# Exact derivatives of the sBG log likelihood

<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->

This folder holds the generator of the answer key `tests/fixtures/sbg_derivatives` and a sweep against it. The section
"The bar" states, as it was written before any measurement, the bar that the crate's score and Hessian must meet
against that key. The derivation follows it.

## What is measured

The cohort has survivor counts `s_0 >= s_1 >= ... >= s_n`, with `c_t = s_(t-1) - s_t` customers who churn at
renewal `t`. The quantity is the mean log likelihood `l = LL / s_0`, with `LL` the log likelihood that
`sbg::log_likelihood` computes, as a function of `z = (ln alpha, ln beta)`. Its score has two entries and its
Hessian three distinct ones. Each entry is computed at the binary64 values of `alpha` and `beta` that the key
gives, so that no rounding of `exp` enters the comparison.

With `j = t - 1`, `b_t = beta + j`, `D_t = alpha + b_t`, `p_t = alpha / D_t`, `q_t = b_t / D_t`,
`w_t = beta / D_t` and `r_t = beta / b_t`, each entry of the score and Hessian of `-LL` is a sum over the periods
`t = 1, ..., n` of the pieces below (the derivation is below; the key's second route does not use it):

| Entry of `-LL` | Pieces of period `t` |
|---|---|
| score in `ln alpha` | `s_t p_t`, `-c_t q_t` |
| score in `ln beta` | `c_t w_t`, `-s_t p_t r_t` |
| Hessian, `ln alpha` twice | `s_(t-1) p_t q_t` |
| Hessian, mixed | `-s_(t-1) p_t w_t` |
| Hessian, `ln beta` twice | `c_t w_t (alpha + j) / D_t`, `-s_t p_t r_t (j (alpha + j) - beta^2) / (b_t D_t)` |

The magnitude `M` of an entry is the sum over all periods of the absolute values of its pieces, divided by `s_0`,
where the last piece counts as `s_t p_t r_t (j (alpha + j) + beta^2) / (b_t D_t)`. `M` is at least the absolute
value of the entry, and it is the scale at which the sum cancels.

## The bar

For every case of the key and every entry `E` of the score and Hessian of `l`, the crate's value `E^` satisfies

    |E^ - E| <= 1e-14 M.

Where the reason comes from (derived here): each piece is formed by at most 17 binary64 operations counted with
their effect on the piece (the conversion of a count, the sums `beta + j` and `alpha + b_t`, the divisions and
products, and `j (alpha + j) - beta^2` with one fused multiply-add), so its relative error is at most about
`17 u` of its magnitude, with `u = 2^-53`; a compensated (Neumaier) sum adds at most about `2 u M` plus a term of
order `n u^2 M`, below `u M` for the 10,000 periods that the likelihood accepts; the division by `s_0` adds `2 u`.
That is about `21 u M = 2.3e-15 M`; the bar leaves a factor of about four for what this first-order count leaves
out. An uncompensated sum over 10,000 periods could err by about `n u M = 1.1e-12 M` and would not meet the bar.

The two high-precision routes of the key must agree to `1e-30 M` on every entry, or the generator stops.

## The derivation (derived here)

The model is the shifted beta-geometric model of Peter S. Fader and Bruce G. S. Hardie (2007), "How to Project
Customer Retention", Journal of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074 (read in the authors' May
2006 working paper): each customer has a
constant churn probability per renewal, with a beta law of shapes `alpha` and `beta` across customers. A customer
still in the cohort after renewal `t - 1` churns at renewal `t` with probability `alpha / (alpha + beta + t - 1)`.
Everything below is derived here from that statement.

**The likelihood by renewals.** The probability of churning at renewal `t` is the product of the probabilities of
staying at renewals `1, ..., t - 1` and of churning at `t`; the probability of still being in after renewal `n` is
the product of the probabilities of staying. Grouping the logarithms by renewal: every customer at risk at renewal
`t` adds either `ln(alpha / D_t)` (the `c_t` who churn) or `ln(b_t / D_t)` (the `s_t` who stay), with
`b_t = beta + t - 1` and `D_t = alpha + b_t`. So

    -LL = sum over t = 1..n of  c_t ln(1 + b_t / alpha) + s_t ln(1 + alpha / b_t),

which is also the form in which `sbg::log_likelihood` sums the losses. The key's second route uses the other form,
with log-gamma functions, and so checks this step as well.

**First derivatives.** With `u = ln alpha` and `v = ln beta`, `d alpha / du = alpha` and `d b_t / dv = beta`, and
`d b_t / du = d alpha / dv = 0`. With `p_t = alpha / D_t` and `q_t = b_t / D_t = 1 - p_t`:

- `d ln(1 + b_t / alpha) / du = -q_t` and `d ln(1 + alpha / b_t) / du = p_t`, so the score of `-LL` in `u` is the
  sum of `s_t p_t - c_t q_t`.
- `d ln(1 + b_t / alpha) / dv = beta / D_t = w_t` and `d ln(1 + alpha / b_t) / dv = beta (1 / D_t - 1 / b_t) =
  -p_t r_t` with `r_t = beta / b_t`, so the score of `-LL` in `v` is the sum of `c_t w_t - s_t p_t r_t`.

**Second derivatives.** `d p_t / du = alpha (1 / D_t - alpha / D_t^2) = p_t q_t`, so `d q_t / du = -p_t q_t`;
`d p_t / dv = -alpha beta / D_t^2 = -p_t w_t`, so `d q_t / dv = p_t w_t`; `d w_t / dv = w_t - w_t^2 = w_t (1 - w_t)`
with `1 - w_t = (alpha + t - 1) / D_t`; `d r_t / dv = r_t (1 - r_t)` with `1 - r_t = (t - 1) / b_t`. Then:

- in `u` twice: the sum of `s_t p_t q_t + c_t p_t q_t = s_(t-1) p_t q_t`;
- mixed, from the score in `u`: the sum of `-s_t p_t w_t - c_t p_t w_t = -s_(t-1) p_t w_t`. From the score in
  `v` instead, `d w_t / du = -w_t p_t` and `d (p_t r_t) / du = p_t q_t r_t` give `-c_t p_t w_t - s_t p_t q_t r_t`,
  the same, as `q_t r_t = beta / D_t = w_t`;
- in `v` twice: the sum of `c_t w_t (1 - w_t) - s_t d(p_t r_t)/dv`, with
  `d (p_t r_t) / dv = -p_t w_t r_t + p_t r_t (1 - r_t) = p_t r_t (1 - r_t - w_t)` and
  `1 - r_t - w_t = (t - 1) / b_t - beta / D_t = ((t - 1) D_t - beta b_t) / (b_t D_t) = ((t - 1)(alpha + t - 1) - beta^2) / (b_t D_t)`,
  since `(t - 1) D_t - beta b_t = (t - 1)(alpha + beta + t - 1) - beta (beta + t - 1)`.

The fit minimises the mean `-LL / s_0`, so the score and Hessian of the mean log likelihood are those of `-LL`
negated and divided by `s_0`. At `t = 1`, `b_1 = beta` and `r_1 = 1` exactly.

**Where the sums cancel.** The score sums have pieces of both signs and cancel near a maximum, where the score is
near zero; the Hessian in `v` twice cancels where `(t - 1)(alpha + t - 1)` crosses `beta^2`. The other two Hessian
sums have pieces of one sign. Near the line on which `alpha / (alpha + beta)` is fixed and both shapes are large,
the likelihood depends almost only on that ratio, and minus the Hessian is close to singular: its determinant is a
small difference of products of entries that are each accurate. The crate's Cholesky solver judges that matrix;
it refuses one whose condition number, scaled to a unit diagonal, exceeds `1e10`.

**The code.** `src/sbg/screen.rs` forms each piece as listed, `j (alpha + j) - beta^2` with one fused multiply-add,
adds the pieces of each entry by a compensated sum, and divides by `s_0`; the count of roundings is under "The bar".

## The key and the sweep

`generate.py` writes the key; its docstring gives the two routes and the cohorts. `sweep.py` checks the crate on a
grid of the whole search box (every half unit, and the points at `±11.99995`) for the key's cohorts of up to 1,000
periods, against route one at 60 digits, with route two on every 50th point.
