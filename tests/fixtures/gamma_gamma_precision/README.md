# Gamma-gamma precision key

This key checks `gamma_gamma::log_likelihood` over the whole admitted range, including large products `p * x`
of the spend shape and the repeat count, and `gamma_gamma::fit` on cohorts with up to 1,000,000,000 repeat
purchases per customer. It was computed with mpmath 1.3.0 by the scripts in `tools/reference/gamma_gamma_precision/`,
which never call the crate. It uses synthetic inputs only. Original material, licensed MIT OR Apache-2.0 like the
crate.

## The density

The log density of a customer's average `m` over `x` repeat purchases, for shapes `p`, `q` and rate `v`, is
equation (1b) of Peter S. Fader and Bruce G. S. Hardie (2013), "The Gamma-Gamma Model of Monetary Value", the
authors' note, <https://www.brucehardie.com/notes/025/gamma_gamma.pdf>; its form (1a) gives the same density.
The model and the integral over the latent rate that gives this density are in Peter S. Fader, Bruce G. S.
Hardie and Ka Lok Lee (2005), "RFM and CLV: Using Iso-Value Curves for Customer Base Analysis", Journal of
Marketing Research 42(4), 415-430, DOI 10.1509/jmkr.2005.42.4.415, equation (3), p. 419; equation (4) on the same
page is the conditional mean. The note's
rate `gamma` is the crate's `v`.

## Files

- `inputs.json`: 8,113 cases `(p, q, v, x, m)`, written by `make_inputs.py` from exact binary64 operations:
  a grid of 11 parameter sets, 11 repeat counts up to 4,294,967,295 and 8 amounts from 1e-200 to 1e200 (968);
  averages at and near the mode `p v / q` for large shapes, where the terms of the textbook form cancel most
  (1,470); 1,500 random cases with shapes from 2^-27 to 2^40 and rates from 2^-330 to 2^330; and every case
  that the crate admits of a grid of extreme values, with subnormal and largest amounts and rates and shapes up
  to the largest binary64 number (4,175). The crate admits positive finite parameters and amounts, a positive
  count, and finite `p * x` and `p * x + q`; an input where `p * x` or `p * x + q` overflows is refused even
  where its log density is inside the binary64 range, and is not in the key.
- `expected.json`: the log density of each case, written by `generate.py`. A case whose value is outside the
  binary64 range has the status `outside_binary64` and must be refused.
- `fits.json`: three synthetic cohorts and their maximum-likelihood fits, written by `fit.py`.
- `manifest.json`: the SHA-256 and byte size of every other file, the counts and the largest disagreement
  between the routes, written by `write_manifest.py`.
- `requirements.txt`: the pinned mpmath version.

## Routes

`generate.py` computes every value twice and stops unless the two agree within `1e-40 * max(1, |value|)`.
Route A is equation (1b) with mpmath's `loggamma`. Route B is equation (1a), with every `ln Gamma` from Euler's
integral by tanh-sinh quadrature and the recurrence `ln Gamma(z) = ln Gamma(z + 1) - ln z` below 10. Each
route works at 60 digits plus the number of digits of the largest term, so that the cancellation of terms of
size `p x ln(p x)` costs no digit of the answer. The written value is route A, rounded once to the nearest
binary64 number. The working precision follows the size of the largest term, so a value far smaller than its
terms is known to an absolute accuracy only: for 37 tiny values (`|l| <= 1.8e-92`) the written number is not the
correctly rounded log density, and it is within 6.7e-63 of it.

`fit.py` solves the score equations of (1b) with mpmath's `findroot` at 80 digits (route A) and checks the
root with numerical first and second derivatives of the total of (1a), without `digamma` (route B): a gradient
below `1e-40` per customer and a negative definite Hessian. Each cohort's maximum is interior; the likelihood
along the ridge where `p` grows with `p v` fixed stays below it.

## Tolerances

They were fixed before the crate's code was compared with the key. A log density must be within
`32 * 2^-53 * (1 + |l| + |ln m| + |ln v|)` of the key: a few roundings of the result and of the logarithms of
the amount and the rate. A fit must report convergence away from the bounds, give log parameters within 1e-5
of the key and a total log likelihood within 1e-10 per customer of the maximum. The bound on the log parameters
was later tightened to 1e-8, which a fit reaches only when its Newton polishing on the analytic score converges;
the fits come within about 2e-14.
