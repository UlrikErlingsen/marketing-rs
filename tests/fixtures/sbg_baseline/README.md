# Independent keys for sBG mean churn and the constant-churn baseline

289 original synthetic cases, written by `generate.py` from a seeded random
generator. No customer data, published example, worked example or library
output supplies an input or an answer.

Each decimal input is first converted to its exact binary64 rational. The
generator then computes:

- 83 mean-churn cases: `alpha / (alpha + beta)`, an exact fraction.
- 80 discounted-comparison cases: `(1 + d) / (d + alpha / (alpha + beta))`, an
  exact fraction.
- 60 likelihood cases: for survivor counts `s[0], ..., s[n]` and a supplied
  probability `p`, `sum over t = 1..n of (s[t-1] - s[t]) * ln(p * (1 - p)^(t-1))
  + n * s[n] * ln(1 - p)`.
- 66 baseline cases: the exact fraction `p = (s[0] - s[n]) / (s[0] + ... + s[n-1])`
  and the log likelihood at that exact `p`. Six are chosen by hand. Cases with no
  departures, or with departures equal to the exposure, record no interior
  answer (`null`).

Logarithms use Python's Decimal at 80 and 110 digits, and the generator stops if
the two runs differ by more than one part in 10^60. Every answer is written with
30 significant digits. The tests accept a relative difference of 2e-12.

The formulas come from the shifted-geometric survivor function `(1 - p)^t` and
the beta mean `alpha / (alpha + beta)`, both stated in Fader and Hardie (2010),
"Customer-Base Valuation in a Contractual Setting: The Perils of Ignoring
Heterogeneity", Marketing Science 29(1), 85-93, DOI 10.1287/mksc.1080.0482,
pages 87 and 89, and from the sum `(1 + d) / (d + theta)` of its Technical
Appendix (the authors' note, November 2008, updated January 2011), equation (B1).

`edge.json` holds 12 more cases from the same generator, chosen by hand: mean
churn at `(alpha, beta)` = `(2, 1e-20)`, `(1e-20, 1e-20)`, `(0.5, 2)` and
`(2, 7)`, and the discounted comparison at each of them with discounts 0 and
16. None of these inputs is refused.

`python3 -B generate.py --check` regenerates both files in memory and compares
them byte for byte. `python3 -B generate.py DIR` writes both into `DIR` and
refuses to replace an existing file. `python3 -B generate.py --manifest` writes
`manifest.json` and `../sbg_baseline.seal.json` after that comparison passes. The fixture and generator are
MIT OR Apache-2.0.
