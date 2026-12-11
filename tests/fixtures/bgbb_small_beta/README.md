# Synthetic BG/BB references for small beta and long histories

These 170 inputs test the BG/BB likelihood, P(alive), the expected purchases and the discounted
expected residual transactions where a small beta meets a long history. Beta runs from 1e-300 to 1e-3 against
n = x from 1 to 1,000,000. Other cases have n above tx, tx above x, few purchases, a small alpha, gamma or delta,
and ordinary parameters. Six long histories (`long_*`) and the two histories of
`tests/bgbb_source_regressions.rs` (`tiny_beta_*`) are where a beta shape summed from left to right as
`beta + n - x` loses the digits of beta or rounds to zero. Each JSON float is used at its exact binary64 value.

The inputs were invented for this key, with one exception. Seven inputs, `ordinary0_*` (six) and
`dert_ordinary`, take the BG/BB estimates of Fader, Hardie and Shang (2010), Table 4, p. 1093 (1.204, 0.750,
0.657, 2.783), rounded to two decimals; the published article was read. Their histories were invented.

The model source is Peter S. Fader, Bruce G. S. Hardie and Jen Shang, 2010, Customer-Base Analysis in a
Discrete-Time Noncontractual Setting, Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580.

The generator is `tools/reference/bgbb_small_beta/generate.py`. It evaluates every value by two routes:

- Route one uses the article's closed forms at 80 digits: the likelihood as the sum over the dropout paths of
  beta-function ratios, P(alive) at the next opportunity, the expected purchases over the next opportunities
  (with the digamma limit at gamma = 1) and equation (14), whose hypergeometric function it sums from the
  defining series.
- Route two calls no beta, gamma or hypergeometric function. It integrates the individual-level probabilities
  numerically over the beta mixing distributions of p and theta, at 80 working digits. Each term of the
  individual-level likelihood is a product of a function of p and a function of theta, so each double integral is
  a product of two one-dimensional integrals; the normalizing constants are integrated as well. mpmath's error
  estimate stays below 1e-50 relative for every integral.

The generator refuses to write a key where any value disagrees between the routes by more than 1e-30;
`manifest.json` records the largest disagreement. `expected.json` holds route one's values rounded to
binary64, the log likelihood to 40 digits, and each case's disagreement. It imports no Rust code, native output
or other answer key.

Six values are subnormal or zero in binary64 (P(alive) near 1e-359, for example), so the test measures relative
error against the smallest normal number when the truth lies below it. Its tolerance is in
`tests/bgbb_small_beta.rs`, with the measured errors it rests on.

Run the generator with `generate --output DIR`, then `seal DIR`. Neither replaces an existing file without
`--overwrite`. The manifest records the generator's SHA-256, the Python and mpmath versions and the SHA-256 of
every other file here; the regression test pins the manifest's own digest. Original inputs, generator and prose
are MIT OR Apache-2.0; the mpmath notice remains.
