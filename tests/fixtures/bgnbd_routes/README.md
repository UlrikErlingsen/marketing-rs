# BG/NBD forecasts that depend on a single step of the ordinary forecast

Eight synthetic inputs from a pseudo-random sample of 300,000 forecasts whose inputs are built from exact binary64
operations (eight families, from ordinary parameters to the corner of the fit box and repeat counts up to
`u32::MAX`), each at a point where one step of the ordinary forecast decides the result:

- `completed_refines_the_product_*`: the candidate is correct, but its first interval is too wide for the product
  with the probability of being active; the forecast must narrow the interval of the untransformed series before
  it accepts the candidate.
- `disproved_tries_the_direct_series_*`: an interval proves the Euler candidate wrong, and the forecast returns the
  value of the untransformed series, which an interval then qualifies, rather than a midpoint.
- `short_series_gate_*`: a zero-repeat forecast that both series refuse, where the short posterior series is not
  used as a candidate, because its ratio bound `u max(r, 1)` exceeds 1/8. The forecast refuses it.

- `recorded_bits.json` holds what this crate returns for each input, the bits of the three fields or the refusal
  text, recorded by `tools/reference/bgnbd_earlier_bits/record.py --name recorded_bits.json` from the crate
  source in this repository. These are recorded outputs, not independent keys, and they are the same on macOS
  arm64 and Linux x86_64. `tests/bgnbd_routes.rs` requires the same texts everywhere and the same bits on those
  two platforms; on another platform, whose maths library can round differently in the last bits, it requires
  the accuracy of 1e-9 against `expected.json` in place of the bits.
- `expected.json` holds independent keys from `tools/reference/bgnbd_posterior_keys/generate.py --key routes`:
  equation 10 of Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
  275-284, DOI 10.1287/mksc.1040.0098, in its direct and its Euler-transformed form, which must agree to 1e-70,
  at 110 and 140 digits, which give identical files. The test requires every returned value within 1e-9 of it.

The manifest records the generator's SHA-256, the Python and mpmath versions and the hash of every other file.
Synthetic inputs, generator and prose are MIT OR Apache-2.0. The mpmath licence notice is kept.
