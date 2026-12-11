# BG/NBD forecasts whose product needs a tight interval

Thirteen synthetic repeat-customer forecasts at long horizons, from 120 to 1031 weeks: large rate shapes (r from 20
to 2000), a nearly homogeneous purchase rate (r = 50000, alpha = 500000) and a customer with 400 repeat
purchases. At each of them the interval that
qualifies the conditional mean within 1e-9 is still too wide for the product with the probability of being
active, so the forecast must refine the interval before it accepts the candidate. The candidate values are
correct, and the forecast must return their bits unchanged.

- `expected.json` holds the keys at 95 digits: the conditional mean, the probability of being active, their
  product, and the posterior integral of the conditional mean.
- `recorded_bits.json` holds the bits that this crate returns for each input, recorded by
  `tools/reference/bgnbd_earlier_bits/record.py --name recorded_bits.json` from the crate source in this repository.
  These are recorded outputs of the crate, not independent keys, and they are the same on macOS arm64 and Linux
  x86_64. The test requires the current forecast to lie within 1e-9 of `expected.json` and, on those two
  platforms, to return the same bits. Until the probability of being active was formed with
  `ln_1p((T - tx) / (alpha + tx))`, the folder held `earlier_bits.json`, the bits of version 0.2.2. The conditional
  means keep those bits; in 12 of the 13 cases the probability of being active and the product changed, the
  probability by at most 9.8e-13 relative, each time closer to `expected.json`.

The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098. `tools/reference/bgnbd_monthly_horizons/generate.py` computes every key from
the exact binary values of `inputs.json` by equation 10 and by a numerical posterior integral, which must agree to
1e-90, at 120 and 180 digits, which must give identical bytes. `tools/reference/bgnbd_earlier_bits/record.py`
records `recorded_bits.json` against a crate source. Neither replaces an existing file. The manifest records the
generator's SHA-256, the Python and mpmath versions and the hash of every other file.

Synthetic inputs, generator and prose are MIT OR Apache-2.0. The mpmath licence notice is kept.
