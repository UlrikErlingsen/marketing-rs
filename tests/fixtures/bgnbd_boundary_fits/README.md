# BG/NBD forecasts at fits on the edges of the fit box

297 forecasts at fits where the probability of being active or the conditional mean is hard to form.
The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD
Model, Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098; the conditional mean is its equation 10 on
p. 279, and the probability of being active is the reciprocal of that equation's denominator.

- `alpha_bound_*` (192): the twelve regular-buyer bases of `tests/fixtures/bgnbd_customer_bases`, with the
  parameters that this crate's fit returns for them on macOS arm64. Those fits end with alpha near the upper bound
  of the fit box, e^16, and r from 9.7e5 to 6.4e6. Per base, eight repeat customers (1 to 43 repeat purchases):
  the five whose probability of being active loses the most digits when it is formed from
  `ln((alpha + T) / (alpha + tx))` in binary64, and three at evenly spaced positions, each at horizon zero and at
  13 weeks (the five) or 52 weeks (the three).
- `corner_*` (60): the loyal bases l00, l13 and l15 of the same folder, whose fits end at the corner of the fit box,
  a near e^-12 and b near e^16; ten customers each at 13 weeks and at 36 months of 365.25/12/7 weeks.
- `small_b_x1_*` (32): one repeat purchase with b from 1e-17 to e^-12, for a = 0.793 and a = 2.3, at horizon zero
  and at 13 weeks (r = 0.243, alpha = 4.414, tx = 20, T = 39). These rows take three of the same article's
  CDNOW estimates, r, alpha and a = 0.793 (Table 2, p. 281, of the article as published, which is the version
  read); b, a = 2.3, tx, T and the horizons were chosen for this key.
- `knife_edge_*` (13): forecasts whose candidate value lies so close to the 1e-9 allowance that no enclosure in
  binary64 can qualify it or prove it wrong. Twelve are near the corner of the fit box: the example of the module
  documentation, six more histories and horizons at its parameters, and five at the fitted parameters of l00, l13
  and l15. One is a zero-repeat forecast with a near 5e-10 from a pseudo-random sample. The example's parameters
  are a converged fit of a simulated customer base in which almost no customer drops out, not of a published data
  set.

`tests/bgnbd_boundary_fits.rs` requires every forecast to answer within 1e-9 of the key in all three fields, at
horizon zero too, and the cached forecast to return the scalar bits. In the crate's repository, the unit tests in
`tests/support/bgnbd_midpoint_checks.rs` also require each knife-edge forecast to refuse without the midpoint of an
undecided forecast, and its conditional mean to lie within 2.5e-10 of the key with it.

`tools/reference/bgnbd_boundary_fits/inputs.py` builds `inputs.json` from the fitted parameters and the knife-edge
inputs. `tools/reference/bgnbd_boundary_fits/generate.py` computes every key from the exact binary values of
`inputs.json`: equation 10 with `hyp2f1`, and the posterior mixture over the beta dropout distribution, integrated
numerically, must agree to 1e-30, and so must two forms of the probability of being active. Run at 110 and 140
digits, the two routes agree to 2.8e-103 and 5.1e-133, and the two runs give identical files. Each value is kept to
40 significant digits as a string. The generator refuses an existing output path and never replaces
`expected.json`. The manifest records the generator's SHA-256, the Python and mpmath versions and the hash of every
other file.

The inputs made for this key, the generators and the prose are MIT OR Apache-2.0. The mpmath licence notice is kept.
