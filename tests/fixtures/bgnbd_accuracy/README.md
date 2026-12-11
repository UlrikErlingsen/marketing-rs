# BG/NBD zero-repeat forecasts at short and long horizons

103 synthetic zero-repeat forecasts of the ordinary BG/NBD forecast. Ninety-six (`short_*`) vary the rate shape,
the dropout shapes and a short horizon from 1e-16 to 0.0025, which is 4e-18 to 1e-4 of alpha + T. Three
(`subtraction_*`, horizons 1e-16, 1e-12 and 1e-8) are inputs where the final subtraction 1 - w 2F1 of equation 10
cancels almost every digit. Four (`euler_*`) need many terms of the Euler series, at horizons of 100 to 1e12 times
alpha + T. Version 0.2.2 of this crate returned 71 of the 103 values more than
1e-9 from the key, the shortest horizons with no correct digit.

The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098. `tools/reference/bgnbd_accuracy/generate.py` computes every key from the
exact binary values of `inputs.json` by two routes that must agree to 1e-40: the posterior beta integral of the
conditional mean, with a power substitution that removes the endpoint behaviour of the density, and the
Euler-transformed equation 10 (at a = 1 its derivative limit). `expected_if_active` holds the integral and
`analytic_expected_if_active` equation 10. Run at 110 and 140 digits, the routes agree to 1.3e-92 and 2.2e-122,
and the two runs give identical files. Both routes use mpmath; they are two formulations, not two libraries.

The tests require the forecast within 1e-9 relative of the key. The generator refuses an existing output path and
never replaces `expected.json`. The manifest records the generator's SHA-256, the Python and mpmath versions and
the hash of every other file. Synthetic inputs, generator and prose are MIT OR Apache-2.0. The mpmath licence
notice is kept.
