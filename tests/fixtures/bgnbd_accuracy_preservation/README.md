# A BG/NBD candidate that is already accurate

One synthetic zero-repeat forecast (a near 5e-9, b near 1e-7, a horizon of 1897 weeks) whose candidate value, the
value of version 0.2.2 of this crate, is within 1e-9 of the key. The forecast must return that candidate bit for
bit: it replaces a candidate only when an enclosure proves it more than 1e-9 from the true value.
`tests/support/bgnbd_key_checks.rs` checks both the bits and the distance to the key.

The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098. `tools/reference/bgnbd_posterior_keys/generate.py` computes the key from the
exact binary values of `inputs.json`: equation 10 in its direct and its Euler-transformed form must agree to
1e-70. Runs at 110 and 140 digits give identical files. The generator refuses an existing output path and never
replaces `expected.json`. The manifest records the generator's SHA-256, the Python and mpmath versions and the
hash of every other file. Synthetic inputs, generator and prose are MIT OR Apache-2.0. The mpmath licence notice
is kept.
