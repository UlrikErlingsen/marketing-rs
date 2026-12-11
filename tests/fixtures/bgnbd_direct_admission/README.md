# One bracket of the untransformed BG/NBD series

One synthetic input of the untransformed series of equation 10, the series the ordinary forecast uses when the
Euler series fails its rounding guard: `a = 40000`, `b = 1.5`, `s = 2.5`, `z = 0.05` and a weight exponent
`log_weight` of -2051.7519782093386, the value that the unit test
`direct_series_closed_form_rescaling_and_refusals` in `src/bgnbd.rs` forms as `40000 * (-0.05).ln_1p() + 0.98.ln()`. The series
2F1(a, b; b; z) is then (1-z)^-a, so the bracket 1 - w 2F1 is about 0.02 and cancels about two digits.

The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098. `tools/reference/bgnbd_direct_admission/generate.py` computes the key from
the exact binary values of `inputs.json` as the elementary -expm1(log_weight - a log1p(-z)) and requires mpmath's
hyp2f1 form to agree within 1e-80. Runs at 110 and 140 digits give identical files.

The series is a candidate: its own rounding bound chooses it, and an enclosure from the original parameters decides
whether a forecast returns it. `tests/support/bgnbd_key_checks.rs` checks that the series answers within 2e-11 of the
key. The generator refuses an existing output path and never replaces `expected.json`. The manifest records the
generator's SHA-256, the Python and mpmath versions and the hash of every other file. Synthetic input, generator
and prose are MIT OR Apache-2.0. The mpmath licence notice is kept.
