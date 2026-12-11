# BG/NBD forecasts that the earlier rounding guard accepted wrongly

Twenty-five synthetic forecasts. Twenty-three (`sweep_*`) come from a pseudo-random sweep of extreme parameters
(shapes from 1e-12 to 1e11, x up to 4294967295) at which the rounding guard of the ordinary forecast accepts a
value that is more than 1e-9 from the true one. `power_subtraction` has r = a = 1e6 and b = 1, where the weight
(1-z)^(a-1) and the series nearly cancel. `formed_shape` repeats the input of `sweep_3085`, where the rounded shape
a + b - r - 1 of the Euler series differs from its exact value. Version 0.2.2 of this crate returned all
twenty-five values 1.1e-9 to 2.3e-6 from the key. The forecast must now answer within 1e-9 of the key or refuse;
`tests/bgnbd_earlier_errors.rs` counts both.

The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098. `tools/reference/bgnbd_posterior_keys/generate.py` computes every key from
the exact binary values of `inputs.json`. Equation 10 in its direct and its Euler-transformed form must agree to
1e-70. Where u max(r + x, 1) < 0.2, with u = horizon/(alpha + T), the alternating posterior series checks it too,
and at r = a, b = 1, x = 0 an elementary closed form. Runs at 110 and 140 digits give identical files. The routes
use one library, mpmath, so they are independent formulations, not independent software.

A refusal is never read as an answer: each key records the true value whether or not the forecast answers. The
generator refuses an existing output path and never replaces `expected.json`. The manifest records the
generator's SHA-256, the Python and mpmath versions and the hash of every other file. Synthetic inputs, generator
and prose are MIT OR Apache-2.0. The mpmath licence notice is kept.
