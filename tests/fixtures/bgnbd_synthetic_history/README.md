# A seeded BG/NBD repeat history

`key.json` holds one repeat history and its forecasts at five horizons under the BG/NBD model of Fader, Hardie and
Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098. The parameters r = 1, a = 2 and b = 3 are integers and alpha and both times are
multiples of 1/8 drawn from seed 2026112109, so every input is exact. No customer data or published record supplies
a value.

`tools/reference/bgnbd_synthetic_history/generate.py` writes every file here. It integrates the active posterior in
closed form with Decimal at 75 and 110 digits, which must agree. `validate.py` beside it checks every value against
equation 10 of the article with mpmath's hyp2f1 at 80 digits. Values are kept to 39 significant digits.
`tests/bgnbd_synthetic_history.rs` requires each forecast within a relative 1e-9 and pins this folder's manifest.

The data, generator and prose are MIT OR Apache-2.0.
