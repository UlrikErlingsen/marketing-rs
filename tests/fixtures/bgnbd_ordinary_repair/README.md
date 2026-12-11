# BG/NBD ordinary forecasts at hard inputs

Forty-one forecasts that test how the ordinary BG/NBD forecast proves or replaces its candidate value.
The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098.

Five inputs take that article's CDNOW estimates r = 0.243, alpha = 4.414, a = 0.793 and b = 2.426 (Table 2,
p. 281). The four `lapsed_*` inputs take r, a and b and set
alpha = 0.5; `tiny_b_x1_h13` takes r, alpha and a and sets b = 1e-17. Their histories and horizons are this key's
own. The page is that of the article as published, which is the version read. The other inputs were made up for this key.

- Three zero-repeat customers at a 13-week horizon (`zero_repeat_13w_*`) and five months of two discounted monthly
  walks (`monthly_walk_*`, horizon = month times 365.25/12/7 weeks). The candidate values were already correct,
  and the forecast must keep answering them.
- Five lapsed customers whose probability of being active lies below the binary64 range (about 1e-503 and
  1e-1245), in its subnormal part (about 1.5e-314), or just inside it with log odds above 700. They must answer
  within 1e-9 of max(value, 2^-1022), the accuracy the module documentation states.
- One customer with b = 1e-17 and one repeat purchase (`tiny_b_x1_h13`). The forecast must answer it within 1e-9
  of its key. Until the probability of being active was formed with the denominator `b + (x - 1)`, which is exact
  at x = 1, the forecast had to refuse it; the key, which records the true value, is unchanged.
- Two long-horizon forecasts whose interval tails must enclose the key: one with r + x below one, one with a
  sign-changing Euler series.
- Seventeen inputs of the unit test `guard_keeps_the_old_arithmetic_bit_for_bit` in `src/bgnbd.rs`, named by their
  index in its input sequence (`guard_input_*`). The rounding guard accepts their candidate, but the candidate is
  1.1e-9 to 2.4e-8 from the key. `earlier_expected_if_active` records the candidate, which is also the value that
  version 0.2.2 of this crate returned. That test exempts these inputs from its bit-for-bit assertion, and
  `tests/support/bgnbd_key_checks.rs` checks that all seventeen answer within 1e-9 of the key.
- Six forecasts at the corner of the fit box (a near e^-12, b near e^16), where customer bases with little visible
  dropout fit: x = 0, 1 and 4 at horizons from one to 36 months. Version 0.2.2 returned one of them 4.5e-9 from the
  key and three more 6e-9 to 1.2e-8 from it; all must answer within 1e-9.
- A repeat customer (x = 1) at horizons 1e-16 and 1e-12, whose candidate values lose almost every digit in the
  final subtraction. The forecast must replace them by an enclosed value.

`tools/reference/bgnbd_ordinary_repair/generate.py` computes every key from the exact binary values of
`inputs.json`. Equation 10 with `hyp2f1` and the posterior mixture over the beta dropout distribution, integrated
numerically, must agree to 1e-30, and so must two forms of the probability of being active. Run at 110 and 140
digits, the two routes agree to 8.1e-93 and 2.1e-124, and the two runs give identical files. The mixture
integrates g(p) - k u and adds k u back, which keeps the quadrature fast when a is tiny. Each value is kept to 40
significant digits as a string, since some lie outside the binary64 range. The generator refuses an existing
output path and never replaces `expected.json`. The manifest records the generator's SHA-256, the Python and
mpmath versions and the hash of every other file.

The inputs made for this key, the generator and the prose are MIT OR Apache-2.0. The mpmath licence notice is kept.
