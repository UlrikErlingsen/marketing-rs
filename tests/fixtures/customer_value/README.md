# Answer key for the customer value from discounted expected transactions

`clv::discounted_transactions_value(margin, expected_spend, discounted_transactions)` is
`margin * expected_spend * discounted_transactions`, equation (1) on page 417 of Peter S. Fader, Bruce G. S. Hardie and
Ka Lok Lee (2005), "RFM and CLV: Using Iso-Value Curves for Customer Base Analysis", Journal of Marketing Research
42(4), 415-430, https://doi.org/10.1509/jmkr.2005.42.4.415.

All inputs are synthetic. Each input is stored as its binary64 bit pattern in hexadecimal; `readable` repeats it in
decimal for people. Each expected value is the exact product of the three inputs rounded once to the nearest binary64
number, ties to even, and is compared bit for bit. A refusal names the first failed check: `margin` (not finite),
`margin_fraction` (above 1: the margin is a fraction of revenue), `spend`, `transactions`, `overflow` (the rounded
product is infinite) or `underflow` (no input is zero and the rounded product is below 2^-1022 in magnitude). Any zero
input gives positive zero. A negative margin, for a customer served at a loss, has no lower limit.

Every case with a finite margin above 1 is followed by a companion case of the same family with the suffix
`_fraction`: the margin divided by a power of two into [0.5, 1), and the expected spend, or else the discounted
transactions, multiplied by the same power where that is exact. The exact product and the significands of the three
inputs are unchanged, so the companion tests the same rounding as the case it follows; 80 cases have one.

The key has 825 cases: 678 values and 147 refusals. The last 53, of the family `tie_dropped_bits`, test the rounding of the
longest products. The crate forms the exact product of the three
significands, of up to 159 bits, folds it to 128 bits and keeps the dropped bits as one flag. In these cases the bits
below the kept 53 are exactly one half down to the fold, so only the dropped bits decide that the product rounds up.
They cover products of 157, 158 and 159 bits; a kept part that is even, odd, or all ones so that the result rounds up
into the next power of two; only the lowest, only the highest, all or some of the dropped bits set; and positive and
negative margins. `search_ties.py` in the same folder found them once with the Python standard library. The generator
holds them as fixed bit patterns and checks each one again.

Two independent routes computed every value and agree on every bit: exact `fractions.Fraction` arithmetic with an
integer rounding to the binary64 grid, and exact `decimal` multiplication at 2,500 digits, rounded by Python's
correctly rounded conversion from a decimal string. The generator is `tools/reference/customer_value/generate.py`; it
uses the Python standard library only and never calls the crate. `runtime.json` records the Python version.
`manifest.json` records the SHA-256 and size of every other file. An expected answer is never rewritten to make a test
pass.
