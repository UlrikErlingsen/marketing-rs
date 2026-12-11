# Prediction corners: gamma-gamma cancellation and BG/BB underflow

Independent answers for two corners of the prediction functions.

`gamma_gamma.json`: the gamma-gamma conditional mean `p (v + x m) / (p x + q - 1)`
where `p x + q - 1` is far smaller than its terms, so that forming it in binary64
can change its value or its sign. 461 cases: 4 chosen by hand, 220
with `q` from 2^-60 to 1 and 100 with `q` from 2^-80 to 2^-50, and `p` within
a few units in the last place or a relative 2^-62 to 2^-20 of `(1 - q) / x`; and
120 with `p x` from 0.5 to 1 (half the draws), from 0.01 to 0.5 (a sixth), or
`p` from one to 64 units in the last place below `1 / x` (a third), and `q` equal
to `1 - p x` in exact arithmetic, rounded once and moved by up to three units in
the last place, so that `p x + q - 1` is zero or a few units in the last place of
`q`. 17 more have the binary64 form `(p x - 1) + q` or `(q - 1) + p x`
close to the exact `p x + q - 1` but not within 2^-44 of it, relative to it:
one chosen by hand, at about 2^-40, and 16 drawn at 2^-42 to 2^-41, so
that a mean from that form is off by more than 2^-42.
228 have `p x + q <= 1` in exact arithmetic, where the mean does not
exist and the crate must refuse.

`bgbb.json`: the BG/BB probability of being alive at opportunity `n + 1` with
fixed purchase probability `p` and dropout probability `q`, for histories whose
probability is near or below the binary64 underflow threshold. 313 cases: 8
chosen by hand at the boundary values 0, 1 and the smallest subnormal number,
220 with a history probability from 2^-1400 to 2^-850, and 80 with a
history probability above 2^-900 and a probability of the alive path from
2^-1070 to 2^-1005, and 5 chosen by hand with `n - tx` from 200,000 to
1,000,000, `p` from 2^-42 to 2^-30 and `q` from 2^-22 to 2^-17, where the
history probability is below 2^-970 and the activity is from 0.2 to 0.8; `1 - p`,
`1 - q` or `(1 - p)(1 - q)` lies nearly half a unit in the last place from the
nearest binary64 number.
2 histories have probability zero; there the activity is undefined
and the crate must refuse.

Sources: Peter S. Fader and Bruce G. S. Hardie, 2013, "The Gamma-Gamma Model of
Monetary Value", the authors' technical note, not peer reviewed, equation 5 (the
conditional mean), <https://www.brucehardie.com/notes/025/gamma_gamma.pdf>;
Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee, 2005, "RFM and CLV: Using
Iso-Value Curves for Customer Base Analysis", Journal of Marketing Research
42(4), 415-430, DOI 10.1509/jmkr.2005.42.4.415; Peter S. Fader, Bruce G. S.
Hardie and Jen Shang, 2010, "Customer-Base Analysis in a Discrete-Time
Noncontractual Setting", Marketing Science 29(6), 1086-1108,
DOI 10.1287/mksc.1100.0580, for the BG/BB model with fixed probabilities. The
closed geometric form of route 2 for BG/BB is derived here.

`tools/reference/prediction_corners/generate.py` writes every file here. Every
expected value is computed by two routes that must agree to 1e-60 relative:
exact rational or integer arithmetic on the binary64 arguments (for BG/BB with
`n - tx` above 20,000, mpmath at 120 significant digits summing every path one
by one), and mpmath at 120 or 400 significant digits from a different form.
Expected values have 40 significant digits. Inputs come from a seeded sample
(seed 20261202) built with exact IEEE operations, plus the hand-chosen cases. No
customer data, published example data or library output supplies a value. The
generator refuses to overwrite without `--overwrite`. `manifest.json` records
the Python and mpmath versions and the SHA-256 of every other file. Expected
values must not be changed to make a test pass.
