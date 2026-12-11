# Independent keys for the sBG precision boundaries

Inputs and independently computed answers for the sBG precision boundaries of
the library: subnormal probabilities, the 8-epsilon rule for retention bits,
discounted series at small discounts and at tolerances near one unit in the
last place, and the bounds of the stable likelihood kernel. No customer data or
library output supplies a value. The series shapes alpha = 0.704, beta = 1.182,
held in the `parameters` and named in the `id` of the twelve cases
`series-0.704-1.182-*`, are the Regular segment's estimates first reported in
Fader and Hardie (2007), "How to Project Customer Retention", Journal of
Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074 (p. 9 of the May 2006 working paper, page 11 of the
PDF file), and restated in
Table 2, p. 3, of Fader, Hardie, Liu, Davin and Steenburgh (2018), "'How to
Project Customer Retention' Revisited: The Role of Duration Dependence",
Journal of Interactive Marketing 43, 1-16, DOI 10.1016/j.intmar.2018.01.002
(which writes the shapes gamma and delta).
The other inputs were made up for this key.

`tools/reference/sbg_boundary_keys/generate.py` writes every file here and states the two routes
for each kind of value. It refuses to overwrite without `--overwrite`.
`manifest.json` records the Python and mpmath versions, the mpmath backend
(and the gmpy2 version when gmpy2 is installed) and the SHA-256 of every other
file. Its `generator_sha256` and tool versions are those of the run that wrote
`keys.json`. The generator has changed since then only in its comments and in
the README text it writes; nothing was generated again. Expected values must not be changed to
make a test pass.
