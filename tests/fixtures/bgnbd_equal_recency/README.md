# BG/NBD active probability at equal recency

Eight synthetic forecasts for four repeat-purchase histories whose last purchase falls at the end of the
observation period (tx = T), each at horizons 0.5 and 6. At equal recency the time ratio of the active posterior
is exactly zero, so the probability of being active is (b+x-1)/(b+x-1+a). The model is Fader, Hardie and Lee
(2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.

`tools/reference/bgnbd_equal_recency/generate.py` computes each probability as an exact rational number from the
binary64 inputs and prints it at 160 and 220 significant digits, which must agree. It uses only the Python
standard library. `tests/bgnbd_equal_recency.rs` requires the forecast within 1e-9 relative. The generator refuses
an existing output path; generate into a new file and compare. The manifest records the generator's SHA-256, the
Python version and the hash of every other file.

Synthetic inputs, generator and prose are MIT OR Apache-2.0.
