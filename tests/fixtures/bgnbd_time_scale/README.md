# BG/NBD fits in seconds and milliseconds

These 3 cases test that a BG/NBD fit reaches the largest maximum of the likelihood when the times are given in a
fine unit, where a search that holds `ln alpha` within `[-12, 16]` and starts from the median observation age, both
in the base's own unit, does not reach it. In `seconds-three-histories` and `milliseconds-1719` the maximum puts
`ln alpha` beyond that range, at 16.2 and 21.5; in `milliseconds-1501` it lies inside it, at 13.2, but the
starting values of such a search from the plain median observation age put `ln alpha` between 20.1 and 23.1, beyond
the range and far from the maximum. Each key is the largest
maximum of the weighted likelihood in the base's own unit, in the format of `tests/fixtures/weighted_fits`.

- `bgnbd-time-scale-seconds-three-histories`: three invented histories in days, `(0, 0, 320)` with weight 4,
  `(6, 560, 640)` and `(2, 160, 640)` with weight 1, with every time multiplied by 86,400.
- `bgnbd-time-scale-milliseconds-1501` and `bgnbd-time-scale-milliseconds-1719`: the bases of index 1501 and 1719
  that `tools/reference/bgnbd_two_starts/generate.py` draws from seed 20261202 (23 customers each, weights of 1 and
  from 0.01 to 5), read as weeks, with every time multiplied by 604,800,000 in binary64.

The bases were picked by running the crate's fit. The key is found without the crate, by the two routes of
`tools/reference/weighted_fits/generate.py`: a closed form at 50 digits with Newton's method, and a numerical
integration over the mixing densities at 40 digits that must give the same likelihood and a zero score. Route one
starts from 24 points in the base's own unit: the fit's four starting points at the plain median observation age,
at the weighted median and at 0.1, 0.3, 3 and 10 times the plain median. Unlike the weighted-fit key, route one
here does not require the maximum to lie inside the crate's search box; it requires a stationary point at which
the Hessian of minus the mean log likelihood is positive definite.

The model is that of Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the
Easy Way: An Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.

`expected.json` holds the tolerances that `tests/bgnbd_time_scale.rs` applies, formed as in the weighted-fit key: a
cost window of 1e-9 times (1 + |mean log likelihood|), the log-parameter tolerance from that window and the
smallest eigenvalue of the Hessian, and the log-likelihood tolerance as the window times the total weight.

Run `tools/reference/bgnbd_time_scale/generate.py` with `generate DIR`, then `seal DIR`. Neither replaces an
existing file. The manifest records the SHA-256 of the three generators, the Python and mpmath versions and the
SHA-256 of every other file here; the test pins the manifest's own digest. Original inputs, generator and prose are
MIT OR Apache-2.0; the mpmath notice remains.
