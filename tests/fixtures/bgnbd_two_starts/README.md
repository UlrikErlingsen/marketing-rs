# BG/NBD fits whose two starts end at different maxima

These 8 cases test that a weighted BG/NBD fit keeps the better of its two searches. The fit starts one search from
the plain median observation age and, when the weights are unequal, a second from the weighted median, and keeps
the search that ends with the higher total log likelihood. On each base here the two searches end at different
maxima: on the four `plain_median_higher` cases the search from the plain median ends higher, on the four
`weighted_median_higher` cases the search from the weighted median. Each key is the largest maximum of the
weighted likelihood, in the format of `tests/fixtures/weighted_fits`.

The bases are invented. `tools/reference/bgnbd_two_starts/generate.py` draws small bases of 2 to 30 customers with
weights of 1 and from 0.01 to 5 from one seed, using additions, multiplications and rounding to two decimals only,
so they do not depend on a platform's floating-point functions; each case records its seed and index. The bases
were picked by running the crate's fit from each start. The key itself is found without the crate, by the two
routes of `tools/reference/weighted_fits/generate.py`: a closed form at 50 digits with Newton's method, and a
numerical integration over the mixing densities at 40 digits that must give the same likelihood and a zero score.
Route one starts from 24 points here: the fit's four starting points at the plain median, at the weighted median
and at 0.1, 0.3, 3 and 10 times the plain median. Every maximum lies at least 1 inside the search box in each log
parameter.

The model is that of Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the
Easy Way: An Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.

`bounds.json` holds three more bases, on which the search from the weighted median ends converged and the search
from the plain median ends higher but not converged, at the edge of the search box, where no maximum can be keyed.
For each it holds a point inside the box, the best end of a float search from the same 24 points, and the total
log likelihood there at 50 digits by route one's closed form: a lower bound on the largest total. Its window is
1e-4 times (1 + |total|), because a search can stop short of that point on the ridge toward the edge; the lower,
converged end of each base lies farther below.

`expected.json` holds the tolerances that `tests/weighted_fits.rs` applies, formed as in the weighted-fit key: a
cost window of 1e-9 times (1 + |mean log likelihood|), the log-parameter tolerance from that window and the
smallest eigenvalue of the Hessian, and the log-likelihood tolerance as the window times the total weight.

Run the generator with `generate DIR`, then `seal DIR`. Neither replaces an existing file. The manifest records the
SHA-256 of both generators, the Python and mpmath versions and the SHA-256 of every other file here; the test pins
the manifest's own digest. Original inputs, generator and prose are MIT OR Apache-2.0; the mpmath notice remains.
