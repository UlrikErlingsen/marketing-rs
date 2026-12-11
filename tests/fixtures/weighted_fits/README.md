# Weighted BG/NBD and BG/BB fits

These 22 cases test how the BG/NBD and BG/BB fits use history weights. Each case is a set of histories with
weights, and its key is the maximum of the weighted likelihood: the parameters, the weighted mean and total log
likelihood there, the Hessian of minus the weighted mean in the logarithms of the parameters, and the covariance
that the inverse of the total information gives.

The histories are invented. A weekly simulation that uses only integer arithmetic draws them, so they do not depend
on a platform's floating-point functions: BG/NBD customers observed for 26 or 52 weeks, and BG/BB customers with 6,
8 or 10 opportunities. Identical histories are pooled, and the weights of each case are built from the pooled
counts:

- `counts`: the counts themselves, from 1 to a few hundred;
- `counts_1e9`: the counts times 1,999,993 plus a remainder from 0 to 6, up to about 8.4e8;
- `mixed_scales`: the counts times 3.7e297, with copies of some histories at weights from 1e-300 to 1e200;
- `tiny_scale`: the counts times 1e-300;
- `subnormal`: the counts times the smallest subnormal number, 5e-324;
- `dominant`: the most common history with a purchase counted 30 times more, about a third (BG/NBD) or half (BG/BB) of the total weight;
- `many_tiny`: every history in 20 copies with weights near 1e-5 times its count, and one copy of the most common
  history with weight 1, the largest;
- `near_max_total`: the counts times a factor that puts the total log likelihood near 0.75 times the largest
  finite number.

Cases `A` use one simulated base of each model, cases `B` a second base, for the first three families only.

The models are those of Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the
Easy Way: An Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098
(BG/NBD), and Peter S. Fader, Bruce G. S. Hardie and Jen Shang (2010), "Customer-Base Analysis in a Discrete-Time
Noncontractual Setting", Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580 (BG/BB).

The generator is `tools/reference/weighted_fits/generate.py`. It finds and checks each maximum by two routes:

- Route one evaluates each history's likelihood in closed form with log-gamma and log-beta functions at 50 digits.
  A float search from four starts gives starting points, and Newton's method solves for a zero of the score, with
  the score and the Hessian from mpmath's numerical differentiation of the closed form. A case fails unless the
  Hessian is positive definite there and every log parameter lies at least 1 inside the crate's search box.
- Route two calls no gamma, beta or digamma function. Each term of a history's likelihood is a product of a factor
  in the purchase rate or purchase probability and a factor in the dropout probability. Route two writes each
  factor as a ratio of two integrals over the mixing density without its normalising constant, and the derivative
  of each factor in a log parameter as an integral of the logarithm of the variable. It integrates them
  numerically at 40 digits, after a substitution that removes the singularity at zero of a power below 1/2.
  At route one's point it computes the weighted mean log likelihood and the score.

The generator refuses to write a key where the two likelihoods differ by more than 1e-30 relative or where an entry
of route two's score exceeds 1e-25 times (1 + |mean log likelihood|); `manifest.json` records the largest of both.
It imports no Rust code, native output or other answer key.

`other_local_maxima` lists every other local maximum that one of route one's starts reached, checked by route two
in the same way; one case, `bgbb-A-many_tiny`, has one. A case with a total weight so small that the inverse of its
total information is outside the binary64 range has `null` as its covariance.

`expected.json` holds the tolerances that `tests/weighted_fits.rs` applies. The cost window is 1e-9 times
(1 + |mean log likelihood|); the log-parameter tolerance is the square root of twice that window over the smallest
eigenvalue of the Hessian, the distance at which the quadratic model of minus the mean rises by the window; the
log-likelihood tolerance is the window times the total weight.

Run the generator with `generate DIR`, then `seal DIR`. Neither replaces an existing file. The manifest records the
generator's SHA-256, the Python and mpmath versions and the SHA-256 of every other file here; the test pins the
manifest's own digest. Original inputs, generator and prose are MIT OR Apache-2.0; the mpmath notice remains.
