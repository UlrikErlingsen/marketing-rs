# BG/NBD customer bases

Fifty-two synthetic customer bases. Forty of them, 8,571 customers in all, are simulated from the BG/NBD model of Fader, Hardie and Lee
(2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098. No
customer data is included. Sixteen "loyal" bases (l00 to l15) have almost no dropout, so their fits tend to the
corner of the fit box, a near e^-12 and b near e^16. Twenty-four "mixed" bases (m00 to m23) use ordinary
parameters. Each base holds its histories `[x, tx, T]` in weeks, the parameters it was drawn from (`gen`), the
calibration histories 91 days before its end (`cal`) and the purchases inside those 91 days (`actual`).

- `bases.json` comes from `tools/reference/bgnbd_customer_bases/generate.py` with the seeds in the manifest, run
  with Python 3.13.5 and numpy 2.1.3. A run with numpy 2.3.5 on Linux x86_64 gives the same histories,
  calibration histories and purchases in every base; 33 of the 160 values of `gen` then differ in their last bits,
  by at most 8.9e-16 relative, because numpy's logarithm and exponential round differently there. The tests read
  only the histories.
- `outcomes.json` records what version 0.2.2 of this crate returns for each base: whether the fit converged and,
  for a converged fit, which histories refuse a forecast at 13, 26, 39, 52, 78 or 104 weeks and which refuse a
  monthly walk. A walk forecasts the history at 1, 2, 3, ... months of 365.25/12/7 weeks, discounts each month's
  increase at 10 % a year, and stops when the discounted remainder is at most 1e-10 or after 12,000 months; it
  refuses when a month refuses or the cumulative forecast falls. `tools/reference/bgnbd_customer_bases/record.py`
  recorded it against the crate package. These are recorded outputs of the crate, not independent keys.
- `regular_bases.json` holds twelve "regular" bases (r00 to r11, 3,372 customers) from `generate.py --regular`
  with seed 20261119, run with Python 3.13.5 and numpy 2.1.3. Their customers do not follow the model's purchase
  process: each base has a common gap between purchases, drawn from 1 to 8 weeks, each customer buys at a gap
  within 15 % of it, and each actual gap is that customer's gap times a factor within 10 % of one. After each
  purchase a customer drops out with a beta-distributed probability, as in the model. `gen` holds the common gap
  and the two beta shapes. Every fit of these bases by this crate ends with alpha near the upper bound of the fit
  box (ln alpha from 15.993 to 15.9995) and r from about 9.7e5 to 6.4e6, a region the other 40 bases do not reach.
- `regular_outcomes.json` records the same outcomes as `outcomes.json` for the regular bases, from version 0.2.2
  of this crate on macOS arm64 (`record.py --regular`). Version 0.2.2 answers every forecast and walk of them.
- `tests/bgnbd_customer_bases.rs` computes the same outcomes with the current crate and fails when a fit that
  converged there does not converge now, or a forecast or walk that answered there refuses now. It takes about two
  minutes in release and is opt-in: `cargo test --release --test bgnbd_customer_bases -- --ignored`.

The manifest records the generator and recorder hashes, the tool versions, the seeds and the hash of every other
file. The outcomes of version 0.2.2 in `outcomes.json` were recorded on Linux x86_64 and record again identically on
macOS arm64 with the recorder whose hashes the manifest gives. The recorder in the tree has since been ported to
the 0.3.0 API; the `recorder_sha256` hashes are those of the recorder that produced the files. Synthetic data, generator, recorder and prose are MIT OR Apache-2.0.
