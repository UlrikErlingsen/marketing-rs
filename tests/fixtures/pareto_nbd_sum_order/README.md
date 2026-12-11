# Pareto/NBD log likelihood at the limit r + x + s = 10000

One synthetic history at the limit of numerical support, where the order of the sum decides: `r =
408.71631176196854`, `s = 4591.2836882380325`, `x = 5000`, `alpha = beta = 2`, `tx = 1`, `T = 2`. In binary64
`(r + x) + s` is 10000 exactly, so the crate evaluates the model, while `r + (x + s)` rounds to
10000.000000000002. For the model, the crate cites Schmittlein, Morrison and Colombo (1987), "Counting Your Customers: Who-Are They
and What Will They Do Next?", Management Science 33(1), 1-24, DOI 10.1287/mnsc.33.1.1 (not opened); the likelihood is written
out in `tests/fixtures/pareto_nbd/EQUATIONS.md`.

`tools/reference/pareto_nbd_sum_order/generate.py` computes the log likelihood with mpmath from the exact binary64
inputs by two routes: the closed form of the dropout integral for `alpha = beta`, derived here, at 70 and at 95
digits, and a numerical quadrature of the integral at 95 digits. The three agree to `1e-60` or better (the
generator records the largest disagreement). `expected.json` keeps the value to 60 significant digits and the
binary64 number nearest to it, found by exact rational comparison. `tests/pareto_nbd_refusal_texts.rs` requires
the crate's log likelihood within 2e-10 absolute plus 2e-12 relative of that number, the tolerance of the fixed
cases in `tests/fixtures/pareto_nbd`.

The generator refuses an existing output path; generate into a new file and compare. The manifest records the
generator's SHA-256, the Python and mpmath versions and the hash of every other file. The generator's hash is that
of the file that ran. Since that run, only the generator's documentation has changed, and no generated value.

Synthetic inputs, generator and prose are MIT OR Apache-2.0.
