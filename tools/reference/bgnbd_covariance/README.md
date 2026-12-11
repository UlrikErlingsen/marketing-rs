# BG/NBD covariance key

`generate.py` builds the answer key in `tests/fixtures/bgnbd_covariance`: at each point of its `inputs.json`, the
total observed information of a BG/NBD customer base in `(ln r, ln alpha, ln a, ln b)`, by two routes that share no
code (log-gamma functions with `mpmath.diff` at 60 digits; explicit sums of logarithms with second differences of
step `1e-30` at 120 digits), which must agree to `1e-30` of the largest entry; then its Cholesky pivots, its condition
number after scaling to a unit diagonal and its inverse at 60 digits. The key's README describes the cases and the
bar the tests apply.

    python3 tools/reference/bgnbd_covariance/generate.py generate tests/fixtures/bgnbd_covariance
    python3 tools/reference/bgnbd_covariance/generate.py seal tests/fixtures/bgnbd_covariance

Neither command replaces an existing file. The key was made on 2026-12-05 on Linux x86_64 with Python 3 and mpmath
1.4.1 (`requirements.txt`), in 5 minutes 6 seconds with four worker processes; the largest disagreement of the two
routes was 2.8e-55 of the largest entry of a case. The same day one case was added to `inputs.json` and the whole
key was made again into a new folder (2 minutes 24 seconds with four worker processes): the 42 earlier cases of
`expected.json` came out with the same bytes, and the added case's routes agreed to 2.8e-60.
