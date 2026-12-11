# Exponential-gamma limit models and identification rule

`generate.py` writes the answer key in `tests/fixtures/exponential_gamma_limits`: for each synthetic base, the two
limit models of the exponential-gamma fit (no dropout and common dropout) with their fitted means and rate, the flags
of the identification rule, the local maxima of the likelihood and the label of the base, and, for a base with a
cancellation at `t = 0`, the path along which its likelihood rises without bound. Its docstring describes the four
parts and their two routes; the key's README gives the derivations, the counts and the tolerances. The script uses
Python and mpmath only and never calls the crate.

```sh
python -m pip install -r requirements.txt
python3 -B generate.py generate OUT
python3 -B generate.py seal OUT
```

Neither command replaces an existing file. Write to a folder outside the repository and compare `inputs.json` and
`expected.json` with the files in the key; the manifest records the SHA-256 of this script and of
`tests/fixtures/exponential_gamma/inputs.json`, from which the base `t0_pooled_weights` is read.

`share_bits.py` prints the bits of the shares that the fit forms on four small inputs, computed with exact rational
arithmetic and one rounding per operation, which `tests/support/exponential_gamma_limit_checks.rs` pins
(`python3 -B share_bits.py`; it needs only Python).
