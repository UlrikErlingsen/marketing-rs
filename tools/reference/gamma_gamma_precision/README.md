# Gamma-gamma precision key generator

These scripts write the answer key in `tests/fixtures/gamma_gamma_precision/`. They use Python 3 and mpmath
1.3.0 only, and they never call the crate. Original material, licensed MIT OR Apache-2.0 like the crate.

```sh
python -m pip install --require-hashes -r requirements.txt
python3 -B make_inputs.py inputs.json
python3 -B generate.py inputs.json expected.json
python3 -B fit.py fits.json
python3 -B write_manifest.py .
```

Copy `inputs.json`, `expected.json`, `fits.json`, `requirements.txt` and the fixture `README.md` into the key
folder before `write_manifest.py`. `make_inputs.py` uses exact binary64 operations only, so it writes the same
bytes on every machine. `generate.py` takes about an hour on one core. `fit.py` draws its synthetic amounts
with Python's `random.gammavariate`, which calls the platform's `log` and `exp`; the amounts are rounded to
cents and written as decimal strings, and `fits.json` is the definition of the inputs.
