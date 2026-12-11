# Exponential-gamma derivatives and screen

`generate.py` writes the answer key in `tests/fixtures/exponential_gamma_derivatives`: for synthetic bases and points
in the fit's search coordinates `(ln r, ln(alpha / m))`, the mean log likelihood, its score and its Hessian, and, at
chosen points, the outcome of the Newton screen and of the wall test. Its docstring describes the two routes (mpmath's
numerical differentiation and automatic differentiation with hyper-dual numbers, both at 100 digits or more), the
scale of each entry and the labels of the screen cases. The script uses Python and mpmath only and never calls the
crate.

```sh
python -m pip install -r requirements.txt
python3 -B generate.py generate OUT
python3 -B generate.py seal OUT
```

Neither command replaces an existing file. Write to a folder outside the repository and compare `inputs.json` and
`expected.json` with the files in the key; the manifest records the SHA-256 of this script.
