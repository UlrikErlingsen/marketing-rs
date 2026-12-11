# Exponential-gamma answer key generator

These scripts write the answer key in `tests/fixtures/exponential_gamma/`. They use Python 3.13 and mpmath 1.3.0 only, and they never call the crate.

```sh
python -m pip install -r requirements.txt
python3 -B make_inputs.py inputs.json
python3 -B generate.py inputs.json 60 > expected-60.json
python3 -B generate.py inputs.json 90 > expected-90.json
cmp expected-60.json expected-90.json
python3 -B generate_large_shape.py 60 > large-60.json
python3 -B generate_large_shape.py 90 > large-90.json
cmp large-60.json large-90.json
python3 -B generate_extra.py 60 > extra-60.json
python3 -B generate_extra.py 90 > extra-90.json
cmp extra-60.json extra-90.json
```

After the validator in the key folder has run without a manifest and its output is saved as `validation.json`, `write_manifest.py` writes `manifest.json` from the key folder and the six standard-error logs of the generators.

`generate_extra.py` writes `extra.json`: the median at shapes from 1e-6 to 0.01 and from 1e151 to 1e300, by the closed form and by bisection on the conditional survival, and survival, both log likelihood contributions and retention where `t / alpha` or `h / (alpha + t)` overflows, by the mixture integral and the closed forms.

Write the outputs to a folder outside the repository and compare them with the files in the key. The two precisions must give identical bytes. Standard error carries the largest disagreement between the two routes and the spread of the fit starts.

## Inputs

`make_inputs.py` writes the synthetic inputs. The fixed cases form a grid of 28 shapes `r` (from `1e-12` to `1e15 + 0.5`, including values at, just below and just above 1, 2, 3 and 5) and 14 values of `z = delta * (alpha + t)` (from `2^-1000` to `2^1000`, the edges of the range the crate admits). For each pair the script tries `alpha`, `t` and `h` from fixed lists and keeps the first combination for which every answer is a normal binary64 number. It decides this with the closed forms at 50 digits; that check selects inputs and computes no answer. The two edge values of `z` use exact powers of two, so the product the crate forms is exactly the edge.

The fit data sets draw each customer's rate from a gamma distribution and the lifetime from an exponential distribution with Python's `random.Random` and the recorded seed. Each customer enters at a uniform time within the observation window and is censored at its end. One set pools rounded times with counts as weights, one has fractional weights, and one has no cancellation. The refusal lists hold inputs that the crate must refuse.

## Routes

Route 1 integrates the model's definition: the gamma mixture, over the cancellation rate, of the exponential lifetime. In units `x = alpha * lambda` the mixing density is `x^(r-1) e^(-x) / Gamma(r)`. Survival to `t` is the integral of `e^(-x t / alpha)` against it; the density, the expected remaining lifetime and the discounted remaining lifetime weight the same integrand with `lambda`, `1 / lambda` and `1 / (lambda + delta)`, and divide by the survival where the answer is conditional on `t`. Retention is the ratio of two such survivals. The quadrature is mpmath's tanh-sinh rule. Near zero the integrand is split into its power-law part, integrated exactly as a power, and a remainder without a singularity. Above that, the quadrature runs in `ln x` with break points around the maximum of the integrand, up to a point where the integrand has fallen below `10^-digits * e^-60` of its maximum. mpmath's quadrature stops on an absolute error estimate, so each piece is scaled to a maximum near one before it is integrated. The median comes from bisection on the conditional survival `((alpha + t) / (alpha + t + h))^r = 1/2` in `ln h`.

Route 2 evaluates the closed forms: survival `exp(-r ln(1 + t/alpha))`, the two log likelihood contributions, retention, `(alpha + t) / (r - 1)`, the median `(alpha + t) (2^(1/r) - 1)`, with `2^(1/r) - 1` computed exactly when `1/r` is an integer so that a median halfway between two binary64 numbers rounds the same way at both precisions, and the discounted lifetime `(alpha + t) z^(r-1) U(r, r, z)` with mpmath's `hyperu`. It carries `log10(1 + r)` extra digits, because `hyperu` loses about that many at large `r`.

mpmath's `hyperu` fails where `z` is close to a large `r`: at `r = 1e6 + 0.5` it does not converge for `z = 1e6` or `2e6`, and it returns wrong values without an error for `z = 3e5` and `5e5`. The grid point `r = 1e6 + 0.5`, `z = 1e6` therefore uses `z = 4e6`, where both routes agree, and `generate_large_shape.py` covers `z / r` from 0.5 to 4 at large `r` with two other routes: the gamma mixture over the rate, and the time integral of `exp(-z v) (1 + v)^(-r)` in `y = (z + r) v`, with break points at every power of two up to a point where a bound on the remaining tail is below `10^-(digits + 10)`. mpmath's `expint` is not used anywhere: in the same region it fails or returns wrong values without an error, for example 4.59e352 times the true value at `r = 1000.5`, `z = 500.25` at every working precision from 15 to 65 digits.

Each run computes both routes at the stated precision and stops unless they agree to `10^-(digits - 15)`, relative for the answers and absolute over `max(1, |value|)` for the logarithms. The key holds route 2 rounded to the nearest binary64 number.

## Fits

The maximum-likelihood parameters solve the two score equations, `sum w (c - r ln(1 + t/alpha)) = 0` and `sum w ((r + c) t / (alpha + t) - c) = 0`, where `c` is 1 for a cancellation. mpmath's `findroot` solves them in `(ln r, ln alpha)` from six starting points. At least three must converge, and they must agree to `10^-(digits - 20)`. The generator then checks that the Hessian of the cost `-loglik / weight` is positive definite.

The tolerance for the crate's fit follows from its stopping rule. The crate's search stops when the cost values of its simplex differ by less than `1e-10 * (1 + |cost|)`. The key allows ten times that, `epsilon = 1e-9 * (1 + |cost|)`. Near the maximum, a point whose cost is within `epsilon` of the minimum lies within `sqrt(2 epsilon / lambda_min)` of it in log parameters, where `lambda_min` is the smallest eigenvalue of the Hessian. That distance is the parameter tolerance, and `epsilon` times the total weight is the log-likelihood tolerance. The tolerance assumes that the search ends within that cost window; the crate's search does not certify this, and the key test checks it.

For the data set with no cancellation, the score in `r` is negative everywhere, so the likelihood has no finite maximum. The key records that, and the crate must return a fit that is not converged.
