# Exponential-gamma answer key

Each customer's time to cancellation is exponential with its own rate, and the rates are gamma with shape `r` and rate parameter `alpha`. This key checks every answer of `exponential_gamma` and the shared function `exp(z) E_r(z)` behind the discounted lifetime. It was computed with mpmath 1.3.0 by the scripts in `tools/reference/exponential_gamma/`, which never call the crate.

## Files

- `inputs.json`: the synthetic inputs, written by `make_inputs.py`: 392 fixed cases, 451 `(r, z)` pairs for the shared function, 8 fit data sets with their seeds, 43 inputs that must be refused and 7 fit inputs that must be refused (empty data, zero total weight, a negative or infinite weight, a time that is not a number or infinite, and data whose times are all zero).
- `expected.json`: the answers, written by `generate.py` at 60 and 90 digits with identical bytes.
- `large_shape.json`: 114 `(r, z)` pairs with `z` close to a large `r`, inputs and answers, written by `generate_large_shape.py` at 60 and 90 digits with identical bytes.
- `extra.json`: 46 median cases at extreme shapes and 6 cases with overflowing time ratios, inputs and answers, written by `generate_extra.py` at 60 and 90 digits with identical bytes.
- `validate.py`: checks the three answer files by a third route at 80 digits and checks the manifest. It reads only.
- `validation.json`: the output of `validate.py`, run before the manifest was written.
- `manifest.json`: SHA-256 and byte size of every other file, the counts and the largest disagreement between routes.
- `requirements.txt`, `runtime.json`: the pinned mpmath version and the Python build that ran the scripts.

## Which answers are stated and which are derived

Survival, the density and the hazard are stated in Donald G. Morrison and David C. Schmittlein (1980), "Jobs, Strikes, and Wars: Probability Models for Duration", Organizational Behavior and Human Performance 25(2), 224–251, equations (10), (11) and (13), DOI 10.1016/0030-5073(80)90065-3, and again in Marnik G. Dekimpe and Donald G. Morrison (1991), "A Modeling Framework for Analyzing Retail Store Durations", Journal of Retailing 67(1), 68–92, Appendix A.2. The likelihood contributions of a cancelled and of a still active customer are stated in Dekimpe and Morrison (1991), Appendix B. The expected remaining lifetime is stated in Morrison and Schmittlein (1980), equation (12), and in Donald G. Morrison (1978), "On Linearly Increasing Mean Residual Lifetimes", Journal of Applied Probability 15(3), 617–620, Section 2, DOI 10.2307/3213124. The median remaining lifetime is stated in Morrison and Schmittlein (1980), Appendix A.1 on page 247, from its equation (A1).

Retention over a further time and the discounted remaining lifetime are derived here and are not printed in the cited articles. The crate's module documentation shows the derivations. Like every other answer, they are checked here by two independent routes and a third in the validator.

## Routes

`generate.py` computes every answer of `expected.json` twice, at the stated precision, and stops unless the two agree to `10^-(digits - 15)`, relative for the answers and absolute over `max(1, |value|)` for logarithms.

- Route 1 integrates the model's definition: the gamma mixture of exponential lifetimes, over the rate, with mpmath's tanh-sinh quadrature. The density, the expected remaining lifetime and the discounted lifetime weight the mixture with `lambda`, `1 / lambda` and `1 / (lambda + delta)`. For the shared function it is `E[1 / (z + S)]` for `S` gamma with shape `r` and scale one. The median is found by bisection on the conditional survival at one half.
- Route 2 evaluates the closed forms. The discounted lifetime and the shared function use the confluent hypergeometric function, `exp(z) E_r(z) = z^(r - 1) U(r, r, z)`, through mpmath's `hyperu`.

The written answer is route 2 rounded to the nearest binary64 number. The largest disagreements between the routes were 6.2e-47 (retention) at 60 digits and 1.1e-76 (retention) at 90 digits, all answers together.

`validate.py` checks every answer by a third route at 80 digits and requires the same binary64 number: survival through the regularized incomplete beta function `I_x(r, 1)` with `x = alpha / (alpha + t)`, the density as its numerical derivative, retention as a ratio of two such survivals, the expected remaining lifetime through the beta function, the median by a secant root of the incomplete-beta retention at one half, and the discounted lifetime and the shared function as the time integral of `exp(-z v) (1 + v)^(-r)`, a form neither generator route uses for them. A fit is checked through the profile likelihood.

### z close to a large r

mpmath's `hyperu` fails where `z` is close to a large `r`. At `r = 1e6 + 0.5` it does not converge for `z = 1e6` or `z = 2e6`, and for `z = 3e5` and `z = 5e5` it returns wrong values without an error; route 1 disagreed with it by a factor of order one and by 41,707 orders of magnitude. mpmath's `expint` also fails in that region, or returns a wrong value without an error: at `r = 1000.5` with `z = 500.25`, `exp(z) * expint(r, z)` is 4.59e352 times the true value at every working precision from 15 to 65 digits, and correct at 70 digits and above (measured against the continued fraction at 120 digits). The key therefore uses neither function there.

- In `expected.json` the grid point `r = 1e6 + 0.5` with `z = 1e6` is replaced by `z = 4e6`, where both routes agree at both precisions.
- `large_shape.json` covers the region instead: `r` near 1e3, 1e4, 1e5 and 1e6, at and next to integers, with `z / r` from 0.5 to 4, plus the four `hyperu` inputs above. Route A is the gamma mixture over the rate; route B is the time integral of `exp(-z v) (1 + v)^(-r)`. They agreed to 1.3e-61 at 60 digits and 1.9e-91 at 90 digits. The validator checks this file by the continued fraction `1/(z + r/(1 + 1/(z + (r + 1)/(1 + ...))))` at 80 digits, whose value lies between any two consecutive truncations.

No case of any answer file rests on a single route.

## Tolerances

The tolerances are the accuracy that the module documentation states for each function, not a model uncertainty. `expected.json` and `large_shape.json` record them:

- survival and retention: `|error| <= 1e-15 * (1 + |ln v|) * |v|`;
- each log likelihood: `|error| <= 4e-15 * (1 + |ln r| + |ln alpha| + (r + 1) * ln(1 + t / alpha))`;
- expected remaining lifetime: relative `1e-15`;
- median remaining lifetime: `|error| <= 1e-15 * (1 + ln(2) / r) * |v|`;
- discounted lifetime and the shared function: relative `1e-12`. The crate's internal test also requires each value of the shared function to be within its own computed bound, plus half a unit for the rounding of the key.

A `null` expected remaining lifetime means `r <= 1`: the mean is unbounded and the crate returns `None`. A `null` median means that the median is outside the normal binary64 range, so the crate must refuse it. In `expected.json` there are 28 such cases, at `r = 1e-12` and `r = 1e-6`, where `2^(1/r)` exceeds every finite number by itself.

### Extreme shapes and overflowing ratios

`extra.json` holds two sections.

- `median_shape`: the median remaining lifetime `(alpha + t) (2^(1/r) - 1)` for `r` from 1e-6 to 0.01, where `2^(1/r)` alone exceeds the binary64 range, and for `r` from 1e151 to 1e300, where `2^(1/r) - 1` is close to `ln 2 / r`. For the small shapes, `alpha` and `t` are powers of two chosen so that the median lies within a factor of two to four below the largest finite number, far inside the range, or a factor of two to four above it, so that no case sits within the crate's tolerance of the edge. Four cases use other values: M039 has `alpha = 1e-300`, an example of a representable median at `r = 5e-4`, and M040, M042 and M044, at the large shapes, have `alpha = 1e300`. There are 30 answers and 16 nulls the crate must refuse. Route 1 is the closed form; route 2 is bisection on the conditional survival `((alpha + t) / (alpha + t + h))^r = 1/2` in `ln h`. They agreed to 1.2e-55 at 60 digits and 2.6e-86 at 90 digits. The validator solves the incomplete-beta retention for one half with a secant root in `ln h`, and for each null checks that the root lies outside the normal range. The tolerance in this region is the one the crate states for the median everywhere, `1e-15 * (1 + ln 2 / r)` relative; at `r = 5e-4` that is `1.4e-12`.
- `ratio_overflow`: survival, both log likelihood contributions and retention where `t / alpha` or `h / (alpha + t)` exceeds the largest finite number while the answers are normal numbers. Route 1 is the gamma-mixture integral; route 2 the closed forms. They agreed to 1.5e-61 at 60 digits and 2.4e-91 at 90 digits.

## Fits

The seven fit data sets with cancellations have a maximum-likelihood point found by mpmath's `findroot` on the two score equations from six starting points; at least three must converge and agree. The tolerance of the crate's fit follows from its stopping rule: its search stops when the cost values of its simplex differ by less than `1e-10 * (1 + |cost|)`, with cost `-loglik / total weight`. The key allows ten times that, `epsilon = 1e-9 * (1 + |cost|)`. Near the maximum, a point whose cost is within `epsilon` of the minimum lies within `sqrt(2 epsilon / lambda_min)` in `(ln r, ln alpha)`, where `lambda_min` is the smallest eigenvalue of the Hessian of the cost. That distance is the parameter tolerance of each data set, and `epsilon` times the total weight is its log-likelihood tolerance. The tolerance assumes that the search ends within that cost window; the search does not certify this, and the test checks it. The data set without cancellations has no finite maximum, and the crate must return a fit that is not converged.

The crate's search works with the weights divided by the largest weight and then by their total, so the tests also check that the same data with every weight multiplied by a power of two, from the factor that makes the largest weight the smallest subnormal number to the one that makes it nearly the largest finite number, gives the same parameters bit for bit, and that unit weights multiplied by 5e-324, 1e-320, 1e-300, 1e10, 1e300, 1e305 and the largest finite number do too.

## Replay

```sh
python -m pip install -r requirements.txt
cd tools/reference/exponential_gamma
python3 -B make_inputs.py /tmp/inputs.json
python3 -B generate.py /tmp/inputs.json 60 > /tmp/expected-60.json
python3 -B generate.py /tmp/inputs.json 90 > /tmp/expected-90.json
python3 -B generate_large_shape.py 60 > /tmp/large-60.json
python3 -B generate_large_shape.py 90 > /tmp/large-90.json
python3 -B generate_extra.py 60 > /tmp/extra-60.json
python3 -B generate_extra.py 90 > /tmp/extra-90.json
cd ../../../tests/fixtures/exponential_gamma
python3 -B validate.py
```

Each pair of outputs must be identical and equal to the file in this folder. The inputs are synthetic; no customer data is used.
