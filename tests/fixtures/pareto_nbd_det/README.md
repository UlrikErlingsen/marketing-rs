# Pareto/NBD discounted expected transactions: answer key

The discounted expected transactions (DET) of one history are the present value, standing at the observation age `T`, of the expected future purchases over an infinite horizon, discounted continuously at rate `delta`. The quantity and its closed form are stated in Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "RFM and CLV: Using Iso-Value Curves for Customer Base Analysis", Journal of Marketing Research 42(4), 415–430, DOI 10.1509/jmkr.2005.42.4.415: equation (2) on page 418, defined by equations (A3) to (A5) on page 428, with the likelihood of equation (A1) on page 428. This key checks `pareto_nbd::discounted_expected_purchases`. It was computed with mpmath 1.3.0 by the scripts in `tools/reference/pareto_nbd_det/`, which never call the crate.

## Files

- `inputs.json`: the synthetic inputs, written by `make_inputs.py`: 406 fixed cases and 17 inputs that must be refused.
- `expected.json`: the answers, written by `generate.py` at 60 and 90 digits with identical bytes.
- `validate.py`: checks every answer by a third route at 80 digits and checks the manifest. It reads only.
- `validation.json`: the output of `validate.py`, run before the manifest was written.
- `manifest.json`: SHA-256 and byte size of every other file, the counts and the largest disagreement between routes.
- `requirements.txt`, `runtime.json`: the pinned mpmath version and the Python build that ran the scripts.

## Inputs

The fixed cases are a grid over the dropout shape `s` (1e-8, the smallest the module supports, 0.05, 0.5, 0.999, 1, 1.001, 1.5, 3, 20 and 500), the relation of `alpha` to `beta` (below, equal, `2^-30` above in relative terms, and above), and five histories: no repeat purchase, one repeat inside the period, five with the last at `T`, fifty, and two thousand. The purchase shape `r` cycles through 0.3, 1.2 and 8. Each grid cell takes up to two discount rates from 1e-8, `ln(1.1)`, 2.5 and 1000, in a fixed order: the first two for which the closed form at 30 digits gives a value within a factor of `2^100` of the normal binary64 range; that check only selects inputs. Four cells, without a repeat purchase and with `s = 500`, have no such rate. Fourteen more cases sit at the edges of the range the crate admits: `delta (beta + T)` at `2^-1000` and `2^1000`, `r + x + s` at the module's limit of 10000, the smallest supported `r` and `s`, time ratios near the module's `1e-150` limit, `t_x` a hair below `T`, an observation much longer than both rate parameters, and the two cases on the rounding of the scaled inputs described under Tolerance.

The refusal cases cover a discount rate that is zero, negative, not a number or infinite; invalid parameters and histories; shapes and time ratios outside the module's support; and `delta (beta + T)` outside `2^-1000` to `2^1000`.

## Routes

`generate.py` computes every answer twice at the stated precision and stops unless the two agree to `10^-(digits - 15)` relative.

- Route 1 integrates the model's definition. Up to constants that cancel, DET is `N / (D_alive + D_dead)`. The numerator `N` is the average of `lambda / (mu + delta)` over the rates of customers alive at `T`: the integral of `lambda^(x+1) e^(-lambda T)` against the gamma density of `lambda`, times the integral of `e^(-mu T) / (mu + delta)` against the gamma density of `mu`. The denominator is the likelihood of the history, split into a customer alive at `T` and one who dropped out at an unobserved time `tau` between `t_x` and `T`. The four rate integrals of `N` and `D_alive` are tanh-sinh quadratures. `D_dead` is a quadrature over `tau`, with the rate integrals inside it at fixed `tau` taken as gamma integrals. Neither equation (2) nor equation (A1) is used.
- Route 2 evaluates equation (2), with `L` from equation (A1) through mpmath's `hyp2f1` in the branch the article gives for the sign of `alpha - beta`, with the series allowed up to `10^6` terms because at `r + x + s` near 10000 its terms peak after tens of thousands. It writes `Psi(s, s; z) = z^(1 - s) exp(z) E_s(z)` and computes `exp(z) E_s(z)` from the continued fraction `1/(z + s/(1 + 1/(z + (s + 1)/(1 + ...))))`. The value lies between any two consecutive truncations, and the generator continues until two consecutive truncations agree to `10^-(digits + 5)`. Only where that does not happen within `2^14` levels, which is for small `z` with small `s`, does it use mpmath's `hyperu`. mpmath's `hyperu` and `expint` fail, sometimes without an error, where `z` is close to a large shape. There the continued fraction converges within a few dozen levels, so neither function is used in that region.

The key holds route 2 rounded to the nearest binary64 number. The largest disagreement between the routes was 7.7e-57 at 60 digits and 1.9e-86 at 90 digits, both at `scaled_times_equal` (f405), where `r + x + s` is 9999.

`validate.py` checks every answer by a third route at 80 digits and requires the same binary64 number. It writes DET as the activity probability times `(r + x) / (alpha + T)` times `(beta + T) exp(z) E_s(z)`, with `z = delta (beta + T)`. The activity probability uses the likelihood (A1) in the branch for the opposite sign of `alpha - beta`, through the analytic continuation of `hyp2f1`; for `alpha = beta` the two branches coincide. `exp(z) E_s(z)` is the time integral of `exp(-z v) (1 + v)^(-s)`. No case rests on a single route.

## Tolerance

The crate states a relative error of at most `1e-9` for this function. `expected.json` records it, and the test compares every fixed case against it. The crate also computes, for each call, a bound on the error from four parts: the rounding of the scaled inputs of the likelihood, the error of the likelihood's log ratio, the bound of the shared evaluation of `exp(z) E_s(z)`, and the rounding of the combination. An internal test checks that this bound covers the true error, measured against this key, on every fixed case. The crate refuses a call whose bound exceeds `1e-9`; that refusal is a guard that never applies to a value in the normal range, because a bound that large needs an activity probability below `exp(-3.5e5)`. The tolerance is not a model uncertainty.

Two fixed cases are there for the rounding of the scaled inputs: `narrow_width` (f404), with `t_x` a few units in the last place below `T`, and `scaled_times_equal` (f405), with `t_x` one unit below `T = 1` and `alpha = 3`, where `t_x` and `T` divided by the largest of `alpha`, `beta` and `T` round to the same number although the true dropout term is not zero.

## Replay

```sh
python -m pip install -r requirements.txt
cd tools/reference/pareto_nbd_det
python3 -B make_inputs.py /tmp/inputs.json
python3 -B generate.py /tmp/inputs.json 60 > /tmp/expected-60.json
python3 -B generate.py /tmp/inputs.json 90 > /tmp/expected-90.json
cd ../../../tests/fixtures/pareto_nbd_det
python3 -B validate.py
```

Each pair of outputs must be identical and equal to the file in this folder. The inputs are synthetic; no customer data is used.
