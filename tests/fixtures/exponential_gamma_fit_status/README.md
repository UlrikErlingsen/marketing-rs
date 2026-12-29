# Exponential-gamma fits on a ridge toward common dropout

Two synthetic customer bases for `tests/exponential_gamma_fit_status.rs`, written by
`tools/reference/exponential_gamma_fit_status/generate.py`, which never calls the crate. No customer data: every
customer is drawn from the recorded generator that the generator's documentation describes, and every weight is 1.

| Base | Customers | Cancellations | Times |
|---|---|---|---|
| `days_1000` | 1,000 | 142 | whole days, rounded up; rates gamma with shape 2 and mean 0.3 per 365 days; observed up to 365 days |
| `weeks_10000` | 10,000 | 251 | whole weeks, rounded up; rates gamma with shape 50 and mean 0.05 per 365 days; observed up to 365 days |

`ridge_bases.json` holds, per base, the times `t` in the base's unit, a string of `0` (active at `t`) and `1`
(cancelled at `t`) in the same order, the SHA-256 of the rows, and the values `exact` that the generator computed
with mpmath at 60 digits on the exact shares (each customer `1 / n`):

- `D`, the cancelled share, and `m`, the mean time served;
- the common-dropout rate `D / m` and mean `D (ln D - ln m - 1)`: the maximum of the mean log likelihood of
  exponential lifetimes with one common rate, the limit of the exponential-gamma model as `r` and `alpha` grow with
  `r / alpha` fixed;
- `Q = D m2 / (2 m) - mc`, with `m2` the mean squared time and `mc` the mean time of the cancellations. Over `r`, the
  mean log likelihood at a large `alpha` is the common-dropout mean plus `Q / alpha` and less, so a negative `Q`
  means that it approaches that mean from below;
- the profile, the mean log likelihood maximised over `r` (at `r = D / M`, `M` the mean of `ln(1 + t / alpha)`), at
  `alpha = m e^z` for `z = 0, 3, 6, 9, 11, 11.999` and `12`. `12` is the upper wall of the fit's search box in
  `ln(alpha / m)`.

The generator stops unless `Q < 0`, the profile rises from each point to the next, and the profile at the wall still
lies below the common-dropout mean, by `1.29e-11` on `days_1000` and `3.91e-12` on `weeks_10000`. Those gaps are
about `0.06` and `0.03` of the fit's tolerance `1e-10 (1 + |l|)`. These are observations at the listed points, not a
proof that no interior maximum exists elsewhere.

On both bases the fit's search stops just short of the upper wall of `ln(alpha / m)`, where minus the Hessian is too
ill-conditioned for the exact Newton screen to decide, and its mean log likelihood there is below the common-dropout
mean. The test checks that the fit compares the common-dropout model first and reports
`FitStatus::AtModelLimit(ModelLimit::CommonDropout)`, with the rate and the mean of that model within the limit
models' tolerance of the values here: `8 (n + 4) 2^-53` relative for the rate and `8 (n + 4) 2^-53 M` for the mean,
`M = D (1 + |ln D| + |ln m|)`.

`manifest.json` records the size and SHA-256 of every other file here and the SHA-256 of the generator. The generator's hash is that of the file that ran. Since that run, only the generator's documentation has changed, and no generated value. Python 3.13 with mpmath 1.3.0
(`requirements.txt`). The recipe calls the platform's `ln`, `cos`, `sqrt` and `pow` before times are rounded to whole
days or weeks, so a replay on another platform could draw other rows; the generator then stops at the recorded
hashes, and the test reads the stored rows.
