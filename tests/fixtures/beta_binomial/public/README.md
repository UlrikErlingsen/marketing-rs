# Beta-binomial response references

This bundle contains fresh synthetic numerical keys for a supplied Beta prior and binary trial counts. It uses SciPy 1.18.1, NumPy 2.5.4 and mpmath 1.3.0 on CPython 3.13.5, macOS ARM64. The downloaded wheels and source archives matched their published PyPI SHA-256 digests. Package implementation source and binaries are external dependencies and are not included.

The 64 fixed cases include a 49-case grid, six uniform-prior cases, six explicit mirror cases and three large-count scalar diagnostics. Four additional numerical cases cover underflow, a small representable mass and interval endpoint rounding. Thirteen validation records state domain or reference limits. They are not numeric oracle executions of invalid inputs.

All inputs were constructed for this bundle. There is no sampling, seed or fitted prior. The grid uses prior shapes 0.1, 0.5, 1, 2, 5, 20 and 100. Observations cover no trials, no successes, all successes and mixed outcomes. Future counts cover 0, 1, 5, 20, 100 and 1000, with lower, middle and upper count evaluations. Coverages are 0.5, 0.8, 0.95 and 0.99. The three scalar diagnostics use future counts of ten million or one billion. They do not establish accuracy over that full range.

## Model and units

For positive finite prior shapes alpha and beta, successes s and observed trials n, the posterior shapes are a = alpha + s and b = beta + n - s. Counts are nonnegative integers with s <= n and k <= N. Zero observations leave the prior unchanged. Future trials must be comparable to the observed trials under the caller's model.

The posterior mean is a / z and the posterior variance is a*b / [z*z*(z+1)], where z = a+b. These describe the latent response probability. An equal-tailed credible interval is an interval for that latent probability, conditional on the supplied prior and model.

The predictive log mass is log C(N,k) + log B(a+k,b+N-k) - log B(a,b). Predictive mean is N*a/z and predictive variance is N*a*b*(z+N) / [z*z*(z+1)]. These describe a future success count. Their units are counts and counts squared. They differ from uncertainty in the latent rate. In particular, Var(K) = N*E[p*(1-p)] + N*N*Var(p). For N=0 the predictive distribution is exactly a point mass at zero.

No prior fitting, regression, shared-group fitting, empirical-Bayes estimator, causal lift or customer-dropout model is included. Dependence between trials, changing conditions and heterogeneous groups can invalidate the interpretation. Audience eligibility, exposure policy and grouping are caller decisions.

## Files and qualification

- `inputs.json` freezes all requested parameters and count locations.
- `expected.json` retains SciPy double outputs and per-output independent checks.
- `tolerances.json` freezes comparison rules and rationales before any target comparison.
- `generate.py` regenerates expectations through public numerical APIs and independent equations.
- `environment.json` records actual versions, numeric settings, platform and installed-file evidence.
- `packages.json` records verified wheel and source archive hashes, public download URLs and release metadata.
- `citation.json` records the checked original bibliography and the Crossref response digest.
- `manifest.json` hashes every other file. `SHA256SUMS` seals the manifest.

Each numeric record has a finite double `value`, a `status`, a `qualified` flag and independent high-precision evidence. The high-precision decimal strings retain evidence too small for JSON doubles. Do not replace the recorded SciPy doubles with those strings. A result marked `reference_disagreement`, `subnormal_precision_loss` or `endpoint_resolution_loss` is not a certified ordinary golden answer at the frozen tolerance. Such a record documents a reference limit.

`numerical_underflow` preserves a zero returned for a mathematically positive probability. That zero is not the expected mathematical PMF or tail. Use the independently checked log mass when qualified, or require an explicit numeric status. No tolerance admits an arbitrary zero for a positive representable mass. Invalid and unsupported records carry no numeric value assertion. Special nonfinite validation inputs use symbolic JSON objects, never nonstandard JSON numbers.

Interval endpoints retain their actual SciPy values. Each has an independent CDF or survival-function check at the recorded endpoint. An upper endpoint rounded to 1 can fail the requested tail mass even though its coordinate error is small. The interval `qualified` flag therefore requires both tail residuals to pass. `coverage_at_recorded_endpoints` checks the coverage those coordinates actually attain, and must not be read as an assertion that it equals the requested coverage.

The posterior CDF is P(p <= x), and its survival function is P(p > x). Direct complementary incomplete-beta integrals check small upper tails without subtracting from one. Subnormal tail probabilities may fail a relative tolerance because the double format lacks sufficient relative resolution.

Full predictive PMF normalization and count moments are checked only for N <= 1000. All 61 such fixed cases, plus the bounded numerical case, use both finite SciPy sums and a separate mpmath recurrence. Larger cases evaluate scalar locations only. Exact Fraction keys cover 26 fixed cases, including every uniform-prior count where P(K=k) = 1/(N+1).

## Independent calculations

Posterior moments and the log-gamma form of the log-beta/binomial equation are evaluated independently at 90 and 130 decimal digits. They must agree within a relative bound of 1e-60. Exact N=0 identities avoid cancellation of equal terms. Incomplete-beta integrals independently check posterior tails and interval endpoint CDFs at both precisions. The summed predictive recurrence uses 90 digits and verifies total mass, mean and centered variance against the closed forms.

Exact rational rising-product identities check small integer-shape predictive keys. Exact rational addition checks the rounded binary64 posterior updates and update associativity. Explicit mirror pairs check predictive symmetry. Zero-observation and zero-future identities are checked separately.

The high-precision calculation receives the exact binary64 input values and the rounded posterior shapes used by SciPy. It does not interpret a floating input of 0.1 as the exact rational 1/10. `update_exact_rational` records each exact binary-input addition before rounding. The separate exact associativity records state their rational inputs; binary64 sequential updates can differ from combined count updates by rounding.

Counts in the numeric references are exact Python integers below 2^53. The supplied examples reach one billion. A validation record above 2^53 documents an uncertified SciPy count conversion, not a required implementation cutoff. Extreme shape records likewise state limits of this reference bundle rather than claiming all finite positive shapes are unsupported.

## Reproduction

Use CPython 3.13 on macOS ARM64 with the exact wheels selected in `requirements.txt`. The file contains hashes for this platform only. No compilation is required. Keep at least 40 GiB of free disk space. Run these commands with the bundle as the current directory.

```sh
WORK=$(mktemp -d)
python3.13 -m venv "$WORK/venv"
"$WORK/venv/bin/python" -m pip install --no-cache-dir --require-hashes -r requirements.txt
mkdir -p "$WORK/out"
"$WORK/venv/bin/python" -B generate.py --out "$WORK/out"
cmp expected.json "$WORK/out/expected.json"
shasum -a 256 -c SHA256SUMS
```

`generate.py` checks the installed numerical package versions and sets numeric thread pools to one. The seed is null because no random operation occurs. Two fresh processes on the recorded environment produced byte-identical `expected.json` and `environment.json`. Regeneration is verified only on the recorded environment. Another installation can change installed RECORD hashes or Python binary metadata, so its `environment.json` may differ. Other platforms and builds have no byte-identity guarantee.

To check all content hashes with the Python standard library, run `python3 -B verify.py`. The immutable manifest excludes itself; the separate `SHA256SUMS` file hashes the manifest. A manifest hash is also reported outside the bundle for a parent seal.

## Sources and licences

J. G. Skellam. 1948. "A Probability Distribution Derived from the Binomial Distribution by Regarding the Probability of Success as Variable between the Sets of Trials." Journal of the Royal Statistical Society, Series B, volume 10, issue 2, pages 257-261. [DOI](https://doi.org/10.1111/j.2517-6161.1948.tb00014.x). The title, sole author, year, volume, issue and pages match the [Crossref record](https://api.crossref.org/works/10.1111/j.2517-6161.1948.tb00014.x). Crossref uses the current journal title. The article was not opened. It is cited for the beta-binomial distribution, and later fitting rules are not attributed to it. Article text is not bundled.

SciPy documents the [beta-binomial PMF](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.betabinom.html) and [Beta distribution APIs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html). These moving documentation URLs displayed version 1.18.0 when checked. The executed release is the verified PyPI 1.18.1 wheel, not an inferred documentation version.

The original generator, synthetic data and documentation are available under MIT OR Apache-2.0. The repository's `LICENSE-MIT` and `LICENSE-APACHE` are included unchanged. Copyright attribution follows those root materials. The external numerical packages have their own licences. See `THIRD_PARTY_NOTICES.md` and the complete package core notices in `notices/`. No package implementation, dependency binary or dataset is redistributed.
