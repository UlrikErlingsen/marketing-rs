# Independent high-precision truth for the sBG discounted series

The independent mathematical answer key of `tests/sbg_series_bits.rs`, verifying the exact series sum of Fader and Hardie (2007, 2010) at all 200 answered inputs of `tests/fixtures/sbg_series_bits/keys.json` (plus the 3 term-cap refusals).

While `tests/fixtures/sbg_series_bits/keys.json` records outputs captured from the crate's earlier directed-interval evaluator (whose values could already sit up to `tol` away from the true sum), this key evaluates the mathematical infinite series independently using `mpmath.hyp2f1` at 200 decimal digits (cross-checked at 300 decimal digits to relative difference `< 1e-120`, and verified on all 200 answered inputs to `1.43e-171`) from the exact IEEE-754 binary64 rational representations of the input bit patterns (`Fraction`):

- Case (i), `renewal = None`, `d > 0`: `2F1(1, beta; alpha + beta; 1 / (1 + d))`
- Case (iii), `renewal = Some(n)` (`n >= 1`), `d > 0`: `((beta + n - 1) / (alpha + beta + n - 1)) * 2F1(1, beta + n; alpha + beta + n; 1 / (1 + d))`
- Zero discount `d == 0` (`alpha > 1`): `(alpha + beta - 1) / (alpha - 1)` or `(beta + n - 1) / (alpha - 1)`

The inputs and refusals match `tests/fixtures/sbg_series_bits/keys.json` 1-to-1 (no customer data and no published observations). The model is P. S. Fader and B. G. S. Hardie (2007), "How to Project Customer Retention", *Journal of Interactive Marketing* 21(1), 76-90, DOI `10.1002/dir.20074`, and P. S. Fader and B. G. S. Hardie (2010), "Customer-Base Valuation in a Contractual Setting: The Perils of Ignoring Heterogeneity", *Marketing Science* 29(1), 85-93, DOI `10.1287/mksc.1080.0482`.

Run `python3 tools/reference/sbg_series_truth/generate_truth.py` to regenerate `keys.json` and `manifest.json`. Original files are licensed under MIT OR Apache-2.0; the third-party `mpmath` notice remains in `LICENSE-mpmath`.
