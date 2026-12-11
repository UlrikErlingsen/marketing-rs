# A seeded sBG cohort and its fit

`key.json` holds a cohort of 1,531 customers observed for seven periods, drawn from seed 2026112108: each customer
gets a churn probability from a fixed list and churns in a period when a fresh draw falls below it. No customer data
or published series supplies a count. It also holds the maximum-likelihood fit of the shifted beta-geometric model of
Fader and Hardie (2007), "How to Project Customer Retention", Journal of Interactive Marketing 21(1), 76-90,
DOI 10.1002/dir.20074 (read in the authors' May 2006 working paper): the two shapes, the log likelihood and the inverse of the Hessian of the negative log
likelihood in (ln alpha, ln beta).

`tools/reference/sbg_covariance/generate.py` writes every file here. It fits with Decimal Newton steps at 95 and 120
digits, which must agree. `validate.py` beside it fits again with mpmath at 60 digits, with log-gamma functions,
mpmath.diff and mpmath.findroot, and requires agreement to 1e-25. `tests/sbg_covariance.rs` compares the crate's fit
with this key and pins this folder's manifest.

The data, generator and prose are MIT OR Apache-2.0.
