# The covariance of an sBG fit

`key.json` holds invented survivor counts and, for each cohort, the maximum of the shifted beta-geometric likelihood
of Fader and Hardie (2007), "How to Project Customer Retention", Journal of Interactive Marketing 21(1), 76-90,
DOI 10.1002/dir.20074 (read in the authors' May 2006 working paper), and the inverse of the Hessian of the negative
total log likelihood in (ln alpha, ln beta). `maximum` and `covariance` are at the exact maximum. `point` is that
maximum rounded to binary64, and `point_covariance` is the covariance there. A covariance is
`[var(ln alpha), cov, var(ln beta)]`. Numbers are decimal strings with 25 digits; the point reads back exactly.

The cohorts run from ordinary ones to cohorts whose customers hardly differ in their churn, where the variances
reach hundreds of thousands. They include small cohorts, a last count of zero and 60 renewals. Every
cohort is invented: no customer data and no published observations.

`tools/reference/sbg_exact_covariance/generate.py` writes every file here. Its docstring gives the two routes, which
agree to 1e-25. `tests/sbg_covariance.rs` and `tests/support/sbg_derivative_checks.rs` compare the crate with this key.

The data, generator and prose are MIT OR Apache-2.0.
