# sBG limit models and the rules that decide where the likelihood is highest

The answer key of `tests/support/sbg_limit_checks.rs` (unit tests of `src/sbg/limits.rs`). For every cohort of
`inputs.json`, `expected.json` holds the number of periods with anyone at risk; each of the four limit models of sBG
(no churn, common churn, polarized churn, churn at once) with its fitted parameter and highest total log likelihood,
or "zero" where it gives the cohort probability zero; the kept limit model; the head-rate condition; the one-sided
derivatives of the log likelihood along the paths into common and polarized churn, with their signs; and the
decision of the rules, with the exact interior maximum of a cohort with two periods at risk. The generator's
docstring, `tools/reference/sbg_limit_models/generate.py`, gives the two routes of each part and the checks that the
generator asserts while it writes the key; `DERIVATION.md` there derives the limit models and the rules.

The cohorts are invented edge cohorts and synthetic cohorts built in exact integer and rational arithmetic: yearly
and monthly renewals of 10 to 1,000,000 customers over 3 to 120 periods, three daily cohorts of 1,000,000 customers
over 1,000 and 10,000 periods, cohorts with constant churn, and counts up to `2^64 - 1`. No customer data and no
published observations.

The model is that of Peter S. Fader and Bruce G. S. Hardie (2007), "How to Project Customer Retention", Journal of
Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074 (read in the authors' May 2006 working paper).

`expected.json` states the tolerances the tests apply: relative error at most 1e-15 for a fitted parameter, the
shapes of an interior maximum and the mean churn of a cohort that is not identified; at most 1e-14 for a total log
likelihood, exactly 0 where the key is 0; every decision exact. `tools/reference/sbg_limit_models/README.md` states
these and the other bars of the tests, with the derived rounding bounds behind them.

Run `python3 tools/reference/sbg_limit_models/generate.py generate DIR`, then `seal DIR`. Neither replaces an
existing file. The manifest records the SHA-256 of the generator, the Python and mpmath versions and the SHA-256 of
every other file here; the test pins the manifest's own digest. Original inputs, generator and prose are MIT OR
Apache-2.0; the mpmath notice remains.
