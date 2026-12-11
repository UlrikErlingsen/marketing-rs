# Independent cohort-likelihood keys

77 original synthetic cases use exact binary64 input rationals, exact integer
counts and beta rising-factorial products followed by Decimal logarithms.
The two precision runs agree to at least 160 digits. seal_keys.py verifies
existing bytes instead of overwriting them. Run it in a scratch directory if
regenerating; no native output supplies answers. Each fixed cohort is either
a seeded cohort of tools/reference/sbg_edge_cohorts/generate.py or a shape
defined by a rule, such as all customers staying or all churning in period 1;
the comment above the case list in seal_keys.py names the origin of each. The
original-synthetic cases are drawn from a fixed seed in seal_keys.py.

The source is Fader and Hardie 2007, How to Project Customer Retention, Journal
of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074 (read in the
authors' May 2006 working paper), equations 5-8 and B3.
The likelihood has no added binomial coefficient. Counts are cohort multiplicities.
Conservative precision and 10000-period refusals are stated separately from the
mathematical answer. The fixture and producer are MIT OR Apache-2.0.
