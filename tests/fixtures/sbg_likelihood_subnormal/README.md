# Independent sBG log likelihoods with a subnormal ratio term

In each of these 33 cohorts one shape is far smaller than the other, so that at
least one ratio term other / own of the likelihood is a subnormal binary64
number or rounds to zero. The likelihood bounds such a term instead of refusing
the whole likelihood. Three inputs have shapes chosen by hand at the edges,
among them the smallest subnormal shapes, and seeded cohorts from
`tools/reference/sbg_edge_cohorts/generate.py`; 30 come from a seeded
wide-range sample, `tools/reference/sbg_likelihood_subnormal/sample.py`. No
customer data, published example data or library output supplies a value.
The model is the shifted beta-geometric of Fader and Hardie (2007), "How to
Project Customer Retention", Journal of Interactive Marketing 21(1), 76-90,
DOI 10.1002/dir.20074 (read in the authors' May 2006 working paper).

`tools/reference/sbg_likelihood_subnormal/generate.py` writes every file here. Each expected value
is computed in mpmath at 140 or more significant digits by two routes that must
agree: log-Beta functions, and the sum of logarithms of the churn and retention
factors. The generator refuses to overwrite without `--overwrite`.
`manifest.json` records the Python and mpmath versions and the SHA-256 of every
other file. Expected values must not be changed to make a test pass.
