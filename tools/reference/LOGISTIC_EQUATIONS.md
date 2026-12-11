# Logistic answer-key equations

These answer keys use synthetic integer counts and direct equations. They contain no external examples or implementation outputs. The generators and keys are MIT licensed; each bundle contains the licence text.

For rows x and binary outcomes y, p equals 1 divided by 1 plus exp of minus x transpose b. The log likelihood is the sum of y log p plus 1 minus y times log of 1 minus p. The score is X transpose times y minus p, and observed information is X transpose diag of p times 1 minus p times X. At an identified interior maximum the inverse information gives the model-based covariance.

For an intercept plus group dummies, the group probabilities are exactly successes divided by trials. The baseline coefficient is the baseline log odds. Each other coefficient is its group's log odds minus the baseline log odds. In group-logit coordinates inverse information is diagonal with entry trials divided by successes times failures. A linear transformation to intercept/dummy coordinates gives the covariance used in the keys.

For numeric predictors x and z taking values zero and one, choose each group's odds as A times B to the x times C to the z, with positive integer A, B and C. The generator records three times the odds as successes and three failures. The known maximum has coefficients log A, log B and log C. Each group contributes the exact rational weight successes times failures divided by trials times its design outer product. Exact rational Gaussian elimination gives the inverse information. The full-rank design and strictly interior group probabilities make the log likelihood strictly concave, so the finite score root is unique.

A coefficient's Wald statistic is its squared estimate divided by its variance. Chi-square-one survival is erfc of the square root of half that statistic. The generator computes erf using its alternating Taylor series. It waits until the terms decrease and the first omitted term is below its stated precision threshold. Machin's formula supplies pi from alternating arctangent series. The numeric bundle's two-degree-of-freedom analytic LR survival is exp of negative half the statistic.

The exact intercept-only null model uses total successes divided by total trials. The analytic null and LR entries are mathematical diagnostics. A finite simplex/score null-likelihood convention may differ slightly. Tests check that difference with a strong-concavity bound derived from the score tolerance. They preserve the fixed 1e-10 absolute assertions for fitted coefficients, errors, Wald values, probabilities and fitted likelihoods.

The generators recompute the complete records at 120 and 180 Decimal digits and require identical 95-significant-digit serializations. Exact rational information and covariance appear explicitly in the numeric keys. The programs refuse to overwrite differing recorded keys or manifests. The SHA-256 bundle seal covers all key, manifest, generator, equation and licence files.

Sources:

- Berkson, J. 1944. Application of the Logistic Function to Bio-Assay. *Journal of the American Statistical Association* 39, 357-365. [DOI](https://doi.org/10.1080/01621459.1944.10500699). Not opened.
- Cox, D. R. 1958. The Regression Analysis of Binary Sequences. *Journal of the Royal Statistical Society, Series B* 20, 215-232. [DOI](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x). Not opened.
- Wald, A. 1943. Tests of Statistical Hypotheses Concerning Several Parameters When the Number of Observations is Large. *Transactions of the American Mathematical Society* 54, 426-482. [DOI](https://doi.org/10.1090/S0002-9947-1943-0012401-3). Not opened.
- Wilks, S. S. 1938. The Large-Sample Distribution of the Likelihood Ratio for Testing Composite Hypotheses. *The Annals of Mathematical Statistics* 9, 60-62. [DOI](https://doi.org/10.1214/aoms/1177732360). Not opened.
