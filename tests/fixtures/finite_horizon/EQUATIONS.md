# Original synthetic reference equations

Sunil Gupta and Donald R. Lehmann, 2003, "Customers as Assets", Journal of Interactive Marketing 17(1), 9-24, DOI 10.1002/dir.10045. The author-hosted article is at https://business.columbia.edu/sites/default/files-efs/pubfiles/721/gupta_customers.pdf. Its survival-weighted discounted sum motivates these independently derived identities. No article data, examples or prose are reproduced.

Constant survival across equally spaced opportunities gives survival r**t at period t. If annual survival is a over k equal periods, per-period survival p solves p**k=a. The positive real root is exp(log(a)/k), with exact endpoints zero and one. This is a declared constant-survival convention, not a new retention estimator.

For payments at ends of periods 1 through N, set q=r/(1+d). The dimensionless finite multiple is sum(q**t,t=1..N). Empty N gives zero and q=1 gives N. The omitted infinite tail is q**(N+1)/(1-q) only for 0<=q<1. Its addition to the finite sum gives q/(1-q). For q>=1, finite sums remain defined but there is no finite infinite-tail remainder. There is no payment at zero, margin growth or acquisition cost in this finite definition.

Inputs are original synthetic dyadic fractions. Their exact binary64 values are stored alongside the input numbers. Finite answers use exact Fraction polynomial accumulation and a separate reverse Decimal power sum. Large-N adversarial answers use 160/220-digit Decimal geometric identities; they are not qualified by a native result. Retention roots use 160/220-digit Decimal calculations and independently check the defining integer power. No compiled target, existing expected file, customer observation or supplied example is used.
