# Numerical specification

The purchase rate lambda has a Gamma distribution with shape r and rate alpha. The independent dropout rate mu has shape s and rate beta. Purchases follow a homogeneous Poisson process until permanent dropout. The dropout time conditional on mu is exponential. Acquisition occurs at time zero and is excluded from repeat counts.

Parameters are positive and finite. Repeat count x is an integer at least zero. Observation age T is positive and finite. Last repeat time tx satisfies 0 <= tx <= T, with tx = 0 when x = 0. The forecast horizon h is finite and nonnegative. All times use one unit. Complete observation and capture are caller assumptions.

## Likelihood

For an ordered repeat history, the parameter-dependent likelihood at fixed rates is

```
lambda^x exp[-(lambda+mu) T]
  + integral(tx,T) lambda^x mu exp[-(lambda+mu) u] du.
```

The two terms correspond to survival through T and dropout between tx and T. Nonnegativity permits interchanging the rate and time integrals. Integrating the independent gamma densities gives

```
q = r + x
C = alpha^r beta^s Gamma(q) / Gamma(r)
A = (alpha+T)^(-q) (beta+T)^(-s)
D = s integral(tx,T) (alpha+u)^(-q) (beta+u)^(-s-1) du
L = C (A + D).
```

This is the ordered-history density convention used by Lifetimes. It omits parameter-independent factors that would arise from a different choice of observed summary measure. It is not a probability mass for x alone. An observation with x > 0 and tx = 0 is a boundary density limit. No assertion about positive probability of tied continuous purchase times follows.

The positive integral below follows from the model densities and agrees with Fader and Hardie's November 2005 note, equations 12, 13, 15 and 21. Their equations 18-20 evaluate the same likelihood through hypergeometric differences. Their equations 22-23 provide another closed form. The 1987 article was not opened; its publisher and Crossref metadata were checked directly. Every equation number below is one of the 2005 note.

When alpha = beta = a, set v = r+x+s. Then

```
A = (a+T)^(-v)
D = s/v * [(a+tx)^(-v) - (a+T)^(-v)].
```

These exact power-integral cases independently check the quadrature.

## Posterior predictions

```
p = P(active at T | history) = A / (A+D).
```

Given survival through T, the posterior rates remain independent, with lambda distributed Gamma(r+x, alpha+T) and mu distributed Gamma(s, beta+T). Thus

```
E[lambda | history, active] = (r+x)/(alpha+T)
B = beta+T
exposure(h) = integral(0,h) [B/(B+u)]^s du
E[future repeats | history] = p * (r+x)/(alpha+T) * exposure(h).
```

With z = log1p(h/B), the finite exposure equals B*z when s = 1 and B*expm1((1-s)*z)/(1-s) otherwise. This form has a continuous limit at one. It is finite for every finite horizon and positive s. For an infinite horizon the posterior exposure mean exists only when s > 1. These fixtures do not supply infinite-horizon forecasts.

Fader and Hardie give the active numerator and posterior normalization in equations 31-35. Their conditional prediction is rearranged after their equation 41. The rearrangement uses alpha+T. The printed denominator alpha+t in the preceding equation 41 is inconsistent with that rearrangement and the rate posterior; this bundle uses the posterior derivation. The gamma density formulas define alpha and beta as rates despite the 2005 prose calling them scales.

At tx = T, D = 0 and p = 1. At h = 0, exposure and expected purchases equal zero. At x = tx = 0 with T > 0, D > 0, so p < 1. No dropout observation is inferred from recency.

## Weighting and time units

For pooling weights w_i >= 0 with positive finite sum, total log likelihood is sum_i w_i log L_i. Integer weights equal repeated rows. Fractional weights define a weighted objective and do not assert an observed integer customer count. The supplied pooling check uses integer weights.

Lifetimes 0.11.3 minimizes minus this sum divided by mean weight. Therefore its collapsed-row objective is not numerically equal to the repeated-row total objective until multiplied by mean weight. This positive factor preserves an unpenalized optimum.

For a time factor k > 0, transform tx, T, h, alpha and beta by k. Lambda and mu transform by 1/k. C transforms by k^(r+s), A and D by k^(-r-s-x), hence L' = k^(-x) L. Therefore log L' = log L - x log k. Active probability and expected purchases are invariant. The x ordered event-time coordinates contribute Jacobian k^x; recency alone is not the density measure for this convention.

Lifetimes rescales data by k = 1/max(T) before fitting. Its scaled negative total log likelihood equals the original negative total log likelihood plus sum(x)*log(k). The fit file preserves the scaled package objective and this correction. All weights in that fit equal one, so mean-weight normalization is one.

## Independent arithmetic and precision

The original generator evaluates the positive dropout integral with mpmath at 70 decimal digits in logarithmic time coordinates. It factors the integrand by its value at the lower endpoint. A separate 95-digit calculation integrates in direct time coordinates normalized to [0, 1]. It also integrates the positive finite exposure directly. Neither calculation calls a hypergeometric function. Expected values retain 62 significant decimal digits as strings. Those digits are storage precision, not a claim that every digit is independently certified.

The fit uses a separately written Gauss-Legendre positive integral and analytic score. The independent optimizer uses log parameters. Orders 96 and 192 check quadrature error. Central objective differences check the analytic score. The full selected package likelihood is separately summed with 60-digit mpmath arithmetic. A positive local Hessian and convergence from fixed starts qualify a local stationary optimum; they do not prove a global maximum.

Frozen output tolerances are in tolerances.json. All genuine high-precision answers remain available even when a raw package value is unqualified. Nonfinite raw doubles become JSON null with an explicit status. Finite raw doubles retain their original values. A raw qualified flag applies only to its named output. Lifetimes' cancellation near s = 1 and its undefined expression exactly at one do not change the model parameters or the independent answers.

The recorded precision differences compare the stored 62-significant-digit strings. A zero difference means rounded agreement at that precision, not equality of unrounded integrals or a rigorous zero-error bound. The 1e-45 absolute qualification limit leaves room for their decimal rounding. Equal-rate integral errors and direct-exposure relative errors provide separate unrounded arithmetic checks.
