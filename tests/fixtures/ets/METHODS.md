# Known-state additive ETS reference

The six forms have additive innovations, no trend or additive trend or damped additive trend, and no season or additive season. All inputs here are original synthetic sequences. Initial states are supplied and held fixed. Time is an observation index in a complete equally spaced sequence.

## State and phase conventions

Let the initial states be level L, trend B if present, and S[0..m-1] if seasonal. S[0] applies to the first observation, S[1] to the second, and so on. These are chronological phases, with no centering or normalization. Some cycles intentionally have a nonzero sum. Construction metadata for the base seasonal cases records a canonical cycle starting at phase 2; the explicit supplied vector already contains that rotation.

For zero-based observation index t, choose q=t mod m. With old states, compute

```
base = L + phi*B
fitted[t] = base + S[q]
e[t] = y[t] - fitted[t]
L_new = base + alpha*e[t]
B_new = phi*B + beta*e[t]
S_new[q] = S[q] + gamma*e[t]
```

Omit absent terms and parameters. With no trend, B=0; with undamped trend, phi=1. Only phase q changes at each observation. The input domain is 0<=alpha<=1, 0<=beta<=alpha, 0<=gamma<=1-alpha, and 0<phi<=1 for damped trend. A parameter for an absent component is an invalid input. The seasonal period must be an integer at least 2, with exactly m initial values. Observations and initial states must be finite. Negative and zero observations and forecasts are valid under additive errors. The corpus does not apply a zero floor.

After n observations, the h-step forecast for h>=1 is

```
L_final + B_final*sum(phi**j for j=1..h) + S[(n+h-1) mod m]
```

Rational strings interpret each finite input number by its shortest decimal spelling. They record full numerators and denominators without a binary64 intermediate. The floating answers use binary64 and have separate arithmetic tolerances.

The implementation in the independent validator instead advances the noiseless trend and level one step at a time. This tests the accumulated forecast formula independently. Horizon 19 covers more than two cycles for periods 4 and 7. Fixed cases have 23 observations, so the forecast starts partway through a cycle.

The statsmodels `initial_seasonal` argument accepts this chronological order. Its returned `initial_state` is level, optional trend, then that same supplied seasonal vector. Its `states[t]` contains the posterior level, optional posterior trend, and only the seasonal value just updated at t. It does not return a whole chronological seasonal queue in each row. `seasonal_history_by_original_phase` in the independent outputs retains all phases; `final.seasonal_next_cycle` rotates those final values into future chronological order. `next_phase` is n mod m.

## Primary mathematics and parameter conventions

The [2002 framework](https://doi.org/10.1016/S0169-2070(01)00110-8), page 441 and Tables 1-2, describes delayed damping, with forecast increments beginning at phi**0. Its trend smoothing notation leads to an innovation gain containing alpha times its component trend coefficient. This bundle uses beta for the innovation gain itself, never for beta/alpha.

The [1985 damping paper](https://doi.org/10.1287/mnsc.31.10.1237), equations 4-8 on pages 1238-1239, begins damping with phi**1 and writes the error-correction trend gain as h2=alpha times the component trend coefficient. Substituting the level update into the component trend update gives B_new=phi*B+beta*e. This is the immediate first-step damping convention used here and by the pinned ETSModel. The 2002 and present parameterizations are not claimed identical.

Publisher metadata, DOI metadata and the two primary papers were checked independently. `sources.json` records the evidence as checked on its verification date. No publication inputs or prose are part of these references.

## Gaussian objective

For n innovations, SSE=sum(e[t]**2) and variance=SSE/n. At positive finite variance, the concentrated Gaussian log likelihood is

```
loglik = -n/2 * (log(2*pi) + 1 + log(SSE/n))
```

Every innovation counts, including the first one. This assumes independent Gaussian innovations with constant variance. Deterministic zero-SSE filtering and forecasts remain meaningful, but no finite Gaussian variance maximum exists. The independent output uses `loglik: null` with an explicit status. Package infinities or NaNs remain in the raw package output as tagged nonfinite values.

## Fitting coordinates and qualification

Initial states never enter the optimization. For each present coordinate z in [0,1], let eps=1e-4 and d=1-2eps.

```
alpha = eps + d*z_alpha
u = eps + d*z_u                 if trend exists
v = eps + d*z_v                 if season exists
beta = alpha*u                 if trend exists
gamma = (1-alpha)*v             if season exists
phi = .8 + .18*z_phi           if damped trend exists
```

The coordinate order is alpha, optional u, optional v, optional phi. These computational fit bounds differ from the closed fixed-parameter domain. The objective is negative concentrated Gaussian log likelihood divided by n. Its unconstrained z-gradient is dSSE/dz divided by 2*SSE. This follows by differentiating one half log(SSE/n). Forward state sensitivities compute dSSE/dz analytically. Central differences check those sensitivities, and the separate validator uses 90-digit Decimal recursions and central differences in z.

Stationarity fields are null for bound-limited candidates. Raw optimizer derivatives at a bound remain optimizer diagnostics, without an interior stationarity claim.

An interior finite candidate qualifies only with a converged solver, no bound limit and gradient infinity norm <=1e-6. The bound-limit test is a minimum z-distance of 1e-5. A constrained optimum at a bound can be mathematically valid; this declared fitted-forecast policy still refuses it. Finite unsuccessful candidates retain their objective and diagnostics. Invalid inputs and absence of any finite candidate have error status. Fixed supplied-parameter filtering is separate.

Multiplying observations and every initial state by c>0 multiplies SSE by c**2, adds log(c) to mean negative log likelihood and leaves this z-gradient unchanged. Adding a constant to observations and initial level leaves residuals, SSE and the score unchanged. The corpus checks both laws.

Three known-state fits use 256, 320 and 392 observations. Their true coefficients are interior. Each stores its MT19937 seed, every uniform draw, and the explicit paired Box-Muller draw order. Three starts plus a deliberately exhausted start run independently derived analytic-gradient L-BFGS-B. SLSQP supplies a different bounded solve. Statsmodels runs its own ML fitting from the same three starts and an exhausted start. Its internal beta/alpha and gamma/(1-alpha) coordinates have exactly the same bounds, with an affine mapping to z. Package approximate-gradient epsilon is 1e-8 in its internal coordinates. Every start and solver option is recorded. No default start or estimated initialization is used.

`fits.json` retains each solver's raw values, independently recomputed objective and score, convergence status, predictions and local curvature. Positive local Hessian eigenvalues support identifiable smoothing coefficients at these stationary points. No global optimum is claimed. `fit-outcomes.json` includes boundary, nonstationary, exhausted and no-finite-candidate policies. Tolerances in `tolerances.json` were frozen without access to a native implementation.

## Package limitations preserved

The pinned package smoother computes beta/alpha and gamma/(1-alpha) internally, even for absent components. At alpha=0 or alpha=1 it returns NaNs in this execution. Eighteen fixed records retain these raw results. Each affected field has `package_defect_or_unavailable` status. Their mathematical answers come from exact Fraction arithmetic, checked separately with Decimal arithmetic. No raw package value is replaced by a corrected one.

Zero-SSE package likelihoods are nonfinite by mathematical necessity and are labeled separately. Some package ML starts terminate unsuccessfully despite small independently measured gradients. The declared policy refuses those candidates; it does not overwrite the package termination status or certify a fit from its objective alone.

## Limits

This corpus defines no native API. It covers known initialization, six additive forms, smoothing fits and point forecasts only. It supplies no automatic selection, estimated initialization, multiplicative forms, missing observations, intervals or parameter covariance. Recorded sales need not equal unconstrained demand. No timestamp handling or data repair is implied. Invalid records express the declared input policy rather than asserting the package rejects the same records.
