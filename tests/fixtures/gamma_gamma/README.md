# Synthetic gamma-gamma spending reference

These keys check a positive-spending gamma-gamma model with parameters p, q and v. They contain 60 fixed positive-frequency histories, 12 population-only cases, and one fitted dataset of 1,000 synthetic customers. They use no published customer observations. Original material is licensed MIT OR Apache-2.0 under the included repository licenses.

The published sources are Colombo and Jiang, 1999, *A stochastic RFM model*, Journal of Interactive Marketing 13(3), 2-12, DOI [10.1002/(SICI)1520-6653(199922)13:3<2::AID-DIR1>3.0.CO;2-H](https://doi.org/10.1002/%28SICI%291520-6653%28199922%2913%3A3%3C2%3A%3AAID-DIR1%3E3.0.CO%3B2-H) (not opened), and Fader, Hardie and Lee, 2005, *RFM and CLV: Using Iso-Value Curves for Customer Base Analysis*, Journal of Marketing Research 42(4), 415-430, DOI [10.1509/jmkr.2005.42.4.415](https://doi.org/10.1509/jmkr.2005.42.4.415).

Fader and Hardie's [2013 mathematical note](https://www.brucehardie.com/notes/025/gamma_gamma.pdf), equations 1, 3 and 5, supplies the explicit likelihood and mean identities. Here v is the note's gamma rate parameter. The generator implements equations independently and calls the installed MIT Lifetimes 0.11.3 reference. It does not redistribute that implementation or any source observations.

## Domain and interpretation

Parameters must be positive and finite. Each observed row has positive integer repeat frequency x and positive finite average value m for those purchases. Callers decide the observation period, acquisition exclusion, currency, refunds and units. These expected amounts are not automatically profit. The model assumes a stable latent spending level independent of purchase frequency.

The population expectation p*v/(q-1) exists only when q>1. A customer expectation p*(v+x*m)/(p*x+q-1) exists only when p*x+q>1. Other cases have status `unbounded`, a null value, and require refusal. Never interpret an algebraically negative quotient as an expectation. Population-only x=0 cases contain neither an observed mean nor a likelihood.

For q=1 and positive x, the customer expectation is m+v/x. Lifetimes' population-weight blend returns NaN here. The bundle records its raw result as null with status `nan` and symbol `NaN`. Exact rational equation keys supply the expected finite value. These cases do not claim reference agreement. For q<1, a finite customer expectation can exist while the population expectation diverges. Lifetimes' raw outputs outside the finite-mean domain are recorded for diagnosis and must not become expected values.

## Files and conventions

- `fixed.json` holds equation values, 60-digit decimal strings, exact rational means, reference outputs and domain qualifications.
- `synthetic_fit.json` holds the 1,000 histories, four reference fit attempts, selected converged result, an independent optimum, objectives, gradients and every fitted prediction at both optima.
- `transformations.json` checks integer pooled weights against repeated rows, nonnegative fractional weights including zero, and amount scaling by 0.001 and 1,000. Scaling both m and v by c adds log(c) to average NLL and scales means by c.
- `generation_metadata.json` records actual runtime and package versions, source checks, optimizer settings, counts, validation scope and comparison tolerances.
- `manifest.json` records citations, archive and wheel hashes, provenance, qualification and the hash of every payload file. `SHA256SUMS` also seals the manifest. It excludes itself to avoid a circular hash. Its own SHA-256 is the bundle seal.

Lifetimes returns average weighted negative log likelihood. Total log likelihood is its negative multiplied by the sum of customer weights, not by total purchase frequency. Penalty is zero and `q_constraint` is false throughout. `initial_params` passed to Lifetimes are log parameters. All natural starts, log starts, termination messages and gradient norms are retained. The smallest objective among successful fits selects the key. A precision-loss attempt remains a failed attempt even if its rounded objective is slightly smaller.

The synthetic draw sequence uses PCG64 seed 20261109024. It draws independent integer x in [1,15], latent nu with Gamma shape q and rate v, then m with Gamma shape p*x and rate nu*x. Generating parameters are p=2.4, q=4.2 and v=18.0. The fit uses the original units without rescaling. Latent draws are not fit inputs. Their binary digest records the draw sequence.

The independent optimizer uses SciPy beta-prime log densities with analytic derivatives of the published likelihood. Both fitted objectives and analytic gradients are checked at 80 decimal digits. A separate validator uses 90-digit beta-prime identities, gamma-ratio means and central numerical derivatives. A positive Hessian supports a strict local optimum. Multiple converged starts support the selected solution. This is not a proof of a global maximum.

Tolerances live in the generator and generated metadata. They were fixed before comparisons with any target implementation. Fixed likelihood and mean tolerances account for double-precision cancellation on the declared grid. Fit parameter tolerances allow small stopping differences while the total objective and stationarity receive separate tighter checks. No expected value depends on a target implementation.

## Regeneration

Use CPython 3.13.5 on macOS arm64 for the recorded byte-identical result. Other environments may have numerical differences. Create a separate environment and install the hash-pinned dependencies.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python generate.py --output regenerated
.venv/bin/python validate.py regenerated
cmp fixed.json regenerated/fixed.json
cmp synthetic_fit.json regenerated/synthetic_fit.json
cmp transformations.json regenerated/transformations.json
cmp generation_metadata.json regenerated/generation_metadata.json
.venv/bin/python validate.py .
shasum -a 256 -c SHA256SUMS
shasum -a 256 SHA256SUMS
```

Run Python with assertions enabled. Generation and validation need only Python packages. The sealed keys are immutable inputs to target tests. A disagreement requires diagnosis, not replacement of expected values. Hash-pinned wheels are fetched during installation, not shipped in this bundle. Their hashes and filenames are in the manifest. The recorded source archive is provenance evidence; its dataset and implementation files are not inputs to generation.

This bundle covers valid scalar equations, finite-mean boundaries, one well-conditioned unpenalized fit, weighted likelihood and fixed-parameter scaling. It does not supply golden behavior for invalid inputs, degenerate fits, artificial parameter bounds, nonconvergence handling or extreme floating-point overflow. Those require separate API tests. No Bayesian answers, intervals or combined lifetime-value calculations are included.
