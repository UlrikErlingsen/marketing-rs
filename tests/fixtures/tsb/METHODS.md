# TSB synthetic reference keys

These keys cover fixed-parameter Teunter-Syntetos-Babai demand smoothing. The method is due to Ruud H. Teunter, Aris A. Syntetos and M. Zied Babai, 2011, *Intermittent demand: Linking forecasting to inventory obsolescence*, European Journal of Operational Research 214, issue 3, pages 606-615. DOI https://doi.org/10.1016/j.ejor.2011.05.018.

An independent Crossref request verified the bibliographic record. A copy of the published version in an author's institutional repository verified Section 3.1 and the end-of-period phase. That copy is not included in this bundle. The paper's numerical study uses supplied correct starting values. The empirical initialization below is a declared policy, rather than a universal initialization inferred from that study.

## Equations and phase

For an observed nonnegative demand y, let I be one if y is positive and zero otherwise. Let a be alpha_size and b be beta_probability. Both coefficients belong to the closed interval [0, 1]. Given occurrence probability p and positive conditional size z, consume one observation with these equations.

```
p_next = (1 - b) * p + b * I
z_next = (1 - a) * z + a * y    if y > 0
z_next = z                      if y = 0
rate_after = p_next * z_next
one_step_before = p * z
```

The before value predicts this observation. The after value predicts the next period. For k actually observed zeros, size is constant and probability becomes p times the kth power of one minus b. Unknown future periods supply no observations, so every requested future mean repeats the final rate. A future horizon must never trigger zero-demand updates.

The known-state route starts with supplied positive finite z and p in [0, 1]. Its first before value is defined. StatsForecast's TSB API has no supplied-state argument. Its raw empirical fits on these same demand arrays are preserved solely as separate package outputs. They are not comparisons against the known-state results.

The data-start route uses the first observation's indicator as p. Size is absent until the first positive observation. If a positive observation arrives later, initialize size to that observation and update the existing probability. Do not reset probability to one. Before any positive history, the initialized empirical rate is zero. This choice does not assert that demand is impossible. The first one-step value is absent. Subsequent no-positive-history one-step zeros carry the explicit `empirical_no_positive_history` label.

A zero size coefficient keeps the first positive or supplied size unchanged. A unit size coefficient takes the most recent positive size. A zero probability coefficient keeps the starting probability. A unit probability coefficient uses the latest occurrence indicator. Endpoints do not skip data-start initialization.

## Inputs and limits

Inputs represent one item in complete equally spaced periods and one consistent demand unit. Zeros must be observed demand zeros with known availability. Missing periods, censored demand during stockouts, negative returns and changing units need caller treatment before this calculation. The method does not identify dates, availability or item status. It produces a smoothed demand rate. It does not establish an intervention effect or a full demand distribution.

All 52 arrays are original hand-authored synthetic values, with an explicitly ordered coefficient grid and no random draws. No external observations enter these arrays. Coefficients are fixed inputs. There is no parameter selection, covariance estimate, interval calculation or accuracy guarantee. The independent check uses exact rational arithmetic after each decimal token is parsed to binary64. Every field retains its full rational truth, nearest binary64 value and an arithmetic status. This distinction matters for positive exact values below the smallest representable binary64 value.

The frozen field bounds in `tolerances.json` predate all target access. Ordinary supported values use relative error 2e-12 and zero absolute slack. Exact zero requires zero. A positive subnormal or a positive value rounded to zero receives a separate qualification. Explicit unsupported-arithmetic refusal is allowed on those cases. These flags do not require one particular native refusal API. They never authorize a silent claim of true zero. No universal accuracy claim applies to extreme values.

`invalid-records.json` distinguishes invalid coefficients, values, dimensions, states and horizons from unsupported interval and automatic-parameter requests. A refusal during an existing-state update must leave the state unchanged. The package is not the authority for input admission. Several invalid records return raw outputs instead of rejecting them.

## Package qualification

The principal permissive reference is the published Apache-2.0 StatsForecast 2.1.1 wheel. Its source tag resolves to commit `264166ec0ddbfd481ee8e0b71e5ca42d2c0676fc`. Installed package files match the published wheel byte for byte. The installed Python models module matches that source commit. Provenance records wheel hashes, installed-source hashes, runtime hashes, dependency hashes and PyPI publication evidence.

The Python `_demand` helper extracts strictly positive sizes. `_probability` forms nonzero indicators, which agree with positive indicators on admitted nonnegative inputs. The current SES wrapper calls a compiled extension. Its native source was not inspected. Direct package probes establish first-element SES initialization and before-observation fitted values. TSB applies SES to the compressed positive-size array and the full indicator array. Its fitted expansion then combines those outputs. All-zero input bypasses SES and yields zero means with a first NaN fitted value.

No claim is made that package TSB exposes internal probability or size states. Calls to the separate helper SES functions are audit observations, not exposed TSB states. All finite package fields, shapes, dtypes, exceptions and warnings remain in `package-outputs.json` and `package-audit.json`. Strict JSON tags encode NaN and signed infinity without replacing their meanings. No raw field is discarded to create agreement.

`forecast`, `fit().model_`, `predict` and `predict_in_sample` are retained separately. Package residual sigma is a diagnostic outside this fixed point-forecast scope. It is preserved even if extreme inputs produce infinity. Float32-input calls diagnose input quantization and possible overflow during conversion. Their raw results do not replace binary64 inputs or exact truth. Comparisons identify undefined fields, declared initialization differences, extreme arithmetic and the frozen precision bound for each relevant numeric output.

The checked ordinary data-start final and fitted values agree within the frozen bounds, including leading-zero, all-zero and single-positive arrays. Package NaN at the first fitted value corresponds to the causal absent prediction. This agreement is a result of the audited policies on these cases, not a general guarantee about alternative initializations.

## Independent validation and execution

`generate.py` uses original Fraction recurrences and calls the installed package independently. `validate.py` imports no generator or numeric dependency. It checks exact identities and a separate 160-digit Decimal closed form for every state, before value and rate. It also checks streaming chunk boundaries, empty chunks, selected package prefixes, flat horizons and an exact power-of-two scaling pair. No target implementation is read or called.

The Python example compiles and runs in the pinned reference environment. It does not prescribe an unimplemented Rust interface.

```sh
python -m pip install --require-hashes -r requirements.txt
python example.py
OUT=$(mktemp -d)
python generate.py --out "$OUT"
python validate.py --root .
```

The requirements pin one compatible wheel per runtime dependency for the recorded Mac arm64 Python environment. They are not a portable multi-platform lock. The existing environment was reused. No package install, JIT or build was needed. All numeric pools are limited to one thread before imports and during package calls.

Two separate generator processes must produce identical bytes for all six generated JSON files. `generation-verification.json` records that check. `manifest.json` hashes every other file in this directory. `tests/tsb_golden.rs` pins the manifest's own SHA-256 and the SHA-256 of the complete file list, including the manifest.
