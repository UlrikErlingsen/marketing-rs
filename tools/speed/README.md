<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->

# Speed Benchmark Suite

Release-mode benchmark suite covering all synthetic cases from the speed study.

## Usage

Run all cases and print per-case median, min, and max times on the current commit:

```bash
python3 tools/speed/run.py
```

Useful options:

```bash
# Run a single module (or comma-separated list)
python3 tools/speed/run.py --module sbg,bgnbd

# Save raw JSON lines to a temporary directory outside the repository
TMP_DIR="$(mktemp -d)"
python3 tools/speed/run.py --out "$TMP_DIR/speed-base.jsonl"

# Compare current timings and answer parity against a saved run
python3 tools/speed/run.py --compare "$TMP_DIR/speed-base.jsonl"
```

By default, compiled artifacts and JSON lines are written under `$CARGO_TARGET_DIR`
(or the system temporary directory if `CARGO_TARGET_DIR` is unset).

## Checking answers

Supply the revision immediately before the full set of changes. Using the
last commit alone misses regressions introduced earlier in a series.
The following checks require Python with `mpmath`, Git and Cargo.
Set `BASE_REV` to a locally available Git commit before running them.

```sh
python3 tools/speed/verify_bgnbd_2c.py --base-rev "$BASE_REV"
python3 tools/speed/verify_pareto_nbd_3b.py --base-rev "$BASE_REV"
python3 tools/speed/verify_bgnbd_complaints.py --base-rev "$BASE_REV"
```

Each check also builds its driver against the base revision, so the base must
already contain the interface that the driver uses. The Pareto/NBD check uses
the limit models of `pareto_nbd`, and the complaints check uses the
`bgnbd_complaints` module. Both are new in 0.4.0. No earlier release can be
the base of these two checks: they compare a later revision with 0.4.0 or
with a revision after it.

The checks fail on changed fit decisions, parameter values, refusals or
numerical results. Timings can differ. The extra high-precision sample
helps diagnose discrepancies. Version 0.5.0 changes the forecasts of
`bgnbd_complaints` and can change the last digits of the Pareto/NBD limit
forecasts, so the last two checks report those against an older base.

The default BG/NBD sweep includes `boundary_0332` with seed 20261211.
This case distinguishes a stalled fit from one qualified for forecasts.
The suite's `--compare` mode also checks the recorded diagnostics and
fails on missing cases. Use different files for the baseline and output.
