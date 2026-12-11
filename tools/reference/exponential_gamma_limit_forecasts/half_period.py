# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""The bases of the half-period example: same-day cancellations recorded at `t = 0`, and at half a day.

    python3 -B tools/reference/exponential_gamma_limit_forecasts/half_period.py OUT

Reads the three bases `whole_days_0`, `whole_days_1` and `whole_days_2` of the answer key
`tests/fixtures/exponential_gamma_limits` (50, 30 and 200 synthetic customers with times in whole days, rounded
down, so that a cancellation on the first day is at `t = 0`), and writes each twice: as it is, and with every
cancellation at `t = 0` moved to `t = 0.5` (identifier suffix `_half`). Writes OUT/bases.lines (the input of
`forecast_measure.rs` and of `status_measure.rs` in `tools/reference/exponential_gamma_fit_status`) and
OUT/bases.jsonl (the input of `status_oracle.py` there). Python only; never calls the crate.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((ROOT / "tests/fixtures/exponential_gamma_limits/inputs.json").read_text())
    lines, records = [], []
    for base in inputs["bases"]:
        if base["id"] not in ("whole_days_0", "whole_days_1", "whole_days_2"):
            continue
        rows = [(h["t"], h["cancelled"], h["weight"]) for h in base["histories"]]
        half = [(0.5 if c and t == 0 else t, c, w) for t, c, w in rows]
        for ident, data in ((base["id"], rows), (base["id"] + "_half", half)):
            lines.append(";".join([ident] + [f"{t!r},{int(c)},{w!r}" for t, c, w in data]))
            records.append(json.dumps({"id": ident, "family": "half_period", "seed": base["id"],
                                       "rows": [[t, c, w] for t, c, w in data]}))
    (out / "bases.lines").write_text("\n".join(lines) + "\n")
    (out / "bases.jsonl").write_text("\n".join(records) + "\n")


if __name__ == "__main__":
    main()
