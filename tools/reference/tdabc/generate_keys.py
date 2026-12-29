#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for costing::tdabc_pool, computed in one way with exact fractions.

There is no second route. The same formula in 70-digit decimals checks the arithmetic of each
`assigned_cost`, to 1e-12 after rounding to binary64. In fractions, the capacity cost rate times
the used capacity must equal `assigned_cost_total` exactly.

The other fields come from the fractions only.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def to_frac(v: float) -> Fraction:
    return Fraction(v)


def to_dec_exact(v: float) -> Decimal:
    f = Fraction(v)
    with localcontext() as ctx:
        ctx.prec = 70
        return Decimal(f.numerator) / Decimal(f.denominator)


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    k_val = float(case["supplied_cost"])
    h_val = float(case["practical_capacity"])
    unit_times = [float(x) for x in case["driver_unit_times"]]
    cases_in = case["cases"]

    k_frac = to_frac(k_val)
    h_frac = to_frac(h_val)
    c_frac = k_frac / h_frac
    a_fracs = [to_frac(a) for a in unit_times]

    case_out = []
    t_fracs = []
    cost_fracs = []

    with localcontext() as ctx:
        ctx.prec = 70
        d_k = to_dec_exact(k_val)
        d_h = to_dec_exact(h_val)
        d_c = d_k / d_h
        d_a = [to_dec_exact(a) for a in unit_times]

        for idx, c_item in enumerate(cases_in):
            b_val = float(c_item["base_time"])
            counts = [float(x) for x in c_item["driver_counts"]]
            if len(counts) != len(unit_times):
                fail(f"case {case['name']}[{idx}]: mismatched count len")
            t_f = to_frac(b_val) + sum(
                (a_f * to_frac(n_val) for a_f, n_val in zip(a_fracs, counts)),
                Fraction(0),
            )
            cost_f = c_frac * t_f
            t_fracs.append(t_f)
            cost_fracs.append(cost_f)

            d_t = to_dec_exact(b_val) + sum(
                (da * to_dec_exact(n_val) for da, n_val in zip(d_a, counts)),
                Decimal(0),
            )
            d_cost = d_c * d_t
            if abs(float(d_cost) - float(cost_f)) > 1e-12 * max(1.0, abs(float(cost_f))):
                fail(f"Decimal vs Fraction disagreement on {case['name']}[{idx}]")

            case_out.append(
                {
                    "assigned_time": float(t_f),
                    "assigned_cost": float(cost_f),
                }
            )

    used_frac = sum(t_fracs, Fraction(0))
    assigned_total_frac = sum(cost_fracs, Fraction(0))
    unused_frac = h_frac - used_frac
    unused_cost_frac = k_frac - assigned_total_frac
    util_frac = used_frac / h_frac

    # Accounting checks in rational arithmetic. The first holds by the definition of the unused cost.
    if assigned_total_frac + unused_cost_frac != k_frac:
        fail(f"cost reconciliation failure on {case['name']}")
    if c_frac * used_frac != assigned_total_frac:
        fail(f"c * used != assigned_total on {case['name']}")

    return {
        "capacity_cost_rate": float(c_frac),
        "cases": case_out,
        "used_capacity": float(used_frac),
        "assigned_cost_total": float(assigned_total_frac),
        "unused_capacity": float(unused_frac),
        "unused_capacity_cost": float(unused_cost_frac),
        "utilization_ratio": float(util_frac),
        "over_capacity": used_frac > h_frac,
    }


def main() -> int:
    cases = [
        {
            "name": "worked_nok_1800_single_account",
            "supplied_cost": 1800.0,
            "practical_capacity": 120.0,
            "driver_unit_times": [3.0, 8.0],
            "cases": [{"base_time": 5.0, "driver_counts": [2.0, 1.0]}],
        },
        {
            "name": "three_activities_with_unused_capacity",
            "supplied_cost": 412500.0,
            "practical_capacity": 550000.0,
            "driver_unit_times": [7.0, 38.0, 12.0],
            "cases": [
                {"base_time": 0.0, "driver_counts": [41000.0, 0.0, 0.0]},
                {"base_time": 0.0, "driver_counts": [0.0, 3500.0, 0.0]},
                {"base_time": 0.0, "driver_counts": [0.0, 0.0, 620.0]},
            ],
        },
        {
            "name": "fractional_repeating_cost_rate",
            "supplied_cost": 100.0,
            "practical_capacity": 300.0,
            "driver_unit_times": [2.5, 7.25],
            "cases": [
                {"base_time": 1.5, "driver_counts": [4.0, 2.0]},
                {"base_time": 0.5, "driver_counts": [12.0, 4.0]},
            ],
        },
        {
            "name": "full_capacity_exact_utilization",
            "supplied_cost": 900.0,
            "practical_capacity": 60.0,
            "driver_unit_times": [10.0],
            "cases": [
                {"base_time": 5.0, "driver_counts": [2.0]},
                {"base_time": 5.0, "driver_counts": [3.0]},
            ],
        },
        {
            "name": "over_capacity_bottleneck_negative_slack",
            "supplied_cost": 1000.0,
            "practical_capacity": 100.0,
            "driver_unit_times": [15.0],
            "cases": [
                {"base_time": 10.0, "driver_counts": [5.0]},
                {"base_time": 10.0, "driver_counts": [3.0]},
            ],
        },
        {
            "name": "zero_supplied_cost_free_tier",
            "supplied_cost": 0.0,
            "practical_capacity": 240.0,
            "driver_unit_times": [4.0],
            "cases": [{"base_time": 2.0, "driver_counts": [3.0]}],
        },
        {
            "name": "empty_workload_all_unused",
            "supplied_cost": 1500.0,
            "practical_capacity": 300.0,
            "driver_unit_times": [],
            "cases": [],
        },
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "tdabc_pool",
        "source": "Kaplan & Anderson (2003), HBS Working Paper #04-045, pp. 7-13",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/tdabc")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "expected.json"
    raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw_bytes)
    seal = {
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "payload_sha256": payload["payload_sha256"],
    }
    (out_dir / "expected.seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(evaluated)} cases) raw_sha256={seal['raw_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
