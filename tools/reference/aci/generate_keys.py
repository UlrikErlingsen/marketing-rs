#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for conformal::aci_*. Only the final level is computed in two ways.

Route 1 (exact Fraction): the recurrence alpha_{t+1} = alpha_t + gamma * (alpha - err_t), one step
  at a time. It gives every recorded level.
Route 2 (exact Fraction): the telescoped sum alpha_{T+1} = alpha_1 + gamma * sum_t (alpha - err_t).
  It gives the final level only and must equal route 1 exactly.

The same recurrence in 80-digit decimals checks the arithmetic of the final level. The levels
before the last, `realized_miscoverage` and `long_run_bound` have no second route.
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


def to_exact_dec(f: Fraction) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 80
        return Decimal(f.numerator) / Decimal(f.denominator)


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    init_a = Fraction(float(case["initial_alpha"]))
    target_a = Fraction(float(case["target_alpha"]))
    gamma = Fraction(float(case["gamma"]))
    missed = [bool(m) for m in case["missed_history"]]
    t_steps = len(missed)
    if t_steps == 0:
        fail("empty missed_history")

    # Route 1: the recurrence in exact fractions
    levels = [init_a]
    cur = init_a
    boundary_consistent = True
    for err in missed:
        if cur <= 0 and err:
            boundary_consistent = False
        if cur >= 1 and not err:
            boundary_consistent = False
        e_f = Fraction(1 if err else 0)
        cur = cur + gamma * (target_a - e_f)
        levels.append(cur)

    realized = Fraction(sum(1 for e in missed if e), t_steps)
    bound = None
    if 0 <= init_a <= 1 and boundary_consistent:
        bound = (max(init_a, 1 - init_a) + gamma) / (t_steps * gamma)

    # Route 2, final level only: the telescoped sum
    # alpha_{T+1} == alpha_1 + gamma * sum(alpha - err_t)
    closed_final = init_a + gamma * (t_steps * target_a - sum(1 for e in missed if e))
    if closed_final != levels[-1]:
        fail(f"telescoping identity failed on {case['name']}: {closed_final} vs {levels[-1]}")

    # Arithmetic check: the route 1 recurrence again, in 80-digit decimals
    with localcontext() as ctx:
        ctx.prec = 80
        d_cur = to_exact_dec(init_a)
        d_t = to_exact_dec(target_a)
        d_g = to_exact_dec(gamma)
        for err in missed:
            d_cur = d_cur + d_g * (d_t - Decimal(1 if err else 0))
        if abs(float(d_cur) - float(closed_final)) > 1e-13 * max(1.0, abs(float(closed_final))):
            fail(f"Decimal vs Fraction disagreement on {case['name']}")

    return {
        "levels": [float(x) for x in levels],
        "final_alpha": float(levels[-1]),
        "realized_miscoverage": float(realized),
        "long_run_bound": None if bound is None else float(bound),
    }


def main() -> int:
    cases = [
        {
            "name": "worked_two_step_miss_then_cover",
            "initial_alpha": 0.1,
            "target_alpha": 0.1,
            "gamma": 0.05,
            "missed_history": [True, False],
        },
        {
            "name": "consecutive_misses_excursion_below_zero",
            "initial_alpha": 0.1,
            "target_alpha": 0.1,
            "gamma": 0.1,
            "missed_history": [True, True, False],
        },
        {
            "name": "consecutive_hits_excursion_above_one_inconsistent_cover",
            "initial_alpha": 0.85,
            "target_alpha": 0.25,
            "gamma": 0.8,
            "missed_history": [False, False, True],
        },
        {
            "name": "consistent_excursion_above_one_returns_to_interior",
            "initial_alpha": 0.85,
            "target_alpha": 0.25,
            "gamma": 0.8,
            "missed_history": [False, True, False],
        },
        {
            "name": "long_oscillating_shift_recovery_20_steps",
            "initial_alpha": 0.125,
            "target_alpha": 0.125,
            "gamma": 0.0625,
            "missed_history": [
                False, False, True, False, False, False, False, True, False, False,
                False, False, False, True, False, False, False, False, False, True,
            ],
        },
        {
            "name": "warm_start_outside_unit_interval",
            "initial_alpha": -0.02,
            "target_alpha": 0.1,
            "gamma": 0.05,
            "missed_history": [False, False, False, True],
        },
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "aci",
        "source": "Gibbs & Candes (2021), NeurIPS 34, eq. (2) p. 3 and Prop. 4.1 p. 6",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/aci")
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
