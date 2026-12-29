#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for experiment::switchback_zero_carryover, computed in one way.

`effect` and `variance` come from exact fractions. The same formulas in 70-digit decimals check
the arithmetic, to 1e-12 after rounding to binary64. That is not a second way to compute them.

When the arms have equal size and q = 1/2, `effect` must also equal the difference of the arm
means exactly. This is a second formula for `effect`. Four of the seven valid cases meet the
condition.

`standard_error` is the square root of the decimal variance and has no check of its own. The arm
means and the block counts have none either. For a refusal, the script only confirms that the
inputs meet the condition for it.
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


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    assignments = case["assignments"]
    outcomes = case["outcomes"]
    m = case["carryover_order"]
    p = case["assignment_probability"]

    t_blocks = [Fraction(str(y)) for a, y in zip(assignments, outcomes) if a == "T"]
    c_blocks = [Fraction(str(y)) for a, y in zip(assignments, outcomes) if a == "C"]

    if case["expected_status"] == "invalid":
        is_invalid = (
            m != 0
            or not (0.0 < float(p) < 1.0)
            or len(assignments) != len(outcomes)
            or len(assignments) < 2
        )
        if not is_invalid:
            fail(f"case {case['name']}: marked invalid but satisfies domain constraints")
        return {"status": "invalid"}

    if case["expected_status"] == "not_identified":
        if len(t_blocks) > 0 and len(c_blocks) > 0:
            fail(f"case {case['name']}: marked not_identified but both arms are present")
        return {"status": "not_identified"}

    if m != 0 or not (0.0 < float(p) < 1.0) or len(t_blocks) == 0 or len(c_blocks) == 0:
        fail(f"case {case['name']}: valid case violates zero-carryover switchback preconditions")

    total = len(outcomes)
    q = Fraction(str(p))
    t_mean = sum(t_blocks) / len(t_blocks)
    c_mean = sum(c_blocks) / len(c_blocks)

    # The keys: direct Bojinov et al. (2023) Eq. (4) Horvitz-Thompson estimator for m=0, Bernoulli(q)
    ht_terms = [
        (Fraction(str(y)) / q if a == "T" else -(Fraction(str(y)) / (1 - q)))
        for a, y in zip(assignments, outcomes)
    ]
    ht_est = sum(ht_terms) / total

    # Conservative randomization variance estimator, derived for m=0 with the inequality of
    # App. EC.4.3. Its expected value is an upper bound of the variance:
    # sigma_hat_U^2 = (1 / T^2) * sum_t Z_t^2
    var_u = sum(z * z for z in ht_terms) / (total * total)

    # Checks: the difference of means when balanced and q=1/2, then the same formulas in Decimal
    if len(t_blocks) == len(c_blocks) and q == Fraction(1, 2):
        if ht_est != t_mean - c_mean:
            fail(f"balanced q=1/2 HT {ht_est} != diff of means {t_mean - c_mean}")

    with localcontext() as ctx:
        ctx.prec = 70
        dq = Decimal(str(p))
        d1mq = Decimal(1) - dq
        dz = [
            (Decimal(str(y)) / dq if a == "T" else -(Decimal(str(y)) / d1mq))
            for a, y in zip(assignments, outcomes)
        ]
        d_eff = sum(dz) / Decimal(total)
        d_var = sum(z * z for z in dz) / Decimal(total * total)
        d_se = d_var.sqrt()
        if abs(float(d_eff) - float(ht_est)) > 1e-12 * max(1.0, abs(float(ht_est))):
            fail(f"Decimal effect disagreement on {case['name']}")
        if abs(float(d_var) - float(var_u)) > 1e-12 * max(1.0, abs(float(var_u))):
            fail(f"Decimal variance disagreement on {case['name']}")

    return {
        "status": "ok",
        "treatment_blocks": len(t_blocks),
        "control_blocks": len(c_blocks),
        "total_blocks": total,
        "treatment_mean": float(t_mean),
        "control_mean": float(c_mean),
        "effect": float(ht_est),
        "variance": float(var_u),
        "standard_error": float(d_se),
    }


def main() -> int:
    cases = [
        {
            "name": "worked_alternating_4_blocks",
            "assignments": ["T", "C", "T", "C"],
            "outcomes": [12.0, 8.0, 14.0, 10.0],
            "carryover_order": 0,
            "assignment_probability": 0.5,
            "expected_status": "ok",
        },
        {
            "name": "minimum_balanced_2_blocks",
            "assignments": ["C", "T"],
            "outcomes": [9.5, 13.0],
            "carryover_order": 0,
            "assignment_probability": 0.5,
            "expected_status": "ok",
        },
        {
            "name": "paired_non_alternating_balanced_8_blocks",
            "assignments": ["T", "T", "C", "T", "C", "C", "C", "T"],
            "outcomes": [105.0, 115.0, 90.0, 120.0, 95.0, 85.0, 90.0, 100.0],
            "carryover_order": 0,
            "assignment_probability": 0.5,
            "expected_status": "ok",
        },
        {
            "name": "negative_and_shifted_outcomes",
            "assignments": ["T", "C", "T", "C", "T", "C"],
            "outcomes": [1e9 + 3.0, 1e9 + 5.0, 1e9 + 1.0, 1e9 + 3.0, 1e9 + 2.0, 1e9 + 4.0],
            "carryover_order": 0,
            "assignment_probability": 0.5,
            "expected_status": "ok",
        },
        {
            "name": "unequal_split_3t_1c_fair_coin",
            "assignments": ["T", "T", "T", "C"],
            "outcomes": [12.0, 14.0, 13.0, 9.0],
            "carryover_order": 0,
            "assignment_probability": 0.5,
            "expected_status": "ok",
        },
        {
            "name": "odd_block_count_5_blocks_fair_coin",
            "assignments": ["T", "C", "T", "C", "T"],
            "outcomes": [12.0, 8.0, 14.0, 10.0, 11.0],
            "carryover_order": 0,
            "assignment_probability": 0.5,
            "expected_status": "ok",
        },
        {
            "name": "unequal_probability_q_0_25_and_unequal_split",
            "assignments": ["T", "C", "C", "T", "C"],
            "outcomes": [15.0, 9.0, 11.0, 13.0, 10.0],
            "carryover_order": 0,
            "assignment_probability": 0.25,
            "expected_status": "ok",
        },
        {
            "name": "refuse_nonzero_carryover_m1",
            "assignments": ["T", "C", "T", "C"],
            "outcomes": [12.0, 8.0, 14.0, 10.0],
            "carryover_order": 1,
            "assignment_probability": 0.5,
            "expected_status": "invalid",
        },
        {
            "name": "refuse_boundary_assignment_probability_one",
            "assignments": ["T", "C", "T", "C"],
            "outcomes": [12.0, 8.0, 14.0, 10.0],
            "carryover_order": 0,
            "assignment_probability": 1.0,
            "expected_status": "invalid",
        },
        {
            "name": "refuse_single_arm_all_treated",
            "assignments": ["T", "T", "T"],
            "outcomes": [12.0, 14.0, 13.0],
            "carryover_order": 0,
            "assignment_probability": 0.5,
            "expected_status": "not_identified",
        },
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "switchback_zero_carryover",
        "source": "Bojinov, Simchi-Levi & Zhao (2023), Management Science 69(7), 3759-3777, arXiv:2009.00148 Sec. 2 eq. (4) and Prop. 1 with m=0. The variance bound is derived for m=0 with the inequality in the proof of Cor. 1, App. EC.4.3.",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/switchback")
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
