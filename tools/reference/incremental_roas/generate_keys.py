#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for incremental_roas, computed with one formula in exact fractions.

The fractions use the exact values of the binary64 inputs. The same formula in 64-digit decimals,
from the printed values of the inputs, checks the arithmetic of `iroas` and `contribution_iroas` to
1e-12 * max(1, |value|). This is not a second way to compute them. The arm means, the differences,
`incremental_contribution` and the `not_identified` status are not repeated.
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


def to_fraction(v: Any) -> Fraction:
    if isinstance(v, int):
        return Fraction(v, 1)
    if isinstance(v, float):
        return Fraction(v)
    return Fraction(str(v))


def solve_exact(case: dict[str, Any]) -> dict[str, Any]:
    ty = [to_fraction(x) for x in case["treatment_outcomes"]]
    ts = [to_fraction(x) for x in case["treatment_spend"]]
    cy = [to_fraction(x) for x in case["control_outcomes"]]
    cs = [to_fraction(x) for x in case["control_spend"]]
    margin = case.get("margin")

    if len(ty) == 0 or len(cy) == 0:
        fail("empty arm in valid case")

    # The recorded values, in exact fractions
    t_mean_y = sum(ty) / len(ty)
    c_mean_y = sum(cy) / len(cy)
    t_mean_s = sum(ts) / len(ts)
    c_mean_s = sum(cs) / len(cs)
    dy = t_mean_y - c_mean_y
    ds = t_mean_s - c_mean_s

    if case["expected_status"] == "not_identified":
        if ds != 0 and abs(float(ds)) > 1e-14 * max(abs(float(t_mean_s)), abs(float(c_mean_s))):
            fail(f"case {case['name']}: expected zero/near-zero ds, got {ds}")
        return {"status": "not_identified"}

    if ds == 0:
        fail(f"case {case['name']}: unexpected zero ds")

    iroas_frac = dy / ds
    contrib_frac = None
    c_iroas_frac = None
    if margin is not None:
        m_frac = to_fraction(margin)
        contrib_frac = dy * m_frac
        c_iroas_frac = (dy * m_frac) / ds

    # Arithmetic check: the same formula in 64-digit decimals
    with localcontext() as ctx:
        ctx.prec = 64
        d_ty = sum(Decimal(str(x)) for x in case["treatment_outcomes"]) / Decimal(len(ty))
        d_cy = sum(Decimal(str(x)) for x in case["control_outcomes"]) / Decimal(len(cy))
        d_ts = sum(Decimal(str(x)) for x in case["treatment_spend"]) / Decimal(len(ts))
        d_cs = sum(Decimal(str(x)) for x in case["control_spend"]) / Decimal(len(cs))
        d_dy = d_ty - d_cy
        d_ds = d_ts - d_cs
        d_iroas = d_dy / d_ds
        if abs(float(d_iroas) - float(iroas_frac)) > 1e-12 * max(1.0, abs(float(iroas_frac))):
            fail(f"route disagreement on {case['name']}: {d_iroas} vs {float(iroas_frac)}")
        if margin is not None:
            d_m = Decimal(str(margin))
            d_c_iroas = (d_dy * d_m) / d_ds
            if abs(float(d_c_iroas) - float(c_iroas_frac)) > 1e-12 * max(
                1.0, abs(float(c_iroas_frac))
            ):
                fail(f"margin route disagreement on {case['name']}")

    return {
        "status": "ok",
        "treatment_n": len(ty),
        "control_n": len(cy),
        "treatment_mean_outcome": float(t_mean_y),
        "control_mean_outcome": float(c_mean_y),
        "treatment_mean_spend": float(t_mean_s),
        "control_mean_spend": float(c_mean_s),
        "incremental_outcome": float(dy),
        "incremental_spend": float(ds),
        "iroas": float(iroas_frac),
        "iroas_exact_rational": f"{iroas_frac.numerator}/{iroas_frac.denominator}",
        "margin": None if margin is None else float(to_fraction(margin)),
        "incremental_contribution": None if contrib_frac is None else float(contrib_frac),
        "contribution_iroas": None if c_iroas_frac is None else float(c_iroas_frac),
    }


def main() -> int:
    cases = [
        {
            "name": "ordinary_unequal_spend_paired",
            "treatment_outcomes": [120.0, 100.0],
            "treatment_spend": [30.0, 20.0],
            "control_outcomes": [80.0, 80.0],
            "control_spend": [10.0, 10.0],
            "margin": None,
            "expected_status": "ok",
        },
        {
            "name": "ordinary_with_gross_margin",
            "treatment_outcomes": [120.0, 100.0],
            "treatment_spend": [30.0, 20.0],
            "control_outcomes": [80.0, 80.0],
            "control_spend": [10.0, 10.0],
            "margin": 0.35,
            "expected_status": "ok",
        },
        {
            "name": "unequal_arm_sizes_unit_margin",
            "treatment_outcomes": [15.0, 21.0, 18.0, 22.0],
            "treatment_spend": [40.0, 50.0, 45.0, 55.0],
            "control_outcomes": [10.0, 12.0, 11.0],
            "control_spend": [20.0, 25.0, 22.5],
            "margin": 4.5,
            "expected_status": "ok",
        },
        {
            "name": "holdout_spend_reduction_positive_iroas",
            "treatment_outcomes": [520.0, 480.0, 500.0],
            "treatment_spend": [50.0, 50.0, 50.0],
            "control_outcomes": [710.0, 690.0, 700.0],
            "control_spend": [150.0, 150.0, 150.0],
            "margin": 0.25,
            "expected_status": "ok",
        },
        {
            "name": "negative_iroas_cannibalization",
            "treatment_outcomes": [90.0, 95.0],
            "treatment_spend": [40.0, 60.0],
            "control_outcomes": [105.0, 110.0],
            "control_spend": [10.0, 10.0],
            "margin": None,
            "expected_status": "ok",
        },
        {
            "name": "zero_incremental_outcome",
            "treatment_outcomes": [100.0, 200.0],
            "treatment_spend": [50.0, 70.0],
            "control_outcomes": [150.0, 150.0],
            "control_spend": [20.0, 20.0],
            "margin": 0.5,
            "expected_status": "ok",
        },
        {
            "name": "zero_incremental_spend_refusal",
            "treatment_outcomes": [120.0],
            "treatment_spend": [10.0],
            "control_outcomes": [80.0],
            "control_spend": [10.0],
            "margin": None,
            "expected_status": "not_identified",
        },
        {
            "name": "large_magnitude_shift_consistency",
            "treatment_outcomes": [1e9 + 120.0, 1e9 + 140.0],
            "treatment_spend": [1e6 + 30.0, 1e6 + 50.0],
            "control_outcomes": [1e9 + 100.0, 1e9 + 100.0],
            "control_spend": [1e6 + 20.0, 1e6 + 20.0],
            "margin": None,
            "expected_status": "ok",
        },
    ]

    evaluated = []
    for case in cases:
        evaluated.append({**case, "expected": solve_exact(case)})

    payload = {
        "schema_version": 1,
        "method": "incremental_roas",
        "source": "Chen and Au (2022), Annals of Applied Statistics 16(1), 1-20, eq. (1.3)",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/incremental_roas")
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
