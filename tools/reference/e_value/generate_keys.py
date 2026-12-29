#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for the E-value sensitivity bounds, computed in one way.

Each E-value is E = R + sqrt(R * (R - 1)) in 80-digit decimals, from the exact value of the binary64
input. For protective ratios R is the reciprocal.

There is no second route. Two checks put the result back into the equation it solves:
E^2 - 2*R*E + R = 0, and, for R > 1, the bounding factor E * E / (E + E - 1) = R. Both roots of the
quadratic satisfy these equations, so the checks do not show that the larger root is the right one.
The effective ratios, the flags and the E-value of 1 for an interval that includes 1 are not checked.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def e_val_decimal(r_star: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 80
        if r_star == Decimal(1):
            return Decimal(1)
        return r_star + (r_star * (r_star - Decimal(1))).sqrt()


def e_val_quadratic_check(r_star: Decimal, e_val: Decimal) -> None:
    # Residual check, not a second computation: E^2 - 2*R*E + R == 0 for R >= 1
    with localcontext() as ctx:
        ctx.prec = 80
        res = e_val * e_val - Decimal(2) * r_star * e_val + r_star
        if abs(res) > Decimal("1e-55") * max(Decimal(1), e_val * e_val):
            fail(f"quadratic check failed for r_star={r_star}: residual={res}")
        # The same condition written as the bounding factor at E_U = E_Y = E:
        # E * E / (E + E - 1) == R* (since (E^2 / (2E - 1)) = R* <=> E^2 - 2 R* E + R* = 0)
        if r_star > Decimal(1):
            bf = (e_val * e_val) / (Decimal(2) * e_val - Decimal(1))
            rel = abs(bf - r_star) / r_star
            if rel > Decimal("1e-60"):
                fail(f"bounding factor check failed: bf={bf} vs r_star={r_star}")


def to_exact_decimal(v: float) -> Decimal:
    # Convert the exact value of a binary64 number to an 80-digit decimal.
    f = Fraction(v)
    with localcontext() as ctx:
        ctx.prec = 80
        return Decimal(f.numerator) / Decimal(f.denominator)


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    rr = float(case["risk_ratio"])
    ci_lo = case.get("ci_lower")
    ci_hi = case.get("ci_upper")

    with localcontext() as ctx:
        ctx.prec = 80
        d_rr = to_exact_decimal(rr)
        is_prot = rr < 1.0
        d_rstar = (Decimal(1) / d_rr) if is_prot else d_rr
        d_ep = e_val_decimal(d_rstar)
        e_val_quadratic_check(d_rstar, d_ep)

        out: dict[str, Any] = {
            "risk_ratio": rr,
            "effective_risk_ratio": float(d_rstar),
            "is_protective": is_prot,
            "point_e_value": float(d_ep),
        }

        if ci_lo is not None and ci_hi is not None:
            ci_lo_f = float(ci_lo)
            ci_hi_f = float(ci_hi)
            includes_null = ci_lo_f <= 1.0 <= ci_hi_f
            if includes_null:
                d_eff_ci = Decimal(1)
                d_eci = Decimal(1)
            elif not is_prot:
                d_eff_ci = to_exact_decimal(ci_lo_f)
                d_eci = e_val_decimal(d_eff_ci)
                e_val_quadratic_check(d_eff_ci, d_eci)
            else:
                d_eff_ci = Decimal(1) / to_exact_decimal(ci_hi_f)
                d_eci = e_val_decimal(d_eff_ci)
                e_val_quadratic_check(d_eff_ci, d_eci)
            out["ci_includes_null"] = includes_null
            out["effective_ci_limit"] = float(d_eff_ci)
            out["ci_e_value"] = float(d_eci)

    if not math.isfinite(out["point_e_value"]):
        fail(f"non-finite point_e_value for {case['name']}")
    return out


def main() -> int:
    cases = [
        {"name": "harmful_rr_2_point", "risk_ratio": 2.0},
        {"name": "null_rr_1_point", "risk_ratio": 1.0},
        # Choose equal link strengths E = 8 and 4. The protective ratio (2E - 1) / E²
        # gives the point and the upper limit respectively.
        {"name": "protective_ci_below_one", "risk_ratio": 15 / 64, "ci_lower": 1 / 8, "ci_upper": 7 / 16},
        {"name": "harmful_ci_above_one", "risk_ratio": 2.4, "ci_lower": 1.6, "ci_upper": 3.6},
        {"name": "harmful_ci_crosses_one", "risk_ratio": 1.8, "ci_lower": 0.95, "ci_upper": 3.4},
        {"name": "protective_ci_crosses_one", "risk_ratio": 0.65, "ci_lower": 0.40, "ci_upper": 1.05},
        {"name": "harmful_ci_touches_one", "risk_ratio": 1.5, "ci_lower": 1.0, "ci_upper": 2.25},
        {"name": "protective_ci_touches_one", "risk_ratio": 0.6, "ci_lower": 0.36, "ci_upper": 1.0},
        {"name": "near_null_harmful", "risk_ratio": 1.0 + 1e-12, "ci_lower": 1.0 + 1e-14, "ci_upper": 1.1},
        {"name": "huge_rr_1e200_no_overflow", "risk_ratio": 1e200, "ci_lower": 1e180, "ci_upper": 1e220},
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "e_value",
        "source": "Ding & VanderWeele (2016) Epidemiology 27(3); VanderWeele & Ding (2017) Ann Intern Med 167(4)",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/e_value")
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
