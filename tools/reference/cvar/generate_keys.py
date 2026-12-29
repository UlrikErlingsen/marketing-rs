#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for risk::cvar and risk::weighted_cvar, computed in two ways.

Route 1 (exact Fraction): Direct minimization of Rockafellar & Uryasev (2000) eq. (9)
  F_beta(z) = z + (1 / (1 - beta)) * sum_i p_i * max(L_i - z, 0)
over every breakpoint z in {L_i}. The minimum is the CVaR. The smallest and largest minimizing
breakpoints are `var` and `var_upper`. This route computes no empirical CDF.

Route 2 (70-digit Decimal): Empirical CDF quantile inversion + fractional atom-splitting
  CVaR_beta = (1 / (1 - beta)) * ((F(VaR) - beta) * VaR + sum_{L_i > VaR} p_i * L_i).

`var`, `var_upper` and `cvar` must agree to 1e-14 * max(1, |value|) after rounding to binary64. Both
routes start from the same probabilities p_i. `tail_probability`, `scenario_count` and
`total_weight` have no second route.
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


def frac_to_dec(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    losses_raw = case["losses"]
    weights_raw = case["weights"]
    conf_raw = float(case["confidence"])
    beta = Fraction(str(case["confidence"]))
    tail = Fraction(1) - beta

    if weights_raw is None:
        pairs = [(Fraction(str(l)), Fraction(1)) for l in losses_raw]
    else:
        pairs = [
            (Fraction(str(l)), Fraction(str(w)))
            for l, w in zip(losses_raw, weights_raw)
            if float(w) > 0.0
        ]

    total_w = sum((w for _, w in pairs), Fraction(0))
    probs = [(l, w / total_w) for l, w in pairs]
    distinct_z = sorted({l for l, _ in probs})

    # Route 1: F_beta(z) in exact fractions at every breakpoint z in distinct_z
    vals = []
    for z in distinct_z:
        exc = sum((p * (l - z) for l, p in probs if l > z), Fraction(0))
        f_z = z + exc / tail
        vals.append((z, f_z))
    min_f = min(f for _, f in vals)
    minimizers = [z for z, f in vals if f == min_f]
    var_r1 = minimizers[0]
    var_upper_r1 = minimizers[-1]
    cvar_r1 = min_f

    # Route 2: CDF inversion and the atom-splitting sum in 70-digit decimals
    with localcontext() as ctx:
        ctx.prec = 70
        beta_d = frac_to_dec(beta)
        tail_d = Decimal(1) - beta_d
        atom_mass: dict[Fraction, Decimal] = {}
        for l, p in probs:
            atom_mass[l] = atom_mass.get(l, Decimal(0)) + frac_to_dec(p)
        cum = Decimal(0)
        var_d = None
        var_upper_d = None
        f_at_var = None
        for idx, z in enumerate(distinct_z):
            cum += atom_mass[z]
            if var_d is None and cum >= beta_d:
                var_d = frac_to_dec(z)
                f_at_var = cum
                if idx + 1 < len(distinct_z) and cum == beta_d:
                    var_upper_d = frac_to_dec(distinct_z[idx + 1])
                else:
                    var_upper_d = var_d
                break
        assert var_d is not None and var_upper_d is not None and f_at_var is not None
        tail_above = sum(
            (atom_mass[z] * frac_to_dec(z) for z in distinct_z if frac_to_dec(z) > var_d),
            Decimal(0),
        )
        atom_split = (f_at_var - beta_d) * var_d
        cvar_r2 = (atom_split + tail_above) / tail_d

        if abs(float(var_r1) - float(var_d)) > 1e-14 * max(1.0, abs(float(var_r1))):
            fail(f"VaR route mismatch: {float(var_r1)} vs {float(var_d)}")
        if abs(float(var_upper_r1) - float(var_upper_d)) > 1e-14 * max(1.0, abs(float(var_upper_r1))):
            fail(f"VaR upper route mismatch: {float(var_upper_r1)} vs {float(var_upper_d)}")
        if abs(float(cvar_r1) - float(cvar_r2)) > 1e-14 * max(1.0, abs(float(cvar_r1))):
            fail(f"CVaR route mismatch: {float(cvar_r1)} vs {float(cvar_r2)}")

    return {
        "confidence": conf_raw,
        "tail_probability": float(tail),
        "var": float(var_r1),
        "var_upper": float(var_upper_r1),
        "cvar": float(cvar_r1),
        "scenario_count": len(pairs),
        "total_weight": float(total_w),
    }


def main() -> int:
    cases = [
        {
            "name": "equal_weight_four_scenarios_half",
            "losses": [15.0, 1.0, 9.0, 3.0],
            "weights": None,
            "confidence": 0.5,
        },
        {
            "name": "equal_weight_atom_straddling_quantile",
            "losses": [0.0, 5.0, 5.0, 5.0, 20.0],
            "weights": None,
            "confidence": 0.6,
        },
        {
            "name": "equal_weight_fractional_tail_split",
            "losses": [2.0, 4.0, 6.0, 10.0, 20.0],
            "weights": None,
            "confidence": 0.75,
        },
        {
            "name": "equal_weight_single_scenario",
            "losses": [-7.5],
            "weights": None,
            "confidence": 0.95,
        },
        {
            "name": "equal_weight_negative_gains_and_huge_shift",
            "losses": [1e9 - 10.0, 1e9 - 2.0, 1e9 + 4.0, 1e9 + 12.0],
            "weights": None,
            "confidence": 0.625,
        },
        {
            "name": "weighted_atom_straddling_with_zero_weight_ignored",
            "losses": [0.0, 10.0, 30.0, 999.0],
            "weights": [0.3, 0.5, 0.2, 0.0],
            "confidence": 0.8,
        },
        {
            "name": "weighted_duplicate_losses_merged_and_split",
            "losses": [4.0, 10.0, 4.0, 25.0, 10.0],
            "weights": [1.0, 2.0, 2.0, 1.0, 4.0],
            "confidence": 0.75,
        },
        {
            "name": "weighted_extreme_tail_99_percent",
            "losses": [-5.0, 0.0, 2.0, 8.0, 50.0, 200.0],
            "weights": [50.0, 30.0, 15.0, 4.0, 0.75, 0.25],
            "confidence": 0.99,
        },
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "cvar",
        "source": "Rockafellar & Uryasev (2000, J. Risk 2(3):21-41), Sec. 2, Theorem 1, eqs. (1)-(9)",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/cvar")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "expected.json"
    raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw_bytes)
    seal = {
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "payload_sha256": payload["payload_sha256"],
    }
    (out_dir / "expected.seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {out_path} ({len(evaluated)} cases) "
        f"raw_sha256={seal['raw_sha256']} payload_sha256={seal['payload_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
