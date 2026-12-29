#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for split conformal & CQR, computed with exact fractions.

The k-th smallest score (`radius` for split conformal, `adjustment` for CQR) is found in two ways
that must be equal: by sorting, and by counting in the unsorted list. The count takes the only
score with fewer than k scores below it and at least k scores up to it.

The same formulas in 80-digit decimals check the arithmetic of `order_index` (the two must be
equal) and of the CQR `adjustment` (to 1e-13 after rounding to binary64).

`quantile_level`, `calibration_scores` and the last subtraction and addition that give the interval
ends have no second route.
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


def exact_conformal_order_rank(n: int, alpha_f64: float) -> int:
    # Fraction(alpha_f64) is the exact value of the binary64 number
    a_frac = Fraction(alpha_f64)
    prod = Fraction(n + 1) * (Fraction(1) - a_frac)
    k = math.ceil(prod)
    # Arithmetic check: the same formula in 80-digit Decimal
    with localcontext() as ctx:
        ctx.prec = 80
        d_a = Decimal(a_frac.numerator) / Decimal(a_frac.denominator)
        d_raw = Decimal(n + 1) * (Decimal(1) - d_a)
        k_dec = int(d_raw.to_integral_value(rounding="ROUND_CEILING"))
        if k_dec != k:
            fail(f"order rank route disagreement: ceil(Fraction)={k} vs ceil(Decimal)={k_dec}")
    return k


def kth_by_count(values: list[Fraction], k: int) -> Fraction:
    """The k-th smallest value, found without sorting."""
    found = {
        v
        for v in values
        if sum(1 for w in values if w < v) < k <= sum(1 for w in values if w <= v)
    }
    if len(found) != 1:
        fail(f"the count of scores gives {len(found)} values for rank {k}")
    return found.pop()


def solve_split(case: dict[str, Any]) -> dict[str, Any]:
    res = [float(x) for x in case["calibration_residuals"]]
    pred = float(case["prediction"])
    alpha = float(case["alpha"])
    n = len(res)
    k = exact_conformal_order_rank(n, alpha)

    if case["expected_status"] == "not_identified":
        if k <= n:
            fail(f"{case['name']}: expected k > n, got k={k} <= {n}")
        return {"status": "not_identified", "order_index": k}

    if k > n or k < 1:
        fail(f"{case['name']}: unexpected k={k} for n={n}")

    # The key: k-th smallest residual, in exact Fractions
    sorted_frac = sorted(Fraction(x) for x in res)
    radius_f = sorted_frac[k - 1]
    lower_f = Fraction(pred) - radius_f
    upper_f = Fraction(pred) + radius_f

    # Second route: the same residual by counting
    radius_f2 = kth_by_count([Fraction(x) for x in res], k)
    if radius_f2 != radius_f:
        fail(f"{case['name']}: radius {radius_f} by sorting, {radius_f2} by counting")

    return {
        "status": "ok",
        "calibration_n": n,
        "order_index": k,
        "quantile_level": float((Fraction(n + 1) * (Fraction(1) - Fraction(alpha))) / Fraction(n)),
        "radius": float(radius_f),
        "lower": float(lower_f),
        "upper": float(upper_f),
    }


def solve_cqr(case: dict[str, Any]) -> dict[str, Any]:
    cal_lo = [float(x) for x in case["cal_lower"]]
    cal_hi = [float(x) for x in case["cal_upper"]]
    cal_y = [float(x) for x in case["cal_y"]]
    pred_lo = float(case["pred_lower"])
    pred_hi = float(case["pred_upper"])
    alpha = float(case["alpha"])
    n = len(cal_y)
    k = exact_conformal_order_rank(n, alpha)

    if case["expected_status"] == "not_identified":
        if k <= n:
            fail(f"{case['name']}: expected k > n, got k={k} <= {n}")
        return {"status": "not_identified", "order_index": k}

    if k > n or k < 1:
        fail(f"{case['name']}: unexpected k={k} for n={n}")

    # The key: exact Fraction scores E_i = max{q_lo - Y, Y - q_hi}
    scores_f = [
        max(Fraction(lo) - Fraction(y), Fraction(y) - Fraction(hi))
        for lo, hi, y in zip(cal_lo, cal_hi, cal_y)
    ]
    q_adj_f = sorted(scores_f)[k - 1]
    # Second route: the same score by counting
    q_adj_f2 = kth_by_count(scores_f, k)
    if q_adj_f2 != q_adj_f:
        fail(f"{case['name']}: adjustment {q_adj_f} by sorting, {q_adj_f2} by counting")
    out_lo_f = Fraction(pred_lo) - q_adj_f
    out_hi_f = Fraction(pred_hi) + q_adj_f

    # Arithmetic check: the same formula in 80-digit Decimal
    with localcontext() as ctx:
        ctx.prec = 80
        d_scores = []
        for lo, hi, y in zip(cal_lo, cal_hi, cal_y):
            f_lo, f_hi, f_y = Fraction(lo), Fraction(hi), Fraction(y)
            d_lo = Decimal(f_lo.numerator) / Decimal(f_lo.denominator)
            d_hi = Decimal(f_hi.numerator) / Decimal(f_hi.denominator)
            d_y = Decimal(f_y.numerator) / Decimal(f_y.denominator)
            d_scores.append(max(d_lo - d_y, d_y - d_hi))
        d_q = sorted(d_scores)[k - 1]
        if abs(float(d_q) - float(q_adj_f)) > 1e-13 * max(1.0, abs(float(q_adj_f))):
            fail(f"Decimal CQR adjustment disagreement on {case['name']}")

    return {
        "status": "ok",
        "calibration_n": n,
        "order_index": k,
        "adjustment": float(q_adj_f),
        "lower": float(out_lo_f),
        "upper": float(out_hi_f),
        "calibration_scores": [float(s) for s in scores_f],
    }


def main() -> int:
    split_cases = [
        {
            "name": "worked_split_residuals_n4_alpha_0_4",
            "calibration_residuals": [7.0, 1.0, 3.0, 2.0],
            "prediction": 12.0,
            "alpha": 0.4,
            "expected_status": "ok",
        },
        {
            "name": "split_n9_alpha_0_1_exact_boundary_ceil_is_9",
            "calibration_residuals": [0.5, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.5],
            "prediction": 100.0,
            "alpha": 0.1,
            "expected_status": "ok",
        },
        {
            "name": "split_with_ties_and_zero_residual",
            "calibration_residuals": [0.0, 2.0, 2.0, 2.0, 5.0, 8.0],
            "prediction": 50.0,
            "alpha": 0.25,
            "expected_status": "ok",
        },
        {
            "name": "split_unbounded_insufficient_n_refusal",
            "calibration_residuals": [1.0, 2.0, 3.0, 4.0],
            "prediction": 10.0,
            "alpha": 0.1,
            "expected_status": "not_identified",
        },
    ]

    cqr_cases = [
        {
            "name": "cqr_positive_undercoverage_widens_interval",
            "cal_lower": [10.0, 12.0, 14.0, 16.0, 18.0],
            "cal_upper": [15.0, 17.0, 19.0, 21.0, 23.0],
            "cal_y": [11.0, 18.0, 12.5, 20.0, 25.5],
            "pred_lower": 20.0,
            "pred_upper": 25.0,
            "alpha": 0.2,
            "expected_status": "ok",
        },
        {
            "name": "cqr_negative_adjustment_narrows_overconservative_quantiles",
            "cal_lower": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "cal_upper": [20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0],
            "cal_y": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 18.5],
            "pred_lower": 4.0,
            "pred_upper": 16.0,
            "alpha": 0.2,
            "expected_status": "ok",
        },
        {
            "name": "cqr_insufficient_calibration_refusal",
            "cal_lower": [1.0, 2.0, 3.0],
            "cal_upper": [4.0, 5.0, 6.0],
            "cal_y": [2.0, 4.0, 5.0],
            "pred_lower": 2.0,
            "pred_upper": 6.0,
            "alpha": 0.1,
            "expected_status": "not_identified",
        },
    ]

    payload = {
        "schema_version": 1,
        "method": "split_conformal_cqr",
        "source": "Romano, Patterson & Candes (2019), NeurIPS 32, eqs. (7)-(11); Lei et al. (2018), JASA 113(523)",
        "split_cases": [{**c, "expected": solve_split(c)} for c in split_cases],
        "cqr_cases": [{**c, "expected": solve_cqr(c)} for c in cqr_cases],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/split_conformal_cqr")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "expected.json"
    raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw_bytes)
    seal = {
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "payload_sha256": payload["payload_sha256"],
    }
    (out_dir / "expected.seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(split_cases)}+{len(cqr_cases)} cases) raw_sha256={seal['raw_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
