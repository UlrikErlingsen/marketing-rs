#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for changepoint::pelt_segment, in 70-digit decimals. The segmentation is found in two
ways.

Route 1 (unpruned Optimal Partitioning, Alg. 1):
  Computes each segment cost from scratch, without prefix sums or pruning, across all
  0 <= tau <= t* - min_segment_len.

Route 2 (exhaustive enumeration, n <= 15):
  Goes through all 2^{n-1} changepoint subsets and keeps the cheapest one that respects
  min_segment_len. `changepoints` must be equal and `penalized_cost` must agree to
  1e-13 * max(1, |value|). Both routes use the same segment cost function.

Every case has at most 15 points, so both routes run on all of them. The pruned PELT recursion
(Alg. 2) is not run here.

For the quadratic cost, exact fractions repeat the penalized cost of the route 1 segmentation with
the same formula, which checks the arithmetic. The Gaussian cost has no such check. The segment
means, variances and costs and `total_cost` are computed once, from the route 1 segmentation.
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


def dec_pi() -> Decimal:
    def atan_inv(m: int) -> Decimal:
        inv_m = Decimal(1) / Decimal(m)
        inv_m2 = inv_m * inv_m
        term = inv_m
        total = term
        k = 1
        while True:
            term = -term * inv_m2
            add = term / Decimal(2 * k + 1)
            if abs(add) < Decimal("1e-65"):
                break
            total += add
            k += 1
        return total

    return Decimal(4) * (Decimal(4) * atan_inv(5) - atan_inv(239))


def seg_cost_dec(ys: list[Decimal], a: int, b: int, cost: str, log_2pi: Decimal) -> Decimal:
    seg = ys[a:b]
    ln = Decimal(len(seg))
    mean = sum(seg, Decimal(0)) / ln
    sse = sum(((v - mean) ** 2 for v in seg), Decimal(0))
    if cost == "quadratic_mean":
        return sse
    if cost == "gaussian_mean_var":
        var = sse / ln
        if var <= 0:
            fail("Zero-variance segment in Gaussian fixture")
        return ln * (log_2pi + var.ln() + Decimal(1))
    fail(f"Unknown cost: {cost}")


def solve_op_dec(ys: list[Decimal], cost: str, beta: Decimal, d: int, log_2pi: Decimal) -> tuple[list[int], Decimal]:
    n = len(ys)
    inf = Decimal("1e100")
    f = [inf] * (n + 1)
    prev = [0] * (n + 1)
    f[0] = -beta
    for t_star in range(d, n + 1):
        best = inf
        best_tau = 0
        for tau in range(0, t_star - d + 1):
            if f[tau] == inf:
                continue
            val = f[tau] + seg_cost_dec(ys, tau, t_star, cost, log_2pi) + beta
            if val < best:
                best = val
                best_tau = tau
        f[t_star] = best
        prev[t_star] = best_tau
    cps: list[int] = []
    cur = n
    while cur > 0:
        p = prev[cur]
        if p > 0:
            cps.append(p)
        cur = p
    cps.reverse()
    return cps, f[n]


def solve_exhaustive_dec(ys: list[Decimal], cost: str, beta: Decimal, d: int, log_2pi: Decimal) -> tuple[list[int], Decimal]:
    n = len(ys)
    best_cost: Decimal | None = None
    best_cps: list[int] = []
    for mask in range(1 << (n - 1)):
        cps = [i + 1 for i in range(n - 1) if (mask >> i) & 1]
        bounds = [0] + cps + [n]
        if any(bounds[k + 1] - bounds[k] < d for k in range(len(bounds) - 1)):
            continue
        tot = beta * Decimal(len(cps)) + sum(
            (seg_cost_dec(ys, bounds[k], bounds[k + 1], cost, log_2pi) for k in range(len(bounds) - 1)),
            Decimal(0),
        )
        if best_cost is None or tot < best_cost:
            best_cost = tot
            best_cps = cps
    assert best_cost is not None
    return best_cps, best_cost


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 70
        log_2pi = (Decimal(2) * dec_pi()).ln()
        ys = [Decimal(str(v)) for v in case["series"]]
        beta = Decimal(str(case["penalty"]))
        cost = case["cost"]
        d = case["min_segment_len"]
        n = len(ys)

        # Route 1: Unpruned Optimal Partitioning (Alg. 1)
        cps_r1, pen_r1 = solve_op_dec(ys, cost, beta, d, log_2pi)

        # Route 2: exhaustive enumeration
        if n > 15:
            fail(f"{case['name']}: too long for the exhaustive route")
        cps_r2, pen_r2 = solve_exhaustive_dec(ys, cost, beta, d, log_2pi)
        if cps_r1 != cps_r2 or abs(float(pen_r1) - float(pen_r2)) > 1e-13 * max(1.0, abs(float(pen_r1))):
            fail(f"{case['name']}: OP vs exhaustive mismatch: {cps_r1}/{float(pen_r1)} vs {cps_r2}/{float(pen_r2)}")

        if cost == "quadratic_mean":
            # Arithmetic check: the penalized cost of the route 1 segmentation in exact fractions
            ys_f = [Fraction(str(v)) for v in case["series"]]
            beta_f = Fraction(str(case["penalty"]))
            bounds = [0] + cps_r1 + [n]
            tot_f = Fraction(0)
            for k in range(len(bounds) - 1):
                seg = ys_f[bounds[k] : bounds[k + 1]]
                mu = sum(seg, Fraction(0)) / len(seg)
                tot_f += sum(((v - mu) ** 2 for v in seg), Fraction(0))
            pen_f = tot_f + beta_f * len(cps_r1)
            if abs(float(pen_f) - float(pen_r1)) > 1e-13 * max(1.0, abs(float(pen_f))):
                fail(f"{case['name']}: Fraction vs Decimal SSE mismatch")

        bounds = [0] + cps_r1 + [n]
        segments = []
        total_cost = Decimal(0)
        for k in range(len(bounds) - 1):
            a, b = bounds[k], bounds[k + 1]
            seg = ys[a:b]
            ln = Decimal(len(seg))
            mean = sum(seg, Decimal(0)) / ln
            sse = sum(((v - mean) ** 2 for v in seg), Decimal(0))
            sc = seg_cost_dec(ys, a, b, cost, log_2pi)
            total_cost += sc
            segments.append({
                "start": a,
                "end": b,
                "mean": float(mean),
                "variance": float(sse / ln),
                "cost": float(sc),
            })

        return {
            "name": case["name"],
            "series": case["series"],
            "cost": cost,
            "penalty": case["penalty"],
            "min_segment_len": d,
            "expected": {
                "changepoints": cps_r1,
                "segments": segments,
                "total_cost": float(total_cost),
                "penalized_cost": float(pen_r1),
            },
        }


def main() -> int:
    cases = [
        {
            "name": "quadratic_two_clear_step_changes",
            "series": [1.0, 1.1, 0.9, 1.0, 5.0, 5.2, 4.8, 5.0, 2.0, 1.9, 2.1, 2.0],
            "cost": "quadratic_mean",
            "penalty": 4.0,
            "min_segment_len": 1,
        },
        {
            "name": "quadratic_high_penalty_single_segment",
            "series": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
            "cost": "quadratic_mean",
            "penalty": 50.0,
            "min_segment_len": 1,
        },
        {
            "name": "quadratic_min_segment_len_three_blocks_short_spike",
            "series": [0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 6.0, 6.0, 6.0],
            "cost": "quadratic_mean",
            "penalty": 5.0,
            "min_segment_len": 3,
        },
        {
            "name": "quadratic_large_offset_cancellation_test",
            "series": [1000000.0, 1000000.0, 1000000.0, 1000005.0, 1000005.0, 1000005.0],
            "cost": "quadratic_mean",
            "penalty": 2.0,
            "min_segment_len": 2,
        },
        {
            "name": "gaussian_variance_regime_shift_same_mean",
            "series": [
                0.1, -0.1, 0.05, -0.05, 0.08, -0.08,
                5.0, -5.0, 4.5, -4.5, 5.5, -5.5,
            ],
            "cost": "gaussian_mean_var",
            "penalty": 6.0,
            "min_segment_len": 3,
        },
        {
            "name": "gaussian_mean_and_variance_two_changes",
            "series": [
                10.0, 10.2, 9.8, 10.1, 9.9,
                20.0, 24.0, 16.0, 25.0, 15.0,
                5.0, 5.1, 4.9, 5.05, 4.95,
            ],
            "cost": "gaussian_mean_var",
            "penalty": 10.0,
            "min_segment_len": 3,
        },
        {
            "name": "quadratic_zero_penalty_min_len_two",
            "series": [1.0, 1.2, 5.0, 5.4, 2.0, 2.1, 8.0, 8.3],
            "cost": "quadratic_mean",
            "penalty": 0.0,
            "min_segment_len": 2,
        },
    ]

    results = [solve_case(c) for c in cases]
    payload = {
        "schema_version": 1,
        "method": "changepoint::pelt_segment",
        "source": "Killick, Fearnhead, and Eckley (2012), JASA 107(500), 1590-1598 (arXiv:1101.1438, Sec. 2-4 eqs. 1, 3-5, 9, Alg. 2)",
        "cases": results,
    }

    out_dir = Path("tests/fixtures/pelt")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "expected.json").write_bytes(raw)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    seal = {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "payload_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    (out_dir / "expected.seal.json").write_text(
        json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(results)} pelt cases: raw={seal['raw_sha256']} payload={seal['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
