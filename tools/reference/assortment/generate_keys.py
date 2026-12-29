#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for assortment::optimize_mnl_assortment. The optimal profit is found in two ways.

Route 1 (exact Fraction exhaustive enumeration):
  Evaluates f(S) = (sum_{i in S} v_i w_i) / (v_0 + sum_{i in S} v_i) for every subset
  S of {0..N-1} with |S| <= capacity, and keeps the largest profit and all tied optima.

Route 2 (exact Fraction StaticMNL geometric algorithm, Rusmevichientong, Shen & Shmoys 2010):
  Finds the pairwise line intersections I(i, j) = (v_i w_i - v_j w_j) / (v_i - v_j) for v_i != v_j
  and the x-intercepts I(0, i) = w_i, takes A(lambda) = the top C positive lines at one point in
  every interval between them and beyond both ends, and keeps the largest f(A(lambda)).

The two profits must be equal as fractions. Both routes use the same function for f(S).
`selected_indices`, `purchase_shares`, `outside_share` and `has_tie_within_tolerance` come from route 1 only.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def eval_subset(v: list[Fraction], w: list[Fraction], v0: Fraction, subset: tuple[int, ...]) -> Fraction:
    num = sum((v[i] * w[i] for i in subset), Fraction(0))
    den = v0 + sum((v[i] for i in subset), Fraction(0))
    return num / den


def solve_exhaustive(v: list[Fraction], w: list[Fraction], v0: Fraction, cap: int) -> tuple[Fraction, list[list[int]]]:
    n = len(v)
    best_val = Fraction(0)
    best_sets: list[list[int]] = [[]]
    for r in range(1, min(cap, n) + 1):
        for comb in itertools.combinations(range(n), r):
            val = eval_subset(v, w, v0, comb)
            if val > best_val:
                best_val = val
                best_sets = [list(comb)]
            elif val == best_val:
                best_sets.append(list(comb))
    best_sets.sort(key=lambda s: (len(s), s))
    return best_val, best_sets


def solve_static_mnl(v: list[Fraction], w: list[Fraction], v0: Fraction, cap: int) -> Fraction:
    n = len(v)
    if cap == 0 or n == 0:
        return Fraction(0)
    bps: set[Fraction] = set(w)
    for i in range(n):
        for j in range(i + 1, n):
            if v[i] != v[j]:
                bps.add((v[i] * w[i] - v[j] * w[j]) / (v[i] - v[j]))
    sorted_bps = sorted(bps)
    test_pts: list[Fraction] = []
    if not sorted_bps:
        test_pts.append(Fraction(0))
    else:
        test_pts.append(sorted_bps[0] - 1)
        for idx in range(len(sorted_bps) - 1):
            test_pts.append((sorted_bps[idx] + sorted_bps[idx + 1]) / 2)
        test_pts.append(sorted_bps[-1] + 1)

    best_val = Fraction(0)
    for lam in test_pts:
        scored = [((v[i] * (w[i] - lam)), -i, i) for i in range(n) if v[i] * (w[i] - lam) > 0]
        scored.sort(reverse=True)
        chosen = tuple(sorted(item[2] for item in scored[:cap]))
        val = eval_subset(v, w, v0, chosen)
        if val > best_val:
            best_val = val
    return best_val


def solve_greedy(v: list[Fraction], w: list[Fraction], v0: Fraction, cap: int) -> Fraction:
    # Not a reference route. It shows that a case named as a greedy failure is one.
    chosen: tuple[int, ...] = ()
    value = Fraction(0)
    while len(chosen) < cap:
        rest = [i for i in range(len(v)) if i not in chosen]
        if not rest:
            break
        best = max(rest, key=lambda i: eval_subset(v, w, v0, (*chosen, i)))
        if eval_subset(v, w, v0, (*chosen, best)) <= value:
            break
        chosen = (*chosen, best)
        value = eval_subset(v, w, v0, chosen)
    return value


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    v = [Fraction(str(x)) for x in case["preference_weights"]]
    w = [Fraction(str(x)) for x in case["unit_margins"]]
    v0 = Fraction(str(case["outside_weight"]))
    cap = case["capacity"]

    best_val_r1, all_optima = solve_exhaustive(v, w, v0, cap)
    best_val_r2 = solve_static_mnl(v, w, v0, cap)
    if best_val_r1 != best_val_r2:
        fail(f"{case['name']}: exhaustive {best_val_r1} != StaticMNL {best_val_r2}")

    if case["name"].startswith("greedy_suboptimal") and solve_greedy(v, w, v0, cap) >= best_val_r1:
        fail(f"{case['name']}: adding the best product one at a time finds the best set")

    chosen = all_optima[0]
    denom = v0 + sum((v[i] for i in chosen), Fraction(0))
    shares = [float(v[i] / denom) for i in chosen]
    outside_share = float(v0 / denom)

    return {
        "name": case["name"],
        "preference_weights": case["preference_weights"],
        "unit_margins": case["unit_margins"],
        "outside_weight": case["outside_weight"],
        "capacity": cap,
        "expected": {
            "selected_indices": chosen,
            "expected_profit": float(best_val_r1),
            "purchase_shares": shares,
            "outside_share": outside_share,
            "has_tie_within_tolerance": len(all_optima) > 1,
        },
    }


def main() -> int:
    cases = [
        {
            "name": "single_slot_demand_vs_margin_tradeoff",
            "preference_weights": [1.0, 3.0],
            "unit_margins": [6.0, 5.0],
            "outside_weight": 1.0,
            "capacity": 1,
        },
        {
            "name": "single_slot_exact_tie",
            "preference_weights": [1.0, 2.0],
            "unit_margins": [4.0, 3.0],
            "outside_weight": 1.0,
            "capacity": 1,
        },
        {
            "name": "greedy_suboptimal_four_products_cap_three",
            # The best set is {0, 1, 2}, with profit 23/5. The best single product is 3, and
            # adding the best product one at a time from there ends at {0, 1, 3}, with 45/11.
            "preference_weights": [1.0, 1.0, 2.0, 8.0],
            "unit_margins": [7.0, 6.0, 5.0, 4.0],
            "outside_weight": 1.0,
            "capacity": 3,
        },
        {
            "name": "revenue_ordered_suboptimal_under_capacity_two",
            # The two highest margins, {0, 1}, yield (0.2*10 + 0.5*9)/(1+0.7)=3.8235,
            # while the best set, {1, 2}, yields (0.5*9 + 4.0*8)/(1+4.5)=6.6364.
            "preference_weights": [0.2, 0.5, 4.0, 0.3],
            "unit_margins": [10.0, 9.0, 8.0, 5.0],
            "outside_weight": 1.0,
            "capacity": 2,
        },
        {
            "name": "negative_and_zero_margins_excluded",
            "preference_weights": [2.0, 3.0, 1.0],
            "unit_margins": [-5.0, 0.0, -1.0],
            "outside_weight": 1.0,
            "capacity": 3,
        },
        {
            "name": "non_unit_outside_weight_and_zero_capacity",
            "preference_weights": [2.0, 5.0, 1.0],
            "unit_margins": [10.0, 6.0, 12.0],
            "outside_weight": 2.5,
            "capacity": 0,
        },
        {
            "name": "equal_preference_weights_parallel_lines",
            "preference_weights": [2.0, 2.0, 2.0, 1.0],
            "unit_margins": [5.0, 9.0, 7.0, 11.0],
            "outside_weight": 1.0,
            "capacity": 2,
        },
    ]

    results = [solve_case(c) for c in cases]
    payload = {
        "schema_version": 1,
        "method": "assortment::optimize_mnl_assortment",
        "source": "Rusmevichientong, Shen, and Shmoys (2010), Oper. Res. 58(6), 1666-1680 (assortment.pdf, eqs. 1-7, StaticMNL Thm. 2.2)",
        "cases": results,
    }

    out_dir = Path("tests/fixtures/assortment")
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
    print(f"Wrote {len(results)} assortment cases: raw={seal['raw_sha256']} payload={seal['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
