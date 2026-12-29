#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for targeting::budgeted_uplift_knapsack,
targeting::fractional_uplift_allocation, and targeting::evaluate_policy_ope.

0-1 knapsack, two routes for `total_uplift`:
  - Route 1: 0-1 knapsack DP over integer costs, in exact fractions.
  - Route 2: enumeration of all 2^N subsets. The best uplift must equal that of the DP exactly.
  - The selected indices, the total cost and the remaining budget come from the DP only.

Fractional knapsack, one route:
  - Fractional knapsack (Luedtke & van der Laan 2016 Thm. 2) with tie-symmetric splitting, in
    exact fractions.
  - Check of the result: `expected_uplift` must equal the LP dual objective at `marginal_ratio`
    exactly. The check does not cover how the budget is split among ties, `expected_cost`, or the
    choice of `marginal_ratio` when several values solve the dual.

Off-policy evaluation, one route and no check:
  - IPS, DM, and DR off-policy value estimators (Dudik, Langford & Li 2011 Sec. 2.1 & eq. 1), the
    Kish effective sample size and the sample variances in exact fractions. The standard errors
    are 70-digit Decimal square roots.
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


def frac_to_dec(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


def solve_knapsack_case(case: dict[str, Any]) -> dict[str, Any]:
    uplifts = [Fraction(str(u)) for u in case["uplifts"]]
    costs = [int(c) for c in case["costs"]]
    budget = int(case["budget"])
    n = len(uplifts)

    # Route 1: Exact DP
    dp = [Fraction(0)] * (budget + 1)
    keep = [[False] * (budget + 1) for _ in range(n)]
    zero_cost_selected = [False] * n
    zero_val = Fraction(0)
    for i in range(n):
        if costs[i] == 0:
            if uplifts[i] > 0:
                zero_cost_selected[i] = True
                zero_val += uplifts[i]
            continue
        if uplifts[i] <= 0 or costs[i] > budget:
            continue
        c = costs[i]
        u = uplifts[i]
        for b in range(budget, c - 1, -1):
            cand = dp[b - c] + u
            if cand > dp[b]:
                dp[b] = cand
                keep[i][b] = True

    # Backtrack optimal cost
    best_b = max(range(budget + 1), key=lambda b: (dp[b], -b))
    sel = zero_cost_selected[:]
    rem = best_b
    for i in range(n - 1, -1, -1):
        if costs[i] > 0 and keep[i][rem]:
            sel[i] = True
            rem -= costs[i]

    val_r1 = zero_val + dp[best_b]
    cost_r1 = sum(costs[i] for i in range(n) if sel[i])

    # Route 2: Brute-force 2^N enumeration
    best_val_r2 = Fraction(0)
    for mask in range(1 << n):
        tot_c = sum(costs[i] for i in range(n) if (mask >> i) & 1)
        if tot_c <= budget:
            tot_u = sum((uplifts[i] for i in range(n) if (mask >> i) & 1), Fraction(0))
            if tot_u > best_val_r2:
                best_val_r2 = tot_u
    if val_r1 != best_val_r2:
        fail(f"{case['name']}: DP {val_r1} != brute-force {best_val_r2}")

    return {
        "name": case["name"],
        "uplifts": case["uplifts"],
        "costs": case["costs"],
        "budget": budget,
        "expected": {
            "total_uplift": float(val_r1),
            "total_cost": cost_r1,
            "remaining_budget": budget - cost_r1,
            "selected_indices": [i for i in range(n) if sel[i]],
        },
    }


def solve_fractional_case(case: dict[str, Any]) -> dict[str, Any]:
    uplifts = [Fraction(str(u)) for u in case["uplifts"]]
    costs = [Fraction(str(c)) for c in case["costs"]]
    budget = Fraction(str(case["budget"]))
    n = len(uplifts)

    probs = [Fraction(0)] * n
    rem = budget
    pos_cost_items = []
    for i in range(n):
        if uplifts[i] <= 0:
            continue
        if costs[i] == 0:
            probs[i] = Fraction(1)
        else:
            pos_cost_items.append((uplifts[i] / costs[i], i))

    # Group by exact uplift/cost ratio descending for tie-symmetric allocation
    ratios = sorted({r for r, _ in pos_cost_items}, reverse=True)
    marginal_ratio = Fraction(0)
    split_boundary = False
    idx_r = 0
    while idx_r < len(ratios) and rem > 0:
        r = ratios[idx_r]
        group = [i for rt, i in pos_cost_items if rt == r]
        group_cost = sum((costs[i] for i in group), Fraction(0))
        if group_cost <= rem:
            for i in group:
                probs[i] = Fraction(1)
            rem -= group_cost
        else:
            frac = rem / group_cost
            for i in group:
                probs[i] = frac
            marginal_ratio = r
            split_boundary = True
            rem = Fraction(0)
        idx_r += 1
    if not split_boundary and rem == 0 and idx_r < len(ratios):
        marginal_ratio = ratios[idx_r]

    exp_uplift = sum((probs[i] * uplifts[i] for i in range(n)), Fraction(0))
    exp_cost = sum((probs[i] * costs[i] for i in range(n)), Fraction(0))

    # Check of the result: LP dual objective at tau = marginal_ratio >= 0
    dual_val = marginal_ratio * budget + sum(
        (max(Fraction(0), uplifts[i] - marginal_ratio * costs[i]) for i in range(n)),
        Fraction(0),
    )
    if exp_uplift != dual_val:
        fail(f"{case['name']}: primal {exp_uplift} != LP dual {dual_val}")

    return {
        "name": case["name"],
        "uplifts": case["uplifts"],
        "costs": case["costs"],
        "budget": case["budget"],
        "expected": {
            "probabilities": [float(p) for p in probs],
            "expected_uplift": float(exp_uplift),
            "expected_cost": float(exp_cost),
            "marginal_ratio": float(marginal_ratio),
        },
    }


def solve_ope_case(case: dict[str, Any]) -> dict[str, Any]:
    """Values are null when no record follows the policy, and errors are null for terms without spread."""
    obs = case["observations"]
    n = len(obs)
    has_dr = all(o["predicted_logged_outcome"] is not None for o in obs)

    ips_terms_f: list[Fraction] = []
    weights_f: list[Fraction] = []
    dm_terms_f: list[Fraction] = []
    dr_terms_f: list[Fraction] = []
    matched = 0

    for o in obs:
        p = Fraction(str(o["propensity"]))
        y = Fraction(str(o["outcome"]))
        m = 1 if o["logged_action"] == o["policy_action"] else 0
        matched += m
        w = Fraction(m) / p
        weights_f.append(w)
        ips_terms_f.append(w * y)
        if has_dr:
            mu_a = Fraction(str(o["predicted_logged_outcome"]))
            mu_pi = Fraction(str(o["predicted_policy_outcome"]))
            dm_terms_f.append(mu_pi)
            dr_terms_f.append(mu_pi + w * (y - mu_a))

    ips_mean = sum(ips_terms_f, Fraction(0)) / n
    sum_w = sum(weights_f, Fraction(0))
    sum_w2 = sum((w * w for w in weights_f), Fraction(0))
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0 else Fraction(0)

    with localcontext() as ctx:
        ctx.prec = 70
        ips_se = None
        if n >= 2 and matched > 0:
            ips_var = sum(((t - ips_mean) ** 2 for t in ips_terms_f), Fraction(0)) / (n - 1)
            ips_se = (frac_to_dec(ips_var) / Decimal(n)).sqrt() if ips_var else None

        dm_val = None
        dr_val = None
        dr_se = None
        if has_dr:
            dm_mean = sum(dm_terms_f, Fraction(0)) / n
            dr_mean = sum(dr_terms_f, Fraction(0)) / n
            dm_val = float(dm_mean)
            dr_val = float(dr_mean) if matched else None
            if n >= 2 and matched > 0:
                dr_var = sum(((t - dr_mean) ** 2 for t in dr_terms_f), Fraction(0)) / (n - 1)
                dr_se = (frac_to_dec(dr_var) / Decimal(n)).sqrt() if dr_var else None

        return {
            "name": case["name"],
            "observations": obs,
            "expected": {
                "n_observations": n,
                "matched_count": matched,
                "effective_sample_size": float(ess),
                "ips_value": float(ips_mean) if matched else None,
                "ips_std_error": None if ips_se is None else float(ips_se),
                "dm_value": dm_val,
                "dr_value": dr_val,
                "dr_std_error": None if dr_se is None else float(dr_se),
            },
        }


def main() -> int:
    knapsack_cases = [
        {
            "name": "best_ratio_blocks_a_better_pair",
            # Item 1 has the best ratio but leaves only 12 for other items.
            # Items 0 and 2 cost 42 together and yield 48.18 instead of 37.91.
            "uplifts": [26.47, 37.91, 21.71, -1.63],
            "costs": [23, 31, 19, 7],
            "budget": 43,
        },
        {
            "name": "zero_budget_takes_only_zero_cost_positive_uplift",
            "uplifts": [5.0, -1.0, 2.5, -0.5],
            "costs": [1, 1, 0, 0],
            "budget": 0,
        },
        {
            "name": "six_candidates_mixed_costs",
            "uplifts": [12.0, 10.0, 20.0, 15.0, 4.0, -3.0],
            "costs": [3, 2, 5, 4, 1, 1],
            "budget": 9,
        },
    ]

    fractional_cases = [
        {
            "name": "fractional_splits_marginal_unit",
            "uplifts": [10.0, 9.0, 4.0, -3.0],
            "costs": [2.0, 3.0, 2.0, 1.0],
            "budget": 4.0,
        },
        {
            "name": "fractional_tie_symmetric_split",
            "uplifts": [6.0, 9.0, 2.0],
            "costs": [2.0, 3.0, 1.0],
            "budget": 3.0,
        },
        {
            "name": "fractional_exact_group_boundary_with_unfunded_tail",
            "uplifts": [10.0, 9.0, 4.0],
            "costs": [2.0, 3.0, 2.0],
            "budget": 2.0,
        },
        {
            "name": "fractional_zero_budget_with_unfunded_positive_items",
            "uplifts": [10.0, 9.0, 2.5],
            "costs": [2.0, 3.0, 0.0],
            "budget": 0.0,
        },
    ]

    ope_cases = [
        {
            "name": "holdout_ips_high_only_policy",
            "observations": [
                {"logged_action": 1, "policy_action": 1, "propensity": 0.5, "outcome": 8.0, "predicted_logged_outcome": None, "predicted_policy_outcome": None},
                {"logged_action": 0, "policy_action": 1, "propensity": 0.5, "outcome": 3.0, "predicted_logged_outcome": None, "predicted_policy_outcome": None},
                {"logged_action": 1, "policy_action": 0, "propensity": 0.5, "outcome": 3.0, "predicted_logged_outcome": None, "predicted_policy_outcome": None},
                {"logged_action": 0, "policy_action": 0, "propensity": 0.5, "outcome": 4.0, "predicted_logged_outcome": None, "predicted_policy_outcome": None},
            ],
        },
        {
            "name": "holdout_doubly_robust_with_outcome_model",
            "observations": [
                {"logged_action": 1, "policy_action": 1, "propensity": 0.4, "outcome": 10.0, "predicted_logged_outcome": 8.5, "predicted_policy_outcome": 8.5},
                {"logged_action": 0, "policy_action": 1, "propensity": 0.6, "outcome": 3.0, "predicted_logged_outcome": 3.5, "predicted_policy_outcome": 8.0},
                {"logged_action": 1, "policy_action": 0, "propensity": 0.25, "outcome": 4.0, "predicted_logged_outcome": 4.5, "predicted_policy_outcome": 5.0},
                {"logged_action": 0, "policy_action": 0, "propensity": 0.75, "outcome": 6.0, "predicted_logged_outcome": 5.2, "predicted_policy_outcome": 5.2},
                {"logged_action": 1, "policy_action": 1, "propensity": 0.5, "outcome": 9.0, "predicted_logged_outcome": 9.0, "predicted_policy_outcome": 9.0},
            ],
        },
        {
            "name": "holdout_zero_matched_actions_omits_se",
            "observations": [
                {"logged_action": 0, "policy_action": 1, "propensity": 0.5, "outcome": 12.0, "predicted_logged_outcome": 4.0, "predicted_policy_outcome": 8.0},
                {"logged_action": 1, "policy_action": 0, "propensity": 0.5, "outcome": 7.0, "predicted_logged_outcome": 5.0, "predicted_policy_outcome": 6.0},
            ],
        },
    ]

    payload = {
        "schema_version": 1,
        "method": "targeting::budgeted_uplift_and_ope",
        "source": "Luedtke and van der Laan (2016), Int. J. Biostat. 12(1), 283-303 (eqs. 1-4, Thms. 1-2); Dudik, Langford, and Li (2011), ICML, pp. 1097-1104 (Sec. 2.1, eq. 1)",
        "knapsack_cases": [solve_knapsack_case(c) for c in knapsack_cases],
        "fractional_cases": [solve_fractional_case(c) for c in fractional_cases],
        "ope_cases": [solve_ope_case(c) for c in ope_cases],
    }

    out_dir = Path("tests/fixtures/uplift_ope")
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
    print(f"Wrote uplift_ope fixture: raw={seal['raw_sha256']} payload={seal['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
