#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for discrete_choice (conditional logit MLE, marginal WTP, Good/Better/Best price tier
evaluation, and aggregate CBC MNL). Only the fitted coefficients are computed in two ways.

Fits, on McFadden 1974 eqs. 16-20 in 70-digit decimals:
  - Route 1: joint Newton-Raphson. Maximizes sum_n sum_j S_{jn} ln P_{jn}(theta) with Fisher
    information I(theta) = -H(theta), until every gradient entry is below 1e-50.
  - Route 2: Newton steps on one coefficient at a time from its own zero start. The coefficients
    must agree to 1e-12 * max(1, |value|). Both routes use the same function for the gradient and
    the information.
  - The covariance I(theta)^{-1}, standard errors, z statistics, p-values, log-likelihoods,
    McFadden R^2 and the marginal WTP = -beta_k / beta_p with its Delta-method SE come from route 1
    only. The p-values use math.erfc in binary64, so their last digits can differ between platforms.

Price tiers, in 70-digit decimals: the shares and contributions are computed once. The first tier
case has attractions 1, 2 and 4 and an outside attraction of 1, so its expected contribution is
also computed from those whole numbers in fractions and must agree to 1e-13 * max(1, |value|). The
other tier values and the second tier case have no such check.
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


def mat_solve(a: list[list[Decimal]], b: list[Decimal]) -> list[Decimal]:
    n = len(a)
    aug = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < Decimal("1e-55"):
            fail("Singular information matrix in discrete_choice generator")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col:
                f = aug[r][col]
                if f != 0:
                    aug[r] = [aug[r][j] - f * aug[col][j] for j in range(n + 1)]
    return [aug[i][n] for i in range(n)]


def mat_inv(a: list[list[Decimal]]) -> list[list[Decimal]]:
    n = len(a)
    cols = [mat_solve(a, [Decimal(1 if i == j else 0) for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def eval_ll_grad_info(
    tasks: list[list[tuple[list[Decimal], Decimal]]], theta: list[Decimal]
) -> tuple[Decimal, list[Decimal], list[list[Decimal]]]:
    k = len(theta)
    ll = Decimal(0)
    grad = [Decimal(0)] * k
    info = [[Decimal(0)] * k for _ in range(k)]
    for alts in tasks:
        utils = [sum((z * t for z, t in zip(feats, theta)), Decimal(0)) for feats, _ in alts]
        m_u = max(utils)
        exps = [(u - m_u).exp() for u in utils]
        sum_e = sum(exps, Decimal(0))
        lse = m_u + sum_e.ln()
        probs = [e / sum_e for e in exps]
        r_n = sum((cnt for _, cnt in alts), Decimal(0))
        for (feats, cnt), u, p in zip(alts, utils, probs):
            if cnt > 0:
                ll += cnt * (u - lse)
            diff = cnt - r_n * p
            for a in range(k):
                grad[a] += diff * feats[a]
        z_bar = [
            sum((probs[j] * alts[j][0][a] for j in range(len(alts))), Decimal(0))
            for a in range(k)
        ]
        for j, (feats, _) in enumerate(alts):
            w = r_n * probs[j]
            for a in range(k):
                da = feats[a] - z_bar[a]
                for b in range(k):
                    info[a][b] += w * da * (feats[b] - z_bar[b])
    return ll, grad, info


def fit_joint_newton(
    tasks: list[list[tuple[list[Decimal], Decimal]]], k: int
) -> tuple[list[Decimal], list[list[Decimal]], Decimal]:
    theta = [Decimal(0)] * k
    for _ in range(120):
        ll, grad, info = eval_ll_grad_info(tasks, theta)
        if max(abs(g) for g in grad) < Decimal("1e-50"):
            cov = mat_inv(info)
            return theta, cov, ll
        step = mat_solve(info, grad)
        alpha = Decimal(1)
        while alpha > Decimal("1e-30"):
            cand = [t + alpha * s for t, s in zip(theta, step)]
            ll_c, _, _ = eval_ll_grad_info(tasks, cand)
            if ll_c >= ll - Decimal("1e-55"):
                theta = cand
                break
            alpha /= Decimal(2)
    fail("Conditional logit Newton did not converge")


def fit_coord_newton(tasks: list[list[tuple[list[Decimal], Decimal]]], k: int) -> list[Decimal]:
    theta = [Decimal(0)] * k
    for _ in range(2500):
        max_step = Decimal(0)
        for a in range(k):
            _, grad, info = eval_ll_grad_info(tasks, theta)
            step = grad[a] / info[a][a]
            theta[a] += step
            max_step = max(max_step, abs(step))
        if max_step < Decimal("1e-35"):
            return theta
    fail("Coordinate Newton did not converge")


def solve_fit_case(case: dict[str, Any]) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 70
        tasks_d = [
            [([Decimal(str(v)) for v in alt["features"]], Decimal(str(alt["chosen_count"]))) for alt in t]
            for t in case["tasks"]
        ]
        k = len(tasks_d[0][0][0])
        theta_r1, cov_r1, ll_r1 = fit_joint_newton(tasks_d, k)
        theta_r2 = fit_coord_newton(tasks_d, k)
        for a in range(k):
            if abs(float(theta_r1[a]) - float(theta_r2[a])) > 1e-12 * max(1.0, abs(float(theta_r1[a]))):
                fail(f"{case['name']} theta[{a}] route mismatch")

        null_ll = sum(
            (-sum((cnt for _, cnt in alts), Decimal(0)) * Decimal(len(alts)).ln() for alts in tasks_d),
            Decimal(0),
        )
        r2_mf = Decimal(1) - ll_r1 / null_ll
        ses = [cov_r1[a][a].sqrt() for a in range(k)]
        z_stats = [theta_r1[a] / ses[a] for a in range(k)]
        p_vals = [math.erfc(abs(float(z)) / math.sqrt(2.0)) for z in z_stats]

        wtp_info = None
        if case["wtp_pair"] is not None:
            fi, pi = case["wtp_pair"]
            bk, bp = theta_r1[fi], theta_r1[pi]
            wtp = -bk / bp
            # Delta method: grad = (-1/bp, bk/bp^2)
            g1 = -Decimal(1) / bp
            g2 = bk / (bp * bp)
            var_wtp = g1 * g1 * cov_r1[fi][fi] + Decimal(2) * g1 * g2 * cov_r1[fi][pi] + g2 * g2 * cov_r1[pi][pi]
            wtp_info = {"wtp": float(wtp), "std_error": float(var_wtp.sqrt())}

        return {
            "name": case["name"],
            "tasks": case["tasks"],
            "wtp_pair": case["wtp_pair"],
            "expected": {
                "coefficients": [float(v) for v in theta_r1],
                "std_errors": [float(v) for v in ses],
                "z_statistics": [float(v) for v in z_stats],
                "p_values": p_vals,
                "covariance": [float(cov_r1[i][j]) for i in range(k) for j in range(k)],
                "log_likelihood": float(ll_r1),
                "null_log_likelihood": float(null_ll),
                "mcfadden_r_squared": float(r2_mf),
                "wtp": wtp_info,
            },
        }


def solve_tier_case(case: dict[str, Any]) -> dict[str, Any]:
    # Shares from the supplied utilities, with a fraction check where whole-number attractions are given
    with localcontext() as ctx:
        ctx.prec = 70
        tiers = case["tiers"]
        out_u = case["outside_utility"]
        utils = [Decimal(str(t["utility"])) for t in tiers]
        all_u = utils + ([] if out_u is None else [Decimal(str(out_u))])
        m_u = max(all_u)
        exps = [(u - m_u).exp() for u in utils]
        out_exp = Decimal(0) if out_u is None else (Decimal(str(out_u)) - m_u).exp()
        denom = sum(exps, out_exp)
        shares = [e / denom for e in exps]
        out_share = out_exp / denom
        margins = [Decimal(str(t["price"])) - Decimal(str(t["unit_cost"])) for t in tiers]
        contribs = [m * s for m, s in zip(margins, shares)]
        tot = sum(contribs, Decimal(0))

        # Check the total only, where the utilities are logs of whole-number attractions (binary64 logs)
        if case.get("exact_attractions") is not None:
            attrs = [Fraction(a) for a in case["exact_attractions"]]
            out_a = Fraction(case["exact_outside_attraction"])
            den_f = sum(attrs, out_a)
            tot_f = sum(
                ((Fraction(str(t["price"])) - Fraction(str(t["unit_cost"]))) * a / den_f for t, a in zip(tiers, attrs)),
                Fraction(0),
            )
            if abs(float(tot) - float(tot_f)) > 1e-13 * max(1.0, abs(float(tot_f))):
                fail(f"{case['name']} tier Fraction mismatch")

        return {
            "name": case["name"],
            "tiers": tiers,
            "outside_utility": out_u,
            "expected": {
                "tier_shares": [float(v) for v in shares],
                "outside_share": float(out_share),
                "tier_contributions": [float(v) for v in contribs],
                "expected_contribution": float(tot),
            },
        }


def main() -> int:
    # Case 1: Individual choice tasks with outside option (0, 0) and 3 tiers
    # Two task designs, each alternative given as (feature, price):
    # Design A: (0,0), (1,1), (2,3), (3,4); Design B: (0,0), (1,3), (2,1), (3,2)
    indiv_tasks = []
    # 12 individual choices, 6 for each design
    design_a = [[0.0, 0.0], [1.0, 1.0], [2.0, 3.0], [3.0, 4.0]]
    design_b = [[0.0, 0.0], [1.0, 3.0], [2.0, 1.0], [3.0, 2.0]]
    for chosen_idx in [0, 1, 1, 2, 2, 3]:
        indiv_tasks.append([
            {"features": f, "chosen_count": 1.0 if i == chosen_idx else 0.0}
            for i, f in enumerate(design_a)
        ])
    for chosen_idx in [0, 2, 2, 3, 3, 3]:
        indiv_tasks.append([
            {"features": f, "chosen_count": 1.0 if i == chosen_idx else 0.0}
            for i, f in enumerate(design_b)
        ])

    # Case 2: Aggregate CBC MNL with repeated counts (R_n > 1) and 3 attributes + variable choice set sizes
    cbc_tasks = [
        [
            {"features": [0.0, 0.0, 0.0], "chosen_count": 12.0},
            {"features": [1.0, 0.0, 2.0], "chosen_count": 28.0},
            {"features": [0.0, 1.0, 3.0], "chosen_count": 20.0},
        ],
        [
            {"features": [0.0, 0.0, 0.0], "chosen_count": 15.0},
            {"features": [1.0, 1.0, 4.0], "chosen_count": 32.0},
            {"features": [1.0, 0.0, 3.5], "chosen_count": 13.0},
            {"features": [0.0, 1.0, 1.5], "chosen_count": 40.0},
        ],
        [
            {"features": [0.0, 0.0, 0.0], "chosen_count": 18.0},
            {"features": [1.0, 1.0, 5.0], "chosen_count": 14.0},
            {"features": [0.0, 1.0, 2.0], "chosen_count": 28.0},
        ],
    ]

    tier_cases = [
        {
            "name": "good_better_best_exact_attractions_1_2_4_outside_1",
            "tiers": [
                {"utility": 0.0, "price": 5.0, "unit_cost": 3.0},
                {"utility": math.log(2.0), "price": 8.0, "unit_cost": 5.0},
                {"utility": math.log(4.0), "price": 11.0, "unit_cost": 7.0},
            ],
            "outside_utility": 0.0,
            "exact_attractions": [1, 2, 4],
            "exact_outside_attraction": 1,
        },
        {
            "name": "two_tiers_no_outside_option",
            "tiers": [
                {"utility": 1.0, "price": 20.0, "unit_cost": 8.0},
                {"utility": 2.0, "price": 35.0, "unit_cost": 15.0},
            ],
            "outside_utility": None,
        },
    ]

    payload = {
        "schema_version": 1,
        "method": "discrete_choice",
        "source": "McFadden (1974), Frontiers in Econometrics, Academic Press, pp. 105-142 (eqs. 12, 16, 17-20)",
        "fit_cases": [
            solve_fit_case({"name": "individual_tier_choice_tasks", "tasks": indiv_tasks, "wtp_pair": [0, 1]}),
            solve_fit_case({"name": "aggregate_cbc_variable_choice_sets", "tasks": cbc_tasks, "wtp_pair": [1, 2]}),
        ],
        "tier_cases": [solve_tier_case(c) for c in tier_cases],
    }

    out_dir = Path("tests/fixtures/discrete_choice")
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
    print(f"Wrote discrete_choice fixture: raw={seal['raw_sha256']} payload={seal['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
