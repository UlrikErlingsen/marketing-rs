#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for pricing::fit_bid_response and pricing::optimal_bid_price, in 70-digit decimals.
The coefficients and the optimal price are computed in two ways.

Coefficients of P(win | p, x) = 1 / (1 + exp(-(a + b_p * p + b_x' x))):
  - Route 1: joint Newton-Raphson with step halving, until the score is below 1e-50.
  - Route 2: Newton steps on one coefficient at a time, on standardized columns, from its own zero
    start. The two must agree to 1e-12 * max(1, |value|).
  - The standard errors and the log-likelihood come from route 1 only.

Optimal price, with the route 1 coefficients in both routes:
  - Route 1: solves u + ln(u) = (a + b_x' x) - k * c - 1 by Newton's method, then
    p* = c + (1 + u) / k where k = -b_p > 0.
  - Route 2: golden-section maximization of (p - c) * Q * rho(p). The two must agree to
    1e-11 * max(1, p*). The upper end of the search bracket is set from the route 1 price.
  - The Agrawal & Ferguson (2007, p. 15) inverse-contribution elasticity identity
    eps(p*) = k * p* * (1 - rho(p*)) == p* / (p* - c) is a check of the route 1 result to
    1e-40 * max(1, p* / (p* - c)).
  - The win probability, expected contribution and elasticity at p* come from route 1 only.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def sigmoid(z: Decimal) -> Decimal:
    if z >= 0:
        return Decimal(1) / (Decimal(1) + (-z).exp())
    ez = z.exp()
    return ez / (Decimal(1) + ez)


def log_lik(x_rows: list[list[Decimal]], y: list[int], beta: list[Decimal]) -> Decimal:
    ll = Decimal(0)
    for row, yi in zip(x_rows, y):
        eta = sum((a * b for a, b in zip(row, beta)), Decimal(0))
        if eta >= 0:
            ll += Decimal(yi) * eta - (eta + (Decimal(1) + (-eta).exp()).ln())
        else:
            ll += Decimal(yi) * eta - (Decimal(1) + eta.exp()).ln()
    return ll


def mat_solve(a: list[list[Decimal]], b: list[Decimal]) -> list[Decimal]:
    n = len(a)
    aug = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < Decimal("1e-55"):
            fail("Singular Hessian in bid_response generator")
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


def fit_newton(x_rows: list[list[Decimal]], y: list[int]) -> tuple[list[Decimal], list[Decimal], Decimal]:
    k = len(x_rows[0])
    beta = [Decimal(0)] * k
    for _ in range(120):
        grad = [Decimal(0)] * k
        hess = [[Decimal(0)] * k for _ in range(k)]
        for row, yi in zip(x_rows, y):
            eta = sum((a * b for a, b in zip(row, beta)), Decimal(0))
            p = sigmoid(eta)
            w = p * (Decimal(1) - p)
            diff = Decimal(yi) - p
            for j in range(k):
                grad[j] += diff * row[j]
                for l in range(k):
                    hess[j][l] += w * row[j] * row[l]
        if max(abs(g) for g in grad) < Decimal("1e-50"):
            cov = mat_inv(hess)
            ses = [cov[j][j].sqrt() for j in range(k)]
            return beta, ses, log_lik(x_rows, y, beta)
        step = mat_solve(hess, grad)
        cur_ll = log_lik(x_rows, y, beta)
        alpha = Decimal(1)
        while alpha > Decimal("1e-30"):
            cand = [b + alpha * s for b, s in zip(beta, step)]
            if log_lik(x_rows, y, cand) >= cur_ll - Decimal("1e-55"):
                beta = cand
                break
            alpha /= Decimal(2)
    fail("Newton did not converge in bid_response generator")


def fit_coord_newton(x_rows: list[list[Decimal]], y: list[int]) -> list[Decimal]:
    n = len(x_rows)
    k = len(x_rows[0])
    means = [Decimal(0)] + [sum((r[j] for r in x_rows), Decimal(0)) / Decimal(n) for j in range(1, k)]
    sds = [Decimal(1)] + [
        (sum(((r[j] - means[j]) ** 2 for r in x_rows), Decimal(0)) / Decimal(n)).sqrt()
        for j in range(1, k)
    ]
    z_rows = [[Decimal(1)] + [(r[j] - means[j]) / sds[j] for j in range(1, k)] for r in x_rows]
    gamma = [Decimal(0)] * k
    for _ in range(1200):
        max_step = Decimal(0)
        for j in range(k):
            g = Decimal(0)
            h = Decimal(0)
            for row, yi in zip(z_rows, y):
                eta = sum((a * b for a, b in zip(row, gamma)), Decimal(0))
                p = sigmoid(eta)
                g += (Decimal(yi) - p) * row[j]
                h += p * (Decimal(1) - p) * row[j] * row[j]
            step = g / h
            gamma[j] += step
            max_step = max(max_step, abs(step))
        if max_step < Decimal("1e-40"):
            slopes = [gamma[j] / sds[j] for j in range(1, k)]
            intercept = gamma[0] - sum((means[j] * slopes[j - 1] for j in range(1, k)), Decimal(0))
            return [intercept] + slopes
    fail("Coordinate Newton did not converge")


def solve_optimal_bid_dec(eta0: Decimal, k_sens: Decimal, cost: Decimal, qty: Decimal) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    # Solve u + ln(u) = z where z = eta0 - k * cost - 1
    z = eta0 - k_sens * cost - Decimal(1)
    if z < Decimal(-40):
        ez = z.exp()
        u = ez * (Decimal(1) - ez)
    elif z > Decimal(3):
        lz = z.ln()
        u = z - lz + lz / z
    else:
        u = Decimal(1)
    for _ in range(80):
        f = u + u.ln() - z
        fp = Decimal(1) + Decimal(1) / u
        step = f / fp
        u -= step
        if abs(step) < Decimal("1e-55") * max(Decimal(1), u):
            break
    p_star = cost + (Decimal(1) + u) / k_sens
    rho_star = sigmoid(eta0 - k_sens * p_star)
    contrib = qty * (p_star - cost) * rho_star
    elast = k_sens * p_star * (Decimal(1) - rho_star)

    # Check of the route 1 price: the elasticity identity that holds at the optimum
    inv_margin = p_star / (p_star - cost)
    if abs(elast - inv_margin) > Decimal("1e-40") * max(Decimal(1), inv_margin):
        fail(f"Elasticity FOC mismatch: {elast} vs {inv_margin}")

    # Route 2: golden-section search. Its upper end uses p_star from route 1.
    lo = cost
    hi = max(p_star * Decimal(2), cost + Decimal(10) / k_sens)
    phi = (Decimal(5).sqrt() - Decimal(1)) / Decimal(2)
    a, b = lo, hi
    x1 = b - phi * (b - a)
    x2 = a + phi * (b - a)
    f1 = qty * (x1 - cost) * sigmoid(eta0 - k_sens * x1)
    f2 = qty * (x2 - cost) * sigmoid(eta0 - k_sens * x2)
    for _ in range(200):
        if f1 < f2:
            a = x1
            x1, f1 = x2, f2
            x2 = a + phi * (b - a)
            f2 = qty * (x2 - cost) * sigmoid(eta0 - k_sens * x2)
        else:
            b = x2
            x2, f2 = x1, f1
            x1 = b - phi * (b - a)
            f1 = qty * (x1 - cost) * sigmoid(eta0 - k_sens * x1)
    p_gs = (a + b) / Decimal(2)
    if abs(float(p_star) - float(p_gs)) > 1e-11 * max(1.0, abs(float(p_star))):
        fail(f"Golden section vs Lambert-W mismatch: {float(p_star)} vs {float(p_gs)}")

    return p_star, rho_star, contrib, elast


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 70
        prices = [Decimal(str(v)) for v in case["prices"]]
        covs = [[Decimal(str(v)) for v in col] for col in case["covariates"]]
        won = [1 if w else 0 for w in case["won"]]
        n = len(prices)
        x_rows = [[Decimal(1), prices[i]] + [col[i] for col in covs] for i in range(n)]

        beta_r1, ses_r1, ll_r1 = fit_newton(x_rows, won)
        beta_r2 = fit_coord_newton(x_rows, won)
        for j in range(len(beta_r1)):
            if abs(float(beta_r1[j]) - float(beta_r2[j])) > 1e-12 * max(1.0, abs(float(beta_r1[j]))):
                fail(f"{case['name']} beta[{j}] route mismatch")

        eval_cov = [Decimal(str(v)) for v in case["eval_covariates"]]
        eta0 = beta_r1[0] + sum((b * x for b, x in zip(beta_r1[2:], eval_cov)), Decimal(0))
        k_sens = -beta_r1[1]
        cost = Decimal(str(case["unit_cost"]))
        qty = Decimal(str(case["quantity"]))
        p_star, rho_star, contrib, elast = solve_optimal_bid_dec(eta0, k_sens, cost, qty)

        return {
            "name": case["name"],
            "prices": case["prices"],
            "covariates": case["covariates"],
            "won": case["won"],
            "eval_covariates": case["eval_covariates"],
            "unit_cost": case["unit_cost"],
            "quantity": case["quantity"],
            "expected": {
                "intercept": float(beta_r1[0]),
                "price_slope": float(beta_r1[1]),
                "price_sensitivity": float(k_sens),
                "covariate_slopes": [float(v) for v in beta_r1[2:]],
                "std_errors": [float(v) for v in ses_r1],
                "log_likelihood": float(ll_r1),
                "optimal_price": float(p_star),
                "optimal_win_probability": float(rho_star),
                "optimal_expected_contribution": float(contrib),
                "optimal_price_elasticity": float(elast),
            },
        }


def main() -> int:
    cases = [
        {
            "name": "two_price_levels_exact_ln2",
            # 2/3 win at p=1, 1/3 win at p=2 -> closed form intercept=3*ln(2), price_slope=-2*ln(2)
            "prices": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            "covariates": [],
            "won": [True, True, False, True, False, False],
            "eval_covariates": [],
            "unit_cost": 0.5,
            "quantity": 1.0,
        },
        {
            "name": "b2b_quotes_with_segment_and_competitor_price",
            "prices": [10.0, 11.0, 12.0, 13.0, 14.0, 10.0, 11.0, 12.0, 13.0, 14.0, 11.5, 12.5, 10.5, 13.5, 11.0, 12.0],
            "covariates": [
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                [12.0, 11.5, 12.0, 12.5, 12.0, 13.0, 12.5, 13.0, 12.0, 13.0, 12.0, 12.5, 11.5, 13.0, 12.5, 12.0],
            ],
            "won": [True, False, True, False, False, True, True, True, False, True, True, False, False, True, True, False],
            "eval_covariates": [1.0, 12.5],
            "unit_cost": 7.0,
            "quantity": 100.0,
        },
    ]

    results = [solve_case(c) for c in cases]
    payload = {
        "schema_version": 1,
        "method": "pricing::bid_response",
        "source": "Agrawal and Ferguson (2007), J. Revenue Pricing Manag. 6, 212-228 (GaTech manuscript pp. 9-10, 12, 14-15)",
        "cases": results,
    }

    out_dir = Path("tests/fixtures/bid_response")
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
    print(f"Wrote {len(results)} bid_response cases: raw={seal['raw_sha256']} payload={seal['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
