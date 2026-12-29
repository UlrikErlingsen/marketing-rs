#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for pricing::linear_cross_demand_fit, pricing::bertrand_linear_equilibrium, and
pricing::bertrand_implied_marginal_costs. Only the OLS coefficients are computed in two ways.

OLS, all in 70-digit decimals:
  - Route 1: centered Gram solve for Q_i = a_i + sum_j B_{ij} P_j.
  - Route 2: uncentered normal equations X^T X b = X^T q with X = [1, P].
  - Intercepts and slopes must agree to 1e-12 * max(1, |value|). Both routes use the same
    elimination routine.
  - Standard errors, t statistics, p-values, R^2 and residual standard deviations come from route 1
    only. The two-sided Student-t p-values use the finite sums for whole degrees of freedom.

Bertrand equilibrium, all in 70-digit decimals:
  - One linear solve of (Delta - B) p* = a + Delta c where Delta = -(H o B^T)
    (Conlon & Gortmaker 2020, eqs. 5-6, p. 7) gives the prices. Quantities, markups and profits
    follow from them. None of these has a second route.
  - Checks of that result: each first-order condition
    q_j(p*) + sum_k H_{jk} B_{kj} (p*_k - c_k) = 0 holds to 1e-50, and raising any one price by 1e-6
    lowers its owner's profit.
  - Implied marginal costs c = p - Delta^{-1} q (eq. 5) must return the input costs to 1e-45.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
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


def dec_atan(x: Decimal) -> Decimal:
    if x < 0:
        return -dec_atan(-x)
    if x > Decimal(1):
        return dec_pi() / Decimal(2) - dec_atan(Decimal(1) / x)
    scale = 1
    y = x
    while y > Decimal("0.1"):
        y = y / (Decimal(1) + (Decimal(1) + y * y).sqrt())
        scale *= 2
    y2 = y * y
    term = y
    total = term
    k = 1
    while True:
        term = -term * y2
        add = term / Decimal(2 * k + 1)
        if abs(add) < Decimal("1e-65"):
            break
        total += add
        k += 1
    return Decimal(scale) * total


def student_t_two_sided_p(t: Decimal, df: int) -> Decimal:
    at = abs(t)
    if at == 0:
        return Decimal(1)
    nu = Decimal(df)
    denom = (nu + at * at).sqrt()
    s = at / denom
    c = nu.sqrt() / denom
    c2 = c * c
    if df % 2 == 1:
        k = (df - 1) // 2
        theta = dec_atan(at / nu.sqrt())
        acc = Decimal(0)
        coeff = Decimal(1)
        pow_c2 = Decimal(1)
        for j in range(k):
            if j > 0:
                coeff = coeff * Decimal(2 * j) / Decimal(2 * j + 1)
                pow_c2 *= c2
            acc += coeff * pow_c2
        cdf_two = (Decimal(2) / dec_pi()) * (theta + s * c * acc)
    else:
        k = df // 2
        acc = Decimal(0)
        coeff = Decimal(1)
        pow_c2 = Decimal(1)
        for j in range(k):
            if j > 0:
                coeff = coeff * Decimal(2 * j - 1) / Decimal(2 * j)
                pow_c2 *= c2
            acc += coeff * pow_c2
        cdf_two = s * acc
    return max(Decimal(0), Decimal(1) - cdf_two)


def mat_solve(a: list[list[Decimal]], b: list[Decimal]) -> list[Decimal]:
    n = len(a)
    aug = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < Decimal("1e-55"):
            fail("Singular matrix in bertrand_pricing generator")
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


def solve_ols_case(case: dict[str, Any]) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 70
        p_cols = [[Decimal(str(v)) for v in col] for col in case["prices"]]
        q_cols = [[Decimal(str(v)) for v in col] for col in case["quantities"]]
        m = len(p_cols)
        n = len(p_cols[0])
        df = n - m - 1

        # Route 1: centered OLS
        p_means = [sum(col, Decimal(0)) / Decimal(n) for col in p_cols]
        pc = [[col[t] - p_means[j] for t in range(n)] for j, col in enumerate(p_cols)]
        gram = [
            [sum((pc[i][t] * pc[j][t] for t in range(n)), Decimal(0)) for j in range(m)]
            for i in range(m)
        ]
        gram_inv = mat_inv(gram)

        # Route 2: uncentered [1, P] normal equations
        x_mat = [[Decimal(1)] + [p_cols[j][t] for j in range(m)] for t in range(n)]
        xtx = [
            [sum((x_mat[t][i] * x_mat[t][j] for t in range(n)), Decimal(0)) for j in range(m + 1)]
            for i in range(m + 1)
        ]

        intercepts: list[float] = []
        slopes: list[float] = []
        slope_ses: list[float] = []
        t_stats: list[float] = []
        p_vals: list[float] = []
        r2s: list[float] = []
        res_stds: list[float] = []

        for prod in range(m):
            q = q_cols[prod]
            q_mean = sum(q, Decimal(0)) / Decimal(n)
            rhs = [sum((pc[j][t] * (q[t] - q_mean) for t in range(n)), Decimal(0)) for j in range(m)]
            b_r1 = mat_solve(gram, rhs)
            a_r1 = q_mean - sum((b_r1[j] * p_means[j] for j in range(m)), Decimal(0))

            # Route 2: solve the uncentered equations and compare the coefficients
            xty = [sum((x_mat[t][i] * q[t] for t in range(n)), Decimal(0)) for i in range(m + 1)]
            full_r2 = mat_solve(xtx, xty)
            if abs(float(a_r1) - float(full_r2[0])) > 1e-12 * max(1.0, abs(float(a_r1))):
                fail(f"{case['name']} intercept mismatch prod {prod}")
            for j in range(m):
                if abs(float(b_r1[j]) - float(full_r2[j + 1])) > 1e-12 * max(1.0, abs(float(b_r1[j]))):
                    fail(f"{case['name']} slope mismatch prod {prod},{j}")

            rss = sum(
                ((q[t] - (a_r1 + sum((b_r1[j] * p_cols[j][t] for j in range(m)), Decimal(0)))) ** 2 for t in range(n)),
                Decimal(0),
            )
            tss = sum(((q[t] - q_mean) ** 2 for t in range(n)), Decimal(0))
            s2 = rss / Decimal(df)
            s_res = s2.sqrt()
            r2 = Decimal(1) - rss / tss if tss > 0 else (Decimal(1) if rss == 0 else Decimal(0))

            intercepts.append(float(a_r1))
            r2s.append(float(r2))
            res_stds.append(float(s_res))
            for j in range(m):
                se = (s2 * gram_inv[j][j]).sqrt()
                ts = b_r1[j] / se if se > 0 else (Decimal(0) if b_r1[j] == 0 else Decimal("1e30"))
                pv = student_t_two_sided_p(ts, df) if se > 0 else (Decimal(1) if b_r1[j] == 0 else Decimal(0))
                slopes.append(float(b_r1[j]))
                slope_ses.append(float(se))
                t_stats.append(float(ts))
                p_vals.append(float(pv))

        return {
            "name": case["name"],
            "prices": case["prices"],
            "quantities": case["quantities"],
            "expected": {
                "n_products": m,
                "n_observations": n,
                "intercepts": intercepts,
                "slopes": slopes,
                "slope_std_errors": slope_ses,
                "t_statistics": t_stats,
                "p_values": p_vals,
                "r_squared": r2s,
                "residual_stds": res_stds,
            },
        }


def solve_bertrand_case(case: dict[str, Any]) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 70
        a = [Decimal(str(v)) for v in case["intercepts"]]
        m = len(a)
        b_flat = [Decimal(str(v)) for v in case["slopes"]]
        b = [[b_flat[i * m + j] for j in range(m)] for i in range(m)]
        c = [Decimal(str(v)) for v in case["marginal_costs"]]
        h_flat = [Decimal(str(v)) for v in case["ownership"]]
        h = [[h_flat[i * m + j] for j in range(m)] for i in range(m)]

        # The only computation of the prices. Delta_{jk} = -H_{jk} * B_{kj}
        delta = [[-h[j][k] * b[k][j] for k in range(m)] for j in range(m)]
        mat_m = [[delta[j][k] - b[j][k] for k in range(m)] for j in range(m)]
        rhs = [a[j] + sum((delta[j][k] * c[k] for k in range(m)), Decimal(0)) for j in range(m)]
        p = mat_solve(mat_m, rhs)
        q = [a[i] + sum((b[i][j] * p[j] for j in range(m)), Decimal(0)) for i in range(m)]
        markups = [p[i] - c[i] for i in range(m)]
        profits = [q[i] * markups[i] for i in range(m)]
        total_profit = sum(profits, Decimal(0))

        # Checks of the solution, not a second route: first-order conditions and one-price increases
        for j in range(m):
            foc = q[j] + sum((h[j][k] * b[k][j] * (p[k] - c[k]) for k in range(m)), Decimal(0))
            if abs(foc) > Decimal("1e-50"):
                fail(f"{case['name']}: FOC[{j}] residual {foc}")
            # Raise p_j by 1e-6: the profit of the firm that owns product j must fall
            p_plus = p[:]
            p_plus[j] += Decimal("1e-6")
            q_plus = [a[i] + sum((b[i][l] * p_plus[l] for l in range(m)), Decimal(0)) for i in range(m)]
            firm_prof = sum((h[j][k] * q[k] * (p[k] - c[k]) for k in range(m)), Decimal(0))
            firm_prof_plus = sum((h[j][k] * q_plus[k] * (p_plus[k] - c[k]) for k in range(m)), Decimal(0))
            if firm_prof_plus >= firm_prof:
                fail(f"{case['name']}: profit did not strictly decrease under perturbation of p[{j}]")

        # Implied marginal costs eq. (5): eta = Delta^{-1} q, c_imp = p - eta.
        # They start from p and q above and must return the input costs.
        eta_imp = mat_solve(delta, q)
        c_imp = [p[i] - eta_imp[i] for i in range(m)]
        for i in range(m):
            if abs(c_imp[i] - c[i]) > Decimal("1e-45"):
                fail(f"{case['name']}: implied marginal cost mismatch at {i}")

        return {
            "name": case["name"],
            "intercepts": case["intercepts"],
            "slopes": case["slopes"],
            "marginal_costs": case["marginal_costs"],
            "ownership": case["ownership"],
            "expected": {
                "prices": [float(v) for v in p],
                "quantities": [float(v) for v in q],
                "markups": [float(v) for v in markups],
                "profits": [float(v) for v in profits],
                "total_profit": float(total_profit),
            },
        }


def main() -> int:
    ols_cases = [
        {
            "name": "two_product_substitutes_ols",
            "prices": [
                [10.0, 12.0, 8.0, 14.0, 9.0, 11.0, 13.0, 15.0],
                [6.0, 9.0, 11.0, 7.0, 8.0, 10.0, 6.0, 12.0],
            ],
            "quantities": [
                [76.5, 73.0, 87.0, 64.5, 81.5, 77.0, 65.5, 65.0],
                [61.0, 56.5, 48.0, 62.0, 55.5, 53.0, 63.0, 54.0],
            ],
        },
        {
            "name": "single_product_linear_cross_ols",
            "prices": [[10.0, 20.0, 30.0, 40.0, 50.0]],
            "quantities": [[90.5, 69.5, 51.0, 29.0, 10.0]],
        },
    ]

    bertrand_cases = [
        {
            "name": "symmetric_two_product_monopoly",
            "intercepts": [20.0, 20.0],
            "slopes": [-2.0, 1.0, 1.0, -2.0],
            "marginal_costs": [4.0, 4.0],
            "ownership": [1.0, 1.0, 1.0, 1.0],
        },
        {
            "name": "symmetric_two_product_duopoly_nash",
            "intercepts": [20.0, 20.0],
            "slopes": [-2.0, 1.0, 1.0, -2.0],
            "marginal_costs": [4.0, 4.0],
            "ownership": [1.0, 0.0, 0.0, 1.0],
        },
        {
            "name": "asymmetric_three_product_two_firm_oligopoly",
            # Firm 1 owns products 0 and 1; Firm 2 owns product 2.
            "intercepts": [100.0, 80.0, 90.0],
            "slopes": [
                -4.0, 0.8, 0.5,
                0.6, -3.5, 0.7,
                0.4, 0.9, -5.0,
            ],
            "marginal_costs": [10.0, 8.0, 6.0],
            "ownership": [
                1.0, 1.0, 0.0,
                1.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
            ],
        },
    ]

    payload = {
        "schema_version": 1,
        "method": "pricing::bertrand_and_linear_cross_demand",
        "source": "Conlon and Gortmaker (2020), RAND J. Econ. 51(4), 1108-1161 (pyblp.pdf, pp. 7-8 eqs. 5-6)",
        "ols_cases": [solve_ols_case(c) for c in ols_cases],
        "bertrand_cases": [solve_bertrand_case(c) for c in bertrand_cases],
    }

    out_dir = Path("tests/fixtures/bertrand_pricing")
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
    print(f"Wrote bertrand_pricing fixture: raw={seal['raw_sha256']} payload={seal['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
