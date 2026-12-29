#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for reconciliation::reconcile_forecasts. The forecasts are computed in two ways.

Route 1 (70-digit Decimal Theorem 1 eq. 9):
  Computes P = (S^T W^{-1} S)^{-1} S^T W^{-1}, b_tilde = P y_hat, y_tilde = S b_tilde,
  and bottom covariance (S^T W^{-1} S)^{-1} via Gauss-Jordan elimination.

Route 2 (70-digit Decimal Theorem 1 eq. 10 constrained projection):
  For partitioned hierarchies S = [C; I_n], forms J = [0, I_n], U^T = [I_{m*}, -C],
  and computes P = J - J W U (U^T W U)^{-1} U^T (Wickramasuriya et al. 2019 eq. 10)
  with an (m-n)x(m-n) solve in place of the n x n solve of eq. 9.

The two must agree on the bottom forecasts to 1e-14 after rounding to binary64. The case with the
bottom rows first is not partitioned in this way and has route 1 only. Both routes use the same W
and the same matrix inversion code.

In every case the route 1 result is also checked, to 1e-50, against the KKT condition
S^T W^{-1} (y_hat - S b_tilde) = 0 and the unbiasedness condition S P S = S.

These have no second route: W estimated from residuals, `shrinkage_intensity`,
`bottom_covariance` and `base_discrepancy_norm`. `reconciled_all` is S times the bottom forecasts
of route 1.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def mat_mul(a: list[list[Decimal]], b: list[list[Decimal]]) -> list[list[Decimal]]:
    r, k, c = len(a), len(b), len(b[0])
    return [
        [sum((a[i][t] * b[t][j] for t in range(k)), Decimal(0)) for j in range(c)]
        for i in range(r)
    ]


def mat_T(a: list[list[Decimal]]) -> list[list[Decimal]]:
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def mat_inv(a: list[list[Decimal]]) -> list[list[Decimal]]:
    n = len(a)
    aug = [a[i][:] + [Decimal(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < Decimal("1e-55"):
            fail("Singular matrix in reference generator")
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col:
                f = aug[r][col]
                if f != 0:
                    aug[r] = [aug[r][j] - f * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def build_w(case: dict[str, Any], s_mat: list[list[Decimal]]) -> tuple[list[list[Decimal]], Decimal | None]:
    m = case["total_series"]
    method = case["method"]
    if method == "ols":
        return [[Decimal(1 if i == j else 0) for j in range(m)] for i in range(m)], None
    if method == "wls_structural":
        return [
            [sum(s_mat[i], Decimal(0)) if i == j else Decimal(0) for j in range(m)]
            for i in range(m)
        ], None
    if method == "wls_variance":
        vs = [Decimal(str(v)) for v in case["variances"]]
        return [[vs[i] if i == j else Decimal(0) for j in range(m)] for i in range(m)], None
    if method == "mint_covariance":
        flat = [Decimal(str(v)) for v in case["covariance"]]
        return [[flat[i * m + j] for j in range(m)] for i in range(m)], None
    if method in ("mint_sample", "mint_shrink"):
        t_obs = case["n_obs"]
        flat = [Decimal(str(v)) for v in case["residuals"]]
        e = [[flat[t * m + j] for j in range(m)] for t in range(t_obs)]
        w1 = [
            [
                sum((e[t][i] * e[t][j] for t in range(t_obs)), Decimal(0)) / Decimal(t_obs)
                for j in range(m)
            ]
            for i in range(m)
        ]
        if method == "mint_sample":
            return w1, None
        sd = [w1[i][i].sqrt() for i in range(m)]
        if m == 1:
            return w1, Decimal(1)
        sum_var = Decimal(0)
        sum_r2 = Decimal(0)
        denom = Decimal(t_obs) * Decimal(t_obs - 1)
        for i in range(m):
            for j in range(i + 1, m):
                r_ij = w1[i][j] / (sd[i] * sd[j])
                ss = sum(
                    ((e[t][i] * e[t][j] / (sd[i] * sd[j]) - r_ij) ** 2 for t in range(t_obs)),
                    Decimal(0),
                )
                sum_var += ss / denom
                sum_r2 += r_ij * r_ij
        lam = Decimal(1) if sum_r2 == 0 else min(Decimal(1), max(Decimal(0), sum_var / sum_r2))
        w_sh = [
            [w1[i][i] if i == j else (Decimal(1) - lam) * w1[i][j] for j in range(m)]
            for i in range(m)
        ]
        return w_sh, lam
    fail(f"Unknown method: {method}")


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 70
        m = case["total_series"]
        n = case["bottom_series"]
        s_flat = [Decimal(str(v)) for v in case["summing_matrix"]]
        s_mat = [[s_flat[i * n + j] for j in range(n)] for i in range(m)]
        y_hat = [[Decimal(str(v))] for v in case["base_forecasts"]]

        w, lam = build_w(case, s_mat)
        w_inv = mat_inv(w)
        s_t = mat_T(s_mat)

        # Route 1: Theorem 1 eq. (9)
        gram = mat_mul(mat_mul(s_t, w_inv), s_mat)
        gram_inv = mat_inv(gram)
        p_r1 = mat_mul(mat_mul(gram_inv, s_t), w_inv)
        b_r1 = [row[0] for row in mat_mul(p_r1, y_hat)]
        y_r1 = [row[0] for row in mat_mul(s_mat, [[v] for v in b_r1])]

        # Check the route 1 result with KKT: S^T W^{-1} (y_hat - S b_tilde) == 0
        resid = [[y_hat[i][0] - y_r1[i]] for i in range(m)]
        kkt = mat_mul(mat_mul(s_t, w_inv), resid)
        for row in kkt:
            if abs(row[0]) > Decimal("1e-50"):
                fail(f"{case['name']}: KKT residual nonzero: {row[0]}")

        # Verify S P S == S
        sps = mat_mul(mat_mul(s_mat, p_r1), s_mat)
        for i in range(m):
            for j in range(n):
                if abs(sps[i][j] - s_mat[i][j]) > Decimal("1e-50"):
                    fail(f"{case['name']}: S P S != S")

        # Route 2: Theorem 1 eq. (10) when bottom n rows of S are I_n and m > n
        is_partitioned = m > n and all(
            s_mat[m - n + i][j] == Decimal(1 if i == j else 0)
            for i in range(n)
            for j in range(n)
        )
        if is_partitioned:
            m_star = m - n
            c_mat = [s_mat[i][:] for i in range(m_star)]
            j_mat = [
                [Decimal(1 if col == m_star + row else 0) for col in range(m)]
                for row in range(n)
            ]
            u_t = [
                [Decimal(1 if col == row else 0) for col in range(m_star)]
                + [-c_mat[row][col] for col in range(n)]
                for row in range(m_star)
            ]
            u_mat = mat_T(u_t)
            uwu = mat_mul(mat_mul(u_t, w), u_mat)
            uwu_inv = mat_inv(uwu)
            jwu = mat_mul(mat_mul(j_mat, w), u_mat)
            corr = mat_mul(mat_mul(jwu, uwu_inv), u_t)
            p_r2 = [[j_mat[i][j] - corr[i][j] for j in range(m)] for i in range(n)]
            b_r2 = [row[0] for row in mat_mul(p_r2, y_hat)]
            for i in range(n):
                if abs(float(b_r1[i]) - float(b_r2[i])) > 1e-14 * max(1.0, abs(float(b_r1[i]))):
                    fail(f"{case['name']}: eq.9 vs eq.10 mismatch at {i}: {float(b_r1[i])} vs {float(b_r2[i])}")

        diff_norm = sum(((y_r1[i] - y_hat[i][0]) ** 2 for i in range(m)), Decimal(0)).sqrt()
        cov_flat = [float(gram_inv[i][j]) for i in range(n) for j in range(n)]

        out = dict(case)
        out["expected"] = {
            "reconciled_bottom": [float(v) for v in b_r1],
            "reconciled_all": [float(v) for v in y_r1],
            "base_discrepancy_norm": float(diff_norm),
            "bottom_covariance": cov_flat,
            "shrinkage_intensity": None if lam is None else float(lam),
        }
        return out


def main() -> int:
    # Tree: Total = A + B; A = AA + AB; B = BA + BB (m = 7, n = 4)
    s_tree = [
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 1.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    y_tree = [110.0, 50.0, 54.0, 22.0, 25.0, 28.0, 23.0]

    # Simple 2-bottom tree: Total = A + B (m = 3, n = 2)
    s_simple = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    y_simple = [100.0, 40.0, 45.0]

    # Grouped (non-hierarchical) 2x2 cross-classification: Total, R1, R2, C1, C2, b11, b12, b21, b22 (m=9, n=4)
    s_grouped = [
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 1.0,
        1.0, 0.0, 1.0, 0.0,
        0.0, 1.0, 0.0, 1.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    y_grouped = [200.0, 95.0, 102.0, 110.0, 88.0, 52.0, 40.0, 55.0, 44.0]

    # Residuals for m = 3 (T = 6 >= 3, full rank)
    res_3x6 = [
        2.0, 1.5, 0.5,
        -1.5, -0.5, -1.0,
        1.0, 0.8, 0.4,
        -2.0, -1.2, -0.6,
        0.5, -0.4, 0.9,
        -0.3, 0.2, -0.5,
    ]

    # Small-T large-m residuals for MinT(Shrink) on m = 7, T = 4 (< m, so the sample W1 is singular)
    res_7x4 = [
        3.0, 1.8, 1.2, 1.0, 0.7, 0.8, 0.5,
        -2.5, -1.2, -1.5, -0.5, -0.8, -0.9, -0.4,
        1.5, 0.6, 0.8, 0.4, 0.3, 0.2, 0.7,
        -1.8, -1.1, -0.6, -0.7, -0.3, -0.4, -0.3,
    ]

    cases = [
        {
            "name": "simple_tree_ols",
            "total_series": 3,
            "bottom_series": 2,
            "summing_matrix": s_simple,
            "base_forecasts": y_simple,
            "method": "ols",
        },
        {
            "name": "seven_series_tree_wls_structural",
            "total_series": 7,
            "bottom_series": 4,
            "summing_matrix": s_tree,
            "base_forecasts": y_tree,
            "method": "wls_structural",
        },
        {
            "name": "grouped_2x2_wls_variance",
            "total_series": 9,
            "bottom_series": 4,
            "summing_matrix": s_grouped,
            "base_forecasts": y_grouped,
            "method": "wls_variance",
            "variances": [16.0, 9.0, 9.0, 8.0, 8.0, 4.0, 3.0, 5.0, 2.0],
        },
        {
            "name": "simple_tree_mint_supplied_covariance",
            "total_series": 3,
            "bottom_series": 2,
            "summing_matrix": s_simple,
            "base_forecasts": y_simple,
            "method": "mint_covariance",
            "covariance": [
                5.0, 2.0, 1.5,
                2.0, 2.5, 0.5,
                1.5, 0.5, 2.0,
            ],
        },
        {
            "name": "simple_tree_mint_sample_residuals",
            "total_series": 3,
            "bottom_series": 2,
            "summing_matrix": s_simple,
            "base_forecasts": y_simple,
            "method": "mint_sample",
            "n_obs": 6,
            "residuals": res_3x6,
        },
        {
            "name": "seven_series_mint_shrink_t_less_than_m",
            "total_series": 7,
            "bottom_series": 4,
            "summing_matrix": s_tree,
            "base_forecasts": y_tree,
            "method": "mint_shrink",
            "n_obs": 4,
            "residuals": res_7x4,
        },
        {
            "name": "general_nonpartitioned_row_order_ols",
            # Bottom rows placed first, aggregate row last
            "total_series": 3,
            "bottom_series": 2,
            "summing_matrix": [1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            "base_forecasts": [40.0, 45.0, 100.0],
            "method": "ols",
        },
    ]

    results = [solve_case(c) for c in cases]
    payload = {
        "schema_version": 1,
        "method": "reconciliation::reconcile_forecasts",
        "source": "Hyndman et al. (2011) CSDA 55:2579-2589; Wickramasuriya, Athanasopoulos, and Hyndman (2019) JASA 114:804-819 Thm. 1 eqs. 9-11; Schafer and Strimmer (2005) SAGMB 4(1) Art. 32",
        "cases": results,
    }

    out_dir = Path("tests/fixtures/reconciliation")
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
    print(f"Wrote {len(results)} reconciliation cases: raw={seal['raw_sha256']} payload={seal['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
