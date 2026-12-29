#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for the Markov CLV and Customer Equity module.

Keys are emitted as binary64 values rounded from route 1 via Python's correctly rounded
Fraction-to-float conversion.

  Route 1 (exact rational): Python `fractions.Fraction` using Gauss-Jordan elimination over Q,
      exact backward recurrence, exact rational matrix powers, and exact rational differentiation.
  Route 2 (80-digit decimal): Python `decimal.Decimal` (prec=80) using LU factorization with
      partial pivoting and direct forward series summation sum_{t} beta^t P^t R.
  Optional Route 3: When `numpy` is installed, also cross-checks infinite-horizon CLV linear
      solves against `numpy.linalg.solve` within 1e-11.

Routes 1 and 2 must agree to 1e-40, relative to the larger of the value and 1, on the state
CLVs (infinite and finite horizon), stationary distributions, state distributions, estimated
transition rows, the discounted equity of each direct cohort and their total. The retention
derivative is compared with an 80-digit central finite difference (step 1e-25) to 1e-20. The
cohort breakdowns of the Markov equity cases, the totals of gross value and acquisition cost,
and the elasticities come from route 1 alone; the absorbing-state lists and transient counts
are written by hand in the case specifications.

Sources:
  - P. E. Pfeifer and R. L. Carraway (2000), "Modeling Customer Relationships as Markov Chains",
    Journal of Interactive Marketing 14(2), 43-55.
  - S. Gupta, D. R. Lehmann, and J. A. Stuart (2004), "Valuing Customers",
    Journal of Marketing Research 41(1), 7-18.
  - R. T. Rust, K. N. Lemon, and V. A. Zeithaml (2004, not opened), "Return on Marketing: Using Customer
    Equity to Focus Marketing Strategy", Journal of Marketing 68(1), 109-127.

Usage:
    python3 tools/reference/markov/generate_keys.py

Writes tests/fixtures/markov_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import decimal
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional extra cross-check
    np = None

decimal.getcontext().prec = 80

CROSS_CHECK_TOL = Decimal("1e-40")


def frac(x: str | int) -> Fraction:
    return Fraction(x)


def dec(x: str | int | Fraction) -> Decimal:
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(str(x))


def assert_close_dec(actual_frac: Fraction, actual_dec: Decimal, label: str) -> None:
    expected_dec = dec(actual_frac)
    scale = max(abs(expected_dec), Decimal(1))
    err = abs(expected_dec - actual_dec)
    if err > CROSS_CHECK_TOL * scale:
        raise AssertionError(
            f"Dual-route mismatch for {label}: frac={expected_dec}, dec={actual_dec}, err={err}"
        )


def assert_vec_close(fvec: list[Fraction], dvec: list[Decimal], label: str) -> None:
    if len(fvec) != len(dvec):
        raise AssertionError(f"Length mismatch for {label}")
    for i, (fv, dv) in enumerate(zip(fvec, dvec)):
        assert_close_dec(fv, dv, f"{label}[{i}]")


# ---------------------------------------------------------------------------
# Route 1: Exact rational linear algebra (Gauss-Jordan over Q)
# ---------------------------------------------------------------------------


def solve_gauss_jordan_frac(a_in: list[list[Fraction]], b_in: list[Fraction]) -> list[Fraction]:
    n = len(a_in)
    aug = [list(a_in[i]) + [b_in[i]] for i in range(n)]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Singular matrix in exact rational solve")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        for c in range(col, n + 1):
            aug[col][c] /= piv_val
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[col][c]
    return [aug[i][n] for i in range(n)]


def mat_vec_frac(p: list[list[Fraction]], v: list[Fraction]) -> list[Fraction]:
    return [sum(p[i][j] * v[j] for j in range(len(v))) for i in range(len(p))]


def vec_mat_frac(v: list[Fraction], p: list[list[Fraction]]) -> list[Fraction]:
    n = len(p)
    return [sum(v[i] * p[i][j] for i in range(n)) for j in range(n)]


def absorbing_indices_frac(p: list[list[Fraction]]) -> list[int]:
    n = len(p)
    out = []
    for i in range(n):
        if p[i][i] == 1 and all(p[i][j] == 0 for j in range(n) if j != i):
            out.append(i)
    return out


def clv_infinite_frac(
    p: list[list[Fraction]], r: list[Fraction], d: Fraction
) -> tuple[list[Fraction], list[Fraction]]:
    n = len(p)
    if d == 0:
        abs_set = set(absorbing_indices_frac(p))
        transient = [i for i in range(n) if i not in abs_set]
        if not abs_set or any(r[a] != 0 for a in abs_set):
            raise ValueError("Zero-discount infinite CLV requires zero-reward absorbing states")
        t = len(transient)
        if t == 0:
            v_beg = [Fraction(0)] * n
        else:
            a = [
                [
                    (Fraction(1) - p[src][dst]) if ti == tj else -p[src][dst]
                    for tj, dst in enumerate(transient)
                ]
                for ti, src in enumerate(transient)
            ]
            b = [r[src] for src in transient]
            sol_t = solve_gauss_jordan_frac(a, b)
            v_beg = [Fraction(0)] * n
            for ti, src in enumerate(transient):
                v_beg[src] = sol_t[ti]
        v_end = mat_vec_frac(p, v_beg)
        return v_beg, v_end

    beta = Fraction(1) / (Fraction(1) + d)
    a = [
        [(Fraction(1) - beta * p[i][j]) if i == j else (-beta * p[i][j]) for j in range(n)]
        for i in range(n)
    ]
    v_beg = solve_gauss_jordan_frac(a, r)
    v_end = [beta * x for x in mat_vec_frac(p, v_beg)]
    return v_beg, v_end


def clv_horizon_frac(
    p: list[list[Fraction]], r: list[Fraction], d: Fraction, periods: int
) -> tuple[list[Fraction], list[Fraction]]:
    n = len(p)
    if periods == 0:
        zeros = [Fraction(0)] * n
        return zeros, list(zeros)
    beta = Fraction(1) / (Fraction(1) + d)
    v = list(r)
    for _ in range(1, periods):
        pv = mat_vec_frac(p, v)
        v = [r[i] + beta * pv[i] for i in range(n)]
    v_end = [beta * x for x in mat_vec_frac(p, v)]
    return v, v_end


def state_dist_frac(
    init: list[Fraction], p: list[list[Fraction]], steps: int
) -> list[Fraction]:
    v = list(init)
    for _ in range(steps):
        v = vec_mat_frac(v, p)
    return v


def stationary_frac(p: list[list[Fraction]]) -> list[Fraction]:
    n = len(p)
    if n == 1:
        return [Fraction(1)]
    a = [
        [(p[col][row] - Fraction(1)) if row == col else p[col][row] for col in range(n)]
        for row in range(n - 1)
    ]
    a.append([Fraction(1)] * n)
    b = [Fraction(0)] * (n - 1) + [Fraction(1)]
    return solve_gauss_jordan_frac(a, b)


def delta_p_retention_frac(p: list[list[Fraction]]) -> list[list[Fraction]] | None:
    n = len(p)
    abs_set = set(absorbing_indices_frac(p))
    if not abs_set:
        return None
    dp = [[Fraction(0)] * n for _ in range(n)]
    any_elastic = False
    for i in range(n):
        if i in abs_set:
            continue
        r_i = sum(p[i][j] for j in range(n) if j not in abs_set)
        c_i = sum(p[i][j] for j in range(n) if j in abs_set)
        if r_i > 0 and c_i > 0:
            any_elastic = True
            for j in range(n):
                if j in abs_set:
                    dp[i][j] = -p[i][j] * r_i / c_i
                else:
                    dp[i][j] = p[i][j]
    return dp if any_elastic else None


def retention_deriv_frac(
    p: list[list[Fraction]],
    r: list[Fraction],
    d: Fraction,
    horizon: int | None,
    timing: str,
) -> list[Fraction] | None:
    dp = delta_p_retention_frac(p)
    if dp is None:
        return None
    n = len(p)
    beta = Fraction(1) / (Fraction(1) + d)
    if horizon is None:
        v_beg, _ = clv_infinite_frac(p, r, d)
        rhs = [beta * x for x in mat_vec_frac(dp, v_beg)]
        dv, _ = clv_infinite_frac(p, rhs, d)
        return dv
    if horizon == 0:
        return [Fraction(0)] * n
    v = list(r)
    dv = [Fraction(0)] * n
    for _ in range(1, horizon):
        pv = mat_vec_frac(p, v)
        dpv = mat_vec_frac(dp, v)
        pdv = mat_vec_frac(p, dv)
        v = [r[i] + beta * pv[i] for i in range(n)]
        dv = [beta * (dpv[i] + pdv[i]) for i in range(n)]
    if timing == "BeginningOfPeriod":
        return dv
    dpv = mat_vec_frac(dp, v)
    pdv = mat_vec_frac(p, dv)
    return [beta * (dpv[i] + pdv[i]) for i in range(n)]


# ---------------------------------------------------------------------------
# Route 2: Independent 80-digit Decimal LU & direct forward summation
# ---------------------------------------------------------------------------


def solve_lu_dec(a_in: list[list[Decimal]], b_in: list[Decimal]) -> list[Decimal]:
    n = len(a_in)
    lu = [list(row) for row in a_in]
    perm = list(range(n))
    for k in range(n):
        pivot_row = max(range(k, n), key=lambda i: abs(lu[i][k]))
        if lu[pivot_row][k] == 0:
            raise ValueError("Singular matrix in Decimal LU solve")
        if pivot_row != k:
            perm[k], perm[pivot_row] = perm[pivot_row], perm[k]
            lu[k], lu[pivot_row] = lu[pivot_row], lu[k]
        piv = lu[k][k]
        for i in range(k + 1, n):
            mult = lu[i][k] / piv
            lu[i][k] = mult
            for j in range(k + 1, n):
                lu[i][j] -= mult * lu[k][j]
    y = [Decimal(0)] * n
    for i in range(n):
        y[i] = b_in[perm[i]] - sum((lu[i][j] * y[j] for j in range(i)), Decimal(0))
    x = [Decimal(0)] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum((lu[i][j] * x[j] for j in range(i + 1, n)), Decimal(0))) / lu[i][i]
    return x


def mat_vec_dec(p: list[list[Decimal]], v: list[Decimal]) -> list[Decimal]:
    return [sum((p[i][j] * v[j] for j in range(len(v))), Decimal(0)) for i in range(len(p))]


def vec_mat_dec(v: list[Decimal], p: list[list[Decimal]]) -> list[Decimal]:
    n = len(p)
    return [sum((v[i] * p[i][j] for i in range(n)), Decimal(0)) for j in range(n)]


def clv_infinite_dec(
    p: list[list[Decimal]], r: list[Decimal], d: Decimal, abs_indices: list[int]
) -> tuple[list[Decimal], list[Decimal]]:
    n = len(p)
    if d == 0:
        abs_set = set(abs_indices)
        transient = [i for i in range(n) if i not in abs_set]
        t = len(transient)
        if t == 0:
            v_beg = [Decimal(0)] * n
        else:
            a = [
                [
                    (Decimal(1) - p[src][dst]) if ti == tj else -p[src][dst]
                    for tj, dst in enumerate(transient)
                ]
                for ti, src in enumerate(transient)
            ]
            b = [r[src] for src in transient]
            sol_t = solve_lu_dec(a, b)
            v_beg = [Decimal(0)] * n
            for ti, src in enumerate(transient):
                v_beg[src] = sol_t[ti]
        v_end = mat_vec_dec(p, v_beg)
        return v_beg, v_end

    # Independent formulation: (d I + (I - P)) V = (1 + d) R
    factor = Decimal(1) + d
    a = [
        [((Decimal(1) - p[i][j]) + d) if i == j else (-p[i][j]) for j in range(n)]
        for i in range(n)
    ]
    b = [factor * ri for ri in r]
    v_beg = solve_lu_dec(a, b)
    v_end = [x / factor for x in mat_vec_dec(p, v_beg)]
    return v_beg, v_end


def clv_horizon_direct_series_dec(
    p: list[list[Decimal]], r: list[Decimal], d: Decimal, periods: int
) -> tuple[list[Decimal], list[Decimal]]:
    """Independent forward sum_{t=0}^{T-1} beta^t (P^t R) instead of backward recurrence."""
    n = len(p)
    if periods == 0:
        zeros = [Decimal(0)] * n
        return zeros, list(zeros)
    beta = Decimal(1) / (Decimal(1) + d)
    term = list(r)  # P^0 R
    v_beg = list(term)
    beta_pow = Decimal(1)
    for _ in range(1, periods):
        term = mat_vec_dec(p, term)
        beta_pow *= beta
        for i in range(n):
            v_beg[i] += beta_pow * term[i]
    # End-of-period: sum_{t=1}^{T} beta^t (P^t R)
    term = list(r)
    v_end = [Decimal(0)] * n
    beta_pow = Decimal(1)
    for _ in range(1, periods + 1):
        term = mat_vec_dec(p, term)
        beta_pow *= beta
        for i in range(n):
            v_end[i] += beta_pow * term[i]
    return v_beg, v_end


def stationary_dec(p: list[list[Decimal]]) -> list[Decimal]:
    n = len(p)
    if n == 1:
        return [Decimal(1)]
    # Independent choice: replace row 0 (not row n-1) with the sum-to-one equation.
    a = [[Decimal(1)] * n]
    for row in range(1, n):
        a.append([(p[col][row] - Decimal(1)) if row == col else p[col][row] for col in range(n)])
    b = [Decimal(1)] + [Decimal(0)] * (n - 1)
    return solve_lu_dec(a, b)


def build_clv_cases() -> list[dict]:
    specs = [
        {
            # Compare both payment timings with the geometric sum at each horizon.
            "name": "two_state_margin_before_and_after_renewal",
            "p": [["0.763", "0.237"], ["0", "1"]],
            "rewards": ["47.36", "0"],
            "discount_rate": "0.083",
            "horizons": [0, 1, 2, 5, 10, 50],
        },
        {
            "name": "two_state_zero_discount",
            "p": [["0.75", "0.25"], ["0", "1"]],
            "rewards": ["80", "0"],
            "discount_rate": "0",
            "horizons": [0, 1, 4, 12, 40],
        },
        {
            # A purchase resets recency. Four consecutive misses stop all rewards and costs.
            "name": "recency_exit_after_four_misses",
            "p": [
                ["0.613", "0.387", "0", "0", "0"],
                ["0.284", "0", "0.716", "0", "0"],
                ["0.137", "0", "0", "0.863", "0"],
                ["0.046", "0", "0", "0", "0.954"],
                ["0", "0", "0", "0", "1"],
            ],
            "rewards": ["43.27", "-2.63", "-2.63", "-2.63", "0"],
            "discount_rate": "0.117",
            "horizons": [0, 1, 2, 5, 15, 60],
        },
        {
            "name": "three_state_ergodic_loyalty",
            "p": [
                ["0.65", "0.25", "0.10"],
                ["0.20", "0.50", "0.30"],
                ["0.10", "0.35", "0.55"],
            ],
            "rewards": ["120", "40", "-10"],
            "discount_rate": "0.08",
            "horizons": [0, 1, 3, 10, 40],
        },
        {
            "name": "four_state_periodic_cycle",
            "p": [
                ["0", "0.6", "0", "0.4"],
                ["0.7", "0", "0.3", "0"],
                ["0", "0.5", "0", "0.5"],
                ["0.25", "0", "0.75", "0"],
            ],
            "rewards": ["50", "20", "35", "10"],
            "discount_rate": "0.15",
            "horizons": [0, 1, 2, 6, 20],
        },
        {
            "name": "four_state_two_absorbing_positive_discount",
            "p": [
                ["0.5", "0.3", "0.1", "0.1"],
                ["0.2", "0.4", "0.3", "0.1"],
                ["0", "0", "1", "0"],
                ["0", "0", "0", "1"],
            ],
            "rewards": ["60", "25", "15", "0"],
            "discount_rate": "0.05",
            "horizons": [0, 1, 4, 12],
        },
        {
            "name": "four_state_two_absorbing_zero_discount",
            "p": [
                ["0.5", "0.25", "0.15", "0.10"],
                ["0.2", "0.3", "0.25", "0.25"],
                ["0", "0", "1", "0"],
                ["0", "0", "0", "1"],
            ],
            "rewards": ["90", "30", "0", "0"],
            "discount_rate": "0",
            "horizons": [0, 1, 3, 10, 30],
        },
        {
            "name": "small_discount_high_retention",
            "p": [
                ["0.999", "0.0005", "0.0005"],
                ["0.001", "0.998", "0.001"],
                ["0", "0", "1"],
            ],
            "rewards": ["25", "10", "0"],
            "discount_rate": "0.000001",
            "horizons": [0, 1, 10, 100],
        },
        {
            "name": "large_discount_gt_one",
            "p": [
                ["0.7", "0.2", "0.1"],
                ["0.1", "0.6", "0.3"],
                ["0.2", "0.3", "0.5"],
            ],
            "rewards": ["300", "150", "50"],
            "discount_rate": "2.5",
            "horizons": [0, 1, 2, 5, 10],
        },
        {
            "name": "single_state_absorbing",
            "p": [["1"]],
            "rewards": ["50"],
            "discount_rate": "0.25",
            "horizons": [0, 1, 3, 10],
        },
    ]

    out = []
    for spec in specs:
        name = spec["name"]
        p_f = [[frac(x) for x in row] for row in spec["p"]]
        r_f = [frac(x) for x in spec["rewards"]]
        d_f = frac(spec["discount_rate"])

        p_d = [[dec(x) for x in row] for row in spec["p"]]
        r_d = [dec(x) for x in spec["rewards"]]
        d_d = dec(spec["discount_rate"])
        abs_idx = absorbing_indices_frac(p_f)

        inf_beg_f, inf_end_f = clv_infinite_frac(p_f, r_f, d_f)
        inf_beg_d, inf_end_d = clv_infinite_dec(p_d, r_d, d_d, abs_idx)
        assert_vec_close(inf_beg_f, inf_beg_d, f"{name}: inf_beg")
        assert_vec_close(inf_end_f, inf_end_d, f"{name}: inf_end")

        if np is not None and d_f > 0:
            p_np = np.array([[float(x) for x in row] for row in p_f], dtype=np.float64)
            r_np = np.array([float(x) for x in r_f], dtype=np.float64)
            beta_np = 1.0 / (1.0 + float(d_f))
            v_np = np.linalg.solve(np.eye(len(p_f)) - beta_np * p_np, r_np)
            for i, fv in enumerate(inf_beg_f):
                scale = max(abs(float(fv)), 1.0)
                assert abs(v_np[i] - float(fv)) <= 1e-11 * scale

        horizon_entries = []
        for t in spec["horizons"]:
            hb_f, he_f = clv_horizon_frac(p_f, r_f, d_f, t)
            hb_d, he_d = clv_horizon_direct_series_dec(p_d, r_d, d_d, t)
            assert_vec_close(hb_f, hb_d, f"{name}: horizon({t})_beg")
            assert_vec_close(he_f, he_d, f"{name}: horizon({t})_end")
            horizon_entries.append(
                {
                    "periods": t,
                    "beginning_of_period": [float(x) for x in hb_f],
                    "end_of_period": [float(x) for x in he_f],
                }
            )

        out.append(
            {
                "name": name,
                "p": [[float(x) for x in row] for row in p_f],
                "rewards": [float(x) for x in r_f],
                "discount_rate": float(d_f),
                "infinite_beginning_of_period": [float(x) for x in inf_beg_f],
                "infinite_end_of_period": [float(x) for x in inf_end_f],
                "horizons": horizon_entries,
            }
        )
    return out


def build_distribution_cases() -> list[dict]:
    specs = [
        {
            "name": "ergodic_three_state",
            "p": [
                ["0.65", "0.25", "0.10"],
                ["0.20", "0.50", "0.30"],
                ["0.10", "0.35", "0.55"],
            ],
            "initial": ["0.5", "0.3", "0.2"],
            "steps": [0, 1, 2, 5, 25, 250],
            "expected_absorbing": [],
            "expected_transient_count": 0,
        },
        {
            "name": "single_absorbing_recency",
            "p": [
                ["0.6", "0.4", "0", "0"],
                ["0.3", "0", "0.7", "0"],
                ["0.1", "0", "0", "0.9"],
                ["0", "0", "0", "1"],
            ],
            "initial": ["1", "0", "0", "0"],
            "steps": [0, 1, 3, 10, 50],
            "expected_absorbing": [3],
            "expected_transient_count": 3,
        },
        {
            "name": "periodic_two_state",
            "p": [["0", "1"], ["1", "0"]],
            "initial": ["0.75", "0.25"],
            "steps": [0, 1, 2, 3, 10],
            "expected_absorbing": [],
            "expected_transient_count": 0,
        },
        {
            "name": "transient_feeding_ergodic_class",
            "p": [
                ["0.2", "0.5", "0.3"],
                ["0", "0.7", "0.3"],
                ["0", "0.4", "0.6"],
            ],
            "initial": ["1", "0", "0"],
            "steps": [0, 1, 5, 20],
            "expected_absorbing": [],
            "expected_transient_count": 1,
        },
    ]

    out = []
    for spec in specs:
        name = spec["name"]
        p_f = [[frac(x) for x in row] for row in spec["p"]]
        init_f = [frac(x) for x in spec["initial"]]
        p_d = [[dec(x) for x in row] for row in spec["p"]]
        init_d = [dec(x) for x in spec["initial"]]

        stat_f = stationary_frac(p_f)
        stat_d = stationary_dec(p_d)
        assert_vec_close(stat_f, stat_d, f"{name}: stationary")

        step_entries = []
        for k in spec["steps"]:
            df = state_dist_frac(init_f, p_f, k)
            dd = list(init_d)
            for _ in range(k):
                dd = vec_mat_dec(dd, p_d)
            assert_vec_close(df, dd, f"{name}: dist({k})")
            step_entries.append({"steps": k, "distribution": [float(x) for x in df]})

        out.append(
            {
                "name": name,
                "p": [[float(x) for x in row] for row in p_f],
                "initial": [float(x) for x in init_f],
                "step_distributions": step_entries,
                "stationary_distribution": [float(x) for x in stat_f],
                "absorbing_states": spec["expected_absorbing"],
                "transient_count": spec["expected_transient_count"],
            }
        )
    return out


def build_estimation_cases() -> list[dict]:
    specs = [
        {
            "name": "three_state_counts",
            "counts": [
                [60, 30, 10],
                [15, 45, 40],
                [5, 20, 75],
            ],
            "pairs": None,
        },
        {
            "name": "small_pairs_sequence",
            "counts": [
                [2, 1, 0],
                [1, 1, 2],
                [0, 0, 3],
            ],
            "pairs": [
                [0, 0],
                [0, 0],
                [0, 1],
                [1, 0],
                [1, 1],
                [1, 2],
                [1, 2],
                [2, 2],
                [2, 2],
                [2, 2],
            ],
        },
    ]

    out = []
    for spec in specs:
        counts = spec["counts"]
        expected = []
        for row in counts:
            total = sum(row)
            f_row = [Fraction(c, total) for c in row]
            d_row = [Decimal(c) / Decimal(total) for c in row]
            assert_vec_close(f_row, d_row, f"est:{spec['name']}")
            expected.append([float(x) for x in f_row])
        out.append(
            {
                "name": spec["name"],
                "counts": counts,
                "pairs": spec["pairs"],
                "expected_p": expected,
            }
        )
    return out


def build_equity_cases() -> list[dict]:
    cases = []

    # 1. Direct CLV multi-cohort case (existing base + 4 acquired future cohorts).
    d_f = frac("0.10")
    d_d = dec("0.10")
    direct_cohorts = [
        {"period": 0, "count": "1000", "acquisition_cost": "0", "clv": "320"},
        {"period": 1, "count": "250", "acquisition_cost": "60", "clv": "320"},
        {"period": 2, "count": "300", "acquisition_cost": "65", "clv": "310"},
        {"period": 3, "count": "350", "acquisition_cost": "70", "clv": "300"},
        {"period": 4, "count": "400", "acquisition_cost": "75", "clv": "295"},
    ]
    breakdowns = []
    tot_g_f = Fraction(0)
    tot_a_f = Fraction(0)
    tot_e_f = Fraction(0)
    fut_e_f = Fraction(0)
    tot_e_d = Decimal(0)
    for c in direct_cohorts:
        t = c["period"]
        cnt_f, acq_f, clv_f = frac(c["count"]), frac(c["acquisition_cost"]), frac(c["clv"])
        df_f = Fraction(1) / ((Fraction(1) + d_f) ** t)
        dg_f = cnt_f * clv_f * df_f
        da_f = cnt_f * acq_f * df_f
        de_f = cnt_f * (clv_f - acq_f) * df_f

        df_d = Decimal(1) / ((Decimal(1) + d_d) ** t)
        de_d = dec(cnt_f) * (dec(clv_f) - dec(acq_f)) * df_d
        assert_close_dec(de_f, de_d, f"direct_cohort[{t}]")

        tot_g_f += dg_f
        tot_a_f += da_f
        tot_e_f += de_f
        tot_e_d += de_d
        if t > 0:
            fut_e_f += de_f
        breakdowns.append(
            {
                "period": t,
                "count": float(cnt_f),
                "per_customer_clv": float(clv_f),
                "acquisition_cost": float(acq_f),
                "discount_factor": float(df_f),
                "discounted_gross_value": float(dg_f),
                "discounted_acquisition_cost": float(da_f),
                "discounted_equity": float(de_f),
            }
        )
    assert_close_dec(tot_e_f, tot_e_d, "direct_multi_cohort: total_equity")
    cases.append(
        {
            "name": "direct_multi_cohort",
            "mode": "direct",
            "discount_rate": float(d_f),
            "cohorts": [
                {
                    "period": c["period"],
                    "count": float(frac(c["count"])),
                    "acquisition_cost": float(frac(c["acquisition_cost"])),
                    "kind": "direct",
                    "clv": float(frac(c["clv"])),
                }
                for c in direct_cohorts
            ],
            "expected": {
                "total_equity": float(tot_e_f),
                "total_discounted_gross_value": float(tot_g_f),
                "total_discounted_acquisition_cost": float(tot_a_f),
                "clv_elasticity": float(tot_g_f / tot_e_f),
                "acquisition_cost_elasticity": float(-tot_a_f / tot_e_f),
                "future_acquisition_elasticity": float(fut_e_f / tot_e_f),
                "retention_elasticity": None,
                "cohorts": breakdowns,
            },
        }
    )

    # 2-4. Markov Customer Equity cases (infinite, finite, and zero-discount).
    markov_specs = [
        {
            # Each cohort earns 119.525 per active customer before acquisition costs and delay.
            "name": "two_state_infinite_end_with_delayed_acquisitions",
            "p": [["0.683", "0.317"], ["0", "1"]],
            "rewards": ["72.45", "0"],
            "discount_rate": "0.097",
            "horizon": None,
            "timing": "EndOfPeriod",
            "cohorts": [
                {"period": 0, "count": "1000", "acquisition_cost": "0", "kind": "state", "state": 0},
                {"period": 1, "count": "200", "acquisition_cost": "50", "kind": "state", "state": 0},
                {"period": 2, "count": "250", "acquisition_cost": "55", "kind": "state", "state": 0},
            ],
        },
        {
            # Beginning-of-period payments with a mixture of states and a direct CLV.
            "name": "recency_mixed_cohorts_paid_at_start",
            "p": [
                ["0.537", "0.463", "0", "0"],
                ["0.263", "0", "0.737", "0"],
                ["0.091", "0", "0", "0.909"],
                ["0", "0", "0", "1"],
            ],
            "rewards": ["57.31", "-4.13", "-4.13", "0"],
            "discount_rate": "0.093",
            "horizon": 6,
            "timing": "BeginningOfPeriod",
            "cohorts": [
                {
                    "period": 0,
                    "count": "500",
                    "acquisition_cost": "0",
                    "kind": "dist",
                    "dist": ["0.572", "0.311", "0.117", "0"],
                },
                {"period": 1, "count": "150", "acquisition_cost": "20", "kind": "state", "state": 0},
                {"period": 2, "count": "100", "acquisition_cost": "15", "kind": "direct", "clv": "110"},
            ],
        },
        {
            # The same chain pays after the transition, including the last period.
            "name": "recency_active_cohorts_paid_at_end",
            "p": [
                ["0.537", "0.463", "0", "0"],
                ["0.263", "0", "0.737", "0"],
                ["0.091", "0", "0", "0.909"],
                ["0", "0", "0", "1"],
            ],
            "rewards": ["57.31", "-4.13", "-4.13", "0"],
            "discount_rate": "0.093",
            "horizon": 6,
            "timing": "EndOfPeriod",
            "cohorts": [
                {"period": 0, "count": "400", "acquisition_cost": "0", "kind": "state", "state": 0},
                {"period": 1, "count": "100", "acquisition_cost": "10", "kind": "state", "state": 0},
            ],
        },
        {
            "name": "absorbing_zero_discount_infinite",
            "p": [["0.75", "0.25"], ["0", "1"]],
            "rewards": ["80", "0"],
            "discount_rate": "0",
            "horizon": None,
            "timing": "EndOfPeriod",
            "cohorts": [
                {"period": 0, "count": "100", "acquisition_cost": "0", "kind": "state", "state": 0},
                {"period": 1, "count": "50", "acquisition_cost": "40", "kind": "state", "state": 0},
            ],
        },
    ]

    for spec in markov_specs:
        name = spec["name"]
        p_f = [[frac(x) for x in row] for row in spec["p"]]
        r_f = [frac(x) for x in spec["rewards"]]
        d_f = frac(spec["discount_rate"])
        p_d = [[dec(x) for x in row] for row in spec["p"]]
        r_d = [dec(x) for x in spec["rewards"]]
        d_d = dec(spec["discount_rate"])
        abs_idx = absorbing_indices_frac(p_f)

        if spec["horizon"] is None:
            vb_f, ve_f = clv_infinite_frac(p_f, r_f, d_f)
            vb_d, ve_d = clv_infinite_dec(p_d, r_d, d_d, abs_idx)
        else:
            vb_f, ve_f = clv_horizon_frac(p_f, r_f, d_f, spec["horizon"])
            vb_d, ve_d = clv_horizon_direct_series_dec(p_d, r_d, d_d, spec["horizon"])

        v_f = vb_f if spec["timing"] == "BeginningOfPeriod" else ve_f
        v_d = vb_d if spec["timing"] == "BeginningOfPeriod" else ve_d
        assert_vec_close(v_f, v_d, f"{name}: state_clv")

        dv_f = retention_deriv_frac(p_f, r_f, d_f, spec["horizon"], spec["timing"])

        # Finite-difference cross-check in 80-digit Decimal with h = 1e-25, to 1e-20.
        dp_f = delta_p_retention_frac(p_f)
        if dp_f is not None and dv_f is not None:
            h = Decimal("1e-25")
            p_plus = [
                [p_d[i][j] + h * dec(dp_f[i][j]) for j in range(len(p_d))]
                for i in range(len(p_d))
            ]
            p_minus = [
                [p_d[i][j] - h * dec(dp_f[i][j]) for j in range(len(p_d))]
                for i in range(len(p_d))
            ]
            if spec["horizon"] is None:
                vp_b, vp_e = clv_infinite_dec(p_plus, r_d, d_d, abs_idx)
                vm_b, vm_e = clv_infinite_dec(p_minus, r_d, d_d, abs_idx)
            else:
                vp_b, vp_e = clv_horizon_direct_series_dec(p_plus, r_d, d_d, spec["horizon"])
                vm_b, vm_e = clv_horizon_direct_series_dec(p_minus, r_d, d_d, spec["horizon"])
            vp = vp_b if spec["timing"] == "BeginningOfPeriod" else vp_e
            vm = vm_b if spec["timing"] == "BeginningOfPeriod" else vm_e
            dv_fd = [(vp[i] - vm[i]) / (Decimal(2) * h) for i in range(len(p_d))]
            for i in range(len(p_d)):
                scale = max(abs(dec(dv_f[i])), Decimal(1))
                err = abs(dec(dv_f[i]) - dv_fd[i])
                if err > Decimal("1e-20") * scale:
                    raise AssertionError(
                        f"Retention derivative mismatch in {name}[{i}]: exact={dec(dv_f[i])}, fd={dv_fd[i]}"
                    )

        tot_g_f = Fraction(0)
        tot_a_f = Fraction(0)
        tot_e_f = Fraction(0)
        fut_e_f = Fraction(0)
        d_ce_f = Fraction(0)
        c_breakdowns = []
        serialized_cohorts = []
        for c in spec["cohorts"]:
            t = c["period"]
            cnt_f = frac(c["count"])
            acq_f = frac(c["acquisition_cost"])
            df_f = Fraction(1) / ((Fraction(1) + d_f) ** t)
            if c["kind"] == "state":
                idx = c["state"]
                clv_f = v_f[idx]
                d_clv_f = dv_f[idx] if dv_f is not None else Fraction(0)
                serialized_cohorts.append(
                    {
                        "period": t,
                        "count": float(cnt_f),
                        "acquisition_cost": float(acq_f),
                        "kind": "state",
                        "state": idx,
                    }
                )
            elif c["kind"] == "dist":
                dist_f = [frac(x) for x in c["dist"]]
                clv_f = sum(dist_f[j] * v_f[j] for j in range(len(v_f)))
                d_clv_f = (
                    sum(dist_f[j] * dv_f[j] for j in range(len(v_f)))
                    if dv_f is not None
                    else Fraction(0)
                )
                serialized_cohorts.append(
                    {
                        "period": t,
                        "count": float(cnt_f),
                        "acquisition_cost": float(acq_f),
                        "kind": "dist",
                        "dist": [float(x) for x in dist_f],
                    }
                )
            else:
                clv_f = frac(c["clv"])
                d_clv_f = Fraction(0)
                serialized_cohorts.append(
                    {
                        "period": t,
                        "count": float(cnt_f),
                        "acquisition_cost": float(acq_f),
                        "kind": "direct",
                        "clv": float(clv_f),
                    }
                )
            dg_f = cnt_f * clv_f * df_f
            da_f = cnt_f * acq_f * df_f
            de_f = cnt_f * (clv_f - acq_f) * df_f
            tot_g_f += dg_f
            tot_a_f += da_f
            tot_e_f += de_f
            if t > 0:
                fut_e_f += de_f
            d_ce_f += cnt_f * d_clv_f * df_f
            c_breakdowns.append(
                {
                    "period": t,
                    "count": float(cnt_f),
                    "per_customer_clv": float(clv_f),
                    "acquisition_cost": float(acq_f),
                    "discount_factor": float(df_f),
                    "discounted_gross_value": float(dg_f),
                    "discounted_acquisition_cost": float(da_f),
                    "discounted_equity": float(de_f),
                }
            )

        cases.append(
            {
                "name": name,
                "mode": "markov",
                "p": [[float(x) for x in row] for row in p_f],
                "rewards": [float(x) for x in r_f],
                "discount_rate": float(d_f),
                "horizon": spec["horizon"],
                "timing": spec["timing"],
                "cohorts": serialized_cohorts,
                "expected": {
                    "total_equity": float(tot_e_f),
                    "total_discounted_gross_value": float(tot_g_f),
                    "total_discounted_acquisition_cost": float(tot_a_f),
                    "clv_elasticity": float(tot_g_f / tot_e_f),
                    "acquisition_cost_elasticity": float(-tot_a_f / tot_e_f),
                    "future_acquisition_elasticity": float(fut_e_f / tot_e_f),
                    "retention_elasticity": float(d_ce_f / tot_e_f) if dv_f is not None else None,
                    "cohorts": c_breakdowns,
                },
            }
        )

    return cases


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    out_path = repo_root / "tests" / "fixtures" / "markov_keys.json"
    payload = {
        "generator": "tools/reference/markov/generate_keys.py",
        "sources": [
            "Pfeifer and Carraway (2000), Journal of Interactive Marketing 14(2), 43-55",
            "Gupta, Lehmann, and Stuart (2004), Journal of Marketing Research 41(1), 7-18",
            "Rust, Lemon, and Zeithaml (2004, not opened), Journal of Marketing 68(1), 109-127",
        ],
        "data_origin": "Synthetic Markov transition matrices, reward vectors, and cohorts; no real customer data.",
        "clv_cases": build_clv_cases(),
        "distribution_cases": build_distribution_cases(),
        "estimation_cases": build_estimation_cases(),
        "equity_cases": build_equity_cases(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path.name}: "
        f"{len(payload['clv_cases'])} clv, "
        f"{len(payload['distribution_cases'])} distribution, "
        f"{len(payload['estimation_cases'])} estimation, "
        f"{len(payload['equity_cases'])} equity cases."
    )


if __name__ == "__main__":
    main()
