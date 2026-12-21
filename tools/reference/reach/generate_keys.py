#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for the spatial reach and competition module.

The routes below must agree to 1e-40, relative to the larger of the value and 1, before
emitting binary64 values. Each section names what its two routes cover; the rest has one
calculation:

  - Huff-model probabilistic spatial gravity, trade-area demand, and new-store impact, in this
    crate's formulas:
      Route 1: Exact rational arithmetic (Fraction) for integer exponents, or direct 80-digit
               Decimal power evaluation S_j^alpha * d_{ij}^(-beta) / sum_k (...).
      Route 2: 80-digit Decimal log-sum-exp softmax over u_{ij} = alpha * ln(S_j) - beta * ln(d_{ij}),
               plus exact IIA cannibalization D_i * P_before_{ij} * P_after_{i,new} cross-checked
               against direct before-minus-after demand differences.
      The probabilities and the cannibalized demand have two routes. Expected demands, market
      shares, cannibalization rates and source of volume are computed once from the route-2
      probabilities, with checks that demand is conserved and shares sum to 1.
  - Huff-model calibration by this crate's log-centering OLS:
      Route 1: Explicit full-matrix 80-digit Decimal OLS with I origin intercept dummies
               ln(P_{ij}) = mu_i + alpha * ln(S_j) - beta * ln(d_{ij}) + e_{ij}.
      Route 2: Nakanishi-Cooper log-centered 2x2 OLS with df = I * (J - 1) - 2.
      The coefficients, residual sum of squares, residual variance and covariance have two
      routes; R^2 and the standard errors are computed once from route 2.
  - Multiplicative Competitive Interaction (MCI), in this crate's formulation:
      Route 1: Explicit full-matrix 80-digit Decimal OLS of period-centered log shares on
               sum-to-zero effects-coded brand indicators and period-centered log instruments.
      Route 2: Doubly-centered Frisch-Waugh-Lovell KxK decomposition with analytical zero-sum
               brand intercepts and closed-form brand-intercept variance.
      The fitted coefficients, their standard errors and covariance, the residual sum of
      squares and the residual variance have two routes. R^2, mean shares, elasticities and
      predicted shares are computed once from route 2, with checks that elasticity rows and
      share-weighted columns sum to zero and predicted shares sum to 1.
  - Duplication of Purchase and brand diversion ratios, as this crate defines them:
      Route 1: Exact rational arithmetic (fractions.Fraction).
      Route 2: 80-digit Decimal arithmetic.

Sources (bibliographic references only; none of the three was opened):
  - D. L. Huff (1964, not opened), "Defining and Estimating a Trading Area", Journal of Marketing 28(3),
    34-38.
  - M. Nakanishi and L. G. Cooper (1974, not opened), "Parameter Estimation for a Multiplicative Competitive
    Interaction Model: Least Squares Approach", Journal of Marketing Research 11(3), 303-311.
  - G. J. Goodhardt, A. S. C. Ehrenberg, and C. Chatfield (1984, not opened), "The Dirichlet: A Comprehensive
    Model of Buying Behaviour", Journal of the Royal Statistical Society: Series A (General)
    147(5), 621-655.

Usage:
    python3 tools/reference/reach/generate_keys.py

Writes tests/fixtures/reach_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import decimal
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

decimal.getcontext().prec = 80

CROSS_CHECK_TOL = Decimal("1e-40")

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "reach_keys.json"


def dec(x: str | int | float | Fraction | Decimal) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(str(x))


def to_f64(x: Decimal | Fraction) -> float:
    return float(dec(x))


def assert_close_dec(a: Decimal | Fraction, b: Decimal | Fraction, label: str) -> None:
    da = dec(a)
    db = dec(b)
    scale = max(abs(da), abs(db), Decimal(1))
    err = abs(da - db)
    if err > CROSS_CHECK_TOL * scale:
        raise AssertionError(f"Dual-route mismatch for {label}: route1={da}, route2={db}, err={err}")


def assert_vec_close(v1: list, v2: list, label: str) -> None:
    if len(v1) != len(v2):
        raise AssertionError(f"Length mismatch for {label}: {len(v1)} vs {len(v2)}")
    for i, (a, b) in enumerate(zip(v1, v2)):
        assert_close_dec(a, b, f"{label}[{i}]")


def assert_mat_close(m1: list[list], m2: list[list], label: str) -> None:
    if len(m1) != len(m2):
        raise AssertionError(f"Row mismatch for {label}: {len(m1)} vs {len(m2)}")
    for i, (r1, r2) in enumerate(zip(m1, m2)):
        assert_vec_close(r1, r2, f"{label}[{i}]")


# ---------------------------------------------------------------------------
# 80-digit Decimal linear algebra helpers (independent solvers)
# ---------------------------------------------------------------------------


def invert_matrix_dec(a_in: list[list[Decimal]]) -> list[list[Decimal]]:
    """Gauss-Jordan matrix inversion with partial pivoting in 80-digit Decimal."""
    n = len(a_in)
    aug = [
        [a_in[i][j] for j in range(n)] + [Decimal(1) if i == j else Decimal(0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if aug[pivot_row][col] == 0:
            raise ValueError("Singular matrix in 80-digit Decimal inversion")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        piv = aug[col][col]
        aug[col] = [v / piv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def mat_mul_dec(a: list[list[Decimal]], b: list[list[Decimal]]) -> list[list[Decimal]]:
    rows = len(a)
    inner = len(b)
    cols = len(b[0])
    out = [[Decimal(0)] * cols for _ in range(rows)]
    for i in range(rows):
        for k in range(inner):
            aik = a[i][k]
            if aik != 0:
                for j in range(cols):
                    out[i][j] += aik * b[k][j]
    return out


def mat_vec_dec(a: list[list[Decimal]], x: list[Decimal]) -> list[Decimal]:
    return [sum((a[i][j] * x[j] for j in range(len(x))), Decimal(0)) for i in range(len(a))]


def transpose_dec(a: list[list[Decimal]]) -> list[list[Decimal]]:
    rows = len(a)
    cols = len(a[0])
    return [[a[r][c] for r in range(rows)] for c in range(cols)]


def ols_dec(x_mat: list[list[Decimal]], y_vec: list[Decimal]) -> tuple[list[Decimal], list[list[Decimal]], list[Decimal]]:
    """80-digit Decimal OLS via normal equations with Gauss-Jordan inverse."""
    xt = transpose_dec(x_mat)
    xtx = mat_mul_dec(xt, x_mat)
    xtx_inv = invert_matrix_dec(xtx)
    xty = mat_vec_dec(xt, y_vec)
    coef = mat_vec_dec(xtx_inv, xty)
    y_hat = mat_vec_dec(x_mat, coef)
    resid = [y_vec[i] - y_hat[i] for i in range(len(y_vec))]
    return coef, xtx_inv, resid


# ---------------------------------------------------------------------------
# 1. Huff model
# ---------------------------------------------------------------------------


def huff_probs_lse(
    attractiveness: list[Decimal],
    distances: list[list[Decimal]],
    alpha: Decimal,
    beta: Decimal,
) -> list[list[Decimal]]:
    ln_s = [s.ln() for s in attractiveness]
    probs: list[list[Decimal]] = []
    for row in distances:
        u = [alpha * ln_s[j] - beta * row[j].ln() for j in range(len(attractiveness))]
        m = max(u)
        w = [(val - m).exp() for val in u]
        total = sum(w, Decimal(0))
        probs.append([val / total for val in w])
    return probs


def huff_probs_direct(
    attractiveness: list[Decimal],
    distances: list[list[Decimal]],
    alpha: Decimal,
    beta: Decimal,
) -> list[list[Decimal]]:
    probs: list[list[Decimal]] = []
    for row in distances:
        # Scale distances by geometric mean or min to stay within Decimal exponent bounds
        # while still using direct power formula (S_j / S_0)^alpha * (d_ij / d_i0)^(-beta).
        s_ref = attractiveness[0]
        d_ref = min(row)
        w = [
            ((attractiveness[j] / s_ref) ** alpha) * ((row[j] / d_ref) ** (-beta))
            for j in range(len(attractiveness))
        ]
        total = sum(w, Decimal(0))
        probs.append([val / total for val in w])
    return probs


def huff_probs_exact_frac(
    attractiveness: list[Fraction],
    distances: list[list[Fraction]],
    alpha: int,
    beta: int,
) -> list[list[Fraction]]:
    probs: list[list[Fraction]] = []
    for row in distances:
        w = [(attractiveness[j] ** alpha) * (row[j] ** (-beta)) for j in range(len(attractiveness))]
        total = sum(w, Fraction(0))
        probs.append([val / total for val in w])
    return probs


def compute_huff_trade_area(
    attractiveness_s: list[str],
    distances_s: list[list[str]],
    demands_s: list[str],
    alpha_s: str,
    beta_s: str,
    name: str,
    exact_int_exponents: bool = False,
) -> dict:
    s_dec = [dec(v) for v in attractiveness_s]
    d_dec = [[dec(v) for v in row] for row in distances_s]
    dem_dec = [dec(v) for v in demands_s]
    alpha = dec(alpha_s)
    beta = dec(beta_s)

    p_lse = huff_probs_lse(s_dec, d_dec, alpha, beta)
    if exact_int_exponents:
        s_f = [Fraction(v) for v in attractiveness_s]
        d_f = [[Fraction(v) for v in row] for row in distances_s]
        p_alt = huff_probs_exact_frac(s_f, d_f, int(alpha_s), int(beta_s))
    else:
        p_alt = huff_probs_direct(s_dec, d_dec, alpha, beta)

    assert_mat_close(p_alt, p_lse, f"huff.{name}.probabilities")

    n_origins = len(d_dec)
    n_stores = len(s_dec)
    total_demand = sum(dem_dec, Decimal(0))
    expected_demand = [
        sum((dem_dec[i] * p_lse[i][j] for i in range(n_origins)), Decimal(0))
        for j in range(n_stores)
    ]
    assert_close_dec(sum(expected_demand, Decimal(0)), total_demand, f"huff.{name}.conservation")
    if total_demand > 0:
        market_shares = [e / total_demand for e in expected_demand]
        assert_close_dec(sum(market_shares, Decimal(0)), Decimal(1), f"huff.{name}.shares_sum")
    else:
        market_shares = [Decimal(0) for _ in range(n_stores)]

    return {
        "name": name,
        "attractiveness": [to_f64(v) for v in s_dec],
        "distances": [[to_f64(v) for v in row] for row in d_dec],
        "origin_demands": [to_f64(v) for v in dem_dec],
        "alpha": to_f64(alpha),
        "beta": to_f64(beta),
        "probabilities": [[to_f64(v) for v in row] for row in p_lse],
        "expected_demand": [to_f64(v) for v in expected_demand],
        "market_shares": [to_f64(v) for v in market_shares],
        "total_demand": to_f64(total_demand),
    }


def compute_new_store_impact(
    existing_s: list[str],
    existing_d: list[list[str]],
    demands_s: list[str],
    new_s: str,
    new_d: list[str],
    alpha_s: str,
    beta_s: str,
    name: str,
) -> dict:
    s_before = [dec(v) for v in existing_s]
    d_before = [[dec(v) for v in row] for row in existing_d]
    dem = [dec(v) for v in demands_s]
    ns = dec(new_s)
    nd = [dec(v) for v in new_d]
    alpha = dec(alpha_s)
    beta = dec(beta_s)

    s_after = s_before + [ns]
    d_after = [d_before[i] + [nd[i]] for i in range(len(d_before))]

    p_before = huff_probs_lse(s_before, d_before, alpha, beta)
    p_after = huff_probs_lse(s_after, d_after, alpha, beta)

    n_origins = len(d_before)
    n_existing = len(s_before)
    total_demand = sum(dem, Decimal(0))

    e_before = [
        sum((dem[i] * p_before[i][j] for i in range(n_origins)), Decimal(0))
        for j in range(n_existing)
    ]
    e_after = [
        sum((dem[i] * p_after[i][j] for i in range(n_origins)), Decimal(0))
        for j in range(n_existing + 1)
    ]

    # Route 1: direct subtraction e_before[j] - e_after[j]
    cannib_direct = [e_before[j] - e_after[j] for j in range(n_existing)]
    # Route 2: exact IIA product sum_i D_i * P_before_{ij} * P_after_{i,new}
    cannib_iia = [
        sum((dem[i] * p_before[i][j] * p_after[i][n_existing] for i in range(n_origins)), Decimal(0))
        for j in range(n_existing)
    ]
    assert_vec_close(cannib_direct, cannib_iia, f"new_store.{name}.cannibalized_demand")
    new_store_demand = e_after[n_existing]
    assert_close_dec(sum(cannib_iia, Decimal(0)), new_store_demand, f"new_store.{name}.conservation")

    shares_before = [e / total_demand for e in e_before] if total_demand > 0 else [Decimal(0)] * n_existing
    shares_after = [e / total_demand for e in e_after] if total_demand > 0 else [Decimal(0)] * (n_existing + 1)
    cannib_rates = [
        cannib_iia[j] / e_before[j] if e_before[j] > 0 else Decimal(0)
        for j in range(n_existing)
    ]
    sov = [
        cannib_iia[j] / new_store_demand if new_store_demand > 0 else Decimal(0)
        for j in range(n_existing)
    ]

    return {
        "name": name,
        "existing_attractiveness": [to_f64(v) for v in s_before],
        "existing_distances": [[to_f64(v) for v in row] for row in d_before],
        "origin_demands": [to_f64(v) for v in dem],
        "new_attractiveness": to_f64(ns),
        "new_distances": [to_f64(v) for v in nd],
        "alpha": to_f64(alpha),
        "beta": to_f64(beta),
        "before_expected_demand": [to_f64(v) for v in e_before],
        "before_market_shares": [to_f64(v) for v in shares_before],
        "after_expected_demand": [to_f64(v) for v in e_after],
        "after_market_shares": [to_f64(v) for v in shares_after],
        "new_store_demand": to_f64(new_store_demand),
        "new_store_share": to_f64(shares_after[n_existing]),
        "cannibalized_demand": [to_f64(v) for v in cannib_iia],
        "cannibalization_rates": [to_f64(v) for v in cannib_rates],
        "source_of_volume": [to_f64(v) for v in sov],
        "total_demand": to_f64(total_demand),
    }


def compute_fit_huff(
    attractiveness_s: list[str],
    distances_s: list[list[str]],
    shares_dec: list[list[Decimal]],
    name: str,
) -> dict:
    s_dec = [dec(v) for v in attractiveness_s]
    d_dec = [[dec(v) for v in row] for row in distances_s]
    n_origins = len(d_dec)
    n_stores = len(s_dec)
    df = n_origins * (n_stores - 1) - 2

    # Route 1: Full-matrix OLS with I origin intercept dummies:
    # ln(P_{ij}) = mu_i + alpha * ln(S_j) - beta * ln(d_{ij}) + e_{ij}
    x_full: list[list[Decimal]] = []
    y_full: list[Decimal] = []
    for i in range(n_origins):
        for j in range(n_stores):
            row = [Decimal(1) if k == i else Decimal(0) for k in range(n_origins)]
            row.append(s_dec[j].ln())
            row.append(-d_dec[i][j].ln())
            x_full.append(row)
            y_full.append(shares_dec[i][j].ln())
    coef_full, inv_full, resid_full = ols_dec(x_full, y_full)
    alpha_r1 = coef_full[n_origins]
    beta_r1 = coef_full[n_origins + 1]
    rss_r1 = sum((r * r for r in resid_full), Decimal(0))
    var_r1 = rss_r1 / Decimal(df)
    cov_r1 = [
        var_r1 * inv_full[n_origins][n_origins],
        var_r1 * inv_full[n_origins][n_origins + 1],
        var_r1 * inv_full[n_origins + 1][n_origins],
        var_r1 * inv_full[n_origins + 1][n_origins + 1],
    ]

    # Route 2: Nakanishi-Cooper log-centering OLS (2 parameters, no intercept)
    ln_s = [s.ln() for s in s_dec]
    mean_ln_s = sum(ln_s, Decimal(0)) / Decimal(n_stores)
    xc_s = [v - mean_ln_s for v in ln_s]

    x_centered: list[list[Decimal]] = []
    y_centered: list[Decimal] = []
    for i in range(n_origins):
        ln_p = [shares_dec[i][j].ln() for j in range(n_stores)]
        mean_ln_p = sum(ln_p, Decimal(0)) / Decimal(n_stores)
        ln_d = [d_dec[i][j].ln() for j in range(n_stores)]
        mean_ln_d = sum(ln_d, Decimal(0)) / Decimal(n_stores)
        for j in range(n_stores):
            y_centered.append(ln_p[j] - mean_ln_p)
            x_centered.append([xc_s[j], -(ln_d[j] - mean_ln_d)])

    coef_r2, inv_r2, resid_r2 = ols_dec(x_centered, y_centered)
    rss_r2 = sum((r * r for r in resid_r2), Decimal(0))
    tss_r2 = sum((y * y for y in y_centered), Decimal(0))
    var_r2 = rss_r2 / Decimal(df)
    cov_r2 = [
        var_r2 * inv_r2[0][0],
        var_r2 * inv_r2[0][1],
        var_r2 * inv_r2[1][0],
        var_r2 * inv_r2[1][1],
    ]
    r_squared = Decimal(1) - rss_r2 / tss_r2 if tss_r2 > 0 else Decimal(0)

    # Cross-check Route 1 vs Route 2 to 1e-40
    assert_close_dec(alpha_r1, coef_r2[0], f"fit_huff.{name}.alpha")
    assert_close_dec(beta_r1, coef_r2[1], f"fit_huff.{name}.beta")
    assert_close_dec(rss_r1, rss_r2, f"fit_huff.{name}.rss")
    assert_close_dec(var_r1, var_r2, f"fit_huff.{name}.residual_variance")
    assert_vec_close(cov_r1, cov_r2, f"fit_huff.{name}.covariance")

    alpha_se = cov_r2[0].sqrt()
    beta_se = cov_r2[3].sqrt()

    return {
        "name": name,
        "attractiveness": [to_f64(v) for v in s_dec],
        "distances": [[to_f64(v) for v in row] for row in d_dec],
        "observed_shares": [[to_f64(v) for v in row] for row in shares_dec],
        "alpha": to_f64(coef_r2[0]),
        "beta": to_f64(coef_r2[1]),
        "alpha_se": to_f64(alpha_se),
        "beta_se": to_f64(beta_se),
        "covariance": [to_f64(v) for v in cov_r2],
        "r_squared": to_f64(r_squared),
        "residual_variance": to_f64(var_r2),
        "df": df,
        "n_origins": n_origins,
        "n_stores": n_stores,
    }


# ---------------------------------------------------------------------------
# 2. MCI model
# ---------------------------------------------------------------------------


def predict_mci_dec(
    brand_intercepts: list[Decimal],
    beta: list[Decimal],
    instruments: list[list[Decimal]],
) -> list[Decimal]:
    n_brands = len(brand_intercepts)
    n_inst = len(beta)
    u = [
        brand_intercepts[i]
        + sum((beta[k] * instruments[i][k].ln() for k in range(n_inst)), Decimal(0))
        for i in range(n_brands)
    ]
    m = max(u)
    w = [(val - m).exp() for val in u]
    total = sum(w, Decimal(0))
    return [val / total for val in w]


def compute_mci_elasticities_dec(
    beta: list[Decimal], shares: list[Decimal]
) -> tuple[list[list[Decimal]], list[list[list[Decimal]]]]:
    n_brands = len(shares)
    n_inst = len(beta)
    own: list[list[Decimal]] = []
    mats: list[list[list[Decimal]]] = []
    for k in range(n_inst):
        bk = beta[k]
        own.append([bk * (Decimal(1) - shares[i]) for i in range(n_brands)])
        mat = []
        for j in range(n_brands):
            row = []
            for i in range(n_brands):
                if j == i:
                    row.append(bk * (Decimal(1) - shares[i]))
                else:
                    row.append(-bk * shares[i])
            mat.append(row)
        # Verify share-weighted column sum == 0 and row sum == 0
        for i in range(n_brands):
            col_sum = sum((shares[j] * mat[j][i] for j in range(n_brands)), Decimal(0))
            assert_close_dec(col_sum, Decimal(0), f"mci.elast_col_sum[{k}][{i}]")
        for j in range(n_brands):
            row_sum = sum(mat[j], Decimal(0))
            assert_close_dec(row_sum, Decimal(0), f"mci.elast_row_sum[{k}][{j}]")
        mats.append(mat)
    return own, mats


def compute_mci_case(
    periods_shares: list[list[Decimal]],
    periods_inst: list[list[list[Decimal]]],
    predict_inst: list[list[Decimal]],
    name: str,
) -> dict:
    n_periods = len(periods_shares)
    n_brands = len(periods_shares[0])
    n_inst = len(periods_inst[0][0])
    df = (n_brands - 1) * (n_periods - 1) - n_inst

    # Period-centered log shares y[t][i] and log instruments z[t][i][k]
    y_cent: list[list[Decimal]] = []
    z_cent: list[list[list[Decimal]]] = []
    for t in range(n_periods):
        ln_s = [periods_shares[t][i].ln() for i in range(n_brands)]
        mean_ln_s = sum(ln_s, Decimal(0)) / Decimal(n_brands)
        y_cent.append([v - mean_ln_s for v in ln_s])

        z_t = [[Decimal(0)] * n_inst for _ in range(n_brands)]
        for k in range(n_inst):
            ln_x = [periods_inst[t][i][k].ln() for i in range(n_brands)]
            mean_ln_x = sum(ln_x, Decimal(0)) / Decimal(n_brands)
            for i in range(n_brands):
                z_t[i][k] = ln_x[i] - mean_ln_x
        z_cent.append(z_t)

    # Route 1: Full-matrix OLS with sum-to-zero effects coding for brand intercepts (M - 1 cols)
    # and period-centered log instruments (K cols).
    x_full: list[list[Decimal]] = []
    y_full: list[Decimal] = []
    for t in range(n_periods):
        for i in range(n_brands):
            if i < n_brands - 1:
                brand_cols = [Decimal(1) if b == i else Decimal(0) for b in range(n_brands - 1)]
            else:
                brand_cols = [Decimal(-1) for _ in range(n_brands - 1)]
            x_full.append(brand_cols + z_cent[t][i])
            y_full.append(y_cent[t][i])

    coef_r1, inv_r1, resid_r1 = ols_dec(x_full, y_full)
    a_r1 = coef_r1[: n_brands - 1] + [-sum(coef_r1[: n_brands - 1], Decimal(0))]
    beta_r1 = coef_r1[n_brands - 1 :]
    rss_r1 = sum((r * r for r in resid_r1), Decimal(0))
    var_r1 = rss_r1 / Decimal(df)

    # Extract brand-intercept variances from inv_r1 (including last brand a_{M-1} = -sum a_0..M-2)
    a_var_r1 = [var_r1 * inv_r1[i][i] for i in range(n_brands - 1)]
    last_var_factor = Decimal(0)
    for r in range(n_brands - 1):
        for c in range(n_brands - 1):
            last_var_factor += inv_r1[r][c]
    a_var_r1.append(var_r1 * last_var_factor)
    a_se_r1 = [v.sqrt() for v in a_var_r1]

    beta_cov_r1 = [
        [var_r1 * inv_r1[n_brands - 1 + r][n_brands - 1 + c] for c in range(n_inst)]
        for r in range(n_inst)
    ]
    beta_se_r1 = [beta_cov_r1[k][k].sqrt() for k in range(n_inst)]

    # Route 2: Doubly-centered Frisch-Waugh-Lovell KxK OLS
    y_bar = [
        sum((y_cent[t][i] for t in range(n_periods)), Decimal(0)) / Decimal(n_periods)
        for i in range(n_brands)
    ]
    z_bar = [
        [
            sum((z_cent[t][i][k] for t in range(n_periods)), Decimal(0)) / Decimal(n_periods)
            for k in range(n_inst)
        ]
        for i in range(n_brands)
    ]

    z_tilde: list[list[Decimal]] = []
    y_tilde: list[Decimal] = []
    for t in range(n_periods):
        for i in range(n_brands):
            y_tilde.append(y_cent[t][i] - y_bar[i])
            z_tilde.append([z_cent[t][i][k] - z_bar[i][k] for k in range(n_inst)])

    beta_r2, b_mat, resid_r2 = ols_dec(z_tilde, y_tilde)
    a_r2 = [
        y_bar[i] - sum((beta_r2[k] * z_bar[i][k] for k in range(n_inst)), Decimal(0))
        for i in range(n_brands)
    ]
    rss_r2 = sum((r * r for r in resid_r2), Decimal(0))
    tss_r2 = sum((y_cent[t][i] ** 2 for t in range(n_periods) for i in range(n_brands)), Decimal(0))
    var_r2 = rss_r2 / Decimal(df)
    r_squared = Decimal(1) - rss_r2 / tss_r2 if tss_r2 > 0 else Decimal(0)

    beta_cov_r2 = [[var_r2 * b_mat[r][c] for c in range(n_inst)] for r in range(n_inst)]
    beta_se_r2 = [beta_cov_r2[k][k].sqrt() for k in range(n_inst)]
    a_se_r2 = []
    base_term = Decimal(n_brands - 1) / Decimal(n_brands * n_periods)
    for i in range(n_brands):
        quad = Decimal(0)
        for r in range(n_inst):
            for c in range(n_inst):
                quad += z_bar[i][r] * b_mat[r][c] * z_bar[i][c]
        a_se_r2.append((var_r2 * (base_term + quad)).sqrt())

    # Cross-check Route 1 vs Route 2 to 1e-40
    assert_vec_close(a_r1, a_r2, f"mci.{name}.brand_intercepts")
    assert_close_dec(sum(a_r2, Decimal(0)), Decimal(0), f"mci.{name}.intercept_zero_sum")
    assert_vec_close(a_se_r1, a_se_r2, f"mci.{name}.brand_intercept_se")
    assert_vec_close(beta_r1, beta_r2, f"mci.{name}.beta")
    assert_vec_close(beta_se_r1, beta_se_r2, f"mci.{name}.beta_se")
    assert_mat_close(beta_cov_r1, beta_cov_r2, f"mci.{name}.beta_covariance")
    assert_close_dec(rss_r1, rss_r2, f"mci.{name}.rss")
    assert_close_dec(var_r1, var_r2, f"mci.{name}.residual_variance")

    alpha_r2 = [v.exp() for v in a_r2]
    mean_shares = [
        sum((periods_shares[t][i] for t in range(n_periods)), Decimal(0)) / Decimal(n_periods)
        for i in range(n_brands)
    ]
    own_el, el_mats = compute_mci_elasticities_dec(beta_r2, mean_shares)
    predicted_shares = predict_mci_dec(a_r2, beta_r2, predict_inst)
    assert_close_dec(sum(predicted_shares, Decimal(0)), Decimal(1), f"mci.{name}.pred_sum")

    return {
        "name": name,
        "periods": [
            {
                "shares": [to_f64(v) for v in periods_shares[t]],
                "instruments": [[to_f64(v) for v in row] for row in periods_inst[t]],
            }
            for t in range(n_periods)
        ],
        "predict_instruments": [[to_f64(v) for v in row] for row in predict_inst],
        "brand_intercepts": [to_f64(v) for v in a_r2],
        "brand_attractiveness": [to_f64(v) for v in alpha_r2],
        "brand_intercept_se": [to_f64(v) for v in a_se_r2],
        "beta": [to_f64(v) for v in beta_r2],
        "beta_se": [to_f64(v) for v in beta_se_r2],
        "beta_covariance": [to_f64(v) for row in beta_cov_r2 for v in row],
        "r_squared": to_f64(r_squared),
        "residual_variance": to_f64(var_r2),
        "df": df,
        "n_brands": n_brands,
        "n_periods": n_periods,
        "n_instruments": n_inst,
        "mean_shares": [to_f64(v) for v in mean_shares],
        "own_elasticities": [[to_f64(v) for v in row] for row in own_el],
        "elasticity_matrices": [[[to_f64(v) for v in row] for row in mat] for mat in el_mats],
        "predicted_shares": [to_f64(v) for v in predicted_shares],
    }


# ---------------------------------------------------------------------------
# 3. Duplication of Purchase & Brand Diversion
# ---------------------------------------------------------------------------


def compute_dop_from_co_buyers(n_buyers: int, co_buyers: list[list[int]], name: str) -> dict:
    n_brands = len(co_buyers)
    brand_buyers = [co_buyers[i][i] for i in range(n_brands)]

    # Route 1: Exact Fraction arithmetic
    b_f = [Fraction(brand_buyers[i], n_buyers) for i in range(n_brands)]
    bij_f = [[Fraction(co_buyers[i][j], n_buyers) for j in range(n_brands)] for i in range(n_brands)]
    obs_dup_f = [
        [Fraction(co_buyers[i][j], brand_buyers[i]) for j in range(n_brands)]
        for i in range(n_brands)
    ]

    num_f = sum(bij_f[i][j] for i in range(n_brands) for j in range(n_brands) if i != j)
    den_f = sum(b_f[i] * b_f[j] for i in range(n_brands) for j in range(n_brands) if i != j)
    d_hat_f = num_f / den_f

    pair_sum_f = sum(
        bij_f[i][j] / (b_f[i] * b_f[j])
        for i in range(n_brands)
        for j in range(n_brands)
        if i != j
    )
    mean_pair_d_f = pair_sum_f / Fraction(n_brands * (n_brands - 1))

    exp_dup_f = [
        [Fraction(1) if i == j else d_hat_f * b_f[j] for j in range(n_brands)]
        for i in range(n_brands)
    ]
    part_f = [
        [obs_dup_f[i][j] - exp_dup_f[i][j] for j in range(n_brands)]
        for i in range(n_brands)
    ]

    div_f = []
    theo_div_f = []
    for i in range(n_brands):
        cross_sum = sum(co_buyers[i][k] for k in range(n_brands) if k != i)
        other_b = sum(brand_buyers[k] for k in range(n_brands) if k != i)
        div_row = []
        theo_row = []
        for j in range(n_brands):
            if i == j:
                div_row.append(Fraction(0))
                theo_row.append(Fraction(0))
            else:
                div_row.append(Fraction(co_buyers[i][j], cross_sum) if cross_sum > 0 else Fraction(0))
                theo_row.append(Fraction(brand_buyers[j], other_b))
        div_f.append(div_row)
        theo_div_f.append(theo_row)

    # Route 2: 80-digit Decimal arithmetic
    n_dec = Decimal(n_buyers)
    b_d = [Decimal(brand_buyers[i]) / n_dec for i in range(n_brands)]
    bij_d = [[Decimal(co_buyers[i][j]) / n_dec for j in range(n_brands)] for i in range(n_brands)]
    obs_dup_d = [[bij_d[i][j] / b_d[i] for j in range(n_brands)] for i in range(n_brands)]

    d_hat_d = (
        sum((bij_d[i][j] for i in range(n_brands) for j in range(n_brands) if i != j), Decimal(0))
        / sum((b_d[i] * b_d[j] for i in range(n_brands) for j in range(n_brands) if i != j), Decimal(0))
    )
    mean_pair_d_d = sum(
        (
            obs_dup_d[i][j] / b_d[j]
            for i in range(n_brands)
            for j in range(n_brands)
            if i != j
        ),
        Decimal(0),
    ) / Decimal(n_brands * (n_brands - 1))

    exp_dup_d = [
        [Decimal(1) if i == j else d_hat_d * b_d[j] for j in range(n_brands)]
        for i in range(n_brands)
    ]
    part_d = [
        [obs_dup_d[i][j] - exp_dup_d[i][j] for j in range(n_brands)]
        for i in range(n_brands)
    ]
    div_d = []
    theo_div_d = []
    for i in range(n_brands):
        row_d_sum = sum((obs_dup_d[i][k] for k in range(n_brands) if k != i), Decimal(0))
        other_b_sum = sum((b_d[k] for k in range(n_brands) if k != i), Decimal(0))
        div_d.append(
            [
                Decimal(0) if (i == j or row_d_sum == 0) else obs_dup_d[i][j] / row_d_sum
                for j in range(n_brands)
            ]
        )
        theo_div_d.append(
            [Decimal(0) if i == j else b_d[j] / other_b_sum for j in range(n_brands)]
        )

    # Cross-check Route 1 vs Route 2
    assert_vec_close(b_f, b_d, f"dop.{name}.penetrations")
    assert_mat_close(obs_dup_f, obs_dup_d, f"dop.{name}.observed_duplication")
    assert_close_dec(d_hat_f, d_hat_d, f"dop.{name}.duplication_coefficient")
    assert_close_dec(mean_pair_d_f, mean_pair_d_d, f"dop.{name}.mean_pair_d")
    assert_mat_close(exp_dup_f, exp_dup_d, f"dop.{name}.expected_duplication")
    assert_mat_close(part_f, part_d, f"dop.{name}.partition_matrix")
    assert_mat_close(div_f, div_d, f"dop.{name}.diversion_ratios")
    assert_mat_close(theo_div_f, theo_div_d, f"dop.{name}.theoretical_diversion_ratios")

    # Verify weighted partition sum identity: sum_{i != j} b_i * partition[i][j] == 0
    weighted_part = sum(
        b_f[i] * part_f[i][j] for i in range(n_brands) for j in range(n_brands) if i != j
    )
    assert weighted_part == 0, f"Weighted partition sum nonzero: {weighted_part}"

    return {
        "name": name,
        "n_buyers": n_buyers,
        "n_brands": n_brands,
        "brand_buyers": brand_buyers,
        "co_buyers": co_buyers,
        "penetrations": [to_f64(v) for v in b_f],
        "observed_duplication": [[to_f64(v) for v in row] for row in obs_dup_f],
        "duplication_coefficient": to_f64(d_hat_f),
        "mean_pair_duplication_coefficient": to_f64(mean_pair_d_f),
        "expected_duplication": [[to_f64(v) for v in row] for row in exp_dup_f],
        "partition_matrix": [[to_f64(v) for v in row] for row in part_f],
        "diversion_ratios": [[to_f64(v) for v in row] for row in div_f],
        "theoretical_diversion_ratios": [[to_f64(v) for v in row] for row in theo_div_f],
    }


def purchases_to_co_buyers(purchases: list[list[bool]]) -> list[list[int]]:
    n_brands = len(purchases[0])
    co = [[0] * n_brands for _ in range(n_brands)]
    for row in purchases:
        for i in range(n_brands):
            if row[i]:
                for j in range(n_brands):
                    if row[j]:
                        co[i][j] += 1
    return co


# ---------------------------------------------------------------------------
# Assemble synthetic datasets
# ---------------------------------------------------------------------------


def build_all_keys() -> dict:
    # 1. Huff trade area cases
    huff_cases = [
        compute_huff_trade_area(
            attractiveness_s=["100", "250", "160"],
            distances_s=[
                ["2", "5", "4"],
                ["6", "3", "2"],
                ["4", "4", "8"],
                ["10", "2", "5"],
            ],
            demands_s=["500", "800", "350", "650"],
            alpha_s="1",
            beta_s="2",
            name="integer_exponents_4x3",
            exact_int_exponents=True,
        ),
        compute_huff_trade_area(
            attractiveness_s=["120.5", "340.0", "85.25", "210.75"],
            distances_s=[
                ["1.5", "4.2", "2.1", "6.8"],
                ["3.7", "1.9", "5.4", "2.3"],
                ["8.0", "3.1", "1.2", "4.5"],
                ["2.4", "6.5", "3.8", "1.4"],
                ["5.1", "2.7", "4.9", "3.2"],
            ],
            demands_s=["1200.5", "950.0", "0.0", "1450.25", "610.0"],
            alpha_s="0.85",
            beta_s="1.65",
            name="fractional_exponents_5x4",
        ),
        compute_huff_trade_area(
            attractiveness_s=["1000000", "2500000", "1500000"],
            distances_s=[
                ["1000000000000", "1050000000000", "1200000000000"],
                ["1100000000000", "1000000000000", "1020000000000"],
            ],
            demands_s=["400", "600"],
            alpha_s="1.2",
            beta_s="50",
            name="extreme_distance_steep_decay",
        ),
        compute_huff_trade_area(
            attractiveness_s=["50", "200", "100"],
            distances_s=[
                ["10", "12", "11"],
                ["15", "10", "14"],
            ],
            demands_s=["300", "700"],
            alpha_s="1.0",
            beta_s="250.0",
            name="very_high_beta_250",
        ),
        compute_huff_trade_area(
            attractiveness_s=["40", "160", "90"],
            distances_s=[["3", "6", "9"], ["5", "2", "4"]],
            demands_s=["100", "200"],
            alpha_s="0",
            beta_s="1.5",
            name="zero_alpha_pure_distance",
        ),
        compute_huff_trade_area(
            attractiveness_s=["40", "160", "90"],
            distances_s=[["3", "6", "9"], ["5", "2", "4"]],
            demands_s=["100", "200"],
            alpha_s="1.2",
            beta_s="0",
            name="zero_beta_pure_attractiveness",
        ),
        compute_huff_trade_area(
            attractiveness_s=["250"],
            distances_s=[["3.5"], ["7.2"]],
            demands_s=["400", "600"],
            alpha_s="1.1",
            beta_s="1.8",
            name="single_store",
        ),
        compute_huff_trade_area(
            attractiveness_s=["100", "200"],
            distances_s=[["2", "4"], ["5", "3"]],
            demands_s=["0", "0"],
            alpha_s="1",
            beta_s="2",
            name="all_zero_demand",
            exact_int_exponents=True,
        ),
    ]

    # 2. Huff new-store entry & cannibalization cases
    new_store_cases = [
        compute_new_store_impact(
            existing_s=["100", "250", "160"],
            existing_d=[
                ["2", "5", "4"],
                ["6", "3", "2"],
                ["4", "4", "8"],
                ["10", "2", "5"],
            ],
            demands_s=["500", "800", "350", "650"],
            new_s="180",
            new_d=["2.5", "3.5", "3.0", "4.0"],
            alpha_s="1.0",
            beta_s="2.0",
            name="central_entry_4x3",
        ),
        compute_new_store_impact(
            existing_s=["500", "400", "300"],
            existing_d=[
                ["1.5", "4.0", "6.0"],
                ["3.5", "1.8", "5.0"],
                ["5.5", "3.2", "1.6"],
            ],
            demands_s=["1000", "1500", "1200"],
            new_s="0.001",
            new_d=["50.0", "60.0", "70.0"],
            alpha_s="1.0",
            beta_s="2.5",
            name="tiny_peripheral_entry_no_cancellation",
        ),
        compute_new_store_impact(
            existing_s=["80", "120"],
            existing_d=[["3.0", "5.0"], ["6.0", "2.0"], ["4.0", "4.0"]],
            demands_s=["250", "350", "400"],
            new_s="600",
            new_d=["1.5", "2.5", "1.2"],
            alpha_s="0.9",
            beta_s="1.75",
            name="dominant_flagship_entry",
        ),
    ]

    # 3. Huff calibration (fit_huff) cases
    # Case 3a: Exact noiseless recovery
    s_3a = ["100", "240", "150", "320"]
    d_3a = [
        ["1.8", "4.5", "3.2", "6.1"],
        ["4.1", "2.0", "5.3", "3.4"],
        ["3.0", "5.8", "1.6", "4.9"],
        ["6.2", "3.1", "4.4", "1.9"],
        ["2.5", "2.9", "3.7", "5.0"],
    ]
    p_3a = huff_probs_lse([dec(v) for v in s_3a], [[dec(v) for v in r] for r in d_3a], dec("1.15"), dec("2.35"))

    # Case 3b: Noisy synthetic shares (exact log-normal multiplicative perturbations)
    s_3b = ["80", "200", "130", "310"]
    d_3b = [
        ["1.5", "3.8", "2.7", "5.9"],
        ["4.4", "1.7", "5.1", "2.8"],
        ["2.9", "5.2", "1.4", "4.6"],
        ["5.8", "2.9", "4.1", "1.6"],
        ["2.1", "3.3", "3.9", "4.8"],
        ["3.6", "2.4", "2.2", "3.5"],
    ]
    noise_3b = [
        ["0.06", "-0.04", "0.03", "-0.05"],
        ["-0.05", "0.08", "-0.02", "-0.01"],
        ["0.02", "-0.07", "0.09", "-0.04"],
        ["-0.03", "0.01", "-0.06", "0.08"],
        ["0.07", "0.02", "-0.08", "-0.01"],
        ["-0.04", "-0.03", "0.05", "0.02"],
    ]
    p_3b_raw = huff_probs_lse([dec(v) for v in s_3b], [[dec(v) for v in r] for r in d_3b], dec("0.92"), dec("1.84"))
    p_3b = []
    for i in range(len(d_3b)):
        w = [p_3b_raw[i][j] * dec(noise_3b[i][j]).exp() for j in range(len(s_3b))]
        tot = sum(w, Decimal(0))
        p_3b.append([v / tot for v in w])

    # Case 3c: Minimal df = 1 (3 origins x 2 stores -> 3*(2-1) - 2 = 1)
    s_3c = ["120", "280"]
    d_3c = [["2.0", "5.0"], ["4.5", "2.5"], ["3.0", "3.5"]]
    p_3c = [
        [dec("0.62"), dec("0.38")],
        [dec("0.21"), dec("0.79")],
        [dec("0.34"), dec("0.66")],
    ]

    fit_huff_cases = [
        compute_fit_huff(s_3a, d_3a, p_3a, "exact_noiseless_5x4"),
        compute_fit_huff(s_3b, d_3b, p_3b, "noisy_synthetic_6x4"),
        compute_fit_huff(s_3c, d_3c, p_3c, "minimal_df1_3x2"),
    ]

    # 4. MCI cases
    # Case 4a: Exact noiseless 4 brands x 6 periods x 2 instruments
    true_a_4a = [dec("0.35"), dec("-0.10"), dec("0.20"), dec("-0.45")]
    true_b_4a = [dec("-1.85"), dec("0.62")]
    inst_4a_raw = [
        [["1.00", "20"], ["1.10", "15"], ["0.95", "25"], ["1.20", "12"]],
        [["1.05", "22"], ["1.00", "18"], ["0.98", "21"], ["1.15", "16"]],
        [["0.92", "28"], ["1.12", "14"], ["1.02", "19"], ["1.18", "15"]],
        [["1.08", "18"], ["0.96", "26"], ["1.00", "22"], ["1.05", "20"]],
        [["0.98", "24"], ["1.04", "20"], ["0.90", "30"], ["1.22", "11"]],
        [["1.03", "21"], ["1.08", "17"], ["1.04", "18"], ["1.02", "24"]],
    ]
    inst_4a = [[[dec(v) for v in row] for row in period] for period in inst_4a_raw]
    shares_4a = [predict_mci_dec(true_a_4a, true_b_4a, p) for p in inst_4a]
    pred_inst_4a = [[dec(v) for v in row] for row in [["0.97", "26"], ["1.05", "19"], ["1.01", "23"], ["1.14", "14"]]]

    # Case 4b: Noisy 4 brands x 8 periods x 3 instruments (price, promo, distribution)
    true_a_4b = [dec("0.42"), dec("0.11"), dec("-0.18"), dec("-0.35")]
    true_b_4b = [dec("-2.10"), dec("0.55"), dec("0.88")]
    inst_4b_raw = [
        [["1.00", "1.2", "0.85"], ["1.08", "1.0", "0.78"], ["0.94", "1.4", "0.70"], ["0.88", "0.9", "0.62"]],
        [["1.04", "1.0", "0.86"], ["1.02", "1.5", "0.80"], ["0.96", "1.1", "0.71"], ["0.91", "1.3", "0.65"]],
        [["0.95", "1.6", "0.84"], ["1.10", "0.9", "0.77"], ["0.92", "1.2", "0.74"], ["0.86", "1.1", "0.60"]],
        [["1.06", "1.1", "0.88"], ["0.99", "1.4", "0.82"], ["0.98", "1.0", "0.69"], ["0.90", "1.6", "0.66"]],
        [["0.98", "1.3", "0.85"], ["1.05", "1.2", "0.79"], ["0.91", "1.7", "0.73"], ["0.93", "0.8", "0.61"]],
        [["1.02", "0.9", "0.87"], ["1.01", "1.3", "0.81"], ["0.97", "1.3", "0.72"], ["0.85", "1.5", "0.68"]],
        [["0.96", "1.5", "0.89"], ["1.07", "1.1", "0.76"], ["0.95", "1.0", "0.75"], ["0.89", "1.2", "0.64"]],
        [["1.03", "1.2", "0.84"], ["1.00", "1.6", "0.83"], ["0.93", "1.5", "0.70"], ["0.92", "1.0", "0.63"]],
    ]
    noise_4b = [
        ["0.04", "-0.03", "0.02", "-0.03"],
        ["-0.05", "0.04", "-0.01", "0.02"],
        ["0.03", "-0.06", "0.05", "-0.02"],
        ["-0.02", "0.03", "-0.04", "0.03"],
        ["0.06", "-0.02", "-0.03", "-0.01"],
        ["-0.03", "0.05", "0.01", "-0.03"],
        ["0.02", "-0.04", "0.03", "-0.01"],
        ["-0.05", "0.03", "-0.03", "0.05"],
    ]
    inst_4b = [[[dec(v) for v in row] for row in period] for period in inst_4b_raw]
    shares_4b = []
    for t in range(len(inst_4b)):
        base = predict_mci_dec(true_a_4b, true_b_4b, inst_4b[t])
        w = [base[i] * dec(noise_4b[t][i]).exp() for i in range(4)]
        tot = sum(w, Decimal(0))
        shares_4b.append([v / tot for v in w])
    pred_inst_4b = [
        [dec(v) for v in row]
        for row in [
            ["0.99", "1.4", "0.87"],
            ["1.03", "1.2", "0.80"],
            ["0.94", "1.3", "0.73"],
            ["0.87", "1.1", "0.65"],
        ]
    ]

    # Case 4c: Minimal df = 1 (3 brands x 2 periods x 1 instrument -> (3-1)*(2-1) - 1 = 1)
    shares_4c = [
        [dec("0.45"), dec("0.35"), dec("0.20")],
        [dec("0.38"), dec("0.40"), dec("0.22")],
    ]
    inst_4c = [
        [[dec("1.0")], [dec("1.2")], [dec("1.5")]],
        [[dec("1.25")], [dec("1.05")], [dec("1.4")]],
    ]
    pred_inst_4c = [[dec("1.1")], [dec("1.1")], [dec("1.3")]]

    mci_cases = [
        compute_mci_case(shares_4a, inst_4a, pred_inst_4a, "exact_noiseless_4x6x2"),
        compute_mci_case(shares_4b, inst_4b, pred_inst_4b, "noisy_panel_4x8x3"),
        compute_mci_case(shares_4c, inst_4c, pred_inst_4c, "minimal_df1_3x2x1"),
    ]

    # Standalone extreme-scale predict_mci case
    ext_a = [dec("0.5"), dec("-0.2"), dec("-0.3")]
    ext_b = [dec("15.0"), dec("-12.0")]
    ext_inst = [
        [dec("1000000000"), dec("500000000")],
        [dec("1050000000"), dec("520000000")],
        [dec("980000000"), dec("490000000")],
    ]
    ext_pred = predict_mci_dec(ext_a, ext_b, ext_inst)
    mci_predict_extreme = {
        "name": "extreme_scale_predict_mci",
        "brand_intercepts": [to_f64(v) for v in ext_a],
        "beta": [to_f64(v) for v in ext_b],
        "instruments": [[to_f64(v) for v in row] for row in ext_inst],
        "predicted_shares": [to_f64(v) for v in ext_pred],
    }

    # 5. Duplication of Purchase & Diversion Ratio cases
    # Case 5a: 40 synthetic buyers x 4 brands with two clear sub-market clusters: (0, 1) and (2, 3)
    purchases_5a: list[list[bool]] = (
        # Cluster A (brands 0 and 1 co-buyers): 10 buyers
        [[True, True, False, False]] * 10
        # Sole brand 0: 5 buyers
        + [[True, False, False, False]] * 5
        # Sole brand 1: 3 buyers
        + [[False, True, False, False]] * 3
        # Cluster B (brands 2 and 3 co-buyers): 9 buyers
        + [[False, False, True, True]] * 9
        # Sole brand 2: 4 buyers
        + [[False, False, True, False]] * 4
        # Sole brand 3: 3 buyers
        + [[False, False, False, True]] * 3
        # Cross-cluster buyers: 4 buyers
        + [[True, False, True, False]] * 2
        + [[False, True, False, True]] * 1
        + [[True, True, True, False]] * 1
        # Non-buyers in panel: 2 buyers
        + [[False, False, False, False]] * 2
    )
    assert len(purchases_5a) == 40
    co_5a = purchases_to_co_buyers(purchases_5a)
    dop_5a = compute_dop_from_co_buyers(len(purchases_5a), co_5a, "partitioned_panel_40x4")
    dop_5a["purchases"] = purchases_5a

    # Case 5b: Exact Duplication-of-Purchase law (D_hat == 1.25 exactly, partition_matrix == 0)
    # N = 1000, b = [0.40, 0.30, 0.20, 0.16] -> n = [400, 300, 200, 160]
    # n_{ij} = 1.25 * n_i * n_j / 1000 (all exact integers!)
    # (0,1): 150, (0,2): 100, (0,3): 80, (1,2): 75, (1,3): 60, (2,3): 40
    co_5b = [
        [400, 150, 100, 80],
        [150, 300, 75, 60],
        [100, 75, 200, 40],
        [80, 60, 40, 160],
    ]
    dop_5b = compute_dop_from_co_buyers(1000, co_5b, "exact_dop_law_1000x4")

    # Case 5c: Zero overlap (all sole buyers)
    purchases_5c: list[list[bool]] = (
        [[True, False, False]] * 8
        + [[False, True, False]] * 6
        + [[False, False, True]] * 4
        + [[False, False, False]] * 2
    )
    co_5c = purchases_to_co_buyers(purchases_5c)
    dop_5c = compute_dop_from_co_buyers(len(purchases_5c), co_5c, "zero_overlap_sole_buyers")
    dop_5c["purchases"] = purchases_5c

    # Case 5d: Full overlap (all buyers buy all brands)
    purchases_5d: list[list[bool]] = [[True, True, True]] * 10
    co_5d = purchases_to_co_buyers(purchases_5d)
    dop_5d = compute_dop_from_co_buyers(len(purchases_5d), co_5d, "full_overlap_10x3")
    dop_5d["purchases"] = purchases_5d

    dop_cases = [dop_5a, dop_5b, dop_5c, dop_5d]

    return {
        "huff_cases": huff_cases,
        "new_store_cases": new_store_cases,
        "fit_huff_cases": fit_huff_cases,
        "mci_cases": mci_cases,
        "mci_predict_extreme": mci_predict_extreme,
        "dop_cases": dop_cases,
    }


def main() -> None:
    keys = build_all_keys()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(keys, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(ROOT)} successfully.")


if __name__ == "__main__":
    main()
