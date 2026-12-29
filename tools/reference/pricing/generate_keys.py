#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for the pricing analytics module.

Most answers are computed by two routes in pure Python that must agree, relative to the larger
of the value and 1, to 1e-40 (1e-35 for p-values) before emitting binary64 values to
tests/fixtures/pricing_keys.json. The answers with one calculation are listed at the end.

  Route 1 (80-digit Decimal):
    - Centered closed-form least squares for log-log elasticity and linear demand, and
      centered normal equations solved by Cholesky factorization for multi-product
      cross-price elasticity, with their standard errors.
    - Regularized incomplete beta continued fraction for two-sided Student's t p-values.
    - Decimal evaluation of the Lerner optimal price, the Van Westendorp intersections, and
      Gabor-Granger revenue, profit, midpoint arc elasticities, and PAVA isotonic demand.

  Route 2:
    - Exact rational arithmetic (fractions.Fraction) for the Lerner optimal price, the
      linear-demand slope, intercept and revenue-maximizing price, the Van Westendorp
      intersections, and the Gabor-Granger metrics above.
    - 80-digit Householder QR decomposition for the coefficients and standard errors of the
      log-log, linear-demand and cross-price fits.
    - The finite trigonometric/algebraic sum for the Student's t tail at integer degrees of
      freedom, at 80 digits.

  One calculation: R^2 and the residual standard error; the log-log optimal prices and
  predictions (route 1); the linear-demand predictions, point elasticities and
  profit-maximizing prices, the Van Westendorp curves, and the Gabor-Granger maximizing
  indices (exact rationals).

Sources (a work marked "not opened" is a bibliographic reference only):
  - A. P. Lerner (1934, not opened), "The Concept of Monopoly and the Measurement of Monopoly Power",
    Review of Economic Studies 1(3), 157-175.
  - A. Gabor and C. W. J. Granger (1966), "Price as an Indicator of Quality: Report on
    an Enquiry", Economica 33(129), 43-70.
  - P. H. van Westendorp (1976, not opened), "NSS-Price Sensitivity Meter (PSM): A New Approach to
    Study Consumer Perception of Price", ESOMAR Congress.
  - D. Kloss and M. Kunter (2016), "The Van Westendorp Price-Sensitivity Meter as a direct
    measure of willingness-to-pay", European Journal of Management 16(2), 45-54 (manuscript
    pp. 2-3: which curves cross at PMC, PME, OPP and IDP). Ties, interpolation, flat crossings
    and the step-curve fallback are conventions of src/pricing.rs.

Usage:
    python3 tools/reference/pricing/generate_keys.py

Writes tests/fixtures/pricing_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import decimal
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

decimal.getcontext().prec = 80

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "pricing_keys.json"

CROSS_CHECK_TOL = Decimal("1e-40")
PVAL_CHECK_TOL = Decimal("1e-35")


def dec(x: str | int | float | Fraction | Decimal) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(str(x))


def frac(x: str | int | Fraction) -> Fraction:
    if isinstance(x, Fraction):
        return x
    return Fraction(x)


def to_f64(x: Decimal | Fraction) -> float:
    if isinstance(x, Fraction):
        return float(x)
    return float(x)


def assert_close(a: Decimal, b: Decimal, label: str, tol: Decimal = CROSS_CHECK_TOL) -> None:
    diff = abs(a - b)
    scale = max(Decimal(1), abs(a), abs(b))
    if diff > tol * scale:
        raise AssertionError(
            f"Dual-route mismatch for {label}: route1={a}, route2={b}, diff={diff}"
        )


def compute_pi() -> Decimal:
    """Chudnovsky-free Machin formula for pi to 80 digits."""
    def arctan_inv(k: int) -> Decimal:
        inv_k = Decimal(1) / Decimal(k)
        inv_k2 = inv_k * inv_k
        term = inv_k
        total = term
        n = 1
        while True:
            term = -term * inv_k2
            contrib = term / Decimal(2 * n + 1)
            if abs(contrib) < Decimal("1e-85"):
                break
            total += contrib
            n += 1
        return total

    return Decimal(4) * (Decimal(4) * arctan_inv(5) - arctan_inv(239))


PI_DEC = compute_pi()


def dec_arctan(x: Decimal) -> Decimal:
    """80-digit arctan(x) for x >= 0 via argument reduction and Taylor series."""
    if x == 0:
        return Decimal(0)
    if x > 1:
        return PI_DEC / Decimal(2) - dec_arctan(Decimal(1) / x)
    # Reduce via tan(theta/2) = x / (1 + sqrt(1 + x^2)) three times so |y| < 0.13
    y = x
    factor = Decimal(1)
    for _ in range(4):
        y = y / (Decimal(1) + (Decimal(1) + y * y).sqrt())
        factor *= Decimal(2)
    y2 = y * y
    term = y
    total = term
    n = 1
    while True:
        term = -term * y2
        contrib = term / Decimal(2 * n + 1)
        if abs(contrib) < Decimal("1e-85"):
            break
        total += contrib
        n += 1
    return factor * total


def dec_ln_beta_half(df: int) -> Decimal:
    """Exact 80-digit ln(B(df / 2, 1 / 2)) via exact half-integer recurrence."""
    if df % 2 == 1:
        val = PI_DEC.ln()
        k = 1
    else:
        val = Decimal(2).ln()
        k = 2
    while k < df:
        val += (Decimal(k) / Decimal(k + 1)).ln()
        k += 2
    return val


def dec_beta_cf(a: Decimal, b: Decimal, x: Decimal) -> Decimal:
    """80-digit regularized incomplete beta I_x(a, b) via modified Lentz CF."""
    if x == 0:
        return Decimal(0)
    if x == 1:
        return Decimal(1)
    if x > (a + Decimal(1)) / (a + b + Decimal(2)):
        return Decimal(1) - dec_beta_cf(b, a, Decimal(1) - x)

    # ln B(a, b) where one of (a, b) is 0.5 and the other is df / 2
    if b == Decimal("0.5"):
        df = int(a * Decimal(2))
    else:
        df = int(b * Decimal(2))
    ln_b = dec_ln_beta_half(df)
    front = (a * x.ln() + b * (Decimal(1) - x).ln() - ln_b).exp()

    c = Decimal(1)
    d = Decimal(1) / (Decimal(1) - ((a + b) / (a + Decimal(1))) * x)
    h = d
    for m in range(1, 5000):
        md = Decimal(m)
        even = (md * (b - md) * x) / ((a + Decimal(2) * md - Decimal(1)) * (a + Decimal(2) * md))
        odd = (
            -(a + md)
            * (a + b + md)
            * x
            / ((a + Decimal(2) * md) * (a + Decimal(2) * md + Decimal(1)))
        )
        for term in (even, odd):
            d = Decimal(1) / (Decimal(1) + term * d)
            c = Decimal(1) + term / c
            delta = c * d
            h *= delta
            if abs(delta - Decimal(1)) < Decimal("1e-72"):
                return front * h / a
    raise RuntimeError("Incomplete beta continued fraction did not converge")


def dec_student_t_p_route1(t_val: Decimal, df: int) -> Decimal:
    """Route 1: Two-sided Student's t p-value via incomplete beta continued fraction."""
    if t_val == 0:
        return Decimal(1)
    t_abs = abs(t_val)
    df_d = Decimal(df)
    u = df_d / (df_d + t_abs * t_abs)
    return dec_beta_cf(df_d / Decimal(2), Decimal("0.5"), u)


def dec_student_t_p_route2(t_val: Decimal, df: int) -> Decimal:
    """Route 2: finite trigonometric/algebraic closed form for Student's t CDF, at 80 digits.

    For integer degrees of freedom df, the two-sided Student's t tail admits an exact
    finite sum in terms of cos(theta) = sqrt(df / (df + t^2)) and sin(theta) = |t| / sqrt(df + t^2).
    """
    if t_val == 0:
        return Decimal(1)
    t_abs = abs(t_val)
    df_d = Decimal(df)
    r = t_abs / df_d.sqrt()
    denom = Decimal(1) + r * r
    cos_t = Decimal(1) / denom.sqrt()
    sin_t = r / denom.sqrt()
    cos2 = Decimal(1) / denom

    if df % 2 == 1:
        # Odd df: A(t | df) = (2 / pi) * (theta + sin(theta)*cos(theta) * sum_{j=0}^{(df-3)/2} c_j cos^{2j}(theta))
        theta = dec_arctan(r)
        if df == 1:
            a_val = (Decimal(2) / PI_DEC) * theta
        else:
            term = Decimal(1)
            s = term
            for j in range(1, (df - 1) // 2):
                term *= (Decimal(2 * j) / Decimal(2 * j + 1)) * cos2
                s += term
            a_val = (Decimal(2) / PI_DEC) * (theta + sin_t * cos_t * s)
    else:
        # Even df: A(t | df) = sin(theta) * sum_{j=0}^{(df-2)/2} d_j cos^{2j}(theta)
        term = Decimal(1)
        s = term
        for j in range(1, df // 2):
            term *= (Decimal(2 * j - 1) / Decimal(2 * j)) * cos2
            s += term
        a_val = sin_t * s

    p = Decimal(1) - a_val
    return max(Decimal(0), p)


def student_t_p_verified(t_val: Decimal, df: int, label: str) -> Decimal:
    p1 = dec_student_t_p_route1(t_val, df)
    p2 = dec_student_t_p_route2(t_val, df)
    assert_close(p1, p2, f"{label}_p_value", tol=PVAL_CHECK_TOL)
    return p1


# ---------------------------------------------------------------------------
# Linear algebra helpers (80-digit Decimal Cholesky + Householder QR)
# ---------------------------------------------------------------------------


def cholesky_solve_and_inv_dec(a: list[list[Decimal]], rhs: list[Decimal]) -> tuple[list[Decimal], list[list[Decimal]]]:
    n = len(a)
    l_mat = [[Decimal(0)] * n for _ in range(n)]
    for j in range(n):
        s = a[j][j] - sum(l_mat[j][k] * l_mat[j][k] for k in range(j))
        l_mat[j][j] = s.sqrt()
        for i in range(j + 1, n):
            s = a[i][j] - sum(l_mat[i][k] * l_mat[j][k] for k in range(j))
            l_mat[i][j] = s / l_mat[j][j]

    def solve_vec(b: list[Decimal]) -> list[Decimal]:
        y = [Decimal(0)] * n
        for i in range(n):
            y[i] = (b[i] - sum(l_mat[i][k] * y[k] for k in range(i))) / l_mat[i][i]
        x = [Decimal(0)] * n
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - sum(l_mat[k][i] * x[k] for k in range(i + 1, n))) / l_mat[i][i]
        return x

    sol = solve_vec(rhs)
    inv_cols = [solve_vec([Decimal(1 if i == j else 0) for i in range(n)]) for j in range(n)]
    inv = [[inv_cols[c][r] for c in range(n)] for r in range(n)]
    return sol, inv


def householder_qr_ols_dec(x_rows: list[list[Decimal]], y: list[Decimal]) -> tuple[list[Decimal], list[list[Decimal]]]:
    """Independent Route 2: Householder QR least squares on full design matrix X."""
    n = len(x_rows)
    p = len(x_rows[0])
    r_mat = [row[:] for row in x_rows]
    qty = y[:]

    for k in range(p):
        norm2 = sum(r_mat[i][k] * r_mat[i][k] for i in range(k, n))
        norm = norm2.sqrt()
        alpha = -norm if r_mat[k][k] >= 0 else norm
        v = [Decimal(0)] * (n - k)
        v[0] = r_mat[k][k] - alpha
        for i in range(k + 1, n):
            v[i - k] = r_mat[i][k]
        v_norm2 = sum(vi * vi for vi in v)
        if v_norm2 == 0:
            continue
        beta = Decimal(2) / v_norm2
        for j in range(k, p):
            dot = sum(v[i - k] * r_mat[i][j] for i in range(k, n))
            for i in range(k, n):
                r_mat[i][j] -= beta * dot * v[i - k]
        dot_y = sum(v[i - k] * qty[i] for i in range(k, n))
        for i in range(k, n):
            qty[i] -= beta * dot_y * v[i - k]

    # Back-substitution for beta
    coef = [Decimal(0)] * p
    for i in range(p - 1, -1, -1):
        coef[i] = (qty[i] - sum(r_mat[i][j] * coef[j] for j in range(i + 1, p))) / r_mat[i][i]

    # R^{-1} then (X' X)^{-1} = R^{-1} R^{-T}
    r_inv = [[Decimal(0)] * p for _ in range(p)]
    for col in range(p):
        for i in range(col, -1, -1):
            rhs_val = Decimal(1) if i == col else Decimal(0)
            r_inv[i][col] = (rhs_val - sum(r_mat[i][j] * r_inv[j][col] for j in range(i + 1, p))) / r_mat[i][i]

    xtx_inv = [
        [sum(r_inv[i][k] * r_inv[j][k] for k in range(p)) for j in range(p)]
        for i in range(p)
    ]
    return coef, xtx_inv


# ---------------------------------------------------------------------------
# 1. Lerner optimal price
# ---------------------------------------------------------------------------


def build_lerner_cases() -> list[dict]:
    raw = [
        ("standard_elastic", "10", "-2.5"),
        ("highly_elastic", "45", "-8"),
        ("barely_elastic", "12", "-1.05"),
        ("near_unit_elastic", "10", "-1.0001"),
        ("very_elastic", "250", "-50"),
        ("small_cost", "0.05", "-1.8"),
    ]
    out = []
    for name, c_s, eps_s in raw:
        # Route 1: Decimal
        c_d, eps_d = dec(c_s), dec(eps_s)
        p_d = c_d / (Decimal(1) + Decimal(1) / eps_d)
        # Route 2: exact Fraction
        c_f, eps_f = frac(c_s), frac(eps_s)
        p_f = c_f * eps_f / (eps_f + Fraction(1))
        assert_close(p_d, dec(p_f), f"lerner_{name}")
        # Verify Lerner identity (p* - c) / p* == -1 / eps
        assert (p_f - c_f) / p_f == Fraction(-1) / eps_f
        out.append(
            {
                "name": name,
                "unit_cost": to_f64(c_f),
                "elasticity": to_f64(eps_f),
                "optimal_price": to_f64(p_f),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 2. Simple OLS (constant elasticity and linear demand)
# ---------------------------------------------------------------------------


def simple_ols_dual_dec(x: list[Decimal], y: list[Decimal], label: str) -> dict:
    n = len(x)
    df = n - 2
    n_d = Decimal(n)
    x_mean = sum(x) / n_d
    y_mean = sum(y) / n_d
    xc = [xi - x_mean for xi in x]
    yc = [yi - y_mean for yi in y]

    sxx = sum(v * v for v in xc)
    sxy = sum(a * b for a, b in zip(xc, yc))
    syy = sum(v * v for v in yc)
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    resids = [yci - slope * xci for xci, yci in zip(xc, yc)]
    rss = sum(r * r for r in resids)
    r_squared = Decimal(1) - rss / syy if syy > 0 else Decimal(0)
    s2 = rss / Decimal(df)
    rse = s2.sqrt()
    slope_se = (s2 / sxx).sqrt()
    intercept_se = (s2 * (Decimal(1) / n_d + (x_mean * x_mean) / sxx)).sqrt()

    # Route 2: Householder QR on [1, x]
    design = [[Decimal(1), xi] for xi in x]
    coef_qr, xtx_inv_qr = householder_qr_ols_dec(design, y)
    assert_close(intercept, coef_qr[0], f"{label}_intercept_qr")
    assert_close(slope, coef_qr[1], f"{label}_slope_qr")
    assert_close(intercept_se, (s2 * xtx_inv_qr[0][0]).sqrt(), f"{label}_intercept_se_qr")
    assert_close(slope_se, (s2 * xtx_inv_qr[1][1]).sqrt(), f"{label}_slope_se_qr")

    if slope_se > 0:
        slope_t = slope / slope_se
        slope_p = student_t_p_verified(slope_t, df, f"{label}_slope")
    elif slope == 0:
        slope_t = Decimal(0)
        slope_p = Decimal(1)
    else:
        slope_t = Decimal("Infinity") if slope > 0 else Decimal("-Infinity")
        slope_p = Decimal(0)

    if intercept_se > 0:
        intercept_t = intercept / intercept_se
        intercept_p = student_t_p_verified(intercept_t, df, f"{label}_intercept")
    elif intercept == 0:
        intercept_t = Decimal(0)
        intercept_p = Decimal(1)
    else:
        intercept_t = Decimal("Infinity") if intercept > 0 else Decimal("-Infinity")
        intercept_p = Decimal(0)

    return {
        "intercept": intercept,
        "slope": slope,
        "intercept_se": intercept_se,
        "slope_se": slope_se,
        "intercept_t_stat": intercept_t,
        "slope_t_stat": slope_t,
        "intercept_p_value": intercept_p,
        "slope_p_value": slope_p,
        "r_squared": r_squared,
        "residual_std_error": rse,
        "n_obs": n,
        "df": df,
    }


def serialize_t(val: Decimal) -> float | str:
    if val.is_infinite():
        return "inf" if val > 0 else "-inf"
    return to_f64(val)


def build_constant_elasticity_cases() -> list[dict]:
    cases_spec = [
        (
            "elastic_synthetic",
            ["10", "12", "14", "16", "18", "20", "22", "25", "28", "32", "36", "40"],
            ["480", "325", "242", "178", "145", "112", "95", "70", "57", "42", "34", "26"],
            ["4.0", "8.5"],
            ["15.0", "24.0"],
        ),
        (
            "inelastic_synthetic",
            ["5", "7", "9", "11", "13", "15", "18", "22"],
            ["210", "172", "146", "131", "118", "109", "96", "85"],
            [],
            ["10.0", "20.0"],
        ),
        (
            "moderate_noise_synthetic",
            ["10", "11", "12", "14", "15", "17", "19", "21", "24", "27"],
            ["310", "240", "265", "185", "205", "145", "160", "110", "120", "85"],
            ["6.0"],
            ["16.0"],
        ),
        (
            "exact_power_two",
            ["2", "4", "8", "16", "32", "64"],
            ["512", "128", "32", "8", "2", "0.5"],
            ["5.0"],
            ["10.0"],
        ),
        (
            "narrow_high_price",
            ["1000", "1010", "1020", "1030", "1040", "1050", "1060", "1070", "1080", "1090"],
            ["500", "488", "472", "463", "449", "438", "425", "416", "402", "394"],
            ["500.0"],
            ["1045.0"],
        ),
    ]
    out = []
    for name, p_strs, q_strs, costs, pred_prices in cases_spec:
        prices_d = [dec(s) for s in p_strs]
        if q_strs is None:
            # Exact power law: Q = 500 * P^(-1.75)
            alpha_true = Decimal(500).ln()
            eps_true = Decimal("-1.75")
            quantities_d = [(alpha_true + eps_true * p.ln()).exp() for p in prices_d]
            # Round to binary64 first so Rust and Python see identical binary64 inputs
            quantities_f = [float(q) for q in quantities_d]
            quantities_d = [Decimal.from_float(q) for q in quantities_f]
        else:
            quantities_d = [dec(s) for s in q_strs]
            quantities_f = [float(q) for q in quantities_d]

        prices_f = [float(p) for p in prices_d]
        ln_p = [Decimal.from_float(p).ln() for p in prices_f]
        ln_q = [Decimal.from_float(q).ln() for q in quantities_f]
        fit = simple_ols_dual_dec(ln_p, ln_q, f"ce_{name}")

        optimal_prices = {}
        for c_s in costs:
            c_d = dec(c_s)
            eps_d = fit["slope"]
            p_star = c_d * eps_d / (eps_d + Decimal(1))
            optimal_prices[c_s] = to_f64(p_star)

        predictions = {}
        for pr_s in pred_prices:
            pr_d = dec(pr_s)
            q_hat = (fit["intercept"] + fit["slope"] * pr_d.ln()).exp()
            predictions[pr_s] = to_f64(q_hat)

        out.append(
            {
                "name": name,
                "prices": prices_f,
                "quantities": quantities_f,
                "intercept": to_f64(fit["intercept"]),
                "elasticity": to_f64(fit["slope"]),
                "intercept_se": to_f64(fit["intercept_se"]),
                "elasticity_se": to_f64(fit["slope_se"]),
                "intercept_t_stat": serialize_t(fit["intercept_t_stat"]),
                "elasticity_t_stat": serialize_t(fit["slope_t_stat"]),
                "intercept_p_value": to_f64(fit["intercept_p_value"]),
                "elasticity_p_value": to_f64(fit["slope_p_value"]),
                "r_squared": to_f64(fit["r_squared"]),
                "residual_std_error": to_f64(fit["residual_std_error"]),
                "n_obs": fit["n_obs"],
                "df": fit["df"],
                "optimal_prices": optimal_prices,
                "predictions": predictions,
            }
        )
    return out


def build_linear_demand_cases() -> list[dict]:
    cases_spec = [
        (
            "standard_synthetic",
            ["10", "12", "15", "18", "20", "22", "25", "28", "30", "35"],
            ["182", "170", "158", "140", "134", "118", "105", "92", "78", "56"],
            ["15.0", "25.0"],
            ["0.0", "5.0", "12.0"],
        ),
        (
            "exact_with_zero_qty",
            ["10", "20", "30", "40", "50", "60"],
            ["100", "80", "60", "40", "20", "0"],
            ["20.0", "30.0"],
            ["0.0", "10.0", "40.0"],
        ),
        (
            "moderate_noise_linear",
            ["8", "10", "12", "14", "16", "18", "20", "22", "24"],
            ["145", "118", "130", "102", "110", "82", "95", "68", "72"],
            ["15.0"],
            ["4.0", "10.0"],
        ),
        (
            "large_offset_prices",
            ["1000000", "1000001", "1000002", "1000003", "1000004", "1000005", "1000006", "1000007"],
            ["420", "398", "381", "362", "339", "318", "302", "280"],
            ["1000003.0"],
            ["1000000.0"],
        ),
    ]
    out = []
    for name, p_strs, q_strs, eval_prices, costs in cases_spec:
        prices_f = [float(dec(s)) for s in p_strs]
        quantities_f = [float(dec(s)) for s in q_strs]
        x_d = [Decimal.from_float(v) for v in prices_f]
        y_d = [Decimal.from_float(v) for v in quantities_f]
        fit = simple_ols_dual_dec(x_d, y_d, f"lin_{name}")

        # Route 2 exact Fraction verification for intercept, slope and the revenue-maximizing price
        x_q = [Fraction(v) for v in prices_f]
        y_q = [Fraction(v) for v in quantities_f]
        n = len(x_q)
        xm = sum(x_q) / n
        ym = sum(y_q) / n
        sxx_q = sum((xi - xm) ** 2 for xi in x_q)
        sxy_q = sum((xi - xm) * (yi - ym) for xi, yi in zip(x_q, y_q))
        slope_q = sxy_q / sxx_q
        intercept_q = ym - slope_q * xm
        assert_close(fit["slope"], dec(slope_q), f"lin_{name}_slope_frac")
        assert_close(fit["intercept"], dec(intercept_q), f"lin_{name}_intercept_frac")

        p_rev_q = -intercept_q / (2 * slope_q)
        p_rev_d = -fit["intercept"] / (Decimal(2) * fit["slope"])
        assert_close(p_rev_d, dec(p_rev_q), f"lin_{name}_p_rev")

        point_elasticities = {}
        predictions = {}
        for pr_s in eval_prices:
            pr_q = frac(pr_s)
            q_hat_q = intercept_q + slope_q * pr_q
            e_q = slope_q * pr_q / q_hat_q
            predictions[pr_s] = to_f64(q_hat_q)
            point_elasticities[pr_s] = to_f64(e_q)

        profit_prices = {}
        for c_s in costs:
            c_q = frac(c_s)
            p_prof_q = (c_q * slope_q - intercept_q) / (2 * slope_q)
            profit_prices[c_s] = to_f64(p_prof_q)

        out.append(
            {
                "name": name,
                "prices": prices_f,
                "quantities": quantities_f,
                "intercept": to_f64(intercept_q),
                "slope": to_f64(slope_q),
                "intercept_se": to_f64(fit["intercept_se"]),
                "slope_se": to_f64(fit["slope_se"]),
                "intercept_t_stat": serialize_t(fit["intercept_t_stat"]),
                "slope_t_stat": serialize_t(fit["slope_t_stat"]),
                "intercept_p_value": to_f64(fit["intercept_p_value"]),
                "slope_p_value": to_f64(fit["slope_p_value"]),
                "r_squared": to_f64(fit["r_squared"]),
                "residual_std_error": to_f64(fit["residual_std_error"]),
                "n_obs": fit["n_obs"],
                "df": fit["df"],
                "revenue_maximizing_price": to_f64(p_rev_q),
                "profit_maximizing_prices": profit_prices,
                "predictions": predictions,
                "point_elasticities": point_elasticities,
            }
        )
    return out


# ---------------------------------------------------------------------------
# 3. Cross-price elasticity matrix
# ---------------------------------------------------------------------------


def build_cross_price_cases() -> list[dict]:
    cases_spec = [
        (
            "two_product_substitutes",
            [
                [10.0, 12.0], [10.5, 11.8], [11.2, 12.4], [9.6, 13.0], [12.0, 11.5],
                [11.5, 13.2], [9.8, 11.2], [12.5, 12.8], [10.2, 13.5], [11.8, 11.0],
                [10.8, 12.6], [9.4, 12.2], [12.2, 13.4], [11.0, 11.4], [10.4, 12.9],
            ],
            [
                [120.0, 95.0], [109.0, 102.0], [99.0, 96.0], [139.0, 82.0], [83.0, 114.0],
                [98.0, 87.0], [121.0, 106.0], [81.0, 95.0], [126.0, 79.0], [84.0, 120.0],
                [108.0, 92.0], [137.0, 89.0], [87.0, 88.0], [97.0, 110.0], [118.0, 86.0],
            ],
        ),
        (
            "three_product_mixed",
            [
                [10.0, 15.0, 8.0], [11.0, 14.5, 8.4], [9.5, 16.0, 7.8], [12.0, 15.5, 9.0],
                [10.5, 13.8, 8.6], [11.4, 16.5, 7.6], [9.2, 14.2, 8.8], [12.4, 14.0, 8.2],
                [10.8, 15.8, 9.2], [9.8, 15.2, 7.5], [11.8, 13.5, 8.5], [10.2, 16.2, 8.9],
                [11.2, 14.8, 7.9], [9.4, 13.6, 8.3], [12.6, 15.4, 7.7], [10.6, 14.4, 9.1],
                [11.6, 16.4, 8.1], [9.6, 15.6, 8.7], [12.2, 13.9, 7.4], [10.4, 14.9, 8.0],
            ],
            [
                [200.0, 150.0, 310.0], [166.0, 162.0, 282.0], [231.0, 132.0, 336.0], [141.0, 152.0, 240.0],
                [172.0, 173.0, 276.0], [169.0, 135.0, 329.0], [218.0, 157.0, 271.0], [132.0, 181.0, 276.0],
                [173.0, 140.0, 245.0], [219.0, 146.0, 355.0], [142.0, 186.0, 267.0], [198.0, 130.0, 265.0],
                [168.0, 159.0, 311.0], [211.0, 171.0, 297.0], [136.0, 156.0, 307.0], [174.0, 157.0, 254.0],
                [161.0, 136.0, 298.0], [216.0, 137.0, 277.0], [139.0, 183.0, 325.0], [186.0, 153.0, 306.0],
            ],
        ),
        (
            "four_product_category",
            [
                [10.0, 20.0, 15.0, 30.0], [10.8, 19.2, 15.5, 31.0], [9.5, 21.0, 14.2, 29.0],
                [11.5, 20.5, 16.0, 28.5], [10.2, 18.8, 14.8, 32.0], [11.0, 21.5, 15.2, 29.5],
                [9.8, 19.6, 16.2, 30.5], [12.0, 20.2, 14.5, 31.5], [10.5, 22.0, 15.8, 28.0],
                [9.2, 19.0, 15.0, 31.2], [11.2, 18.5, 16.4, 29.8], [10.4, 20.8, 14.0, 30.2],
                [11.8, 21.2, 15.6, 32.5], [9.6, 18.4, 15.4, 28.8], [10.9, 19.8, 16.6, 30.8],
                [11.4, 21.8, 14.4, 29.2], [10.1, 20.4, 15.9, 31.8], [9.4, 21.4, 14.6, 28.2],
                [12.2, 19.4, 16.1, 30.4], [10.6, 18.6, 14.9, 32.2], [11.6, 20.6, 15.3, 29.6],
                [9.9, 22.2, 15.7, 31.4], [10.3, 19.5, 14.3, 28.6], [11.1, 20.0, 16.5, 30.0],
            ],
            [
                [150.0, 100.0, 120.0, 80.0], [131.0, 111.0, 114.0, 77.0], [169.0, 90.0, 134.0, 85.0],
                [119.0, 99.0, 108.0, 88.0], [142.0, 114.0, 122.0, 72.0], [132.0, 89.0, 119.0, 83.0],
                [157.0, 103.0, 105.0, 78.0], [109.0, 104.0, 128.0, 74.0], [145.0, 85.0, 110.0, 90.0],
                [172.0, 108.0, 119.0, 76.0], [123.0, 117.0, 103.0, 82.0], [141.0, 95.0, 137.0, 79.0],
                [116.0, 94.0, 113.0, 71.0], [159.0, 116.0, 115.0, 87.0], [130.0, 103.0, 101.0, 78.0],
                [124.0, 88.0, 131.0, 85.0], [149.0, 97.0, 109.0, 73.0], [171.0, 87.0, 127.0, 89.0],
                [106.0, 112.0, 106.0, 79.0], [135.0, 116.0, 121.0, 72.0], [118.0, 99.0, 117.0, 83.0],
                [160.0, 83.0, 111.0, 75.0], [142.0, 105.0, 132.0, 87.0], [127.0, 102.0, 102.0, 81.0],
            ],
        ),
    ]

    out = []
    for name, prices_rows, qty_rows in cases_spec:
        n = len(prices_rows)
        m = len(prices_rows[0])
        df = n - m - 1
        n_d = Decimal(n)

        lp = [[Decimal.from_float(v).ln() for v in row] for row in prices_rows]
        lq = [[Decimal.from_float(v).ln() for v in row] for row in qty_rows]

        lp_mean = [sum(lp[t][j] for t in range(n)) / n_d for j in range(m)]
        lq_mean = [sum(lq[t][i] for t in range(n)) / n_d for i in range(m)]
        z = [[lp[t][j] - lp_mean[j] for j in range(m)] for t in range(n)]

        # Route 1: Centered Gram + Cholesky
        gram = [
            [sum(z[t][r] * z[t][c] for t in range(n)) for c in range(m)]
            for r in range(m)
        ]

        # Full design for Route 2: Householder QR on [1, lp]
        design_full = [[Decimal(1)] + lp[t] for t in range(n)]

        intercepts = []
        intercept_se = []
        elasticities = []
        standard_errors = []
        t_stats = []
        p_values = []
        r_squared_list = []

        for i in range(m):
            yc = [lq[t][i] - lq_mean[i] for t in range(n)]
            rhs = [sum(z[t][j] * yc[t] for t in range(n)) for j in range(m)]
            e_row, g_inv = cholesky_solve_and_inv_dec(gram, rhs)
            alpha_i = lq_mean[i] - sum(e_row[j] * lp_mean[j] for j in range(m))
            resids = [yc[t] - sum(z[t][j] * e_row[j] for j in range(m)) for t in range(n)]
            rss = sum(r * r for r in resids)
            tss = sum(v * v for v in yc)
            r2 = Decimal(1) - rss / tss if tss > 0 else Decimal(0)
            s2 = rss / Decimal(df)

            # Intercept variance: s2 * (1/n + mu' G^{-1} mu)
            mu_ginv_mu = sum(
                lp_mean[r] * g_inv[r][c] * lp_mean[c] for r in range(m) for c in range(m)
            )
            alpha_se = (s2 * (Decimal(1) / n_d + mu_ginv_mu)).sqrt()
            se_row = [(s2 * g_inv[j][j]).sqrt() for j in range(m)]

            # Route 2 cross-check via Householder QR
            y_full = [lq[t][i] for t in range(n)]
            coef_qr, xtx_inv_qr = householder_qr_ols_dec(design_full, y_full)
            assert_close(alpha_i, coef_qr[0], f"xprice_{name}_eq{i}_alpha")
            assert_close(alpha_se, (s2 * xtx_inv_qr[0][0]).sqrt(), f"xprice_{name}_eq{i}_alpha_se")
            for j in range(m):
                assert_close(e_row[j], coef_qr[j + 1], f"xprice_{name}_eq{i}_e{j}")
                assert_close(se_row[j], (s2 * xtx_inv_qr[j + 1][j + 1]).sqrt(), f"xprice_{name}_eq{i}_se{j}")

            t_row = []
            p_row = []
            for j in range(m):
                tj = e_row[j] / se_row[j]
                pj = student_t_p_verified(tj, df, f"xprice_{name}_eq{i}_e{j}")
                t_row.append(to_f64(tj))
                p_row.append(to_f64(pj))

            intercepts.append(to_f64(alpha_i))
            intercept_se.append(to_f64(alpha_se))
            elasticities.append([to_f64(v) for v in e_row])
            standard_errors.append([to_f64(v) for v in se_row])
            t_stats.append(t_row)
            p_values.append(p_row)
            r_squared_list.append(to_f64(r2))

        out.append(
            {
                "name": name,
                "prices": prices_rows,
                "quantities": qty_rows,
                "n_products": m,
                "n_obs": n,
                "df": df,
                "intercepts": intercepts,
                "intercept_se": intercept_se,
                "elasticities": elasticities,
                "standard_errors": standard_errors,
                "t_stats": t_stats,
                "p_values": p_values,
                "r_squared": r_squared_list,
            }
        )
    return out


# ---------------------------------------------------------------------------
# 4. Van Westendorp Price Sensitivity Meter
# ---------------------------------------------------------------------------


def vw_intersect_pair_fraction(upper_col: list[Fraction], lower_col: list[Fraction]) -> Fraction:
    """Exact rational intersection of P(upper_col >= p) and P(lower_col <= p) on the
    sorted unique knot grid of ONLY those two columns."""
    n = len(upper_col)
    grid = sorted(set(upper_col) | set(lower_col))
    a_vals = [Fraction(sum(1 for v in upper_col if v >= p), n) for p in grid]
    b_vals = [Fraction(sum(1 for v in lower_col if v <= p), n) for p in grid]
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    zeros = [i for i, d in enumerate(diffs) if d == 0]
    if zeros:
        return (grid[zeros[0]] + grid[zeros[-1]]) / Fraction(2)
    for i in range(len(grid) - 1):
        if diffs[i] > 0 and diffs[i + 1] < 0:
            t = diffs[i] / (diffs[i] - diffs[i + 1])
            return grid[i] + (grid[i + 1] - grid[i]) * t
    raise RuntimeError("No intersection found")


def vw_intersect_pair_decimal(upper_col: list[Decimal], lower_col: list[Decimal]) -> Decimal:
    """80-digit Decimal intersection of P(upper_col >= p) and P(lower_col <= p) on the
    sorted unique knot grid of ONLY those two columns."""
    n_d = Decimal(len(upper_col))
    grid = sorted(set(upper_col) | set(lower_col))
    a_vals = [Decimal(sum(1 for v in upper_col if v >= p)) / n_d for p in grid]
    b_vals = [Decimal(sum(1 for v in lower_col if v <= p)) / n_d for p in grid]
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    zeros = [i for i, d in enumerate(diffs) if abs(d) < Decimal("1e-70")]
    if zeros:
        return (grid[zeros[0]] + grid[zeros[-1]]) / Decimal(2)
    for i in range(len(grid) - 1):
        if diffs[i] > 0 and diffs[i + 1] < 0:
            t = diffs[i] / (diffs[i] - diffs[i + 1])
            return grid[i] + (grid[i + 1] - grid[i]) * t
    raise RuntimeError("No intersection found")


def build_van_westendorp_cases() -> list[dict]:
    cases_spec = [
        (
            "symmetric_twelve",
            [
                ("10", "18", "30", "42"),
                ("12", "20", "32", "45"),
                ("14", "22", "34", "48"),
                ("15", "24", "36", "50"),
                ("16", "25", "38", "52"),
                ("18", "26", "40", "55"),
                ("11", "19", "31", "44"),
                ("13", "21", "33", "46"),
                ("17", "27", "39", "54"),
                ("19", "28", "41", "56"),
                ("20", "29", "43", "58"),
                ("22", "31", "45", "60"),
            ],
        ),
        (
            "skewed_fifteen",
            [
                ("8", "15", "24", "45"),
                ("10", "16", "25", "48"),
                ("10", "18", "26", "50"),
                ("12", "18", "28", "52"),
                ("12", "20", "28", "55"),
                ("14", "20", "30", "58"),
                ("15", "22", "30", "60"),
                ("15", "22", "32", "62"),
                ("16", "24", "34", "65"),
                ("18", "25", "35", "68"),
                ("18", "26", "36", "70"),
                ("20", "28", "38", "72"),
                ("22", "30", "40", "75"),
                ("24", "32", "42", "80"),
                ("25", "35", "45", "85"),
            ],
        ),
        (
            "left_skewed_opp_below_idp",
            [
                ("5", "22", "30", "33"),
                ("6", "24", "32", "35"),
                ("8", "25", "34", "37"),
                ("10", "27", "35", "38"),
                ("12", "28", "36", "40"),
                ("14", "29", "38", "41"),
                ("16", "31", "39", "43"),
                ("18", "32", "41", "44"),
                ("20", "34", "42", "46"),
                ("22", "35", "44", "48"),
                ("25", "37", "45", "50"),
            ],
        ),
        (
            "flat_plateau_ties",
            [
                ("10", "20", "30", "40"),
                ("10", "20", "30", "40"),
                ("10", "20", "30", "40"),
                ("50", "60", "70", "80"),
                ("50", "60", "70", "80"),
                ("50", "60", "70", "80"),
            ],
        ),
        (
            "single_price_degenerate",
            [
                ("25", "25", "25", "25"),
                ("25", "25", "25", "25"),
                ("25", "25", "25", "25"),
                ("25", "25", "25", "25"),
            ],
        ),
        (
            "single_respondent",
            [
                ("10", "20", "35", "50"),
            ],
        ),
    ]

    out = []
    for name, rows in cases_spec:
        n = len(rows)
        rows_f = [[float(frac(x)) for x in r] for r in rows]
        rows_q = [[frac(x) for x in r] for r in rows]
        rows_d = [[dec(x) for x in r] for r in rows]

        grid_q = sorted({v for r in rows_q for v in r})

        tc_col_q = [r[0] for r in rows_q]
        ch_col_q = [r[1] for r in rows_q]
        ex_col_q = [r[2] for r in rows_q]
        te_col_q = [r[3] for r in rows_q]

        tc_col_d = [r[0] for r in rows_d]
        ch_col_d = [r[1] for r in rows_d]
        ex_col_d = [r[2] for r in rows_d]
        te_col_d = [r[3] for r in rows_d]

        # Pairs of curves from Kloss and Kunter (2016), on each pair's own 2-curve knot grid:
        #   PMC = too_cheap ∩ not_cheap       (P(tc >= p) vs P(ch <= p))
        #   PME = not_expensive ∩ too_expensive (P(ex >= p) vs P(te <= p))
        #   OPP = too_cheap ∩ too_expensive   (P(tc >= p) vs P(te <= p))
        #   IDP = cheap ∩ expensive           (P(ch >= p) vs P(ex <= p))
        pmc_q = vw_intersect_pair_fraction(tc_col_q, ch_col_q)
        pme_q = vw_intersect_pair_fraction(ex_col_q, te_col_q)
        opp_q = vw_intersect_pair_fraction(tc_col_q, te_col_q)
        idp_q = vw_intersect_pair_fraction(ch_col_q, ex_col_q)

        pmc_d = vw_intersect_pair_decimal(tc_col_d, ch_col_d)
        pme_d = vw_intersect_pair_decimal(ex_col_d, te_col_d)
        opp_d = vw_intersect_pair_decimal(tc_col_d, te_col_d)
        idp_d = vw_intersect_pair_decimal(ch_col_d, ex_col_d)

        assert_close(pmc_d, dec(pmc_q), f"vw_{name}_pmc")
        assert_close(pme_d, dec(pme_q), f"vw_{name}_pme")
        assert_close(opp_d, dec(opp_q), f"vw_{name}_opp")
        assert_close(idp_d, dec(idp_q), f"vw_{name}_idp")

        assert pmc_q <= idp_q <= pme_q
        assert pmc_q <= opp_q <= pme_q

        tc_q = [Fraction(sum(1 for v in tc_col_q if v >= p), n) for p in grid_q]
        ch_q = [Fraction(sum(1 for v in ch_col_q if v >= p), n) for p in grid_q]
        nc_q = [Fraction(sum(1 for v in ch_col_q if v <= p), n) for p in grid_q]
        ex_q = [Fraction(sum(1 for v in ex_col_q if v <= p), n) for p in grid_q]
        ne_q = [Fraction(sum(1 for v in ex_col_q if v >= p), n) for p in grid_q]
        te_q = [Fraction(sum(1 for v in te_col_q if v <= p), n) for p in grid_q]

        curves = [
            {
                "price": to_f64(p),
                "too_cheap": to_f64(tc),
                "cheap": to_f64(ch),
                "not_cheap": to_f64(nc),
                "expensive": to_f64(ex),
                "not_expensive": to_f64(ne),
                "too_expensive": to_f64(te),
            }
            for p, tc, ch, nc, ex, ne, te in zip(grid_q, tc_q, ch_q, nc_q, ex_q, ne_q, te_q)
        ]

        out.append(
            {
                "name": name,
                "responses": rows_f,
                "pmc": to_f64(pmc_q),
                "pme": to_f64(pme_q),
                "opp": to_f64(opp_q),
                "idp": to_f64(idp_q),
                "n_respondents": n,
                "curves": curves,
            }
        )
    return out


# ---------------------------------------------------------------------------
# 5. Gabor-Granger Price-Demand & Revenue Optimization
# ---------------------------------------------------------------------------


def pava_non_increasing_frac(values: list[Fraction]) -> list[Fraction]:
    blocks: list[list] = []  # [sum_frac, count]
    for v in values:
        blocks.append([v, 1])
        while len(blocks) >= 2:
            prev_s, prev_c = blocks[-2]
            curr_s, curr_c = blocks[-1]
            if prev_s * curr_c < curr_s * prev_c:
                blocks.pop()
                blocks[-1] = [prev_s + curr_s, prev_c + curr_c]
            else:
                break
    out: list[Fraction] = []
    for s, c in blocks:
        val = s / c
        out.extend([val] * c)
    return out


def pava_non_increasing_dec(values: list[Decimal]) -> list[Decimal]:
    blocks: list[list] = []
    for v in values:
        blocks.append([v, 1])
        while len(blocks) >= 2:
            prev_s, prev_c = blocks[-2]
            curr_s, curr_c = blocks[-1]
            if prev_s / Decimal(prev_c) < curr_s / Decimal(curr_c):
                blocks.pop()
                blocks[-1] = [prev_s + curr_s, prev_c + curr_c]
            else:
                break
    out: list[Decimal] = []
    for s, c in blocks:
        val = s / Decimal(c)
        out.extend([val] * c)
    return out


def build_gabor_granger_cases() -> list[dict]:
    cases_spec = [
        (
            "monotone_with_cost",
            ["10", "15", "20", "25", "30", "35", "40"],
            ["0.95", "0.85", "0.72", "0.58", "0.42", "0.25", "0.10"],
            None,
            None,
            "12",
        ),
        (
            "non_monotone_quality_signal",
            ["10", "15", "20", "25", "30", "35"],
            ["0.50", "0.70", "0.65", "0.52", "0.35", "0.15"],
            None,
            None,
            "8",
        ),
        (
            "zero_demand_tail",
            ["10", "20", "30", "40", "50", "60"],
            ["0.90", "0.65", "0.30", "0.10", "0.0", "0.0"],
            None,
            None,
            None,
        ),
        (
            "from_counts_with_tie",
            ["20", "25", "30", "40", "50"],
            None,
            [90, 72, 60, 45, 20],
            [100, 100, 100, 100, 100],
            "15",
        ),
    ]

    out = []
    for name, p_strs, prob_strs, buyers, respondents, cost_s in cases_spec:
        prices_q = [frac(s) for s in p_strs]
        prices_d = [dec(s) for s in p_strs]
        if prob_strs is not None:
            dem_q = [frac(s) for s in prob_strs]
            dem_d = [dec(s) for s in prob_strs]
        else:
            dem_q = [Fraction(b, r) for b, r in zip(buyers, respondents)]
            dem_d = [Decimal(b) / Decimal(r) for b, r in zip(buyers, respondents)]

        cost_q = frac(cost_s) if cost_s is not None else None
        cost_d = dec(cost_s) if cost_s is not None else None

        revs_q = [p * d for p, d in zip(prices_q, dem_q)]
        revs_d = [p * d for p, d in zip(prices_d, dem_d)]
        for i, (rq, rd) in enumerate(zip(revs_q, revs_d)):
            assert_close(rd, dec(rq), f"gg_{name}_rev_{i}")

        profs_q = [(p - cost_q) * d for p, d in zip(prices_q, dem_q)] if cost_q is not None else None
        profs_d = [(p - cost_d) * d for p, d in zip(prices_d, dem_d)] if cost_d is not None else None
        if profs_q is not None and profs_d is not None:
            for i, (pq, pd) in enumerate(zip(profs_q, profs_d)):
                assert_close(pd, dec(pq), f"gg_{name}_prof_{i}")

        # Tie-breaking: strictly greater (lowest price on exact ties)
        rev_idx = 0
        for i in range(1, len(revs_q)):
            if revs_q[i] > revs_q[rev_idx]:
                rev_idx = i

        prof_idx = None
        if profs_q is not None:
            prof_idx = 0
            for i in range(1, len(profs_q)):
                if profs_q[i] > profs_q[prof_idx]:
                    prof_idx = i

        arcs = []
        for i in range(len(prices_q) - 1):
            p1_q, p2_q = prices_q[i], prices_q[i + 1]
            d1_q, d2_q = dem_q[i], dem_q[i + 1]
            if d1_q + d2_q == 0:
                e_val = None
            else:
                e_q = ((d2_q - d1_q) / (d2_q + d1_q)) / ((p2_q - p1_q) / (p2_q + p1_q))
                p1_d, p2_d = prices_d[i], prices_d[i + 1]
                d1_d, d2_d = dem_d[i], dem_d[i + 1]
                e_d = ((d2_d - d1_d) / (d2_d + d1_d)) / ((p2_d - p1_d) / (p2_d + p1_d))
                assert_close(e_d, dec(e_q), f"gg_{name}_arc_{i}")
                e_val = to_f64(e_q)
            arcs.append(
                {
                    "price_low": to_f64(p1_q),
                    "price_high": to_f64(p2_q),
                    "elasticity": e_val,
                }
            )

        non_mono = [i for i in range(1, len(dem_q)) if dem_q[i] > dem_q[i - 1]]
        iso_q = pava_non_increasing_frac(dem_q)
        iso_d = pava_non_increasing_dec(dem_d)
        for i, (iq, id_) in enumerate(zip(iso_q, iso_d)):
            assert_close(id_, dec(iq), f"gg_{name}_iso_{i}")

        entry = {
            "name": name,
            "prices": [to_f64(p) for p in prices_q],
            "purchase_probabilities": [to_f64(d) for d in dem_q],
            "buyers": buyers,
            "respondents": respondents,
            "unit_cost": to_f64(cost_q) if cost_q is not None else None,
            "expected_revenues": [to_f64(r) for r in revs_q],
            "expected_profits": [to_f64(p) for p in profs_q] if profs_q is not None else None,
            "revenue_maximizing_index": rev_idx,
            "revenue_maximizing_price": to_f64(prices_q[rev_idx]),
            "max_expected_revenue": to_f64(revs_q[rev_idx]),
            "profit_maximizing_index": prof_idx,
            "profit_maximizing_price": to_f64(prices_q[prof_idx]) if prof_idx is not None else None,
            "max_expected_profit": to_f64(profs_q[prof_idx]) if prof_idx is not None else None,
            "arc_elasticities": arcs,
            "is_monotone_non_increasing": len(non_mono) == 0,
            "non_monotone_steps": non_mono,
            "isotonic_demand": [to_f64(v) for v in iso_q],
        }
        out.append(entry)
    return out


def main() -> None:
    payload = {
        "schema_version": 1,
        "description": "Independent dual-route synthetic answer keys for pricing analytics.",
        "lerner_cases": build_lerner_cases(),
        "constant_elasticity_cases": build_constant_elasticity_cases(),
        "linear_demand_cases": build_linear_demand_cases(),
        "cross_price_cases": build_cross_price_cases(),
        "van_westendorp_cases": build_van_westendorp_cases(),
        "gabor_granger_cases": build_gabor_granger_cases(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(ROOT)} successfully (all dual-route checks passed).")


if __name__ == "__main__":
    main()
