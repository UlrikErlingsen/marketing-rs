#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for the key driver analysis module (src/driver.rs).

Computes all quantities independently with NumPy and SciPy on synthetic datasets:
- Centered/QR OLS regression, standard errors, Student-t statistics, and two-sided p-values
  (scipy.stats.t.sf).
- Partial and semipartial correlations computed directly from leave-one-out residual vectors
  (Frisch-Waugh-Lovell) and cross-checked against VIF / t-statistic identities.
- Variance Inflation Factors diag(R_{XX}^{-1}).
- Relative weights (Johnson 2000, not opened) as src/driver.rs defines them, via
  scipy.linalg.eigh symmetric square root.
- Exact LMG / Shapley R^2 decomposition (Lindeman, Merenda, and Gold 1980, not opened;
  Groemping 2006)
  via the exact 2^p subset formula, cross-checked against exhaustive p! permutation averaging
  for every case with p <= 6.
- Importance-Performance Analysis quadrant classifications, by the rules of src/driver.rs.

Usage:
    python3 tools/reference/driver/generate_keys.py

Writes tests/fixtures/driver_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "driver_keys.json"


def _ols_qr_centered(x: np.ndarray, y: np.ndarray) -> dict:
    """Fit OLS y = beta_0 + X beta via centered reduced QR and compute all diagnostics."""
    n, p = x.shape
    df = n - p - 1
    assert df >= 1

    # Shifted centering for high accuracy on offset columns.
    x_anchor = x[0]
    x_rel = x - x_anchor
    x_mean_rel = np.mean(x_rel, axis=0)
    x_c = x_rel - x_mean_rel
    x_corr = np.mean(x_c, axis=0)
    x_c = x_c - x_corr
    x_mean = x_anchor + (x_mean_rel + x_corr)

    y_anchor = y[0]
    y_rel = y - y_anchor
    y_mean_rel = float(np.mean(y_rel))
    y_c = y_rel - y_mean_rel
    y_corr = float(np.mean(y_c))
    y_c = y_c - y_corr
    y_mean = float(y_anchor + (y_mean_rel + y_corr))

    x_sd = np.std(x_c, axis=0, ddof=1)
    y_sd = float(np.std(y_c, ddof=1))

    # Unit-norm centered columns for QR and correlations.
    x_norms = np.linalg.norm(x_c, axis=0)
    y_norm = float(np.linalg.norm(y_c))
    q_x = x_c / x_norms
    q_y = y_c / y_norm

    r_xx = q_x.T @ q_x
    r_xx = 0.5 * (r_xx + r_xx.T)
    np.fill_diagonal(r_xx, 1.0)
    r_xy = q_x.T @ q_y

    # Reduced QR on unit-norm centered design matrix q_x.
    q_mat, r_mat = np.linalg.qr(q_x, mode="reduced")
    beta_std = np.linalg.solve(r_mat, q_mat.T @ q_y)
    resid_q = q_y - q_x @ beta_std
    rss_ratio = float(resid_q @ resid_q)
    r_squared = float(np.clip(1.0 - rss_ratio, 0.0, 1.0))
    adjusted_r_squared = float(1.0 - rss_ratio * (n - 1) / df)

    r_inv = np.linalg.inv(r_mat)
    r_xx_inv = r_inv @ r_inv.T
    r_xx_inv = 0.5 * (r_xx_inv + r_xx_inv.T)
    vif = np.diag(r_xx_inv)

    rss = rss_ratio * (y_norm**2)
    residual_std_error = float(math.sqrt(rss / df))

    coefficients = beta_std * (y_sd / x_sd)
    intercept = float(y_mean - np.dot(coefficients, x_mean))

    std_errors = residual_std_error * np.sqrt(vif) / x_norms
    t_stats = coefficients / std_errors
    p_values = np.clip(2.0 * student_t.sf(np.abs(t_stats), df), 0.0, 1.0)

    # Intercept standard error: sigma * sqrt(1/n + x_mean^T (X_c^T X_c)^{-1} x_mean).
    w = x_mean / x_norms
    intercept_var_factor = (1.0 / n) + float(w @ r_xx_inv @ w)
    intercept_std_error = float(residual_std_error * math.sqrt(intercept_var_factor))
    intercept_t_stat = float(intercept / intercept_std_error)
    intercept_p_value = float(np.clip(2.0 * student_t.sf(abs(intercept_t_stat), df), 0.0, 1.0))

    # Independent direct leave-one-out residual computation of partial & semipartial correlations.
    partial_corr = np.zeros(p, dtype=np.float64)
    semipartial_corr = np.zeros(p, dtype=np.float64)
    for j in range(p):
        if p == 1:
            e_y = y_c
            e_xj = x_c[:, 0]
        else:
            others = [k for k in range(p) if k != j]
            x_other = x_c[:, others]
            q_o, r_o = np.linalg.qr(x_other, mode="reduced")
            e_y = y_c - q_o @ (q_o.T @ y_c)
            e_xj = x_c[:, j] - q_o @ (q_o.T @ x_c[:, j])
        sr_j = float(np.dot(y_c, e_xj) / (np.linalg.norm(y_c) * np.linalg.norm(e_xj)))
        pr_j = float(np.dot(e_y, e_xj) / (np.linalg.norm(e_y) * np.linalg.norm(e_xj)))
        semipartial_corr[j] = sr_j
        partial_corr[j] = pr_j

        # Cross-check against algebraic identities.
        sr_alg = float(beta_std[j] / math.sqrt(vif[j]))
        pr_alg = float(t_stats[j] / math.sqrt(t_stats[j] ** 2 + df))
        assert abs(sr_j - sr_alg) < 1e-12, f"sr mismatch: {sr_j} vs {sr_alg}"
        assert abs(pr_j - pr_alg) < 1e-12, f"pr mismatch: {pr_j} vs {pr_alg}"

    return {
        "r_xx": r_xx,
        "r_xy": r_xy,
        "regression": {
            "intercept": intercept,
            "intercept_std_error": intercept_std_error,
            "intercept_t_stat": intercept_t_stat,
            "intercept_p_value": intercept_p_value,
            "coefficients": coefficients.tolist(),
            "std_errors": std_errors.tolist(),
            "t_stats": t_stats.tolist(),
            "p_values": p_values.tolist(),
            "standardized_betas": beta_std.tolist(),
            "r_squared": r_squared,
            "adjusted_r_squared": adjusted_r_squared,
            "residual_std_error": residual_std_error,
            "zero_order_correlations": r_xy.tolist(),
            "partial_correlations": partial_corr.tolist(),
            "semipartial_correlations": semipartial_corr.tolist(),
            "vif": vif.tolist(),
            "n_obs": int(n),
            "n_predictors": int(p),
            "df": int(df),
        },
    }


def johnson_relative_weights(r_xx: np.ndarray, r_xy: np.ndarray) -> dict:
    """Relative weights via SciPy symmetric eigendecomposition."""
    evals, evecs = eigh(r_xx)
    assert np.all(evals > 0.0), f"non-positive eigenvalue: {evals}"
    sqrt_d = np.sqrt(evals)
    inv_sqrt_d = 1.0 / sqrt_d

    lam = (evecs * sqrt_d) @ evecs.T
    lam_inv = (evecs * inv_sqrt_d) @ evecs.T
    beta_star = lam_inv @ r_xy
    raw = (lam**2) @ (beta_star**2)
    r2 = float(np.sum(raw))
    r2_quad = float(r_xy @ np.linalg.solve(r_xx, r_xy))
    assert abs(r2 - r2_quad) < 1e-12, f"Johnson sum mismatch: {r2} vs {r2_quad}"
    norm = (raw / r2).tolist() if r2 > 0.0 else [0.0] * len(r_xy)
    return {
        "raw_weights": raw.tolist(),
        "normalized_weights": norm,
        "r_squared": r2,
        "orthogonal_weights": beta_star.tolist(),
    }


def shapley_r_squared(r_xx: np.ndarray, r_xy: np.ndarray, verify_permutations: bool) -> dict:
    """Exact LMG / Shapley R^2 decomposition (Lindeman, Merenda & Gold 1980, not opened; Groemping 2006)."""
    p = len(r_xy)
    r2_cache = np.zeros(1 << p, dtype=np.float64)
    for mask in range(1, 1 << p):
        idx = [j for j in range(p) if (mask >> j) & 1]
        sub_rxx = r_xx[np.ix_(idx, idx)]
        sub_rxy = r_xy[idx]
        r2_cache[mask] = float(sub_rxy @ np.linalg.solve(sub_rxx, sub_rxy))

    full_r2 = float(r2_cache[(1 << p) - 1])
    raw = np.zeros(p, dtype=np.float64)
    p_fact = math.factorial(p)
    for j in range(p):
        bit = 1 << j
        acc = 0.0
        for mask in range(1 << p):
            if mask & bit:
                continue
            s = mask.bit_count()
            w = math.factorial(s) * math.factorial(p - s - 1) / p_fact
            acc += w * (r2_cache[mask | bit] - r2_cache[mask])
        raw[j] = acc

    assert abs(float(np.sum(raw)) - full_r2) < 1e-12

    if verify_permutations:
        perm_raw = np.zeros(p, dtype=np.float64)
        for perm in itertools.permutations(range(p)):
            mask = 0
            prev_r2 = 0.0
            for j in perm:
                mask |= 1 << j
                cur_r2 = r2_cache[mask]
                perm_raw[j] += cur_r2 - prev_r2
                prev_r2 = cur_r2
        perm_raw /= p_fact
        max_diff = float(np.max(np.abs(raw - perm_raw)))
        assert max_diff < 1e-13, f"permutation cross-check failed: {max_diff}"

    norm = (raw / full_r2).tolist() if full_r2 > 0.0 else [0.0] * p
    return {
        "raw_weights": raw.tolist(),
        "normalized_weights": norm,
        "r_squared": full_r2,
    }


def ipa_classify(
    importances: list[float],
    performances: list[float],
    imp_thresh: float | None,
    perf_thresh: float | None,
) -> dict:
    it = float(np.mean(importances)) if imp_thresh is None else float(imp_thresh)
    pt = float(np.mean(performances)) if perf_thresh is None else float(perf_thresh)
    quadrants = []
    for imp, perf in zip(importances, performances):
        if imp >= it and perf < pt:
            quadrants.append("ConcentrateHere")
        elif imp >= it and perf >= pt:
            quadrants.append("KeepUpGoodWork")
        elif imp < it and perf < pt:
            quadrants.append("LowPriority")
        else:
            quadrants.append("PossibleOverkill")
    return {
        "importance_threshold": it,
        "performance_threshold": pt,
        "quadrants": quadrants,
    }


def make_orthogonal_p4() -> dict:
    """Exact orthogonal 16x4 design using Walsh/Hadamard columns (R_{XX} = I_4)."""
    rows = []
    for i in range(16):
        b0 = 1.0 if ((i >> 0) & 1) else -1.0
        b1 = 1.0 if ((i >> 1) & 1) else -1.0
        b2 = 1.0 if ((i >> 2) & 1) else -1.0
        b3 = 1.0 if ((i >> 3) & 1) else -1.0
        rows.append([b0, b1, b2, b3])
    x = np.array(rows, dtype=np.float64)
    # Deterministic orthogonal residual vector (product b0*b1*b2*b3 has zero correlation with all 4).
    resid = np.array(
        [1.0 if (i.bit_count() % 2 == 0) else -1.0 for i in range(16)], dtype=np.float64
    )
    y = 5.0 + 2.4 * x[:, 0] - 1.5 * x[:, 1] + 0.9 * x[:, 2] + 0.3 * x[:, 3] + 0.8 * resid
    ols = _ols_qr_centered(x, y)
    r_xx, r_xy = ols["r_xx"], ols["r_xy"]
    assert np.max(np.abs(r_xx - np.eye(4))) < 1e-14
    rw = johnson_relative_weights(r_xx, r_xy)
    lmg = shapley_r_squared(r_xx, r_xy, verify_permutations=True)
    # For orthogonal predictors, Johnson == LMG == r_xy^2 identically.
    assert np.max(np.abs(np.array(rw["raw_weights"]) - np.array(lmg["raw_weights"]))) < 1e-14
    assert np.max(np.abs(np.array(rw["raw_weights"]) - r_xy**2)) < 1e-14
    perf = [3.1, 4.4, 2.8, 4.7]
    return {
        "name": "orthogonal_p4",
        "x": x.tolist(),
        "y": y.tolist(),
        "r_xx": r_xx.tolist(),
        "r_xy": r_xy.tolist(),
        "regression": ols["regression"],
        "johnson": rw,
        "shapley": lmg,
        "ipa_mean": {
            "performances": perf,
            "result": ipa_classify(rw["normalized_weights"], perf, None, None),
        },
        "ipa_explicit": {
            "performances": perf,
            "importance_threshold": 0.20,
            "performance_threshold": 3.50,
            "result": ipa_classify(rw["normalized_weights"], perf, 0.20, 3.50),
        },
    }


def make_correlated_case(
    name: str, seed: int, n: int, cov_mat: np.ndarray, true_beta: np.ndarray, noise_sd: float,
    verify_permutations: bool, performances: list[float] | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    p = cov_mat.shape[0]
    x = rng.multivariate_normal(np.zeros(p), cov_mat, size=n)
    x = np.round(x, 6)
    eps = np.round(rng.normal(0.0, noise_sd, size=n), 6)
    y = 3.5 + x @ true_beta + eps
    ols = _ols_qr_centered(x, y)
    r_xx, r_xy = ols["r_xx"], ols["r_xy"]
    rw = johnson_relative_weights(r_xx, r_xy)
    lmg = shapley_r_squared(r_xx, r_xy, verify_permutations=verify_permutations)
    case = {
        "name": name,
        "x": x.tolist(),
        "y": y.tolist(),
        "r_xx": r_xx.tolist(),
        "r_xy": r_xy.tolist(),
        "regression": ols["regression"],
        "johnson": rw,
        "shapley": lmg,
    }
    if performances is not None:
        case["ipa_mean"] = {
            "performances": performances,
            "result": ipa_classify(lmg["normalized_weights"], performances, None, None),
        }
    return case


def make_suppressor_p3() -> dict:
    """Classical suppressor structure where x_2 has near-zero zero-order correlation with y
    but strong correlation with x_1 and opposite-sign partial effect."""
    rng = np.random.default_rng(20260403)
    n = 50
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    z3 = rng.normal(size=n)
    x1 = np.round(z1 + 0.85 * z2, 6)
    x2 = np.round(0.95 * z2 + 0.35 * rng.normal(size=n), 6)
    x3 = np.round(0.25 * z1 + 0.90 * z3, 6)
    x = np.column_stack([x1, x2, x3])
    # y depends strongly on z1 (the clean signal inside x1) and z3, NOT on z2:
    # thus x2 suppresses the z2 noise inside x1!
    y = np.round(2.0 + 1.8 * z1 + 0.7 * z3 + 0.35 * rng.normal(size=n), 6)
    ols = _ols_qr_centered(x, y)
    r_xx, r_xy = ols["r_xx"], ols["r_xy"]
    # Confirm genuine suppressor signature: |beta_std[0]| > |r_xy[0]| and |r_xy[1]| is small.
    assert abs(ols["regression"]["standardized_betas"][0]) > abs(r_xy[0])
    assert abs(r_xy[1]) < 0.25
    rw = johnson_relative_weights(r_xx, r_xy)
    lmg = shapley_r_squared(r_xx, r_xy, verify_permutations=True)
    return {
        "name": "suppressor_p3",
        "x": x.tolist(),
        "y": y.tolist(),
        "r_xx": r_xx.tolist(),
        "r_xy": r_xy.tolist(),
        "regression": ols["regression"],
        "johnson": rw,
        "shapley": lmg,
    }


def make_shifted_scaled_p3() -> dict:
    """Large column offsets and wide scale differences to test shift/scale numerical stability."""
    rng = np.random.default_rng(20260404)
    n = 40
    cov = np.array(
        [
            [1.0, 0.55, 0.20],
            [0.55, 1.0, 0.45],
            [0.20, 0.45, 1.0],
        ]
    )
    base = np.round(rng.multivariate_normal(np.zeros(3), cov, size=n), 6)
    x = np.column_stack(
        [
            1.0e8 + 1.0e-3 * base[:, 0],
            -5.0e7 + 2.5e3 * base[:, 1],
            2.0e6 + 5.0e-2 * base[:, 2],
        ]
    )
    y = 1.0e7 + 1.4 * base[:, 0] + 0.9 * base[:, 1] - 0.6 * base[:, 2] + np.round(
        rng.normal(0.0, 0.4, size=n), 6
    )
    ols = _ols_qr_centered(x, y)
    r_xx, r_xy = ols["r_xx"], ols["r_xy"]
    rw = johnson_relative_weights(r_xx, r_xy)
    lmg = shapley_r_squared(r_xx, r_xy, verify_permutations=True)
    return {
        "name": "shifted_scaled_p3",
        "x": x.tolist(),
        "y": y.tolist(),
        "r_xx": r_xx.tolist(),
        "r_xy": r_xy.tolist(),
        "regression": ols["regression"],
        "johnson": rw,
        "shapley": lmg,
    }


def make_single_predictor_p1() -> dict:
    rng = np.random.default_rng(20260405)
    n = 20
    x = np.round(rng.normal(10.0, 2.5, size=(n, 1)), 6)
    y = np.round(1.5 + 0.85 * x[:, 0] + rng.normal(0.0, 1.2, size=n), 6)
    ols = _ols_qr_centered(x, y)
    r_xx, r_xy = ols["r_xx"], ols["r_xy"]
    rw = johnson_relative_weights(r_xx, r_xy)
    lmg = shapley_r_squared(r_xx, r_xy, verify_permutations=True)
    return {
        "name": "single_predictor_p1",
        "x": x.tolist(),
        "y": y.tolist(),
        "r_xx": r_xx.tolist(),
        "r_xy": r_xy.tolist(),
        "regression": ols["regression"],
        "johnson": rw,
        "shapley": lmg,
    }


def make_correlation_only_cases() -> list[dict]:
    # 1. Equicorrelated p=5 (4-fold repeated eigenvalue 0.4 -> tests degenerate eigenspace uniqueness).
    p = 5
    rho = 0.6
    r_xx_eq = np.full((p, p), rho, dtype=np.float64)
    np.fill_diagonal(r_xx_eq, 1.0)
    r_xy_eq = np.array([0.72, 0.65, 0.50, 0.35, 0.18], dtype=np.float64)
    case_eq = {
        "name": "equicorrelated_p5",
        "r_xx": r_xx_eq.tolist(),
        "r_xy": r_xy_eq.tolist(),
        "johnson": johnson_relative_weights(r_xx_eq, r_xy_eq),
        "shapley": shapley_r_squared(r_xx_eq, r_xy_eq, verify_permutations=True),
    }

    # 2. Zero R^2 case (r_xy = 0).
    r_xx_z = np.array(
        [
            [1.0, 0.4, -0.2],
            [0.4, 1.0, 0.3],
            [-0.2, 0.3, 1.0],
        ],
        dtype=np.float64,
    )
    r_xy_z = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    case_z = {
        "name": "zero_r2_p3",
        "r_xx": r_xx_z.tolist(),
        "r_xy": r_xy_z.tolist(),
        "johnson": johnson_relative_weights(r_xx_z, r_xy_z),
        "shapley": shapley_r_squared(r_xx_z, r_xy_z, verify_permutations=True),
    }
    return [case_eq, case_z]


def main() -> None:
    cov_p4 = np.array(
        [
            [1.00, 0.65, 0.40, 0.25],
            [0.65, 1.00, 0.55, 0.30],
            [0.40, 0.55, 1.00, 0.60],
            [0.25, 0.30, 0.60, 1.00],
        ]
    )
    cov_p6 = np.array(
        [
            [1.00, 0.60, 0.35, 0.20, 0.15, 0.10],
            [0.60, 1.00, 0.50, 0.30, 0.20, 0.15],
            [0.35, 0.50, 1.00, 0.55, 0.30, 0.20],
            [0.20, 0.30, 0.55, 1.00, 0.45, 0.25],
            [0.15, 0.20, 0.30, 0.45, 1.00, 0.50],
            [0.10, 0.15, 0.20, 0.25, 0.50, 1.00],
        ]
    )
    # Toeplitz-like SPD covariance matrix for p=8.
    idx = np.arange(8)
    cov_p8 = 0.62 ** np.abs(idx[:, None] - idx[None, :])

    data_cases = [
        make_orthogonal_p4(),
        make_correlated_case(
            name="correlated_p4",
            seed=20260402,
            n=60,
            cov_mat=cov_p4,
            true_beta=np.array([1.2, 0.8, 0.45, -0.35]),
            noise_sd=0.75,
            verify_permutations=True,
            performances=[3.1, 4.3, 2.9, 4.5],
        ),
        make_suppressor_p3(),
        make_shifted_scaled_p3(),
        make_correlated_case(
            name="correlated_p6",
            seed=20260406,
            n=80,
            cov_mat=cov_p6,
            true_beta=np.array([1.0, 0.75, 0.5, 0.35, -0.25, 0.6]),
            noise_sd=0.9,
            verify_permutations=True,
            performances=[3.0, 4.2, 3.8, 2.7, 4.6, 3.4],
        ),
        make_correlated_case(
            name="correlated_p8",
            seed=20260408,
            n=120,
            cov_mat=cov_p8,
            true_beta=np.array([0.9, 0.7, 0.55, 0.4, 0.25, -0.3, 0.5, 0.15]),
            noise_sd=1.0,
            verify_permutations=False,
        ),
        make_single_predictor_p1(),
    ]

    correlation_cases = make_correlation_only_cases()

    payload = {
        "schema_version": 1,
        "data_cases": data_cases,
        "correlation_cases": correlation_cases,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUT_PATH.name}: {len(data_cases)} data cases, "
        f"{len(correlation_cases)} correlation-only cases."
    )


if __name__ == "__main__":
    main()
