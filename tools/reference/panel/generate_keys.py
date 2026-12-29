#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for the panel data regression and Hausman test module.

Implements Pooled OLS, one-way Fixed Effects (within), Swamy-Arora Random Effects
(using the unbalanced variance-component formula of src/panel.rs; background references,
not opened: Swamy and Arora 1972, Baltagi and Chang 1994, Baltagi 2021), entity-clustered HC0 sandwich standard errors (Arellano 1987 form, as in Croissant and
Millo, 2008), and the Hausman (1978) specification test with SciPy chi-square survival p-values.

Usage:
    python3 tools/reference/panel/generate_keys.py

Writes tests/fixtures/panel_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "panel_keys.json"


def _group_by_entity(
    entity_ids: list[int], y: np.ndarray, x: np.ndarray
) -> tuple[list[int], list[np.ndarray]]:
    unique_ids = sorted(set(entity_ids))
    groups = [
        np.array([i for i, eid in enumerate(entity_ids) if eid == uid], dtype=int)
        for uid in unique_ids
    ]
    return unique_ids, groups


def _arellano_hc0(
    bread: np.ndarray,
    z: np.ndarray,
    resid: np.ndarray,
    groups: list[np.ndarray],
) -> np.ndarray:
    p = z.shape[1]
    meat = np.zeros((p, p), dtype=np.float64)
    for idx in groups:
        s_i = z[idx].T @ resid[idx]
        meat += np.outer(s_i, s_i)
    cov = bread @ meat @ bread
    return 0.5 * (cov + cov.T)


def _se_and_t(coef: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_stats = coef / se
    return se, t_stats


def _ols_qr(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve min ||y - Z b||_2 and compute (Z' Z)^(-1) via reduced QR decomposition."""
    q, r = np.linalg.qr(z, mode="reduced")
    coef = np.linalg.solve(r, q.T @ y)
    r_inv = np.linalg.inv(r)
    bread = r_inv @ r_inv.T
    bread = 0.5 * (bread + bread.T)
    return coef, bread


def _ols_qr_shifted(
    c_col: np.ndarray,
    x_cols: np.ndarray,
    y: np.ndarray,
    groups: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve OLS with intercept column c_col and predictor matrix x_cols in an orthogonalized
    shifted basis, then map coefficients, (Z' Z)^(-1), and Arellano HC0 covariance back cleanly."""
    k = x_cols.shape[1]
    p = k + 1
    w_sum = float(c_col @ c_col)
    shift = (c_col @ x_cols) / w_sum
    x_shift = x_cols - np.outer(c_col, shift)
    z_c = np.column_stack([c_col, x_shift])

    coef_c, bread_c = _ols_qr(z_c, y)
    resid = y - z_c @ coef_c
    cov_cl_c = _arellano_hc0(bread_c, z_c, resid, groups)

    t_mat = np.eye(p, dtype=np.float64)
    t_mat[0, 1:] = -shift
    coef = t_mat @ coef_c
    bread = t_mat @ bread_c @ t_mat.T
    bread = 0.5 * (bread + bread.T)
    cov_cl = t_mat @ cov_cl_c @ t_mat.T
    cov_cl = 0.5 * (cov_cl + cov_cl.T)
    return coef, bread, cov_cl, resid


def fit_pooled_ols(entity_ids: list[int], y: np.ndarray, x: np.ndarray) -> dict:
    n_obs, k = x.shape
    unique_ids, groups = _group_by_entity(entity_ids, y, x)
    n_entities = len(unique_ids)
    p = k + 1
    df = n_obs - p

    ones = np.ones(n_obs, dtype=np.float64)
    coef, bread, cov_cl, resid = _ols_qr_shifted(ones, x, y, groups)

    rss = float(resid @ resid)
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - rss / tss if tss > 0.0 else 0.0
    residual_variance = rss / df

    cov = residual_variance * bread
    se, t_stats = _se_and_t(coef, cov)
    se_cl, t_cl = _se_and_t(coef, cov_cl)

    return {
        "coefficients": coef.tolist(),
        "standard_errors": se.tolist(),
        "clustered_standard_errors": se_cl.tolist(),
        "t_stats": t_stats.tolist(),
        "clustered_t_stats": t_cl.tolist(),
        "covariance": cov.ravel().tolist(),
        "clustered_covariance": cov_cl.ravel().tolist(),
        "r_squared": r_squared,
        "residual_variance": residual_variance,
        "df": df,
        "n_obs": n_obs,
        "n_entities": n_entities,
        "n_predictors": k,
    }


def fit_fixed_effects(entity_ids: list[int], y: np.ndarray, x: np.ndarray) -> dict:
    n_obs, k = x.shape
    unique_ids, groups = _group_by_entity(entity_ids, y, x)
    n_entities = len(unique_ids)
    df = n_obs - n_entities - k

    y_tilde = np.empty_like(y)
    x_tilde = np.empty_like(x)
    y_means = np.empty(n_entities, dtype=np.float64)
    x_means = np.empty((n_entities, k), dtype=np.float64)
    for g, idx in enumerate(groups):
        y_means[g] = np.mean(y[idx])
        x_means[g] = np.mean(x[idx], axis=0)
        y_tilde[idx] = y[idx] - y_means[g]
        x_tilde[idx] = x[idx] - x_means[g]

    coef, bread = _ols_qr(x_tilde, y_tilde)

    resid = y_tilde - x_tilde @ coef
    rss = float(resid @ resid)
    tss_within = float(y_tilde @ y_tilde)
    r_squared = 1.0 - rss / tss_within if tss_within > 0.0 else 0.0
    residual_variance = rss / df

    cov = residual_variance * bread
    cov_cl = _arellano_hc0(bread, x_tilde, resid, groups)
    se, t_stats = _se_and_t(coef, cov)
    se_cl, t_cl = _se_and_t(coef, cov_cl)
    entity_effects = y_means - x_means @ coef

    return {
        "coefficients": coef.tolist(),
        "standard_errors": se.tolist(),
        "clustered_standard_errors": se_cl.tolist(),
        "t_stats": t_stats.tolist(),
        "clustered_t_stats": t_cl.tolist(),
        "covariance": cov.ravel().tolist(),
        "clustered_covariance": cov_cl.ravel().tolist(),
        "entity_ids": unique_ids,
        "entity_effects": entity_effects.tolist(),
        "r_squared": r_squared,
        "residual_variance": residual_variance,
        "df": df,
        "n_obs": n_obs,
        "n_entities": n_entities,
        "n_predictors": k,
    }


def fit_random_effects(entity_ids: list[int], y: np.ndarray, x: np.ndarray) -> dict:
    n_obs, k = x.shape
    unique_ids, groups = _group_by_entity(entity_ids, y, x)
    n_entities = len(unique_ids)
    p = k + 1
    df = n_obs - p
    counts = np.array([len(idx) for idx in groups], dtype=np.float64)
    balanced = bool(np.all(counts == counts[0]))

    # Step 1: Within variance sigma_e^2
    y_tilde = np.empty_like(y)
    x_tilde = np.empty_like(x)
    y_means = np.empty(n_entities, dtype=np.float64)
    x_means = np.empty((n_entities, k), dtype=np.float64)
    for g, idx in enumerate(groups):
        y_means[g] = np.mean(y[idx])
        x_means[g] = np.mean(x[idx], axis=0)
        y_tilde[idx] = y[idx] - y_means[g]
        x_tilde[idx] = x[idx] - x_means[g]

    varying = [j for j in range(k) if not np.all(x_tilde[:, j] == 0.0)]
    k_w = len(varying)
    df_within = n_obs - n_entities - k_w
    if k_w == 0:
        rss_within = float(y_tilde @ y_tilde)
    else:
        xw = x_tilde[:, varying]
        beta_w = np.linalg.solve(xw.T @ xw, xw.T @ y_tilde)
        resid_w = y_tilde - xw @ beta_w
        rss_within = float(resid_w @ resid_w)
    sigma_e2 = rss_within / df_within
    sigma_e = float(np.sqrt(sigma_e2))

    # Step 2: Weighted between regression, as src/panel.rs defines it
    # Solve in weighted-mean-centered coordinates for full accuracy on large-offset predictors.
    # A predictor with the same mean in every entity has no between slope.
    between = [j for j in range(k) if np.ptp(x_means[:, j]) > 1e-9 * np.ptp(x[:, j])]
    x_wmean = (counts @ x_means) / n_obs
    x_means_c = x_means - x_wmean
    z_bar_c = np.column_stack([np.ones(n_entities, dtype=np.float64), x_means_c[:, between]])
    sqrt_t = np.sqrt(counts)
    gamma_b_c, zpz_c_inv = _ols_qr(sqrt_t[:, None] * z_bar_c, sqrt_t * y_means)
    resid_b = y_means - z_bar_c @ gamma_b_c
    q2 = float(np.sum(counts * (resid_b**2)))

    m2_c = z_bar_c.T @ ((counts**2)[:, None] * z_bar_c)
    c_denom = float(n_obs - np.trace(zpz_c_inv @ m2_c))
    df_between = n_entities - len(between) - 1
    sigma_u2 = max(0.0, (q2 - df_between * sigma_e2) / c_denom)
    sigma_u = float(np.sqrt(sigma_u2))

    # Step 3: Per-entity theta_i and quasi-demeaned GLS
    thetas = 1.0 - np.sqrt(sigma_e2 / (sigma_e2 + counts * sigma_u2)) if sigma_u2 > 0.0 else np.zeros(n_entities)
    y_star = np.empty_like(y)
    c_star = np.empty(n_obs, dtype=np.float64)
    x_star = np.empty_like(x)
    for g, idx in enumerate(groups):
        th = thetas[g]
        y_star[idx] = y[idx] - th * y_means[g]
        c_star[idx] = 1.0 - th
        x_star[idx] = x[idx] - th * x_means[g]

    coef, bread, cov_cl, resid_star = _ols_qr_shifted(c_star, x_star, y_star, groups)

    rss_star = float(resid_star @ resid_star)
    tss_star = float(np.sum((y_star - np.mean(y_star)) ** 2))
    r_squared = 1.0 - rss_star / tss_star if tss_star > 0.0 else 0.0
    residual_variance = rss_star / df

    cov = residual_variance * bread
    se, t_stats = _se_and_t(coef, cov)
    se_cl, t_cl = _se_and_t(coef, cov_cl)

    return {
        "coefficients": coef.tolist(),
        "standard_errors": se.tolist(),
        "clustered_standard_errors": se_cl.tolist(),
        "t_stats": t_stats.tolist(),
        "clustered_t_stats": t_cl.tolist(),
        "covariance": cov.ravel().tolist(),
        "clustered_covariance": cov_cl.ravel().tolist(),
        "sigma_u": sigma_u,
        "sigma_e": sigma_e,
        "entity_ids": unique_ids,
        "thetas": thetas.tolist(),
        "common_theta": float(thetas[0]) if balanced else None,
        "r_squared": r_squared,
        "residual_variance": residual_variance,
        "df": df,
        "n_obs": n_obs,
        "n_entities": n_entities,
        "n_predictors": k,
    }


def compute_hausman(entity_ids: list[int], y: np.ndarray, x: np.ndarray, fe: dict, re: dict) -> dict | None:
    """Both covariances use the residual variance of fixed effects. The predictors with the same mean in every
    entity are left out of the test. The statistic has a second route that never subtracts two covariances: the
    entity means of the other predictors are added to the random-effects regression (Hausman 1978 tests such added
    terms), and their coefficients are tested against zero with the same variance."""
    k = fe["n_predictors"]
    p = k + 1
    b_fe = np.array(fe["coefficients"], dtype=np.float64)
    b_re = np.array(re["coefficients"][1:], dtype=np.float64)
    v_fe = np.array(fe["covariance"], dtype=np.float64).reshape((k, k))
    v_re_full = np.array(re["covariance"], dtype=np.float64).reshape((p, p))
    v_re = v_re_full[1:, 1:] * (fe["residual_variance"] / re["residual_variance"])

    diff = b_fe - b_re
    v_diff = 0.5 * ((v_fe - v_re) + (v_fe - v_re).T)

    _, inverse = np.unique(np.array(entity_ids), return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    means = np.column_stack([np.bincount(inverse, weights=x[:, j]) / counts for j in range(k)])
    compared = [j for j in range(k) if np.ptp(means[:, j]) > 1e-9 * np.ptp(x[:, j])]
    if not compared:
        return None
    part = np.ix_(compared, compared)
    if np.min(np.linalg.eigvalsh(v_diff[part])) <= 0.0:
        return None
    stat = float(diff[compared] @ np.linalg.solve(v_diff[part], diff[compared]))

    theta = np.array(re["thetas"], dtype=np.float64)[inverse][:, None]
    ones = np.ones((len(y), 1))
    y_mean = (np.bincount(inverse, weights=y) / counts)[inverse]
    centred = means[inverse] - means[inverse].mean(axis=0)
    z = np.hstack([(1.0 - theta) * ones, x - theta * means[inverse], (1.0 - theta) * centred[:, compared]])
    y_star = y - theta[:, 0] * y_mean
    added, *_ = np.linalg.lstsq(z, y_star, rcond=None)
    bread = np.linalg.inv(z.T @ z)[p:, p:]
    second = float(added[p:] @ np.linalg.solve(bread, added[p:]) / fe["residual_variance"])
    assert abs(stat - second) <= 1e-8 * max(1.0, stat), (stat, second)

    df = len(compared)
    return {
        "statistic": stat,
        "df": df,
        "p_value": float(chi2.sf(stat, df=df)),
        "diff": diff.tolist(),
        "diff_covariance": v_diff.ravel().tolist(),
    }


def make_case(
    name: str,
    description: str,
    entity_ids: list[int],
    y: np.ndarray,
    x: np.ndarray,
) -> dict:
    ols = fit_pooled_ols(entity_ids, y, x)
    fe = fit_fixed_effects(entity_ids, y, x)
    re = fit_random_effects(entity_ids, y, x)
    hausman = compute_hausman(entity_ids, y, x, fe, re)
    observations = [
        {"entity_id": int(eid), "y": float(yi), "x": [float(v) for v in xi]}
        for eid, yi, xi in zip(entity_ids, y, x)
    ]
    return {
        "name": name,
        "description": description,
        "observations": observations,
        "pooled_ols": ols,
        "fixed_effects": fe,
        "random_effects": re,
        "hausman": hausman,
    }


def generate_all() -> dict:
    cases: list[dict] = []

    # Case 1: Balanced panel where random effects are independent of predictors (H0 holds).
    rng = np.random.default_rng(20260401)
    n_ent, t_len = 16, 6
    eids, ys, xs = [], [], []
    u = rng.normal(0.0, 2.2, size=n_ent)
    for i in range(n_ent):
        x_base = rng.normal(0.0, 1.2, size=2)
        for _ in range(t_len):
            xi = np.array([10.0, 5.0]) + x_base + rng.normal(0.0, 1.0, size=2)
            yi = 4.5 - 1.35 * xi[0] + 0.85 * xi[1] + u[i] + rng.normal(0.0, 0.9)
            eids.append(i + 1)
            ys.append(yi)
            xs.append(xi)
    cases.append(
        make_case(
            "balanced_re_valid",
            "Balanced 16x6 marketing panel with exogenous entity random effects (k=2).",
            eids,
            np.array(ys),
            np.array(xs),
        )
    )

    # Case 2: Balanced panel with entity effects strongly correlated with predictors (FE required, PD Hausman).
    rng = np.random.default_rng(20260402)
    n_ent, t_len = 25, 6
    eids, ys, xs = [], [], []
    for i in range(n_ent):
        x_b = rng.normal(0.0, 2.0, size=3)
        brand_equity = 0.8 * x_b[0] - 0.6 * x_b[1] + rng.normal(0.0, 1.2)
        for _ in range(t_len):
            x1 = x_b[0] + rng.normal(0.0, 1.0)
            x2 = x_b[1] + rng.normal(3.0, 1.0)
            x3 = x_b[2] + rng.normal(1.5, 1.0)
            yi = 8.0 + 1.6 * x1 - 0.9 * x2 + 0.45 * x3 + brand_equity + rng.normal(0.0, 0.8)
            eids.append(100 + i)
            ys.append(yi)
            xs.append([x1, x2, x3])
    cases.append(
        make_case(
            "balanced_fe_correlated",
            "Balanced 25x6 panel with strong entity-predictor correlation favoring FE and extreme upper-tail Hausman p-value (k=3).",
            eids,
            np.array(ys),
            np.array(xs),
        )
    )

    # Case 3: Unbalanced panel with arbitrary non-contiguous entity IDs and interleaved row order.
    rng = np.random.default_rng(20260403)
    id_list = [42, 7, 305, 19, 88, 12, 999, 54, 3, 211, 67, 144, 28, 512]
    lengths = [2, 5, 3, 7, 4, 6, 2, 5, 4, 3, 6, 4, 5, 6]
    rows_raw = []
    for eid, ti in zip(id_list, lengths):
        x_b = rng.normal(0.0, 1.8, size=2)
        u_i = 0.45 * x_b[0] - 0.30 * x_b[1] + rng.normal(0.0, 1.4)
        for _ in range(ti):
            xi = np.array([2.0, -1.0]) + x_b + rng.normal(0.0, 1.0, size=2)
            yi = -2.2 + 2.4 * xi[0] + 1.15 * xi[1] + u_i + rng.normal(0.0, 0.75)
            rows_raw.append((eid, float(yi), xi))
    perm = rng.permutation(len(rows_raw))
    eids = [rows_raw[i][0] for i in perm]
    ys = [rows_raw[i][1] for i in perm]
    xs = [rows_raw[i][2] for i in perm]
    cases.append(
        make_case(
            "unbalanced_interleaved",
            "Unbalanced 14-entity panel with arbitrary IDs and shuffled row order (k=2).",
            eids,
            np.array(ys),
            np.array(xs),
        )
    )

    # Case 4: Unbalanced panel containing singleton entities (T_i = 1).
    rng = np.random.default_rng(20260409)
    lengths = [1, 4, 5, 1, 6, 3, 4, 5, 3, 6, 4, 5]
    eids, ys, xs = [], [], []
    for i, ti in enumerate(lengths):
        x_b = rng.normal(0.0, 1.5, size=2)
        u_i = rng.normal(0.0, 1.5)
        for _ in range(ti):
            xi = x_b + rng.normal([0.5, 2.0], [1.0, 0.9])
            yi = 1.2 + 0.95 * xi[0] - 1.4 * xi[1] + u_i + rng.normal(0.0, 0.7)
            eids.append(i)
            ys.append(yi)
            xs.append(xi)
    cases.append(
        make_case(
            "unbalanced_with_singletons",
            "Unbalanced 12-entity panel including singleton entities with T_i = 1 (k=2).",
            eids,
            np.array(ys),
            np.array(xs),
        )
    )

    # Case 5: Zero random-effect variance boundary (Swamy-Arora truncates sigma_u^2 to 0).
    rng = np.random.default_rng(20260405)
    n_ent, t_len = 15, 4
    eids, ys, xs = [], [], []
    for i in range(n_ent):
        for _ in range(t_len):
            xi = rng.normal(0.0, 1.0, size=2)
            # Pure idiosyncratic noise (u_i = 0) and small between variation -> sigma_u^2 clipped to 0.
            yi = 3.0 + 1.2 * xi[0] - 0.7 * xi[1] + rng.normal(0.0, 1.5)
            eids.append(i + 1)
            ys.append(yi)
            xs.append(xi)
    case5 = make_case(
        "zero_sigma_u_boundary",
        "Balanced 15x4 panel where Swamy-Arora truncates sigma_u^2 to 0 so RE equals pooled OLS.",
        eids,
        np.array(ys),
        np.array(xs),
    )
    assert case5["random_effects"]["sigma_u"] == 0.0, (
        f"Expected truncated sigma_u == 0, got {case5['random_effects']['sigma_u']}"
    )
    cases.append(case5)

    # Case 6: Single predictor (df = 1 in Hausman test), unbalanced panel.
    rng = np.random.default_rng(20260406)
    lengths = [3, 5, 4, 6, 3, 5, 4, 7, 3, 5]
    eids, ys, xs = [], [], []
    for i, ti in enumerate(lengths):
        x_b = rng.normal(0.0, 2.0)
        u_i = 0.55 * x_b + rng.normal(0.0, 1.2)
        for _ in range(ti):
            x0 = x_b + rng.normal(4.0, 1.0)
            yi = -1.5 + 3.1 * x0 + u_i + rng.normal(0.0, 0.8)
            eids.append(10 * (i + 1))
            ys.append(yi)
            xs.append([x0])
    cases.append(
        make_case(
            "single_predictor_unbalanced",
            "Unbalanced 10-entity panel with a single predictor exercising df=1 Hausman test.",
            eids,
            np.array(ys),
            np.array(xs),
        )
    )

    # Case 7: Higher-dimensional balanced panel (k = 5) with large predictor offsets.
    rng = np.random.default_rng(20260407)
    n_ent, t_len, k = 24, 6, 5
    offsets = np.array([1.0e4, 2024.0, -500.0, 10.0, 0.0])
    betas = np.array([0.5, -1.25, 0.8, 2.1, -0.65])
    eids, ys, xs = [], [], []
    for i in range(n_ent):
        x_b = rng.normal(0.0, 1.8, size=k)
        u_i = 0.35 * x_b[0] - 0.25 * x_b[1] + 0.15 * x_b[4] + rng.normal(0.0, 1.3)
        for _ in range(t_len):
            xi_local = x_b + rng.normal(0.0, 1.0, size=k)
            xi = offsets + xi_local
            yi = 12.0 + float(xi_local @ betas) + u_i + rng.normal(0.0, 0.85)
            eids.append(i + 1)
            ys.append(yi)
            xs.append(xi)
    cases.append(
        make_case(
            "higher_dim_large_offset",
            "Balanced 24x6 panel with k=5 predictors including large constant offsets.",
            eids,
            np.array(ys),
            np.array(xs),
        )
    )

    # Case 8: Balanced panel where strong finite-sample misspecification makes V_fe - V_re indefinite.
    rng = np.random.default_rng(20260408)
    n_ent, t_len = 18, 5
    eids, ys, xs = [], [], []
    for i in range(n_ent):
        brand_equity = rng.normal(0.0, 2.5)
        for _ in range(t_len):
            x1 = 0.75 * brand_equity + rng.normal(0.0, 1.1)
            x2 = -0.50 * brand_equity + rng.normal(3.0, 1.3)
            x3 = rng.normal(1.5, 0.8)
            yi = 8.0 + 1.6 * x1 - 0.9 * x2 + 0.45 * x3 + brand_equity + rng.normal(0.0, 0.8)
            eids.append(100 + i)
            ys.append(yi)
            xs.append([x1, x2, x3])
    case8 = make_case(
        "balanced_two_scales_non_pd",
        "Balanced 18x5 panel where V_fe - V_re is indefinite when each has a residual variance of its own.",
        eids,
        np.array(ys),
        np.array(xs),
    )
    own = np.array(case8["fixed_effects"]["covariance"]).reshape(3, 3) - np.array(
        case8["random_effects"]["covariance"]
    ).reshape(4, 4)[1:, 1:]
    assert np.min(np.linalg.eigvalsh(own)) < 0.0, "Expected an indefinite difference with two scales."
    cases.append(case8)

    # Case 9: a campaign that all stores run in the same weeks, and a price of their own.
    n_ent, t_len = 14, 8
    eids, ys, xs = [], [], []
    for i in range(n_ent):
        level = rng.normal(0.0, 1.5)
        for t in range(t_len):
            campaign = 1.0 if t in (2, 3, 6) else 0.0
            price = round(3.0 + 0.2 * level + 0.4 * rng.normal(), 2)
            eids.append(200 + i)
            ys.append(20.0 + level + 2.5 * campaign - 1.4 * price + rng.normal(0.0, 0.7))
            xs.append([campaign, price])
    cases.append(
        make_case(
            "balanced_common_campaign",
            "Balanced 14x8 panel with one predictor that has the same mean in every entity.",
            eids,
            np.array(ys),
            np.array(xs),
        )
    )
    assert cases[-1]["hausman"]["df"] == 1

    # With one scale every case has a test.
    for c in cases:
        assert c["hausman"] is not None, f"Case {c['name']} has no Hausman test."

    return {
        "schema_version": 1,
        "cases": cases,
    }


def main() -> None:
    payload = generate_all()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['cases'])} panel cases to {OUT_PATH.relative_to(ROOT)}")
    for c in payload["cases"]:
        h = c["hausman"]
        h_str = (
            f"H={h['statistic']:.6f}, df={h['df']}, p={h['p_value']:.6e}"
            if h is not None
            else "H=non-PD"
        )
        print(
            f"  {c['name']}: N={c['pooled_ols']['n_obs']}, n={c['pooled_ols']['n_entities']}, "
            f"k={c['pooled_ols']['n_predictors']}, sigma_u={c['random_effects']['sigma_u']:.6f}, {h_str}"
        )


if __name__ == "__main__":
    main()
