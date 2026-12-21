#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for the psychometrics and exploratory factor analysis module.

Implements:
- Cronbach's alpha (raw and standardized), corrected item-total correlations,
  alpha-if-item-deleted, and McDonald's omega total (1-factor PAF, raw and standardized).
- Kaiser-Meyer-Olkin (KMO) overall and per-item MSA, and Bartlett's test of sphericity
  (with SciPy chi-square upper-tail survival p-values).
- Exploratory factor analysis (Principal Components and iterated Principal Axis Factoring
  from SMC initial communalities), Kaiser (1958) normal Varimax rotation cross-checked by
  two independent algorithms (planar Givens sweeps and SVD polar iteration), and Thomson
  regression factor scores for in-sample and out-of-sample respondents.

Usage:
    python3 tools/reference/measure/generate_keys.py

Writes tests/fixtures/measure_keys.json with 100% synthetic data and no machine-local paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "measure_keys.json"


def _canonicalize_columns(
    loadings: np.ndarray, rot: np.ndarray | None = None, sort_by_ss: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """Optionally sort columns by descending sum of squared loadings, then flip each column so
    its largest-magnitude entry (ties broken by lowest row index) is positive."""
    l_out = loadings.copy()
    t_out = rot.copy() if rot is not None else None
    m = l_out.shape[1]

    if sort_by_ss:
        col_ss = np.sum(l_out**2, axis=0)
        order = sorted(range(m), key=lambda k: (-float(col_ss[k]), k))
        l_out = l_out[:, order]
        if t_out is not None:
            t_out = t_out[:, order]

    for k in range(m):
        col = l_out[:, k]
        max_idx = int(np.argmax(np.abs(col)))
        if col[max_idx] < 0.0:
            l_out[:, k] = -col
            if t_out is not None:
                t_out[:, k] = -t_out[:, k]

    return l_out, t_out


def _eigh_desc(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric eigendecomposition sorted descending with canonical positive max-abs signs."""
    evals, evecs = np.linalg.eigh(0.5 * (mat + mat.T))
    evals = evals[::-1].copy()
    evecs = evecs[:, ::-1].copy()
    evecs, _ = _canonicalize_columns(evecs, sort_by_ss=False)
    return evals, evecs


def _varimax_svd(
    unrotated: np.ndarray, tol: float = 1e-14, max_iter: int = 5000
) -> tuple[np.ndarray, np.ndarray]:
    """Independent Route B: SVD / polar-decomposition Kaiser normal Varimax."""
    p, m = unrotated.shape
    if m == 1:
        l_can, t_can = _canonicalize_columns(unrotated, np.eye(1), sort_by_ss=False)
        assert t_can is not None
        return l_can, t_can

    h = np.linalg.norm(unrotated, axis=1)
    b0 = np.zeros_like(unrotated)
    nz = h > 0.0
    b0[nz] = unrotated[nz] / h[nz, None]

    t = np.eye(m, dtype=np.float64)
    for _ in range(max_iter):
        b = b0 @ t
        b2 = b * b
        grad_b = b * b2 - (b * np.sum(b2, axis=0, keepdims=True)) / p
        u, _s, vt = np.linalg.svd(b0.T @ grad_b, full_matrices=False)
        t_new = u @ vt
        if float(np.max(np.abs(t_new - t))) <= tol:
            t = t_new
            break
        t = t_new

    rot_loadings = unrotated @ t
    l_can, t_can = _canonicalize_columns(rot_loadings, t, sort_by_ss=True)
    assert t_can is not None
    return l_can, t_can


def _varimax_givens(
    unrotated: np.ndarray, tol: float = 1e-12, max_iter: int = 1000
) -> tuple[np.ndarray, np.ndarray]:
    """Route A: Kaiser (1958) normal Varimax via planar Givens sweeps."""
    p, m = unrotated.shape
    if m == 1:
        l_can, t_can = _canonicalize_columns(unrotated, np.eye(1), sort_by_ss=False)
        assert t_can is not None
        return l_can, t_can

    h = np.linalg.norm(unrotated, axis=1)
    b = np.zeros_like(unrotated)
    nz = h > 0.0
    b[nz] = unrotated[nz] / h[nz, None]
    t = np.eye(m, dtype=np.float64)

    for _ in range(max_iter):
        max_phi = 0.0
        for r in range(m):
            for s in range(r + 1, m):
                xr = b[:, r]
                xs = b[:, s]
                u = xr * xr - xs * xs
                v = 2.0 * xr * xs
                a_sum = float(np.sum(u))
                b_sum = float(np.sum(v))
                c_sum = float(np.sum(u * u - v * v))
                d_sum = float(2.0 * np.sum(u * v))
                x_num = d_sum - 2.0 * a_sum * b_sum / p
                y_den = c_sum - (a_sum * a_sum - b_sum * b_sum) / p
                if np.hypot(x_num, y_den) <= 1e-30:
                    continue
                phi = 0.25 * float(np.arctan2(x_num, y_den))
                max_phi = max(max_phi, abs(phi))
                if phi == 0.0:
                    continue
                cp, sp = float(np.cos(phi)), float(np.sin(phi))
                b_r = b[:, r].copy()
                b_s = b[:, s].copy()
                b[:, r] = b_r * cp + b_s * sp
                b[:, s] = -b_r * sp + b_s * cp
                t_r = t[:, r].copy()
                t_s = t[:, s].copy()
                t[:, r] = t_r * cp + t_s * sp
                t[:, s] = -t_r * sp + t_s * cp
        if max_phi <= tol:
            break

    rot_loadings = unrotated @ t
    l_can, t_can = _canonicalize_columns(rot_loadings, t, sort_by_ss=True)
    assert t_can is not None
    return l_can, t_can


def _compute_omega_1f(corr: np.ndarray, std_devs: np.ndarray, item_vars: np.ndarray) -> tuple[float | None, float | None]:
    p = corr.shape[0]
    try:
        r_inv = np.linalg.inv(corr)
        h2 = np.clip(1.0 - 1.0 / np.diag(r_inv), 0.0, 1.0)
    except np.linalg.LinAlgError:
        off = np.abs(corr.copy())
        np.fill_diagonal(off, 0.0)
        h2 = np.max(off, axis=1)

    lam = np.zeros(p, dtype=np.float64)
    converged = False
    for _ in range(1000):
        r_red = corr.copy()
        np.fill_diagonal(r_red, h2)
        evals, evecs = _eigh_desc(r_red)
        if evals[0] < 0.0:
            return None, None
        if evals[0] == 0.0:
            return 0.0, 0.0
        lam = evecs[:, 0] * float(np.sqrt(evals[0]))
        h2_new = lam * lam
        if np.any(h2_new >= 1.0):
            return None, None
        if float(np.max(np.abs(h2_new - h2))) <= 1e-12:
            h2 = h2_new
            converged = True
            break
        h2 = h2_new

    if not converged:
        return None, None

    psi = 1.0 - h2
    sum_l_std = float(np.sum(lam))
    omega_std = (sum_l_std**2) / (sum_l_std**2 + float(np.sum(psi)))
    sum_l_cov = float(np.sum(std_devs * lam))
    omega_cov = (sum_l_cov**2) / (sum_l_cov**2 + float(np.sum(item_vars * psi)))
    return float(omega_cov), float(omega_std)


def ref_scale_reliability(x: np.ndarray) -> dict:
    n, p = x.shape
    cov = np.cov(x, rowvar=False, ddof=1)
    item_vars = np.diag(cov)
    std_devs = np.sqrt(item_vars)
    corr = np.corrcoef(x, rowvar=False)
    np.fill_diagonal(corr, 1.0)

    total = np.sum(x, axis=1)
    total_var = float(np.var(total, ddof=1))
    alpha = (p / (p - 1.0)) * (1.0 - float(np.sum(item_vars)) / total_var)

    tri = corr[np.triu_indices(p, k=1)]
    r_bar = float(np.mean(tri))
    alpha_std = (p * r_bar) / (1.0 + (p - 1.0) * r_bar)

    r_it = []
    alpha_del: list[float | None] = []
    for j in range(p):
        rest = total - x[:, j]
        r_it.append(float(np.corrcoef(x[:, j], rest)[0, 1]))
        if p == 2:
            alpha_del.append(None)
        else:
            rest_var = float(np.var(rest, ddof=1))
            sum_vars_wo = float(np.sum(np.delete(item_vars, j)))
            alpha_del.append(((p - 1.0) / (p - 2.0)) * (1.0 - sum_vars_wo / rest_var))

    omega_cov, omega_std = _compute_omega_1f(corr, std_devs, item_vars)

    return {
        "cronbach_alpha": float(alpha),
        "standardized_alpha": float(alpha_std),
        "omega_total": omega_cov,
        "omega_total_standardized": omega_std,
        "corrected_item_total_correlations": r_it,
        "alpha_if_item_deleted": alpha_del,
        "item_variances": item_vars.tolist(),
        "total_variance": total_var,
        "mean_inter_item_correlation": r_bar,
        "n_obs": n,
        "n_items": p,
    }


def ref_factor_adequacy(x: np.ndarray) -> dict:
    n, p = x.shape
    corr = np.corrcoef(x, rowvar=False)
    np.fill_diagonal(corr, 1.0)
    r_inv = np.linalg.inv(corr)
    sign, log_det = np.linalg.slogdet(corr)
    assert sign > 0.0
    log_det = min(float(log_det), 0.0)

    d = np.sqrt(np.diag(r_inv))
    q = -r_inv / np.outer(d, d)
    r2 = corr * corr
    q2 = q * q
    np.fill_diagonal(r2, 0.0)
    np.fill_diagonal(q2, 0.0)

    r2_row = np.sum(r2, axis=1)
    q2_row = np.sum(q2, axis=1)
    item_msa = np.where(r2_row + q2_row > 0.0, r2_row / (r2_row + q2_row), 0.0)
    tot_r2 = float(np.sum(r2))
    tot_q2 = float(np.sum(q2))
    kmo = tot_r2 / (tot_r2 + tot_q2) if (tot_r2 + tot_q2) > 0.0 else 0.0

    df = p * (p - 1) // 2
    chi2_stat = max(0.0, -(n - 1.0 - (2.0 * p + 5.0) / 6.0) * log_det)
    p_val = float(chi2.sf(chi2_stat, df=df))

    return {
        "kmo": float(kmo),
        "item_msa": item_msa.tolist(),
        "bartlett_chi_square": float(chi2_stat),
        "bartlett_df": df,
        "bartlett_p_value": p_val,
        "log_det_correlation": log_det,
        "n_obs": n,
        "n_items": p,
    }


def ref_efa(
    x: np.ndarray,
    x_oos: np.ndarray,
    n_factors: int,
    extraction: str,
    rotation: str,
) -> dict:
    n, p = x.shape
    means = np.mean(x, axis=0)
    sds = np.std(x, axis=0, ddof=1)
    z = (x - means) / sds
    z_oos = (x_oos - means) / sds
    corr = np.corrcoef(x, rowvar=False)
    np.fill_diagonal(corr, 1.0)
    evals_r, evecs_r = _eigh_desc(corr)

    if extraction == "PrincipalComponents":
        unrot = evecs_r[:, :n_factors] * np.sqrt(evals_r[:n_factors])[None, :]
    elif extraction == "PrincipalAxisFactoring":
        r_inv = np.linalg.inv(corr)
        h2 = np.clip(1.0 - 1.0 / np.diag(r_inv), 0.0, 1.0)
        unrot = np.zeros((p, n_factors), dtype=np.float64)
        converged = False
        for _ in range(1000):
            r_red = corr.copy()
            np.fill_diagonal(r_red, h2)
            ev, evc = _eigh_desc(r_red)
            assert np.all(ev[:n_factors] > 0.0), "non-positive reduced eigenvalue"
            unrot = evc[:, :n_factors] * np.sqrt(ev[:n_factors])[None, :]
            h2_new = np.sum(unrot**2, axis=1)
            assert np.all(h2_new < 1.0), "unexpected Heywood case in reference fixture"
            if float(np.max(np.abs(h2_new - h2))) <= 1e-12:
                h2 = h2_new
                converged = True
                break
            h2 = h2_new
        assert converged, "PAF failed to converge on synthetic fixture"
    else:
        raise ValueError(f"Unknown extraction: {extraction}")

    if rotation == "None":
        loadings = unrot.copy()
        rot_mat = np.eye(n_factors, dtype=np.float64)
    elif rotation == "Varimax":
        loadings_a, rot_a = _varimax_givens(unrot)
        loadings_b, rot_b = _varimax_svd(unrot)
        # Dual-route verification: Kaiser planar Givens vs SVD polar iteration must agree.
        max_diff_l = float(np.max(np.abs(loadings_a - loadings_b)))
        max_diff_t = float(np.max(np.abs(rot_a - rot_b)))
        assert max_diff_l < 1e-11, f"Varimax dual-route loading mismatch: {max_diff_l}"
        assert max_diff_t < 1e-11, f"Varimax dual-route rotation mismatch: {max_diff_t}"
        # Verify orthogonality and communality invariance.
        assert float(np.max(np.abs(rot_a.T @ rot_a - np.eye(n_factors)))) < 1e-13
        h2_unrot = np.sum(unrot**2, axis=1)
        h2_rot = np.sum(loadings_a**2, axis=1)
        assert float(np.max(np.abs(h2_unrot - h2_rot))) < 1e-13
        loadings = loadings_a
        rot_mat = rot_a
    else:
        raise ValueError(f"Unknown rotation: {rotation}")

    communalities = np.sum(loadings**2, axis=1)
    if extraction == "PrincipalComponents":
        communalities = np.minimum(communalities, 1.0)
    uniquenesses = np.maximum(1.0 - communalities, 0.0)
    var_exp = np.sum(loadings**2, axis=0)
    prop_var = var_exp / p
    cum_var = np.cumsum(prop_var)

    weights = np.linalg.solve(corr, loadings)
    scores = z @ weights
    scores_oos = z_oos @ weights

    return {
        "n_factors": n_factors,
        "extraction": extraction,
        "rotation": rotation,
        "loadings": loadings.tolist(),
        "communalities": communalities.tolist(),
        "uniquenesses": uniquenesses.tolist(),
        "eigenvalues": evals_r.tolist(),
        "variance_explained": var_exp.tolist(),
        "proportion_variance": prop_var.tolist(),
        "cumulative_variance": cum_var.tolist(),
        "rotation_matrix": rot_mat.tolist(),
        "factor_score_weights": weights.tolist(),
        "item_means": means.tolist(),
        "item_std_devs": sds.tolist(),
        "scores_in_sample": scores.tolist(),
        "scores_out_of_sample": scores_oos.tolist(),
    }


def _simulate_factor_survey(
    seed: int,
    n: int,
    n_oos: int,
    true_loadings: np.ndarray,
    noise_sds: np.ndarray,
    item_shifts: np.ndarray,
    item_scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p, m = true_loadings.shape
    f_all = rng.standard_normal((n + n_oos, m))
    eps_all = rng.standard_normal((n + n_oos, p)) * noise_sds[None, :]
    raw = f_all @ true_loadings.T + eps_all
    scaled = raw * item_scales[None, :] + item_shifts[None, :]
    # Round to 6 decimals so JSON fixtures stay compact and exact across Python/Rust parsing.
    scaled = np.round(scaled, 6)
    return scaled[:n], scaled[n:]


def build_case(
    name: str,
    description: str,
    x: np.ndarray,
    x_oos: np.ndarray,
    efa_specs: list[tuple[int, str, str]],
) -> dict:
    rel = ref_scale_reliability(x)
    adeq = ref_factor_adequacy(x)
    efa_runs = [
        ref_efa(x, x_oos, n_f, ext, rot) for (n_f, ext, rot) in efa_specs
    ]
    return {
        "name": name,
        "description": description,
        "data": x.tolist(),
        "out_of_sample": x_oos.tolist(),
        "scale_reliability": rel,
        "factor_adequacy": adeq,
        "efa_runs": efa_runs,
    }


def generate_all() -> dict:
    cases: list[dict] = []

    # Case 1: Clean 2-factor synthetic survey (n=120, p=6), unequal loadings so omega_t > alpha.
    l1 = np.array(
        [
            [0.88, 0.05],
            [0.78, 0.08],
            [0.64, 0.10],
            [0.08, 0.85],
            [0.05, 0.76],
            [0.12, 0.62],
        ]
    )
    x1, oos1 = _simulate_factor_survey(
        seed=20260501,
        n=120,
        n_oos=4,
        true_loadings=l1,
        noise_sds=np.array([0.45, 0.58, 0.72, 0.48, 0.60, 0.74]),
        item_shifts=np.array([4.0, 3.8, 3.5, 4.2, 3.9, 3.6]),
        item_scales=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    )
    cases.append(
        build_case(
            "two_factor_simple_structure",
            "Synthetic 120x6 two-factor survey with clean simple structure.",
            x1,
            oos1,
            [
                (2, "PrincipalComponents", "None"),
                (2, "PrincipalComponents", "Varimax"),
                (2, "PrincipalAxisFactoring", "None"),
                (2, "PrincipalAxisFactoring", "Varimax"),
            ],
        )
    )

    # Case 2: 3-factor synthetic survey (n=180, p=9) with unequal item scales and cross-loadings.
    l2 = np.array(
        [
            [0.82, 0.12, 0.04],
            [0.75, 0.18, 0.06],
            [0.68, 0.05, 0.14],
            [0.15, 0.84, 0.08],
            [0.10, 0.74, 0.16],
            [0.06, 0.66, 0.12],
            [0.08, 0.10, 0.86],
            [0.14, 0.05, 0.76],
            [0.04, 0.15, 0.65],
        ]
    )
    x2, oos2 = _simulate_factor_survey(
        seed=20260502,
        n=180,
        n_oos=5,
        true_loadings=l2,
        noise_sds=np.array([0.52, 0.60, 0.68, 0.48, 0.62, 0.70, 0.46, 0.58, 0.71]),
        item_shifts=np.array([5.0, 4.5, 3.0, 10.0, 9.0, 8.0, 2.5, 2.0, 1.5]),
        item_scales=np.array([1.0, 1.4, 0.8, 2.5, 2.0, 1.8, 0.6, 0.9, 1.2]),
    )
    cases.append(
        build_case(
            "three_factor_heterogeneous_scales",
            "Synthetic 180x9 three-factor survey with unequal item scales and cross-loadings.",
            x2,
            oos2,
            [
                (3, "PrincipalComponents", "Varimax"),
                (3, "PrincipalAxisFactoring", "None"),
                (3, "PrincipalAxisFactoring", "Varimax"),
            ],
        )
    )

    # Case 3: Single-factor congeneric scale (n=100, p=5) where omega_t strictly exceeds alpha.
    l3 = np.array([[0.90], [0.82], [0.74], [0.58], [0.46]])
    x3, oos3 = _simulate_factor_survey(
        seed=20260503,
        n=100,
        n_oos=3,
        true_loadings=l3,
        noise_sds=np.sqrt(1.0 - l3[:, 0] ** 2),
        item_shifts=np.array([4.0, 4.1, 3.9, 3.7, 3.5]),
        item_scales=np.array([1.2, 1.0, 1.1, 0.9, 1.3]),
    )
    c3 = build_case(
        "single_factor_congeneric",
        "Synthetic 100x5 single-factor congeneric scale where omega_total > cronbach_alpha.",
        x3,
        oos3,
        [
            (1, "PrincipalComponents", "None"),
            (1, "PrincipalAxisFactoring", "None"),
            (1, "PrincipalAxisFactoring", "Varimax"),
        ],
    )
    assert c3["scale_reliability"]["omega_total"] is not None
    assert c3["scale_reliability"]["omega_total"] > c3["scale_reliability"]["cronbach_alpha"]
    cases.append(c3)

    # Case 4: Two-item scale (n=60, p=2), exercising p=2 alpha_if_item_deleted=None and df=1 Bartlett.
    l4 = np.array([[0.82], [0.76]])
    x4, oos4 = _simulate_factor_survey(
        seed=20260504,
        n=60,
        n_oos=2,
        true_loadings=l4,
        noise_sds=np.array([0.55, 0.62]),
        item_shifts=np.array([3.5, 4.0]),
        item_scales=np.array([1.0, 1.5]),
    )
    c4 = build_case(
        "two_item_scale",
        "Synthetic 60x2 two-item scale exercising alpha_if_item_deleted=None and df=1 Bartlett.",
        x4,
        oos4,
        [
            (1, "PrincipalComponents", "None"),
            (1, "PrincipalAxisFactoring", "None"),
        ],
    )
    assert c4["scale_reliability"]["alpha_if_item_deleted"] == [None, None]
    cases.append(c4)

    # Case 5: Large constant offsets and reverse-coded items (negative loadings/correlations).
    l5 = np.array(
        [
            [0.84, 0.06],
            [-0.78, -0.05],  # reverse-coded on factor 1
            [0.72, 0.10],
            [0.05, 0.86],
            [0.08, -0.75],  # reverse-coded on factor 2
            [0.10, 0.69],
        ]
    )
    x5, oos5 = _simulate_factor_survey(
        seed=20260505,
        n=90,
        n_oos=3,
        true_loadings=l5,
        noise_sds=np.array([0.50, 0.56, 0.64, 0.48, 0.58, 0.66]),
        item_shifts=np.array([10000.0, -500.0, 2025.0, 5000.0, 100.0, -1200.0]),
        item_scales=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    )
    cases.append(
        build_case(
            "large_offsets_reverse_coded",
            "Synthetic 90x6 two-factor survey with large constant offsets and reverse-coded items.",
            x5,
            oos5,
            [
                (2, "PrincipalComponents", "Varimax"),
                (2, "PrincipalAxisFactoring", "Varimax"),
            ],
        )
    )

    # Case 6: Near-spherical / low-correlation survey (Bartlett non-significant, power-series chi2 tail).
    rng6 = np.random.default_rng(20260506)
    x6 = np.round(rng6.normal(loc=3.0, scale=1.0, size=(150, 6)), 6)
    oos6 = np.round(rng6.normal(loc=3.0, scale=1.0, size=(3, 6)), 6)
    c6 = build_case(
        "near_spherical_low_kmo",
        "Synthetic 150x6 independent normal items testing low KMO and non-significant Bartlett test.",
        x6,
        oos6,
        [
            (2, "PrincipalComponents", "None"),
            (2, "PrincipalComponents", "Varimax"),
        ],
    )
    assert c6["factor_adequacy"]["bartlett_p_value"] > 0.05
    cases.append(c6)

    # Case 7: Higher-dimensional 4-factor synthetic survey (n=240, p=12, Bartlett df=66).
    l7 = np.array(
        [
            [0.84, 0.06, 0.04, 0.02],
            [0.78, 0.08, 0.05, 0.03],
            [0.70, 0.05, 0.08, 0.04],
            [0.06, 0.85, 0.05, 0.04],
            [0.08, 0.77, 0.06, 0.02],
            [0.04, 0.69, 0.07, 0.06],
            [0.05, 0.06, 0.83, 0.05],
            [0.03, 0.08, 0.76, 0.07],
            [0.07, 0.04, 0.68, 0.06],
            [0.04, 0.05, 0.06, 0.86],
            [0.06, 0.03, 0.05, 0.78],
            [0.05, 0.07, 0.04, 0.67],
        ]
    )
    x7, oos7 = _simulate_factor_survey(
        seed=20260507,
        n=240,
        n_oos=4,
        true_loadings=l7,
        noise_sds=np.array([0.48, 0.56, 0.64] * 4),
        item_shifts=np.linspace(2.0, 5.0, 12),
        item_scales=np.array([1.0, 1.1, 0.9, 1.2, 0.8, 1.0, 1.3, 0.9, 1.1, 1.0, 0.85, 1.15]),
    )
    cases.append(
        build_case(
            "four_factor_twelve_items",
            "Synthetic 240x12 four-factor survey exercising df=66 Bartlett test and 4-factor Varimax.",
            x7,
            oos7,
            [
                (4, "PrincipalComponents", "Varimax"),
                (4, "PrincipalAxisFactoring", "None"),
                (4, "PrincipalAxisFactoring", "Varimax"),
            ],
        )
    )

    return {
        "schema_version": 1,
        "cases": cases,
    }


def main() -> None:
    payload = generate_all()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['cases'])} measure cases to {OUT_PATH.relative_to(ROOT)}")
    for c in payload["cases"]:
        rel = c["scale_reliability"]
        adeq = c["factor_adequacy"]
        om = (
            f"{rel['omega_total']:.6f}"
            if rel["omega_total"] is not None
            else "None"
        )
        print(
            f"  {c['name']}: n={rel['n_obs']}, p={rel['n_items']}, "
            f"alpha={rel['cronbach_alpha']:.6f}, alpha_std={rel['standardized_alpha']:.6f}, "
            f"omega={om}, KMO={adeq['kmo']:.6f}, "
            f"Bartlett chi2={adeq['bartlett_chi_square']:.4f} (df={adeq['bartlett_df']}, p={adeq['bartlett_p_value']:.4e}), "
            f"efa_runs={len(c['efa_runs'])}"
        )


if __name__ == "__main__":
    main()
