#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent 60-digit answer-key generator for the marketing experimentation
and A/B testing module (src/experiment.rs).

Computes reference answers in 60-digit mpmath for:
  - Wilson (1927) binomial score intervals
  - Two-proportion comparison: pooled z-test, Pearson chi-square, Wilks G-test,
    and the hybrid Wilson score confidence interval for a difference, as
    src/experiment.rs defines it (Newcombe 1998, not opened, is a background reference)
  - Sample ratio mismatch (SRM) Pearson chi-square goodness-of-fit test
  - Welch unequal-variance two-sample t-test (Welch 1947, not opened)
  - Deng, Xu, Kohavi, and Walker (2013) CUPED covariate adjustment
  - Lin (2013) interacted OLS ANCOVA with MacKinnon and White (1985) HC2/HC3 SE
  - Bonferroni (Dunn 1961), Holm (1979, not opened), and Benjamini-Hochberg (1995)
    multiplicity adjustments
  - Two-sample normal-approximation sample size and exact inverse MDE for
    proportions and means, by the formulas in src/experiment.rs (background
    references, not opened: Fleiss, Levin, and Paik 2003; Cohen 1988)

Some outputs are checked against SciPy or NumPy in binary64: the Pearson
chi-square and G statistics with their p-values (when the difference in rates
exceeds 1e-6 and both groups have at most 1e9 trials), the SRM statistic and
p-value (at most 1e12 observations), the Welch statistic, p-value and degrees of
freedom (when both groups vary and every value is below 1e5 in absolute value), the Lin
ANCOVA estimate and standard error, and the Benjamini-Hochberg adjustments. The
tolerances are 1e-10 to 1e-13. The CUPED variance ratio is checked against
1 - rho^2 at 60 digits. Every other output has one calculation.

Usage:
    python3 tools/reference/experiment/generate_keys.py

Writes tests/fixtures/experiment_keys.json and its SHA-256 seal.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy import stats

mp.mp.dps = 60

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "experiment_keys.json"


def exact(value: float | int) -> mp.mpf:
    """Convert an IEEE binary64 float or int to its exact rational value in mpmath."""
    if isinstance(value, int):
        return mp.mpf(value)
    num, den = float(value).as_integer_ratio()
    return mp.mpf(num) / mp.mpf(den)


def to_f64(val: mp.mpf) -> float:
    """Round a 60-digit mpf cleanly via decimal string to IEEE binary64."""
    return float(mp.nstr(val, 25))


def normal_upper_quantile_mp(tail: mp.mpf) -> mp.mpf:
    """Phi^{-1}(1 - tail) = sqrt(2) * erfinv(1 - 2 * tail) via root-finding on erfc."""
    if tail == mp.mpf("0.5"):
        return mp.mpf(0)
    if tail > mp.mpf("0.5"):
        return -normal_upper_quantile_mp(mp.mpf(1) - tail)
    z0 = mp.mpf(stats.norm.isf(float(tail)))
    return mp.findroot(lambda z: mp.mpf("0.5") * mp.erfc(z / mp.sqrt(2)) - tail, z0)


def normal_quantile_mp(p: mp.mpf) -> mp.mpf:
    if p >= mp.mpf("0.5"):
        return normal_upper_quantile_mp(mp.mpf(1) - p)
    return -normal_upper_quantile_mp(p)


def normal_two_sided_p_mp(z: mp.mpf) -> mp.mpf:
    return mp.erfc(abs(z) / mp.sqrt(2))


def chi2_survival_mp(stat: mp.mpf, df: int) -> mp.mpf:
    if stat == 0:
        return mp.mpf(1)
    return mp.gammainc(mp.mpf(df) / 2, stat / 2, regularized=True)


def student_t_two_sided_p_mp(t_val: mp.mpf, df: mp.mpf) -> mp.mpf:
    at = abs(t_val)
    if at == 0:
        return mp.mpf(1)
    x = df / (df + at * at)
    return mp.betainc(df / 2, mp.mpf("0.5"), 0, x, regularized=True)


def student_t_upper_quantile_mp(tail: mp.mpf, df: mp.mpf) -> mp.mpf:
    target = 2 * tail
    t0 = mp.mpf(stats.t.isf(float(tail), float(df)))
    return mp.findroot(lambda t: student_t_two_sided_p_mp(t, df) - target, t0)


# ---------------------------------------------------------------------------
# 1. Wilson interval & Two-proportion test
# ---------------------------------------------------------------------------


def wilson_mp(successes: int, trials: int, confidence: float) -> dict:
    conf = exact(confidence)
    z = normal_upper_quantile_mp((mp.mpf(1) - conf) / 2)
    z2 = z * z
    n = mp.mpf(trials)
    p = mp.mpf(successes) / n
    q = mp.mpf(trials - successes) / n
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half_width = (z / denom) * mp.sqrt(p * q / n + z2 / (4 * n * n))
    lower = mp.mpf(0) if successes == 0 else max(mp.mpf(0), center - half_width)
    upper = mp.mpf(1) if successes == trials else min(mp.mpf(1), center + half_width)
    return {
        "successes": successes,
        "trials": trials,
        "confidence": confidence,
        "rate": to_f64(p),
        "lower": to_f64(lower),
        "upper": to_f64(upper),
        "center": to_f64(center),
        "half_width": to_f64(half_width),
        "_mp": (p, lower, upper),
    }


def two_proportion_mp(
    x1: int, n1: int, x2: int, n2: int, confidence: float
) -> dict:
    w1 = wilson_mp(x1, n1, confidence)
    w2 = wilson_mp(x2, n2, confidence)
    p1, l1, u1 = w1["_mp"]
    p2, l2, u2 = w2["_mp"]
    diff = p2 - p1
    rel_lift = None if x1 == 0 else to_f64(diff / p1)

    x_pool = mp.mpf(x1 + x2)
    n_pool = mp.mpf(n1 + n2)
    p_pool = x_pool / n_pool
    q_pool = mp.mpf((n1 - x1) + (n2 - x2)) / n_pool

    # Hybrid Wilson score interval for p2 - p1, as src/experiment.rs defines it
    delta_lo = mp.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    delta_hi = mp.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    ci_lower = max(mp.mpf(-1), diff - delta_lo)
    ci_upper = min(mp.mpf(1), diff + delta_hi)

    if x1 + x2 == 0 or x1 + x2 == n1 + n2:
        pooled_se = mp.mpf(0)
        z_stat = mp.mpf(0)
        p_val = mp.mpf(1)
        chi2_stat = mp.mpf(0)
        chi2_p = mp.mpf(1)
        g_stat = mp.mpf(0)
        g_p = mp.mpf(1)
    else:
        pooled_se = mp.sqrt(p_pool * q_pool * (1 / mp.mpf(n1) + 1 / mp.mpf(n2)))
        z_stat = diff / pooled_se
        p_val = normal_two_sided_p_mp(z_stat)
        chi2_stat = z_stat * z_stat
        chi2_p = chi2_survival_mp(chi2_stat, 1)

        cells = [
            (mp.mpf(x1), mp.mpf(n1) * p_pool),
            (mp.mpf(n1 - x1), mp.mpf(n1) * q_pool),
            (mp.mpf(x2), mp.mpf(n2) * p_pool),
            (mp.mpf(n2 - x2), mp.mpf(n2) * q_pool),
        ]
        g_sum = mp.mpf(0)
        for o, e in cells:
            if o > 0:
                g_sum += o * mp.log(o / e)
        g_stat = max(mp.mpf(0), 2 * g_sum)
        g_p = chi2_survival_mp(g_stat, 1)

        # Cross-check with SciPy for moderate counts where float64 has no cancellation.
        if n1 <= 10**9 and n2 <= 10**9 and abs(float(diff)) > 1e-6:
            table = np.array([[x1, n1 - x1], [x2, n2 - x2]], dtype=float)
            chi2_sp, p_chi2_sp, _, _ = stats.chi2_contingency(table, correction=False)
            g_sp, p_g_sp, _, _ = stats.chi2_contingency(
                table, correction=False, lambda_="log-likelihood"
            )
            assert abs(chi2_sp - float(chi2_stat)) <= 1e-10 * max(1.0, float(chi2_stat))
            assert abs(p_chi2_sp - float(chi2_p)) <= 1e-11
            assert abs(g_sp - float(g_stat)) <= 1e-10 * max(1.0, float(g_stat))
            assert abs(p_g_sp - float(g_p)) <= 1e-11

    return {
        "control_successes": x1,
        "control_trials": n1,
        "treatment_successes": x2,
        "treatment_trials": n2,
        "confidence": confidence,
        "control_rate": to_f64(p1),
        "treatment_rate": to_f64(p2),
        "difference": to_f64(diff),
        "relative_lift": rel_lift,
        "pooled_rate": to_f64(p_pool),
        "pooled_se": to_f64(pooled_se),
        "z_statistic": to_f64(z_stat),
        "p_value": to_f64(p_val),
        "chi_square_statistic": to_f64(chi2_stat),
        "chi_square_p_value": to_f64(chi2_p),
        "g_statistic": to_f64(g_stat),
        "g_p_value": to_f64(g_p),
        "ci_lower": to_f64(ci_lower),
        "ci_upper": to_f64(ci_upper),
    }


def srm_mp(observed: list[int], expected_shares: list[float]) -> dict:
    shares = [exact(s) for s in expected_shares]
    share_sum = mp.fsum(shares)
    norm_shares = [s / share_sum for s in shares]
    total = mp.mpf(sum(observed))
    expected_counts = [total * s for s in norm_shares]
    observed_shares = [mp.mpf(o) / total for o in observed]
    stat = mp.fsum(
        ((mp.mpf(o) - e) ** 2) / e for o, e in zip(observed, expected_counts)
    )
    df = len(observed) - 1
    p_val = chi2_survival_mp(stat, df)

    # Cross-check with SciPy chisquare for moderate counts.
    if sum(observed) <= 10**12:
        obs_arr = np.array(observed, dtype=float)
        exp_arr = np.array([float(e) for e in expected_counts], dtype=float)
        res = stats.chisquare(obs_arr, f_exp=exp_arr)
        assert abs(res.statistic - float(stat)) <= 1e-10 * max(1.0, float(stat))
        assert abs(res.pvalue - float(p_val)) <= 1e-11

    return {
        "observed": observed,
        "expected_shares": expected_shares,
        "statistic": to_f64(stat),
        "df": df,
        "p_value": to_f64(p_val),
        "observed_shares": [to_f64(s) for s in observed_shares],
        "expected_counts": [to_f64(e) for e in expected_counts],
    }


# ---------------------------------------------------------------------------
# 2. Welch t-test, CUPED, and Lin (2013) ANCOVA
# ---------------------------------------------------------------------------


def mean_var_mp(values: list[float]) -> tuple[mp.mpf, mp.mpf]:
    xs = [exact(v) for v in values]
    n = mp.mpf(len(xs))
    m = mp.fsum(xs) / n
    v = mp.fsum((x - m) ** 2 for x in xs) / (n - 1)
    return m, v


def welch_mp(control: list[float], treatment: list[float], confidence: float) -> dict:
    mc, vc = mean_var_mp(control)
    mt, vt = mean_var_mp(treatment)
    nc = mp.mpf(len(control))
    nt = mp.mpf(len(treatment))
    sec2 = vc / nc
    set2 = vt / nt
    se2 = sec2 + set2
    se = mp.sqrt(se2)
    df = (se2 * se2) / ((sec2 * sec2) / (nc - 1) + (set2 * set2) / (nt - 1))
    diff = mt - mc
    t_stat = diff / se
    p_val = student_t_two_sided_p_mp(t_stat, df)
    conf = exact(confidence)
    t_crit = student_t_upper_quantile_mp((mp.mpf(1) - conf) / 2, df)
    ci_lower = diff - t_crit * se
    ci_upper = diff + t_crit * se

    # Cross-check with SciPy ttest_ind(equal_var=False) when both groups vary and no huge offset.
    if vc > 0 and vt > 0 and max(abs(x) for x in control + treatment) < 1e5:
        sp = stats.ttest_ind(treatment, control, equal_var=False)
        assert abs(sp.statistic - float(t_stat)) <= 1e-11 * max(1.0, abs(float(t_stat)))
        assert abs(sp.pvalue - float(p_val)) <= 1e-11
        assert abs(sp.df - float(df)) <= 1e-11 * max(1.0, float(df))

    return {
        "control": control,
        "treatment": treatment,
        "confidence": confidence,
        "control_mean": to_f64(mc),
        "treatment_mean": to_f64(mt),
        "control_variance": to_f64(vc),
        "treatment_variance": to_f64(vt),
        "difference": to_f64(diff),
        "standard_error": to_f64(se),
        "t_statistic": to_f64(t_stat),
        "df": to_f64(df),
        "p_value": to_f64(p_val),
        "ci_lower": to_f64(ci_lower),
        "ci_upper": to_f64(ci_upper),
    }


def cuped_mp(
    control_y: list[float],
    control_x: list[float],
    treatment_y: list[float],
    treatment_x: list[float],
    confidence: float,
) -> dict:
    cy = [exact(v) for v in control_y]
    cx = [exact(v) for v in control_x]
    ty = [exact(v) for v in treatment_y]
    tx = [exact(v) for v in treatment_x]
    all_y = cy + ty
    all_x = cx + tx
    n_tot = mp.mpf(len(all_y))

    unadj_diff = mp.fsum(ty) / len(ty) - mp.fsum(cy) / len(cy)
    x_bar = mp.fsum(all_x) / n_tot
    y_bar = mp.fsum(all_y) / n_tot
    s_xx = mp.fsum((x - x_bar) ** 2 for x in all_x)
    s_yy = mp.fsum((y - y_bar) ** 2 for y in all_y)
    s_xy = mp.fsum((x - x_bar) * (y - y_bar) for x, y in zip(all_x, all_y))
    unadj_var = s_yy / (n_tot - 1)

    if s_xx == 0 or s_yy == 0:
        theta = mp.mpf(0)
        rho = mp.mpf(0)
    else:
        theta = s_xy / s_xx
        rho = s_xy / mp.sqrt(s_xx * s_yy)

    cy_c = [y - theta * (x - x_bar) for y, x in zip(cy, cx)]
    ty_c = [y - theta * (x - x_bar) for y, x in zip(ty, tx)]
    all_yc = cy_c + ty_c
    yc_bar = mp.fsum(all_yc) / n_tot
    cuped_var = mp.fsum((y - yc_bar) ** 2 for y in all_yc) / (n_tot - 1)
    vr_ratio = cuped_var / unadj_var if unadj_var > 0 else mp.mpf(1)
    vr_frac = 1 - vr_ratio

    # Identity check in 60-digit arithmetic.
    if unadj_var > 0:
        assert abs(vr_ratio - (1 - rho * rho)) < mp.mpf("1e-50")

    nc = mp.mpf(len(cy_c))
    nt = mp.mpf(len(ty_c))
    mc = mp.fsum(cy_c) / nc
    mt = mp.fsum(ty_c) / nt
    vc = mp.fsum((v - mc) ** 2 for v in cy_c) / (nc - 1)
    vt = mp.fsum((v - mt) ** 2 for v in ty_c) / (nt - 1)
    sec2 = vc / nc
    set2 = vt / nt
    se2 = sec2 + set2
    se = mp.sqrt(se2)
    df = (se2 * se2) / ((sec2 * sec2) / (nc - 1) + (set2 * set2) / (nt - 1))
    diff = mt - mc
    t_stat = diff / se
    p_val = student_t_two_sided_p_mp(t_stat, df)
    conf = exact(confidence)
    t_crit = student_t_upper_quantile_mp((mp.mpf(1) - conf) / 2, df)
    ci_lower = diff - t_crit * se
    ci_upper = diff + t_crit * se

    return {
        "control_y": control_y,
        "control_x": control_x,
        "treatment_y": treatment_y,
        "treatment_x": treatment_x,
        "confidence": confidence,
        "unadjusted_difference": to_f64(unadj_diff),
        "difference": to_f64(diff),
        "theta": to_f64(theta),
        "correlation": to_f64(rho),
        "unadjusted_variance": to_f64(unadj_var),
        "cuped_variance": to_f64(cuped_var),
        "variance_reduction_ratio": to_f64(vr_ratio),
        "variance_reduction_fraction": to_f64(vr_frac),
        "standard_error": to_f64(se),
        "t_statistic": to_f64(t_stat),
        "df": to_f64(df),
        "p_value": to_f64(p_val),
        "ci_lower": to_f64(ci_lower),
        "ci_upper": to_f64(ci_upper),
    }


def lin_ancova_mp(
    control_y: list[float],
    control_x: list[float],
    treatment_y: list[float],
    treatment_x: list[float],
    confidence: float,
    se_type: str,
) -> dict:
    assert se_type in ("Hc2", "Hc3")
    power = 1 if se_type == "Hc2" else 2
    cy = [exact(v) for v in control_y]
    cx = [exact(v) for v in control_x]
    ty = [exact(v) for v in treatment_y]
    tx = [exact(v) for v in treatment_x]
    all_y = cy + ty
    all_x = cx + tx
    n_tot = len(all_y)
    x_bar_all = mp.fsum(all_x) / n_tot
    y_bar_all = mp.fsum(all_y) / n_tot

    # Construct full N x 4 design matrix Z = [1, T, X - x_bar_all, T * (X - x_bar_all)]
    # in 60-digit mpmath and solve normal equations + exact HC2/HC3 sandwich directly!
    z_rows = []
    for x in cx:
        xc = x - x_bar_all
        z_rows.append([mp.mpf(1), mp.mpf(0), xc, mp.mpf(0)])
    for x in tx:
        xc = x - x_bar_all
        z_rows.append([mp.mpf(1), mp.mpf(1), xc, xc])
    z_mat = mp.matrix(z_rows)
    y_vec = mp.matrix(all_y)
    ztz = z_mat.T * z_mat
    ztz_inv = ztz**-1
    coef = ztz_inv * (z_mat.T * y_vec)
    resid = y_vec - z_mat * coef

    # Hat matrix diagonals h_i = z_i' (Z' Z)^(-1) z_i and sandwich meat.
    meat = mp.zeros(4, 4)
    for i in range(n_tot):
        zi = mp.matrix([z_rows[i]]).T  # 4 x 1
        h_i = (zi.T * ztz_inv * zi)[0, 0]
        weight = (resid[i, 0] ** 2) / ((1 - h_i) ** power)
        meat += weight * (zi * zi.T)
    vcov = ztz_inv * meat * ztz_inv

    estimate = coef[1, 0]
    control_slope = coef[2, 0]
    treatment_slope = coef[2, 0] + coef[3, 0]
    se = mp.sqrt(vcov[1, 1])
    df = mp.mpf(n_tot - 4)
    t_stat = estimate / se
    p_val = student_t_two_sided_p_mp(t_stat, df)
    conf = exact(confidence)
    t_crit = student_t_upper_quantile_mp((mp.mpf(1) - conf) / 2, df)
    ci_lower = estimate - t_crit * se
    ci_upper = estimate + t_crit * se

    rss = mp.fsum(resid[i, 0] ** 2 for i in range(n_tot))
    tss = mp.fsum((y - y_bar_all) ** 2 for y in all_y)
    r_squared = 1 - rss / tss if tss > 0 else mp.mpf(0)

    # Independent cross-check against NumPy matrix OLS + HC2/HC3.
    z_np = np.array([[float(v) for v in row] for row in z_rows], dtype=float)
    y_np = np.array(control_y + treatment_y, dtype=float)
    q, r = np.linalg.qr(z_np, mode="reduced")
    coef_np = np.linalg.solve(r, q.T @ y_np)
    resid_np = y_np - z_np @ coef_np
    h_np = np.sum(q * q, axis=1)
    bread_np = np.linalg.inv(r) @ np.linalg.inv(r).T
    w_np = (resid_np**2) / ((1.0 - h_np) ** power)
    vcov_np = bread_np @ (z_np.T @ (w_np[:, None] * z_np)) @ bread_np
    assert abs(coef_np[1] - float(estimate)) <= 1e-11 * max(1.0, abs(float(estimate)))
    assert abs(np.sqrt(vcov_np[1, 1]) - float(se)) <= 1e-11 * max(1.0, float(se))

    return {
        "control_y": control_y,
        "control_x": control_x,
        "treatment_y": treatment_y,
        "treatment_x": treatment_x,
        "confidence": confidence,
        "robust_se": se_type,
        "estimate": to_f64(estimate),
        "control_slope": to_f64(control_slope),
        "treatment_slope": to_f64(treatment_slope),
        "standard_error": to_f64(se),
        "t_statistic": to_f64(t_stat),
        "df": to_f64(df),
        "p_value": to_f64(p_val),
        "ci_lower": to_f64(ci_lower),
        "ci_upper": to_f64(ci_upper),
        "r_squared": to_f64(r_squared),
    }


# ---------------------------------------------------------------------------
# 3. Multiplicity corrections
# ---------------------------------------------------------------------------


def multiplicity_mp(p_values: list[float]) -> dict:
    ps = [exact(p) for p in p_values]
    m = len(ps)
    bonf = [min(mp.mpf(1), p * m) for p in ps]

    order = sorted(range(m), key=lambda i: (ps[i], i))
    holm = [mp.mpf(0)] * m
    rmax = mp.mpf(0)
    for k, idx in enumerate(order):
        rmax = min(mp.mpf(1), max(rmax, (m - k) * ps[idx]))
        holm[idx] = rmax

    bh = [mp.mpf(0)] * m
    rmin = mp.mpf(1)
    for k in range(m - 1, -1, -1):
        idx = order[k]
        rmin = min(rmin, (mp.mpf(m) / (k + 1)) * ps[idx])
        bh[idx] = rmin

    # Cross-check BH against SciPy's false_discovery_control.
    bh_sp = stats.false_discovery_control(np.array(p_values, dtype=float), method="bh")
    for a, b in zip(bh_sp, bh):
        assert abs(a - float(b)) <= 1e-13

    return {
        "p_values": p_values,
        "bonferroni": [to_f64(v) for v in bonf],
        "holm": [to_f64(v) for v in holm],
        "benjamini_hochberg": [to_f64(v) for v in bh],
    }


# ---------------------------------------------------------------------------
# 4. Power and sample size analysis
# ---------------------------------------------------------------------------


def prop_se_mp(p1: mp.mpf, p2: mp.mpf, kappa: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    p_bar = (p1 + kappa * p2) / (1 + kappa)
    se0 = mp.sqrt(p_bar * (1 - p_bar) * (1 + 1 / kappa))
    se1 = mp.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / kappa)
    return se0, se1


def sample_size_proportions_mp(
    baseline_rate: float, mde: float, alpha: float, power: float, ratio: float
) -> dict:
    p1 = exact(baseline_rate)
    d = exact(mde)
    p2 = p1 + d
    a = exact(alpha)
    pw = exact(power)
    k = exact(ratio)
    za = normal_upper_quantile_mp(a / 2)
    zb = normal_quantile_mp(pw)
    se0, se1 = prop_se_mp(p1, p2, k)
    nc_exact = ((za * se0 + zb * se1) / d) ** 2
    nt_exact = k * nc_exact
    nc = int(mp.ceil(nc_exact))
    nt = int(mp.ceil(nt_exact))
    return {
        "baseline_rate": baseline_rate,
        "mde": mde,
        "alpha": alpha,
        "power": power,
        "allocation_ratio": ratio,
        "n_control": nc,
        "n_treatment": nt,
        "total": nc + nt,
        "n_control_exact": to_f64(nc_exact),
        "n_treatment_exact": to_f64(nt_exact),
    }


def mde_proportions_mp(
    baseline_rate: float, n_control: int, n_treatment: int, alpha: float, power: float
) -> dict:
    p1 = exact(baseline_rate)
    nc = mp.mpf(n_control)
    nt = mp.mpf(n_treatment)
    k = nt / nc
    a = exact(alpha)
    pw = exact(power)
    za = normal_upper_quantile_mp(a / 2)
    zb = normal_quantile_mp(pw)
    inv_sqrt_n = 1 / mp.sqrt(nc)

    def f(d: mp.mpf) -> mp.mpf:
        se0, se1 = prop_se_mp(p1, p1 + d, k)
        return d - (za * se0 + zb * se1) * inv_sqrt_n

    # Bracketed bisection + secant polish in 60-digit arithmetic.
    lo = mp.mpf(0)
    hi = 1 - p1
    assert f(hi) > 0
    for _ in range(250):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    mde_val = (lo + hi) / 2
    return {
        "baseline_rate": baseline_rate,
        "n_control": n_control,
        "n_treatment": n_treatment,
        "alpha": alpha,
        "power": power,
        "mde": to_f64(mde_val),
    }


def sample_size_means_mp(
    std_dev: float, mde: float, alpha: float, power: float, ratio: float
) -> dict:
    s = exact(std_dev)
    d = exact(mde)
    a = exact(alpha)
    pw = exact(power)
    k = exact(ratio)
    za = normal_upper_quantile_mp(a / 2)
    zb = normal_quantile_mp(pw)
    base = ((za + zb) * s / d) ** 2
    nc_exact = base * (1 + 1 / k)
    nt_exact = base * (1 + k)
    nc = int(mp.ceil(nc_exact))
    nt = int(mp.ceil(nt_exact))
    return {
        "std_dev": std_dev,
        "mde": mde,
        "alpha": alpha,
        "power": power,
        "allocation_ratio": ratio,
        "n_control": nc,
        "n_treatment": nt,
        "total": nc + nt,
        "n_control_exact": to_f64(nc_exact),
        "n_treatment_exact": to_f64(nt_exact),
    }


def mde_means_mp(
    std_dev: float, n_control: int, n_treatment: int, alpha: float, power: float
) -> dict:
    s = exact(std_dev)
    nc = mp.mpf(n_control)
    nt = mp.mpf(n_treatment)
    a = exact(alpha)
    pw = exact(power)
    za = normal_upper_quantile_mp(a / 2)
    zb = normal_quantile_mp(pw)
    mde_val = (za + zb) * s * mp.sqrt(1 / nc + 1 / nt)
    return {
        "std_dev": std_dev,
        "n_control": n_control,
        "n_treatment": n_treatment,
        "alpha": alpha,
        "power": power,
        "mde": to_f64(mde_val),
    }


def main() -> None:
    wilson_cases = [
        ("ordinary_10pct", wilson_mp(50, 500, 0.95)),
        ("small_sample_90", wilson_mp(3, 10, 0.90)),
        ("zero_conversions", wilson_mp(0, 100, 0.95)),
        ("full_conversions", wilson_mp(100, 100, 0.95)),
        ("single_trial_zero", wilson_mp(0, 1, 0.95)),
        ("single_trial_one", wilson_mp(1, 1, 0.99)),
        ("rare_event_99", wilson_mp(1, 10_000, 0.99)),
        ("near_one_99", wilson_mp(9_999, 10_000, 0.99)),
        ("huge_u64_counts", wilson_mp(500_000_000_000_000, 1_000_000_000_000_000, 0.95)),
        ("huge_u64_rare", wilson_mp(1, 1_000_000_000_000_000, 0.95)),
        ("huge_u64_near_one", wilson_mp(999_999_999_999_999, 1_000_000_000_000_000, 0.95)),
    ]
    for _, case in wilson_cases:
        del case["_mp"]

    two_prop_cases = [
        ("positive_lift_95", two_proportion_mp(120, 1000, 155, 1000, 0.95)),
        ("negative_lift_99", two_proportion_mp(240, 800, 190, 900, 0.99)),
        ("unequal_arms_90", two_proportion_mp(45, 500, 180, 1500, 0.90)),
        ("equal_rates", two_proportion_mp(50, 200, 100, 400, 0.95)),
        ("both_zero", two_proportion_mp(0, 50, 0, 80, 0.95)),
        ("both_full", two_proportion_mp(50, 50, 80, 80, 0.95)),
        ("zero_vs_full", two_proportion_mp(0, 20, 25, 25, 0.95)),
        ("zero_vs_positive", two_proportion_mp(0, 200, 6, 200, 0.95)),
        ("positive_vs_full", two_proportion_mp(95, 100, 100, 100, 0.95)),
        ("small_rare_events", two_proportion_mp(2, 1000, 7, 1000, 0.95)),
        (
            "huge_u64_tiny_diff",
            two_proportion_mp(
                500_000_000_000_000,
                1_000_000_000_000_000,
                500_000_050_000_000,
                1_000_000_000_000_000,
                0.95,
            ),
        ),
    ]

    srm_cases = [
        ("two_arm_exact", srm_mp([5000, 5000], [0.5, 0.5])),
        ("two_arm_mild", srm_mp([5040, 4960], [0.5, 0.5])),
        ("two_arm_severe", srm_mp([4800, 5200], [0.5, 0.5])),
        ("three_arm_thirds_exact", srm_mp([3000, 3000, 3000], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])),
        ("three_arm_thirds_skew", srm_mp([2950, 3100, 2950], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])),
        ("four_arm_uneven", srm_mp([4050, 2940, 2030, 980], [0.4, 0.3, 0.2, 0.1])),
        ("five_arm_zero_arm", srm_mp([0, 250, 250, 250, 250], [0.2, 0.2, 0.2, 0.2, 0.2])),
        (
            "huge_u64_balanced",
            srm_mp([5_000_000_000_000_000, 5_000_000_100_000_000], [0.5, 0.5]),
        ),
    ]

    welch_cases = [
        (
            "balanced_moderate",
            welch_mp(
                [10.2, 11.8, 9.5, 12.1, 10.9, 11.4, 9.8, 10.6],
                [12.4, 13.9, 11.7, 14.2, 12.8, 13.5, 12.1, 13.0],
                0.95,
            ),
        ),
        (
            "unequal_var_and_n_99",
            welch_mp(
                [2.1, 2.3, 1.9, 2.0, 2.2, 2.15, 2.05],
                [5.0, 1.2, 8.4, 3.7, 6.1, 2.5, 9.2, 4.3, 7.8, 3.1, 5.5],
                0.99,
            ),
        ),
        (
            "negative_diff_90",
            welch_mp(
                [50.4, 52.1, 48.9, 51.3, 49.7],
                [46.2, 47.8, 45.1, 48.0, 46.9, 47.2],
                0.90,
            ),
        ),
        (
            "minimal_n2_small_df",
            welch_mp([1.0, 2.0], [3.5, 9.5], 0.95),
        ),
        (
            "one_arm_zero_variance",
            welch_mp([5.0, 5.0, 5.0, 5.0], [6.0, 7.2, 5.8, 6.5, 7.0], 0.95),
        ),
        (
            "large_offset_stability",
            welch_mp(
                [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0, 1e9 + 5.0],
                [1e9 + 3.5, 1e9 + 4.5, 1e9 + 5.5, 1e9 + 6.5, 1e9 + 7.5],
                0.95,
            ),
        ),
    ]

    cuped_cases = [
        (
            "strong_positive_corr",
            cuped_mp(
                [10.2, 12.1, 14.3, 15.9, 18.0, 20.4, 21.8, 24.1],
                [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0],
                [11.4, 13.0, 15.2, 17.1, 19.3, 21.0, 23.4, 25.1],
                [10.1, 11.9, 14.1, 16.0, 18.2, 19.8, 22.1, 23.9],
                0.95,
            ),
        ),
        (
            "negative_corr_unbalanced",
            cuped_mp(
                [29.5, 25.2, 22.8, 19.4, 15.9, 12.1],
                [1.0, 3.0, 5.0, 7.0, 9.0, 11.0],
                [31.8, 28.4, 24.1, 20.5, 18.0, 14.7, 11.9, 9.8],
                [1.2, 2.8, 4.9, 6.8, 8.5, 10.2, 11.5, 12.8],
                0.99,
            ),
        ),
        (
            "constant_covariate_fallback",
            cuped_mp(
                [10.0, 12.0, 11.0, 13.0, 9.0],
                [5.0, 5.0, 5.0, 5.0, 5.0],
                [14.0, 16.0, 15.0, 13.0, 17.0],
                [5.0, 5.0, 5.0, 5.0, 5.0],
                0.95,
            ),
        ),
        (
            "weak_corr_90",
            cuped_mp(
                [5.1, 8.3, 4.2, 9.7, 6.4, 7.8],
                [2.0, 1.5, 3.1, 2.8, 1.9, 2.5],
                [7.4, 6.2, 10.1, 8.9, 5.8, 9.2, 7.5],
                [2.2, 3.0, 1.7, 2.4, 2.9, 1.8, 2.1],
                0.90,
            ),
        ),
    ]

    lin_cy = [10.4, 12.1, 13.7, 16.5, 17.8, 20.6, 22.1, 24.9]
    lin_cx = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0]
    lin_ty = [11.2, 14.5, 17.9, 21.6, 25.0, 28.8, 32.1, 35.4, 38.9, 41.2]
    lin_tx = [9.5, 11.5, 13.5, 15.5, 17.5, 19.5, 21.5, 23.5, 25.5, 27.0]

    lin_cases = [
        (
            "heterogeneous_slopes_hc2",
            lin_ancova_mp(lin_cy, lin_cx, lin_ty, lin_tx, 0.95, "Hc2"),
        ),
        (
            "heterogeneous_slopes_hc3",
            lin_ancova_mp(lin_cy, lin_cx, lin_ty, lin_tx, 0.95, "Hc3"),
        ),
        (
            "small_sample_heteroskedastic_hc2",
            lin_ancova_mp(
                [2.1, 4.5, 5.8, 9.2],
                [1.0, 2.0, 3.0, 4.0],
                [3.9, 7.1, 10.8, 11.2, 18.4],
                [1.2, 2.3, 3.1, 3.8, 5.2],
                0.90,
                "Hc2",
            ),
        ),
        (
            "small_sample_heteroskedastic_hc3",
            lin_ancova_mp(
                [2.1, 4.5, 5.8, 9.2],
                [1.0, 2.0, 3.0, 4.0],
                [3.9, 7.1, 10.8, 11.2, 18.4],
                [1.2, 2.3, 3.1, 3.8, 5.2],
                0.99,
                "Hc3",
            ),
        ),
    ]

    multiplicity_cases = [
        # Sorting moves all four entries. Holm and BH pool the middle ranks
        # in opposite directions and must restore the input order.
        ("unsorted_four", multiplicity_mp([0.0639, 0.1877, 0.0127, 0.0461])),
        ("single_value", multiplicity_mp([0.037])),
        ("ties_and_boundaries", multiplicity_mp([0.02, 0.0, 0.02, 1.0, 0.05, 0.02])),
        ("all_equal", multiplicity_mp([0.04, 0.04, 0.04, 0.04])),
        # The close pairs make both raw adjustments fall at ranks three,
        # six and nine, exercising more than one monotonicity correction.
        ("non_monotone_raw", multiplicity_mp([
            0.0028, 0.0153, 0.0166, 0.0331, 0.0635,
            0.0671, 0.1193, 0.1727, 0.1811, 0.2837,
        ])),
        ("clamped_to_one", multiplicity_mp([0.3, 0.5, 0.8, 0.95])),
    ]

    ss_prop_cases = [
        ("baseline_10pct_lift_2pp_50_50", sample_size_proportions_mp(0.10, 0.02, 0.05, 0.80, 1.0)),
        ("baseline_25pct_drop_4pp_unbal", sample_size_proportions_mp(0.25, -0.04, 0.01, 0.90, 2.0)),
        ("baseline_1pct_lift_0p2pp_ratio_0p5", sample_size_proportions_mp(0.01, 0.002, 0.05, 0.80, 0.5)),
        ("baseline_85pct_lift_5pp_95pow", sample_size_proportions_mp(0.85, 0.05, 0.10, 0.95, 1.5)),
        ("power_50pct_boundary", sample_size_proportions_mp(0.20, 0.05, 0.05, 0.50, 1.0)),
    ]

    mde_prop_cases = [
        ("balanced_3842", mde_proportions_mp(0.10, 3842, 3842, 0.05, 0.80)),
        ("unbalanced_1000_2000", mde_proportions_mp(0.15, 1000, 2000, 0.01, 0.90)),
        ("small_baseline_50000", mde_proportions_mp(0.01, 50_000, 25_000, 0.05, 0.80)),
        ("high_baseline_500", mde_proportions_mp(0.80, 500, 750, 0.10, 0.95)),
        ("power_50pct", mde_proportions_mp(0.20, 400, 400, 0.05, 0.50)),
    ]

    ss_means_cases = [
        ("balanced_sd10_mde2", sample_size_means_mp(10.0, 2.0, 0.05, 0.80, 1.0)),
        ("unbalanced_ratio_2", sample_size_means_mp(25.0, 3.5, 0.01, 0.90, 2.0)),
        ("unbalanced_ratio_0p25", sample_size_means_mp(1.5, 0.2, 0.10, 0.95, 0.25)),
        ("power_50pct", sample_size_means_mp(5.0, 1.0, 0.05, 0.50, 1.0)),
    ]

    mde_means_cases = [
        ("balanced_393", mde_means_mp(10.0, 393, 393, 0.05, 0.80)),
        ("unbalanced_1000_2000", mde_means_mp(25.0, 1000, 2000, 0.01, 0.90)),
        ("asymmetric_500_2000", mde_means_mp(4.2, 500, 2000, 0.10, 0.95)),
    ]

    payload = {
        "schema_version": 1,
        "precision_digits": 60,
        "wilson": [{"name": n, **c} for n, c in wilson_cases],
        "two_proportion": [{"name": n, **c} for n, c in two_prop_cases],
        "srm": [{"name": n, **c} for n, c in srm_cases],
        "welch": [{"name": n, **c} for n, c in welch_cases],
        "cuped": [{"name": n, **c} for n, c in cuped_cases],
        "lin_ancova": [{"name": n, **c} for n, c in lin_cases],
        "multiplicity": [{"name": n, **c} for n, c in multiplicity_cases],
        "sample_size_proportions": [{"name": n, **c} for n, c in ss_prop_cases],
        "mde_proportions": [{"name": n, **c} for n, c in mde_prop_cases],
        "sample_size_means": [{"name": n, **c} for n, c in ss_means_cases],
        "mde_means": [{"name": n, **c} for n, c in mde_means_cases],
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    seal = {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "payload_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    OUT_PATH.write_bytes(raw)
    OUT_PATH.with_suffix(".seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(ROOT)} and its seal.")


if __name__ == "__main__":
    main()
