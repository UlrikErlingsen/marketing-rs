#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# MIT License
#
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Independent Python answer-key generator for late 0.4.0 additions:

1. experiment::{anova_one_way, welch_anova, difference_in_differences} (HC2, HC3, CR1)
2. allocation::{ResponseCurve::Hill, calibrate_hill}
3. targeting::{rfm_cell_response, fit_classification_tree} (Gini and Entropy CART)
4. clv_prep::assess_cbs_regularity (this crate's within-customer CV rules)

Exact `fractions.Fraction` for the ANOVA and Welch statistics, the 2x2 DiD OLS (exact 4x4
Gauss-Jordan inversion) and its sandwich covariances, RFM cell rates, lifts and profits, and
the CBS regularity gap means and variances; 64-digit `decimal.Decimal` for the Hill
calibration and the implied Erlang k. Binary64 (Python's `math` module) for square roots,
standard errors, Wilson limits, normal and Student-t critical values, and the F and
Student-t p-values, which use a binary64 continued fraction for the regularized incomplete
beta function; the CART impurities, gains and split search are binary64 as well.

Checks: the ANOVA sums of squares must add up exactly, the OLS DiD coefficient must equal the
cell-means DiD exactly, and the Hill curve must pass both anchors within 1e-40 with its
derivative within 1e-25 of a central finite difference. Everything else has one calculation.

All inputs are 100% synthetic. Output carries a SHA-256 payload digest.

Usage:
    python3 tools/reference/late_04_extensions/generate_keys.py
"""

from __future__ import annotations

from decimal import Decimal, getcontext
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

getcontext().prec = 64

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "late_04_extensions_keys.json"

F0 = Fraction(0)
F1 = Fraction(1)


def fr(x: float | int | str) -> Fraction:
    return Fraction(str(x))


def fl(x: Fraction | Decimal | float) -> float:
    v = float(x)
    return 0.0 if v == 0.0 else v


def betacf(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b


def f_sf(f_stat: float, df1: float, df2: float) -> float:
    if f_stat <= 0.0:
        return 1.0
    x = df2 / (df2 + df1 * f_stat)
    return max(0.0, min(1.0, betainc(0.5 * df2, 0.5 * df1, x)))


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    x = df / (df + t_stat * t_stat)
    return max(0.0, min(1.0, betainc(0.5 * df, 0.5, x)))


def student_t_inv(p: float, df: float) -> float:
    lo, hi = 0.0, 200.0
    while 1.0 - 0.5 * student_t_two_sided_p(hi, df) < p:
        hi *= 2.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if 1.0 - 0.5 * student_t_two_sided_p(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def normal_inv(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(-mid / math.sqrt(2.0)) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def inv_4x4_exact(mat: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact Gauss-Jordan inverse of a 4x4 Fraction matrix."""
    n = 4
    aug = [mat[i][:] + [F1 if i == j else F0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != F0)
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != F0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


# =============================================================================
# 1. Experiment: ANOVA, Welch ANOVA, and 2x2 DiD (HC2 / HC3 / CR1)
# =============================================================================

def ref_anova(groups: list[list[float]]) -> dict:
    gf = [[fr(v) for v in g] for g in groups]
    k = len(gf)
    ns = [len(g) for g in gf]
    N = sum(ns)
    all_vals = [v for g in gf for v in g]
    grand_mean = sum(all_vals, F0) / N
    means = [sum(g, F0) / len(g) for g in gf]
    ss_between = sum((Fraction(len(g)) * ((m - grand_mean) ** 2) for g, m in zip(gf, means)), F0)
    ss_within = sum((sum(((v - m) ** 2 for v in g), F0) for g, m in zip(gf, means)), F0)
    ss_total = sum(((v - grand_mean) ** 2 for v in all_vals), F0)
    assert ss_between + ss_within == ss_total
    df_b = k - 1
    df_w = N - k
    ms_b = ss_between / df_b
    ms_w = ss_within / df_w
    f_stat = ms_b / ms_w
    eta2 = ss_between / ss_total
    omega2 = (ss_between - Fraction(df_b) * ms_w) / (ss_total + ms_w)
    # Welch ANOVA, this crate's formula
    vars_ = [sum(((v - m) ** 2 for v in g), F0) / (len(g) - 1) for g, m in zip(gf, means)]
    ws = [Fraction(len(g)) / s2 for g, s2 in zip(gf, vars_)]
    sum_w = sum(ws, F0)
    w_mean = sum((w * m for w, m in zip(ws, means)), F0) / sum_w
    num_w = sum((w * ((m - w_mean) ** 2) for w, m in zip(ws, means)), F0) / (k - 1)
    lam_sum = sum((((F1 - w / sum_w) ** 2) / (len(g) - 1) for w, g in zip(ws, gf)), F0)
    denom_w = F1 + Fraction(2 * (k - 2), k * k - 1) * lam_sum
    f_welch = num_w / denom_w
    df2_welch = Fraction(k * k - 1, 3) / lam_sum
    return {
        "one_way": {
            "f_statistic": fl(f_stat),
            "df_between": df_b,
            "df_within": df_w,
            "p_value": f_sf(fl(f_stat), float(df_b), float(df_w)),
            "ss_between": fl(ss_between),
            "ss_within": fl(ss_within),
            "eta_squared": fl(eta2),
            "omega_squared": fl(omega2),
        },
        "welch": {
            "f_statistic": fl(f_welch),
            "df1": float(df_b),
            "df2": fl(df2_welch),
            "p_value": f_sf(fl(f_welch), float(df_b), fl(df2_welch)),
        },
    }


def ref_did(obs: list[dict], cov_type: str, confidence: float) -> dict:
    """Exact Fraction 2x2 DiD OLS + HC2/HC3/CR1 sandwich SE + Route B cell-means check."""
    rows = []
    for o in obs:
        t = F1 if o["treated"] else F0
        p = F1 if o["post"] else F0
        rows.append(([F1, t, p, t * p], fr(o["outcome"]), o.get("cluster")))

    # Route A: Exact 4x4 OLS normal equations
    xtx = [[F0] * 4 for _ in range(4)]
    xty = [F0] * 4
    for x, y, _ in rows:
        for i in range(4):
            xty[i] += x[i] * y
            for j in range(4):
                xtx[i][j] += x[i] * x[j]
    xtx_inv = inv_4x4_exact(xtx)
    beta = [sum(xtx_inv[i][j] * xty[j] for j in range(4)) for i in range(4)]

    # Route B: Cell means identity beta_3 == (y11 - y10) - (y01 - y00)
    cells = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
    for x, y, _ in rows:
        cells[(int(x[1]), int(x[2]))].append(y)
    m00 = sum(cells[(0, 0)], F0) / len(cells[(0, 0)])
    m01 = sum(cells[(0, 1)], F0) / len(cells[(0, 1)])
    m10 = sum(cells[(1, 0)], F0) / len(cells[(1, 0)])
    m11 = sum(cells[(1, 1)], F0) / len(cells[(1, 1)])
    did_cell = (m11 - m10) - (m01 - m00)
    assert beta[3] == did_cell, f"OLS beta3 {beta[3]} != cell-means DiD {did_cell}"

    n = len(rows)
    resids = [y - sum(x[j] * beta[j] for j in range(4)) for x, y, _ in rows]

    # Exact sandwich meat matrix M
    meat = [[F0] * 4 for _ in range(4)]
    if cov_type in ("HC2", "HC3"):
        for (x, _, _), e in zip(rows, resids):
            h_ii = sum(x[i] * xtx_inv[i][j] * x[j] for i in range(4) for j in range(4))
            scale = (F1 - h_ii) if cov_type == "HC2" else ((F1 - h_ii) ** 2)
            w = (e * e) / scale
            for i in range(4):
                for j in range(4):
                    meat[i][j] += w * x[i] * x[j]
        df = float(n - 4)
        n_clusters = None
    elif cov_type == "ClusterCr1":
        clusters: dict[int, list[int]] = {}
        for idx, (_, _, cid) in enumerate(rows):
            clusters.setdefault(cid, []).append(idx)
        G = len(clusters)
        for idxs in clusters.values():
            ug = [F0] * 4
            for idx in idxs:
                x = rows[idx][0]
                e = resids[idx]
                for i in range(4):
                    ug[i] += x[i] * e
            for i in range(4):
                for j in range(4):
                    meat[i][j] += ug[i] * ug[j]
        # CR1 finite-sample adjustment: (G / (G - 1)) * ((N - 1) / (N - k))
        adj = Fraction(G, G - 1) * Fraction(n - 1, n - 4)
        for i in range(4):
            for j in range(4):
                meat[i][j] *= adj
        df = float(G - 1)
        n_clusters = G
    else:
        raise ValueError(cov_type)

    # V = (X'X)^-1 M (X'X)^-1
    tmp = [[sum(xtx_inv[i][k] * meat[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    vcov = [[sum(tmp[i][k] * xtx_inv[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    se = math.sqrt(float(vcov[3][3]))
    est = float(beta[3])
    t_stat = est / se
    p_val = student_t_two_sided_p(t_stat, df)
    t_crit = student_t_inv(0.5 + 0.5 * confidence, df)
    return {
        "estimate": est,
        "standard_error": se,
        "t_statistic": t_stat,
        "df": df,
        "p_value": p_val,
        "ci_lower": est - t_crit * se,
        "ci_upper": est + t_crit * se,
        "treated_pre_mean": fl(m10),
        "treated_post_mean": fl(m11),
        "control_pre_mean": fl(m00),
        "control_post_mean": fl(m01),
        "n_clusters": n_clusters,
    }


# =============================================================================
# 2. Allocation: Hill curve & two-point calibration (64-digit Decimal)
# =============================================================================

def ref_hill_case(x1: float, y1: float, x2: float, y2: float, vmax: float, eval_x: float) -> dict:
    dx1, dy1, dx2, dy2, dv, dev = (
        Decimal(str(x1)), Decimal(str(y1)), Decimal(str(x2)), Decimal(str(y2)),
        Decimal(str(vmax)), Decimal(str(eval_x)),
    )
    # y / (vmax - y) = (x / K)^n => ln(y/(vmax-y)) = n * ln(x) - n * ln(K)
    lr1 = (dy1 / (dv - dy1)).ln()
    lr2 = (dy2 / (dv - dy2)).ln()
    n = (lr2 - lr1) / (dx2 / dx1).ln()
    ln_k = dx1.ln() - lr1 / n
    k = ln_k.exp()
    # Evaluate at eval_x
    r = (dev / k) ** n
    val = dv * r / (Decimal(1) + r)
    # First derivative: dv * n * (dev/k)^n / (dev * (1 + (dev/k)^n)^2)
    deriv = dv * n * r / (dev * ((Decimal(1) + r) ** 2))
    # Elasticity: n / (1 + (dev/k)^n)
    elas = n / (Decimal(1) + r)
    # Route B cross-check: verify calibration hits both anchors and numerical derivative matches
    for xa, ya in ((dx1, dy1), (dx2, dy2)):
        ra = (xa / k) ** n
        assert abs(dv * ra / (Decimal(1) + ra) - ya) < Decimal("1e-40")
    h = Decimal("1e-20")
    rp = ((dev + h) / k) ** n
    rm = ((dev - h) / k) ** n
    deriv_fd = (dv * rp / (Decimal(1) + rp) - dv * rm / (Decimal(1) + rm)) / (Decimal(2) * h)
    assert abs(deriv - deriv_fd) < Decimal("1e-25")
    return {
        "max": vmax,
        "half_saturation": fl(k),
        "shape": fl(n),
        "eval_x": eval_x,
        "value": fl(val),
        "derivative": fl(deriv),
        "elasticity": fl(elas),
    }


# =============================================================================
# 3. Targeting: RFM cell response & CART tree
# =============================================================================

def ref_rfm_cell_response(
    segments: list[str], outcomes: list[bool], margin: float, cost: float, conf: float
) -> dict:
    groups: dict[str, list[bool]] = {}
    for s, o in zip(segments, outcomes):
        groups.setdefault(s, []).append(o)
    n_tot = len(outcomes)
    pos_tot = sum(1 for o in outcomes if o)
    overall_r = Fraction(pos_tot, n_tot)
    m_f, c_f = fr(margin), fr(cost)
    be_rate = c_f / m_f
    z = normal_inv(0.5 + 0.5 * conf)
    z2 = z * z
    cells = []
    rec_contacted = 0
    rec_profit = F0
    for seg, outs in groups.items():
        n = len(outs)
        p_cnt = sum(1 for o in outs if o)
        r = Fraction(p_cnt, n)
        r_fl = float(r)
        denom = 1.0 + z2 / n
        center = (r_fl + z2 / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(r_fl * (1.0 - r_fl) / n + z2 / (4.0 * n * n))
        lift = (r / overall_r) if overall_r > F0 else F0
        epc = r * m_f - c_f
        tep = epc * n
        target = r * m_f >= c_f
        if target:
            rec_contacted += n
            rec_profit += tep
        cells.append({
            "segment": seg,
            "n_obs": n,
            "n_positive": p_cnt,
            "response_rate": r_fl,
            "ci_lower": max(0.0, center - half),
            "ci_upper": min(1.0, center + half),
            "lift": fl(lift),
            "expected_profit_per_contact": fl(epc),
            "total_expected_profit": fl(tep),
            "should_target": target,
            "_r": r,
        })
    cells.sort(key=lambda c: (-c["_r"], c["segment"]))
    for c in cells:
        del c["_r"]
    return {
        "n_obs": n_tot,
        "total_positives": pos_tot,
        "overall_response_rate": fl(overall_r),
        "break_even_rate": fl(be_rate),
        "recommended_contacted": rec_contacted,
        "recommended_total_profit": fl(rec_profit),
        "cells": cells,
    }


def ref_cart_tree(
    features: list[list[float]],
    outcomes: list[bool],
    max_depth: int,
    min_split: int,
    min_leaf: int,
    criterion: str,
) -> dict:
    """Independent Gini / Entropy CART recursive builder, in binary64."""
    n_total = len(outcomes)
    n_feat = len(features[0])

    def impurity(idxs: list[int]) -> float:
        n = len(idxs)
        p = sum(1 for i in idxs if outcomes[i]) / n
        if criterion == "Gini":
            return 2.0 * p * (1.0 - p)
        if p <= 0.0 or p >= 1.0:
            return 0.0
        return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))

    def build(idxs: list[int], depth: int) -> dict:
        n = len(idxs)
        n_pos = sum(1 for i in idxs if outcomes[i])
        imp = impurity(idxs)
        prob = n_pos / n
        if depth >= max_depth or n < min_split or n_pos == 0 or n_pos == n:
            return {"leaf": True, "prob": prob, "n": n, "imp": imp}
        best_gain = -1.0
        best_split = None
        for f_idx in range(n_feat):
            vals = sorted({features[i][f_idx] for i in idxs})
            for a, b in zip(vals, vals[1:]):
                thr = 0.5 * (a + b)
                left = [i for i in idxs if features[i][f_idx] <= thr]
                right = [i for i in idxs if features[i][f_idx] > thr]
                if len(left) < min_leaf or len(right) < min_leaf:
                    continue
                gain = (n / n_total) * (
                    imp - (len(left) / n) * impurity(left) - (len(right) / n) * impurity(right)
                )
                if gain > best_gain + 1e-15:
                    best_gain = gain
                    best_split = (f_idx, thr, left, right)
        if best_split is None or best_gain <= 0.0:
            return {"leaf": True, "prob": prob, "n": n, "imp": imp}
        f_idx, thr, left, right = best_split
        return {
            "leaf": False,
            "feature": f_idx,
            "threshold": thr,
            "prob": prob,
            "imp": imp,
            "left": build(left, depth + 1),
            "right": build(right, depth + 1),
        }

    tree = build(list(range(n_total)), 0)

    def predict_one(node: dict, x: list[float]) -> float:
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["prob"]

    def count_leaves(node: dict) -> int:
        return 1 if node["leaf"] else count_leaves(node["left"]) + count_leaves(node["right"])

    def collect_leaf_impurities(node: dict) -> list[float]:
        if node["leaf"]:
            return [node["imp"]]
        return collect_leaf_impurities(node["left"]) + collect_leaf_impurities(node["right"])

    preds = [predict_one(tree, row) for row in features]
    return {
        "root_feature": None if tree["leaf"] else tree["feature"],
        "root_threshold": None if tree["leaf"] else tree["threshold"],
        "root_impurity": tree["imp"],
        "leaf_impurities": collect_leaf_impurities(tree),
        "n_leaves": count_leaves(tree),
        "train_predictions": preds,
    }


# =============================================================================
# 4. clv_prep::assess_cbs_regularity
# =============================================================================

def ref_cbs_regularity(txns: list[tuple[int, int]], cal_end: int, period_days: float) -> dict:
    """Within-customer inter-purchase CV (exact moments, binary64 square roots) and bias-corrected MoM Erlang k."""
    by_cust: dict[int, set[int]] = {}
    for cid, day in txns:
        if day <= cal_end:
            by_cust.setdefault(cid, set()).add(day)
    all_gaps = []
    cust_cvs = []
    cust_cv2s_and_m = []
    n_repeat = 0
    for days_set in by_cust.values():
        days = sorted(days_set)
        if len(days) >= 2:
            n_repeat += 1
            gaps = [Fraction(b - a) / fr(period_days) for a, b in zip(days, days[1:])]
            all_gaps.extend(gaps)
            if len(gaps) >= 2:
                m_len = len(gaps)
                m = sum(gaps, F0) / m_len
                var = sum(((g - m) ** 2 for g in gaps), F0) / (m_len - 1)
                cv2 = var / (m * m)
                cust_cvs.append(math.sqrt(float(cv2)))
                cust_cv2s_and_m.append((cv2, m_len))
    pooled_mean = sum(all_gaps, F0) / len(all_gaps)
    pooled_var = sum(((g - pooled_mean) ** 2 for g in all_gaps), F0) / (len(all_gaps) - 1)
    pooled_std = math.sqrt(float(pooled_var))
    pooled_cv = pooled_std / float(pooled_mean)
    within_cv = sum(cust_cvs) / len(cust_cvs)
    target = sum((c for c, _ in cust_cv2s_and_m), F0) / len(cust_cv2s_and_m)
    target_d = Decimal(target.numerator) / Decimal(target.denominator)
    lo = Decimal(0)
    hi = max(Decimal(1), Decimal(1) / target_d)
    while sum(Decimal(1) / (hi + Decimal(1) / Decimal(mi)) for _, mi in cust_cv2s_and_m) / Decimal(len(cust_cv2s_and_m)) > target_d:
        lo = hi
        hi *= Decimal(2)
    for _ in range(220):
        mid = (lo + hi) / Decimal(2)
        val = sum(Decimal(1) / (mid + Decimal(1) / Decimal(mi)) for _, mi in cust_cv2s_and_m) / Decimal(len(cust_cv2s_and_m))
        if val > target_d:
            lo = mid
        else:
            hi = mid
    implied_k = float((lo + hi) / Decimal(2))
    return {
        "n_customers": len(by_cust),
        "n_repeat_customers": n_repeat,
        "total_repeat_purchases": len(all_gaps),
        "n_multi_gap_customers": len(cust_cvs),
        "pooled_gap_mean": fl(pooled_mean),
        "pooled_gap_std": pooled_std,
        "pooled_gap_cv": pooled_cv,
        "within_customer_cv_mean": within_cv,
        "implied_erlang_k": implied_k,
    }


def main() -> None:
    anova_cases = []
    for name, groups in [
        ("balanced_4_arms", [[10.0, 12.0, 11.0, 13.0, 9.0], [15.0, 16.0, 14.0, 17.0, 13.0], [18.0, 20.0, 19.0, 21.0, 17.0], [11.0, 13.0, 12.0, 10.0, 14.0]]),
        ("unbalanced_heteroskedastic_3_arms", [[1.0, 2.0, 1.5, 1.8], [5.0, 12.0, 2.0, 9.0, 15.0, 3.0], [8.0, 8.2, 7.9, 8.1, 8.0]]),
    ]:
        anova_cases.append({"name": name, "groups": groups, "expected": ref_anova(groups)})

    did_obs = [
        # Control pre (clusters 1..4)
        {"treated": False, "post": False, "outcome": 10.0, "cluster": 1},
        {"treated": False, "post": False, "outcome": 12.0, "cluster": 1},
        {"treated": False, "post": False, "outcome": 11.0, "cluster": 2},
        {"treated": False, "post": False, "outcome": 13.0, "cluster": 2},
        {"treated": False, "post": False, "outcome": 9.5, "cluster": 3},
        {"treated": False, "post": False, "outcome": 10.5, "cluster": 3},
        {"treated": False, "post": False, "outcome": 14.0, "cluster": 4},
        {"treated": False, "post": False, "outcome": 12.0, "cluster": 4},
        # Control post (clusters 1..4)
        {"treated": False, "post": True, "outcome": 12.0, "cluster": 1},
        {"treated": False, "post": True, "outcome": 13.5, "cluster": 1},
        {"treated": False, "post": True, "outcome": 12.5, "cluster": 2},
        {"treated": False, "post": True, "outcome": 14.5, "cluster": 2},
        {"treated": False, "post": True, "outcome": 11.0, "cluster": 3},
        {"treated": False, "post": True, "outcome": 12.0, "cluster": 3},
        {"treated": False, "post": True, "outcome": 15.5, "cluster": 4},
        {"treated": False, "post": True, "outcome": 13.0, "cluster": 4},
        # Treated pre (clusters 5..8)
        {"treated": True, "post": False, "outcome": 15.0, "cluster": 5},
        {"treated": True, "post": False, "outcome": 17.0, "cluster": 5},
        {"treated": True, "post": False, "outcome": 14.5, "cluster": 6},
        {"treated": True, "post": False, "outcome": 16.5, "cluster": 6},
        {"treated": True, "post": False, "outcome": 13.0, "cluster": 7},
        {"treated": True, "post": False, "outcome": 15.0, "cluster": 7},
        {"treated": True, "post": False, "outcome": 18.0, "cluster": 8},
        {"treated": True, "post": False, "outcome": 16.0, "cluster": 8},
        # Treated post (clusters 5..8)
        {"treated": True, "post": True, "outcome": 22.0, "cluster": 5},
        {"treated": True, "post": True, "outcome": 24.5, "cluster": 5},
        {"treated": True, "post": True, "outcome": 20.5, "cluster": 6},
        {"treated": True, "post": True, "outcome": 23.0, "cluster": 6},
        {"treated": True, "post": True, "outcome": 19.0, "cluster": 7},
        {"treated": True, "post": True, "outcome": 21.5, "cluster": 7},
        {"treated": True, "post": True, "outcome": 25.0, "cluster": 8},
        {"treated": True, "post": True, "outcome": 22.5, "cluster": 8},
    ]
    did_cases = [
        {"name": "did_hc2_95", "cov_type": "HC2", "confidence": 0.95, "observations": did_obs, "expected": ref_did(did_obs, "HC2", 0.95)},
        {"name": "did_hc3_95", "cov_type": "HC3", "confidence": 0.95, "observations": did_obs, "expected": ref_did(did_obs, "HC3", 0.95)},
        {"name": "did_cr1_95", "cov_type": "ClusterCr1", "confidence": 0.95, "observations": did_obs, "expected": ref_did(did_obs, "ClusterCr1", 0.95)},
    ]

    hill_cases = [
        {"name": "s_shaped_hill", "x1": 10.0, "y1": 25.0, "x2": 30.0, "y2": 85.0, "vmax": 100.0, "eval_x": 20.0, "expected": ref_hill_case(10.0, 25.0, 30.0, 85.0, 100.0, 20.0)},
        {"name": "concave_hill", "x1": 5.0, "y1": 30.0, "x2": 20.0, "y2": 50.0, "vmax": 100.0, "eval_x": 12.0, "expected": ref_hill_case(5.0, 30.0, 20.0, 50.0, 100.0, 12.0)},
    ]

    rfm_segs = ["1-1-1"] * 5 + ["1-2-1"] * 5 + ["3-3-3"] * 6
    rfm_outs = [True, True, True, True, False, True, True, False, False, False, False, False, False, False, False, True]
    rfm_case = {
        "name": "three_rfm_cells",
        "segments": rfm_segs,
        "outcomes": rfm_outs,
        "positive_margin": 40.0,
        "contact_cost": 12.0,
        "confidence_level": 0.95,
        "expected": ref_rfm_cell_response(rfm_segs, rfm_outs, 40.0, 12.0, 0.95),
    }

    cart_feats = [
        [1.0, 10.0], [1.5, 12.0], [2.0, 11.0], [2.5, 15.0],
        [6.0, 10.0], [6.5, 12.0], [7.0, 2.0], [7.5, 1.0],
        [8.0, 14.0], [8.5, 15.0], [9.0, 3.0], [9.5, 2.0],
    ]
    cart_outs = [False, False, False, False, True, True, False, False, True, True, False, False]
    cart_impure_feats = [
        [1.0, 1.0], [1.5, 2.0], [2.0, 8.0], [2.5, 9.0], [3.0, 3.0], [3.5, 7.0],
        [7.0, 1.5], [7.5, 2.5], [8.0, 8.5], [8.5, 9.5], [9.0, 3.5], [9.5, 7.5],
    ]
    cart_impure_outs = [
        True, True, True, True, True, False,
        False, False, False, False, False, True,
    ]
    cart_cases = [
        {
            "name": "gini_depth_2",
            "features": cart_feats,
            "outcomes": cart_outs,
            "max_depth": 2,
            "min_samples_split": 2,
            "min_samples_leaf": 2,
            "criterion": "Gini",
            "expected": ref_cart_tree(cart_feats, cart_outs, 2, 2, 2, "Gini"),
        },
        {
            "name": "entropy_depth_2",
            "features": cart_feats,
            "outcomes": cart_outs,
            "max_depth": 2,
            "min_samples_split": 2,
            "min_samples_leaf": 2,
            "criterion": "Entropy",
            "expected": ref_cart_tree(cart_feats, cart_outs, 2, 2, 2, "Entropy"),
        },
        {
            "name": "gini_impure_competing_features_depth_1",
            "features": cart_impure_feats,
            "outcomes": cart_impure_outs,
            "max_depth": 1,
            "min_samples_split": 2,
            "min_samples_leaf": 2,
            "criterion": "Gini",
            "expected": ref_cart_tree(cart_impure_feats, cart_impure_outs, 1, 2, 2, "Gini"),
        },
    ]

    reg_txns = []
    # 6 regular customers buying every ~7 days (with tiny jitter 6/7/8 days)
    for cid in range(1, 7):
        t = 0
        for g in [7, 7, 8, 6, 7]:
            reg_txns.append((cid, t))
            t += g
        reg_txns.append((cid, t))
    reg_case = {
        "name": "regular_weekly_replenishment",
        "transactions": [{"customer_id": c, "day": d} for c, d in reg_txns],
        "calibration_end_day": 60,
        "period_days": 7.0,
        "expected": ref_cbs_regularity(reg_txns, 60, 7.0),
    }

    body = {
        "schema_version": 1,
        "generator": "tools/reference/late_04_extensions/generate_keys.py",
        "method": (
            "Exact fractions for ANOVA, OLS and its covariances, RFM cells and gap variances. 64-digit "
            "decimals for the Hill calibration. Binary64 for square roots, limits, p-values and trees."
        ),
        "anova_cases": anova_cases,
        "did_cases": did_cases,
        "hill_cases": hill_cases,
        "rfm_cell_case": rfm_case,
        "cart_cases": cart_cases,
        "cbs_regularity_case": reg_case,
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {"payload_sha256": digest, **body}
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} (sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
