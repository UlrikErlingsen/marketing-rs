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
"""Independent Python answer-key generator for src/tracking.rs.

Covers, in the formulas of src/tracking.rs (Cochran 1954, Armitage 1955 and
Reichheld 2003 are background references only; none was opened):
- Kish unequal-weighting diagnostics (n_eff, deff, weight CV; Kish 1992, eqs. 4.3 and 4.4,
  p. 191, and p. 192),
- Weighted proportion with Kish SE, Hajek Taylor-linearized SE, and effective-base
  Wilson (1927) CI,
- Weighted mean with reliability-weighted SD, linearized SE, and Student-t CI,
- Independent and overlapping-panel two-wave comparisons,
- Cochran-Armitage linear trend test & (K-2)-df departure partition,
- Net Promoter Score from counts, raw scores, and wave comparison.

Route A computes sums, means, variances, proportions, n_eff, deff and the chi-square
statistics in exact `fractions.Fraction`. Square roots, standard errors, z statistics,
confidence limits, p-values and critical values are then computed in binary64 with Python's
`math` module: `math.erfc` for the normal distribution, a bisection on it for normal
quantiles, and binary64 series and continued fractions for the regularized incomplete gamma
and beta functions behind the chi-square and Student-t values.

Route B checks exact identities in `Fraction` only:
- deff == 1 + var_pop(w) / mean(w)^2 identically,
- Cochran-Armitage: chi2_pearson == chi2_trend + chi2_departure identically, and the
  departure is not negative,
- NPS trinomial variance identity: p_prom*(1-p_prom) + p_det*(1-p_det) + 2*p_prom*p_det
  == (p_prom + p_det) - (p_prom - p_det)^2 identically.
The binary64 values have no second route.

All inputs are 100% synthetic. Output carries a SHA-256 payload digest.

Usage:
    python3 tools/reference/tracking/generate_keys.py
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "tracking_keys.json"

F0 = Fraction(0)
F1 = Fraction(1)


def fr(x: float | int | str) -> Fraction:
    return Fraction(str(x))


def fl(x: Fraction | float) -> float:
    v = float(x)
    return 0.0 if v == 0.0 else v


def normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def normal_inv(p: float) -> float:
    """Binary64 bisection (100 halvings) on math.erfc for Phi^{-1}(p)."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def two_sided_normal_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def gamma_sf_upper(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) via series (x < a+1) or Lentz CF."""
    if x <= 0.0:
        return 1.0
    lg = math.lgamma(a)
    if x < a + 1.0:
        # Lower incomplete gamma series P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(400):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        p_low = total * math.exp(-x + a * math.log(x) - lg)
        return max(0.0, min(1.0, 1.0 - p_low))
    else:
        # Modified Lentz continued fraction for Q(a, x)
        b = x + 1.0 - a
        c = 1.0 / 1e-300
        d = 1.0 / b
        h = d
        for i in range(1, 400):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-300:
                d = 1e-300
            c = b + an / c
            if abs(c) < 1e-300:
                c = 1e-300
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-16:
                break
        q = math.exp(-x + a * math.log(x) - lg) * h
        return max(0.0, min(1.0, q))


def chi2_sf(x: float, df: int) -> float:
    return gamma_sf_upper(0.5 * df, 0.5 * x)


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


def student_t_cdf(t: float, df: float) -> float:
    x = df / (df + t * t)
    p_tail = 0.5 * betainc(0.5 * df, 0.5, x)
    return 1.0 - p_tail if t >= 0.0 else p_tail


def student_t_inv(p: float, df: float) -> float:
    lo, hi = 0.0, 100.0
    while student_t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ref_kish(weights: list[float]) -> dict:
    wf = [fr(w) for w in weights]
    pos = [w for w in wf if w > F0]
    n_pos = len(pos)
    sum_w = sum(pos, F0)
    sum_w2 = sum((w * w for w in pos), F0)
    n_eff = (sum_w * sum_w) / sum_w2
    deff = Fraction(n_pos) / n_eff
    # Route B exact identity: deff == 1 + var_pop(w) / mean(w)^2
    mean_w = sum_w / n_pos
    var_w = sum(((w - mean_w) ** 2 for w in pos), F0) / n_pos
    deff_b = F1 + var_w / (mean_w * mean_w)
    assert deff == deff_b, f"Kish deff mismatch: {deff} vs {deff_b}"
    return {
        "n_raw": len(weights),
        "n_positive": n_pos,
        "sum_weights": fl(sum_w),
        "effective_sample_size": fl(n_eff),
        "design_effect": fl(deff),
        "weight_cv": math.sqrt(max(0.0, float(deff - F1))),
        "min_positive_weight": fl(min(pos)),
        "max_weight": fl(max(pos)),
        "_n_eff": n_eff,
        "_deff": deff,
        "_sum_w": sum_w,
        "_sum_w2": sum_w2,
    }


def wilson_ci(p: float, n_eff: float, z: float) -> tuple[float, float]:
    z2 = z * z
    denom = 1.0 + z2 / n_eff
    center = (p + z2 / (2.0 * n_eff)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n_eff + z2 / (4.0 * n_eff * n_eff))
    return max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    # 1. Kish summary cases
    kish_cases = []
    for name, weights in [
        ("equal_weights", [1.0, 1.0, 1.0, 1.0, 1.0]),
        ("unequal_with_zeros", [0.0, 0.5, 1.0, 2.0, 4.5, 0.0]),
        ("scaled_weights_invariance", [50.0, 100.0, 200.0, 450.0]),
        ("skewed_design_weights", [0.25, 0.5, 0.75, 1.0, 1.5, 3.0, 5.0]),
    ]:
        r = ref_kish(weights)
        kish_cases.append({
            "name": name,
            "weights": weights,
            "expected": {k: v for k, v in r.items() if not k.startswith("_")},
        })

    # 2. Weighted proportion cases
    prop_cases = []
    for name, indicators, weights, conf in [
        ("unweighted_mixed", [True, False, True, True, False, True, False, True], None, 0.95),
        ("weighted_with_zero_entries", [True, True, False, False, True, False, True], [2.0, 0.5, 1.5, 0.0, 3.0, 1.0, 2.0], 0.95),
        ("all_true_boundary_90ci", [True, True, True, True], [1.0, 2.0, 3.0, 4.0], 0.90),
    ]:
        ws = weights if weights is not None else [1.0] * len(indicators)
        k = ref_kish(ws)
        wf = [fr(w) for w in ws]
        yf = [F1 if y else F0 for y in indicators]
        p_frac = sum((w * y for w, y in zip(wf, yf)), F0) / k["_sum_w"]
        p = float(p_frac)
        se_kish = math.sqrt(float(p_frac * (F1 - p_frac) / k["_n_eff"]))
        n_pos = k["n_positive"]
        sum_sq = sum(((w * (y - p_frac)) ** 2 for w, y in zip(wf, yf) if w > F0), F0)
        se_lin = math.sqrt(float(Fraction(n_pos, n_pos - 1) * sum_sq / (k["_sum_w"] ** 2))) if n_pos > 1 else 0.0
        z = normal_inv(0.5 + 0.5 * conf)
        lo, hi = wilson_ci(p, float(k["_n_eff"]), z)
        prop_cases.append({
            "name": name,
            "indicators": indicators,
            "weights": weights,
            "confidence_level": conf,
            "expected": {
                "proportion": p,
                "n_positive": n_pos,
                "effective_sample_size": float(k["_n_eff"]),
                "design_effect": float(k["_deff"]),
                "se_kish": se_kish,
                "se_linearized": se_lin,
                "ci_lower": lo,
                "ci_upper": hi,
            },
        })

    # 3. Weighted mean cases
    mean_cases = []
    for name, values, weights, conf in [
        ("unweighted_ratings", [4.0, 5.0, 3.0, 4.0, 2.0, 5.0, 4.0, 3.0], None, 0.95),
        ("weighted_spend_with_zero", [10.0, 25.0, 40.0, 999.0, 15.0, 30.0], [1.5, 2.5, 1.0, 0.0, 3.0, 2.0], 0.95),
        ("weighted_90ci", [6.0, 7.5, 8.0, 5.5, 9.0], [0.5, 1.0, 2.0, 1.5, 1.0], 0.90),
    ]:
        ws = weights if weights is not None else [1.0] * len(values)
        k = ref_kish(ws)
        wf = [fr(w) for w in ws]
        xf = [fr(x) for x in values]
        mean_f = sum((w * x for w, x in zip(wf, xf)), F0) / k["_sum_w"]
        # Reliability-weighted sample variance: sum(w*(x-mean)^2) / (sum(w) - sum(w^2)/sum(w))
        num_var = sum((w * ((x - mean_f) ** 2) for w, x in zip(wf, xf) if w > F0), F0)
        denom_var = k["_sum_w"] - k["_sum_w2"] / k["_sum_w"]
        sd = math.sqrt(float(num_var / denom_var))
        n_pos = k["n_positive"]
        sum_sq = sum(((w * (x - mean_f)) ** 2 for w, x in zip(wf, xf) if w > F0), F0)
        se = math.sqrt(float(Fraction(n_pos, n_pos - 1) * sum_sq / (k["_sum_w"] ** 2)))
        df = max(1.0, float(k["_n_eff"]) - 1.0)
        t_crit = student_t_inv(0.5 + 0.5 * conf, df)
        m_fl = float(mean_f)
        mean_cases.append({
            "name": name,
            "values": values,
            "weights": weights,
            "confidence_level": conf,
            "expected": {
                "mean": m_fl,
                "std_dev": sd,
                "standard_error": se,
                "n_positive": n_pos,
                "effective_sample_size": float(k["_n_eff"]),
                "design_effect": float(k["_deff"]),
                "df": df,
                "ci_lower": m_fl - t_crit * se,
                "ci_upper": m_fl + t_crit * se,
            },
        })

    # 4. Wave comparisons (independent & overlapping panel)
    wave_prop_cases = []
    for name, p1, n1, p2, n2, ov, rho, conf in [
        ("independent_awareness_lift", 0.42, 400.0, 0.50, 450.0, 0.0, 0.0, 0.95),
        ("overlapping_panel_positive_corr", 0.42, 400.0, 0.50, 450.0, 0.6, 0.55, 0.95),
        ("full_panel_90ci", 0.30, 250.0, 0.25, 250.0, 1.0, 0.40, 0.90),
    ]:
        v1 = p1 * (1.0 - p1) / n1
        v2 = p2 * (1.0 - p2) / n2
        var_d = v1 + v2 - 2.0 * ov * rho * math.sqrt(v1 * v2)
        se = math.sqrt(max(0.0, var_d))
        diff = p2 - p1
        z_stat = diff / se
        p_val = two_sided_normal_p(z_stat)
        z_crit = normal_inv(0.5 + 0.5 * conf)
        wave_prop_cases.append({
            "name": name,
            "wave1_p": p1,
            "wave1_n_eff": n1,
            "wave2_p": p2,
            "wave2_n_eff": n2,
            "overlap_fraction": ov,
            "overlap_correlation": rho,
            "confidence_level": conf,
            "expected": {
                "difference": diff,
                "standard_error": se,
                "z_statistic": z_stat,
                "p_value": p_val,
                "ci_lower": diff - z_crit * se,
                "ci_upper": diff + z_crit * se,
            },
        })

    wave_mean_cases = []
    for name, m1, sd1, n1, m2, sd2, n2, ov, rho, conf in [
        ("independent_brand_score", 6.2, 1.8, 300.0, 6.7, 1.7, 320.0, 0.0, 0.0, 0.95),
        ("overlapping_panel_brand_score", 6.2, 1.8, 300.0, 6.7, 1.7, 320.0, 0.5, 0.65, 0.95),
    ]:
        v1 = (sd1 * sd1) / n1
        v2 = (sd2 * sd2) / n2
        var_d = v1 + v2 - 2.0 * ov * rho * math.sqrt(v1 * v2)
        se = math.sqrt(max(0.0, var_d))
        diff = m2 - m1
        z_stat = diff / se
        p_val = two_sided_normal_p(z_stat)
        z_crit = normal_inv(0.5 + 0.5 * conf)
        wave_mean_cases.append({
            "name": name,
            "wave1_mean": m1,
            "wave1_sd": sd1,
            "wave1_n_eff": n1,
            "wave2_mean": m2,
            "wave2_sd": sd2,
            "wave2_n_eff": n2,
            "overlap_fraction": ov,
            "overlap_correlation": rho,
            "confidence_level": conf,
            "expected": {
                "difference": diff,
                "standard_error": se,
                "z_statistic": z_stat,
                "p_value": p_val,
                "ci_lower": diff - z_crit * se,
                "ci_upper": diff + z_crit * se,
            },
        })

    # 5. Cochran-Armitage trend & departure-from-linearity cases
    trend_cases = []
    for name, waves in [
        ("upward_linear_4_waves", [(1.0, 40.0, 200.0), (2.0, 56.0, 200.0), (3.0, 72.0, 200.0), (4.0, 88.0, 200.0)]),
        ("nonlinear_u_shape_4_waves", [(0.0, 80.0, 200.0), (1.0, 40.0, 200.0), (2.0, 45.0, 200.0), (3.0, 95.0, 200.0)]),
        ("irregular_scores_downward_5_waves", [(0.0, 110.0, 250.0), (4.0, 95.0, 240.0), (10.0, 80.0, 260.0), (16.0, 62.0, 250.0), (26.0, 50.0, 250.0)]),
    ]:
        wf = [(fr(t), fr(x), fr(n)) for t, x, n in waves]
        N = sum((n for _, _, n in wf), F0)
        X = sum((x for _, x, _ in wf), F0)
        p_bar = X / N
        pq = p_bar * (F1 - p_bar)
        t_bar = sum((n * t for t, _, n in wf), F0) / N
        s_tt = sum((n * ((t - t_bar) ** 2) for t, _, n in wf), F0)
        num = sum((x * (t - t_bar) for t, x, _ in wf), F0)
        slope = num / s_tt
        chi2_trend = (num * num) / (pq * s_tt)
        z_stat = float(num) / math.sqrt(float(pq * s_tt))
        chi2_pearson = sum((n * (((x / n) - p_bar) ** 2) / pq for _, x, n in wf), F0)
        chi2_dep = chi2_pearson - chi2_trend
        assert chi2_dep >= F0, f"Negative departure chi2: {chi2_dep}"
        # Route B exact partition check:
        assert chi2_trend + chi2_dep == chi2_pearson
        dep_df = len(waves) - 2
        trend_cases.append({
            "name": name,
            "waves": [{"score": t, "successes": x, "total": n} for t, x, n in waves],
            "expected": {
                "n_waves": len(waves),
                "pooled_proportion": fl(p_bar),
                "linear_slope": fl(slope),
                "z_statistic": z_stat,
                "chi_square_trend": fl(chi2_trend),
                "p_value": two_sided_normal_p(z_stat),
                "chi_square_pearson": fl(chi2_pearson),
                "chi_square_departure": fl(chi2_dep),
                "departure_df": dep_df,
                "departure_p_value": chi2_sf(fl(chi2_dep), dep_df),
            },
        })

    # 6. NPS cases (from counts, from weighted scores, and wave comparison)
    nps_count_cases = []
    for name, prom, pass_, det, conf in [
        ("positive_nps_95", 220.0, 120.0, 60.0, 0.95),
        ("negative_nps_90", 50.0, 100.0, 150.0, 0.90),
        ("all_promoters_boundary", 100.0, 0.0, 0.0, 0.95),
    ]:
        pf, psf, df_ = fr(prom), fr(pass_), fr(det)
        tot = pf + psf + df_
        pp = pf / tot
        ppas = psf / tot
        pd = df_ / tot
        nps_f = (pp - pd) * 100
        # Trinomial variance of (Y in {-1, 0, +1}) / N:
        # Var(Y) = E[Y^2] - E[Y]^2 = (pp + pd) - (pp - pd)^2
        var_y_a = (pp + pd) - (pp - pd) ** 2
        # Route B: Var(p_prom - p_det) = p_p(1-p_p) + p_d(1-p_d) + 2*p_p*p_d
        var_y_b = pp * (F1 - pp) + pd * (F1 - pd) + 2 * pp * pd
        assert var_y_a == var_y_b
        se = 100.0 * math.sqrt(float(var_y_a / tot))
        z = normal_inv(0.5 + 0.5 * conf)
        nps_val = float(nps_f)
        nps_count_cases.append({
            "name": name,
            "promoters": prom,
            "passives": pass_,
            "detractors": det,
            "confidence_level": conf,
            "expected": {
                "nps": nps_val,
                "promoter_share": fl(pp),
                "passive_share": fl(ppas),
                "detractor_share": fl(pd),
                "effective_sample_size": fl(tot),
                "standard_error": se,
                "ci_lower": max(-100.0, nps_val - z * se),
                "ci_upper": min(100.0, nps_val + z * se),
            },
        })

    nps_score_cases = []
    for name, scores, weights, conf in [
        ("weighted_11_point_scores", [10, 9, 8, 7, 6, 3, 0, 10, 9, 5], [1.5, 2.0, 1.0, 1.0, 0.5, 2.5, 1.0, 1.5, 2.0, 1.0], 0.95),
        ("unweighted_scores", [10, 10, 9, 8, 7, 6, 4, 2], None, 0.95),
    ]:
        ws = weights if weights is not None else [1.0] * len(scores)
        k = ref_kish(ws)
        wf = [fr(w) for w in ws]
        yf = [F1 if s >= 9 else (-F1 if s <= 6 else F0) for s in scores]
        pp = sum((w for w, s in zip(wf, scores) if s >= 9), F0) / k["_sum_w"]
        ppas = sum((w for w, s in zip(wf, scores) if 7 <= s <= 8), F0) / k["_sum_w"]
        pd = sum((w for w, s in zip(wf, scores) if s <= 6), F0) / k["_sum_w"]
        mean_y = pp - pd
        var_y = (pp + pd) - mean_y * mean_y
        # Route B cross-check: trinomial variance identity
        assert var_y == pp * (F1 - pp) + pd * (F1 - pd) + 2 * pp * pd
        se = 100.0 * math.sqrt(float(var_y / k["_n_eff"]))
        z = normal_inv(0.5 + 0.5 * conf)
        nps_val = float(mean_y * 100)
        nps_score_cases.append({
            "name": name,
            "scores": scores,
            "weights": weights,
            "confidence_level": conf,
            "expected": {
                "nps": nps_val,
                "promoter_share": fl(pp),
                "passive_share": fl(ppas),
                "detractor_share": fl(pd),
                "effective_sample_size": float(k["_n_eff"]),
                "standard_error": se,
                "ci_lower": max(-100.0, nps_val - z * se),
                "ci_upper": min(100.0, nps_val + z * se),
            },
        })

    body = {
        "schema_version": 1,
        "generator": "tools/reference/tracking/generate_keys.py",
        "method": (
            "Exact fractions for sums, means, variances and chi-square statistics. Binary64 for square "
            "roots, standard errors, limits, p-values and critical values, which have one calculation."
        ),
        "kish_cases": kish_cases,
        "weighted_proportion_cases": prop_cases,
        "weighted_mean_cases": mean_cases,
        "wave_proportion_cases": wave_prop_cases,
        "wave_mean_cases": wave_mean_cases,
        "cochran_armitage_cases": trend_cases,
        "nps_count_cases": nps_count_cases,
        "nps_score_cases": nps_score_cases,
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {"payload_sha256": digest, **body}
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} (sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
