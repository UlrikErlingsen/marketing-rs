#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent exact-rational answer-key generator for src/targeting.rs.

Uses Python's exact `fractions.Fraction` over IEEE 754 binary64 inputs with direct
textbook algorithms (O(n^2) pairwise Wilcoxon-Mann-Whitney AUROC, explicit threshold scans,
exact rational tie-group proportions, an exact rational Qini curve and its areas, and exact Brier /
Murphy decomposition) to generate tests/fixtures/targeting_keys.json on 100% synthetic data.

Usage:
    python3 tools/reference/targeting/generate_keys.py
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "targeting_keys.json"


def _canon(x: float) -> float:
    return 0.0 if x == 0.0 else float(x)


def _frac(x: float) -> Fraction:
    return Fraction(_canon(x))


def _lcg_uniforms(seed: int, count: int) -> list[float]:
    """Deterministic portable PRNG for synthetic test inputs."""
    state = seed & 0xFFFFFFFFFFFFFFFF
    out: list[float] = []
    for _ in range(count):
        state = (6364136223846793005 * state + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        # 53-bit uniform in [0, 1)
        val = ((state >> 11) & ((1 << 53) - 1)) / float(1 << 53)
        out.append(round(val, 6))
    return out


def ref_auroc_and_gini(scores: list[float], outcomes: list[bool]) -> dict:
    """Direct O(n^2) exact-rational Wilcoxon-Mann-Whitney AUROC, Gini, and KS statistic."""
    n = len(scores)
    cs = [_canon(s) for s in scores]
    pos_scores = [cs[i] for i in range(n) if outcomes[i]]
    neg_scores = [cs[i] for i in range(n) if not outcomes[i]]
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    assert n_pos > 0 and n_neg > 0

    twice_conc = 0
    for sp in pos_scores:
        for sn in neg_scores:
            if sp > sn:
                twice_conc += 2
            elif sp == sn:
                twice_conc += 1

    total_pairs = n_pos * n_neg
    auroc = Fraction(twice_conc, 2 * total_pairs)
    gini = 2 * auroc - 1

    # Two-sample KS across all distinct observed score thresholds
    distinct = sorted(set(cs))
    max_ks = Fraction(0)
    for t in distinct:
        f_pos = Fraction(sum(1 for sp in pos_scores if sp <= t), n_pos)
        f_neg = Fraction(sum(1 for sn in neg_scores if sn <= t), n_neg)
        d = abs(f_pos - f_neg)
        if d > max_ks:
            max_ks = d

    return {
        "auroc": float(auroc),
        "gini": float(gini),
        "ks_statistic": float(max_ks),
        "n_obs": n,
        "n_positives": n_pos,
        "n_negatives": n_neg,
    }


def ref_lift_table(scores: list[float], outcomes: list[bool], n_bins: int) -> dict:
    """Exact-rational descending quantile lift table with order-invariant tie averaging."""
    n = len(scores)
    cs = [_canon(s) for s in scores]
    total_pos = sum(1 for y in outcomes if y)
    assert total_pos > 0

    # Group by score to assign each observation its tie-group exact rational positive rate
    by_score: dict[float, list[bool]] = {}
    for s, y in zip(cs, outcomes):
        by_score.setdefault(s, []).append(y)

    expanded: list[tuple[float, Fraction]] = []
    for s in sorted(by_score.keys(), reverse=True):
        ys = by_score[s]
        rate = Fraction(sum(1 for y in ys if y), len(ys))
        for _ in ys:
            expanded.append((s, rate))

    base_rate = Fraction(total_pos, n)
    base_size = n // n_bins
    rem = n % n_bins

    bins_out = []
    pos_cursor = 0
    cum_pos = Fraction(0)
    for b in range(n_bins):
        count = base_size + (1 if b < rem else 0)
        chunk = expanded[pos_cursor : pos_cursor + count]
        pos_cursor += count

        bin_pos = sum((r for _, r in chunk), Fraction(0))
        cum_pos += bin_pos
        resp_rate = bin_pos / count
        lift = resp_rate / base_rate
        cum_pop = Fraction(pos_cursor, n)
        cum_cap = cum_pos / total_pos
        cum_lift = cum_cap / cum_pop

        bins_out.append(
            {
                "bin": b + 1,
                "count": count,
                "positives": float(bin_pos),
                "response_rate": float(resp_rate),
                "lift": float(lift),
                "cumulative_population_share": float(cum_pop),
                "cumulative_capture_rate": float(cum_cap),
                "cumulative_lift": float(cum_lift),
                "min_score": chunk[-1][0],
                "max_score": chunk[0][0],
            }
        )

    return {
        "n_obs": n,
        "total_positives": total_pos,
        "base_rate": float(base_rate),
        "bins": bins_out,
    }


def ref_profit_curve(
    probabilities: list[float],
    outcomes: list[bool],
    contact_cost: float,
    positive_margin: float,
) -> dict:
    """Exact-rational profit curve evaluated at every distinct probability threshold."""
    n = len(probabilities)
    cp = [_canon(p) for p in probabilities]
    cost_f = _frac(contact_cost)
    margin_f = _frac(positive_margin)
    p_star = cost_f / margin_f

    distinct_desc = sorted(set(cp), reverse=True)
    points = []
    theoretical_idx = None
    best_realized = Fraction(0)
    empirical_idx = None

    for idx, t in enumerate(distinct_desc):
        selected = [i for i in range(n) if cp[i] >= t]
        k = len(selected)
        pos = sum(1 for i in selected if outcomes[i])
        sum_p = sum((_frac(cp[i]) for i in selected), Fraction(0))
        total_cost = cost_f * k
        realized = margin_f * pos - total_cost
        expected = margin_f * sum_p - total_cost
        roi = float(realized / total_cost) if total_cost > 0 else None

        points.append(
            {
                "threshold": t,
                "cumulative_contacted": k,
                "population_share": float(Fraction(k, n)),
                "cumulative_positives": pos,
                "expected_profit": float(expected),
                "realized_profit": float(realized),
                "total_cost": float(total_cost),
                "realized_roi": roi,
                "_realized_frac": realized,
                "_expected_frac": expected,
                "_cost_frac": total_cost,
            }
        )
        if _frac(t) >= p_star:
            theoretical_idx = idx
        if realized > best_realized:
            best_realized = realized
            empirical_idx = idx

    blanket_frac = points[-1]["_realized_frac"]

    def build_slice(sel_idx: int | None) -> dict:
        if sel_idx is None:
            return {
                "threshold": None,
                "contacted": 0,
                "population_share": 0.0,
                "positives": 0,
                "expected_profit": 0.0,
                "realized_profit": 0.0,
                "total_cost": 0.0,
                "realized_roi": None,
                "incremental_profit_over_blanket": float(-blanket_frac),
                "incremental_profit_over_none": 0.0,
            }
        pt = points[sel_idx]
        return {
            "threshold": pt["threshold"],
            "contacted": pt["cumulative_contacted"],
            "population_share": pt["population_share"],
            "positives": pt["cumulative_positives"],
            "expected_profit": pt["expected_profit"],
            "realized_profit": pt["realized_profit"],
            "total_cost": pt["total_cost"],
            "realized_roi": pt["realized_roi"],
            "incremental_profit_over_blanket": float(pt["_realized_frac"] - blanket_frac),
            "incremental_profit_over_none": pt["realized_profit"],
        }

    clean_points = [
        {k: v for k, v in pt.items() if not k.startswith("_")} for pt in points
    ]

    return {
        "n_obs": n,
        "total_positives": sum(1 for y in outcomes if y),
        "contact_cost": _canon(contact_cost),
        "positive_margin": _canon(positive_margin),
        "break_even_probability": float(p_star),
        "blanket_profit": float(blanket_frac),
        "target_none_profit": 0.0,
        "theoretical_cutoff": build_slice(theoretical_idx),
        "empirical_optimal": build_slice(empirical_idx),
        "points": clean_points,
    }


def _radcliffe_u(y_t, y_c, n_t, n_c):
    """Radcliffe (2007), eq. (6), as an exact rational; None without controls."""
    if n_c == 0:
        return None
    return Fraction(y_t) - Fraction(y_c) * Fraction(n_t) / Fraction(n_c)


def ref_qini_curve(
    uplift_scores: list[float],
    treated: list[bool],
    outcomes: list[bool],
    n_bins: int,
) -> dict:
    """Exact-rational Qini curve of Radcliffe (2007), Section 4.2, eq. (6) on each prefix."""
    n = len(uplift_scores)
    cs = [_canon(s) for s in uplift_scores]
    n_t = sum(1 for t in treated if t)
    n_c = n - n_t
    y_t = sum(1 for t, y in zip(treated, outcomes) if t and y)
    y_c = sum(1 for t, y in zip(treated, outcomes) if (not t) and y)
    assert n_t > 0 and n_c > 0

    by_score: dict[float, list[tuple[bool, bool]]] = {}
    for s, t, y in zip(cs, treated, outcomes):
        by_score.setdefault(s, []).append((t, y))

    # One point per distinct score, descending; area over the polyline through the origin and
    # the defined points (x = population share).
    points = []
    area = Fraction(0)
    abs_area = Fraction(0)
    prev_phi = Fraction(0)
    prev_u = Fraction(0)
    cum = [0, 0, 0, 0]  # targeted treated, control, treated positives, control positives
    cum_k = 0
    expanded: list[tuple[float, Fraction, Fraction, Fraction, Fraction]] = []
    for s in sorted(by_score.keys(), reverse=True):
        rows = by_score[s]
        g_len = len(rows)
        g_nt = sum(1 for t, _ in rows if t)
        g_nc = g_len - g_nt
        g_yt = sum(1 for t, y in rows if t and y)
        g_yc = sum(1 for t, y in rows if (not t) and y)
        cum_k += g_len
        cum[0] += g_nt
        cum[1] += g_nc
        cum[2] += g_yt
        cum[3] += g_yc
        u = _radcliffe_u(cum[2], cum[3], cum[0], cum[1])
        phi = Fraction(cum_k, n)
        if u is not None:
            area += (phi - prev_phi) * (prev_u + u) / 2
            abs_area += (phi - prev_phi) * (abs(prev_u) + abs(u)) / 2
            prev_phi = phi
            prev_u = u
        points.append(
            {
                "score": s,
                "targeted": cum_k,
                "population_share": float(phi),
                "treated": cum[0],
                "control": cum[1],
                "treated_positives": cum[2],
                "control_positives": cum[3],
                "incremental_conversions": None if u is None else float(u),
            }
        )
        for _ in range(g_len):
            expanded.append(
                (
                    s,
                    Fraction(g_nt, g_len),
                    Fraction(g_nc, g_len),
                    Fraction(g_yt, g_len),
                    Fraction(g_yc, g_len),
                )
            )

    share_without = Fraction(0)
    for pt in points:
        if pt["incremental_conversions"] is not None:
            break
        share_without = Fraction(pt["targeted"], n)
    overall_treated_rate = Fraction(y_t, n_t)
    overall_control_rate = Fraction(y_c, n_c)
    overall_uplift = overall_treated_rate - overall_control_rate
    total_inc_conv = _radcliffe_u(y_t, y_c, n_t, n_c)
    area_above = area - total_inc_conv / 2
    # Perfect curve as scikit-uplift draws it: treated converters, non-converters, control
    # converters, each treated converter counted as incremental. Built point by point here; the
    # crate uses the closed form.
    perfect_pts = [
        (Fraction(0), Fraction(0)),
        (Fraction(y_t, n), Fraction(y_t)),
        (Fraction(n - y_c, n), Fraction(y_t)),
        (Fraction(1), total_inc_conv),
    ]
    perfect_area = sum(
        (x1 - x0) * (v0 + v1) / 2 for (x0, v0), (x1, v1) in zip(perfect_pts, perfect_pts[1:])
    )
    perfect_above = perfect_area - total_inc_conv / 2
    ratio = None if perfect_above == 0 else area_above / perfect_above

    base_size = n // n_bins
    rem = n % n_bins
    pos_cursor = 0
    cum_f = [Fraction(0)] * 4
    bins_out = []
    for b in range(n_bins):
        count = base_size + (1 if b < rem else 0)
        chunk = expanded[pos_cursor : pos_cursor + count]
        pos_cursor += count

        b_nt = sum((r[1] for r in chunk), Fraction(0))
        b_nc = sum((r[2] for r in chunk), Fraction(0))
        b_yt = sum((r[3] for r in chunk), Fraction(0))
        b_yc = sum((r[4] for r in chunk), Fraction(0))
        cum_f = [cum_f[0] + b_nt, cum_f[1] + b_nc, cum_f[2] + b_yt, cum_f[3] + b_yc]

        rt = (b_yt / b_nt) if b_nt > 0 else None
        rc = (b_yc / b_nc) if b_nc > 0 else None
        obs_up = (rt - rc) if (rt is not None and rc is not None) else None
        inc_conv = _radcliffe_u(b_yt, b_yc, b_nt, b_nc)
        cum_inc_conv = _radcliffe_u(cum_f[2], cum_f[3], cum_f[0], cum_f[1])

        bins_out.append(
            {
                "bin": b + 1,
                "count": count,
                "treated_count": float(b_nt),
                "control_count": float(b_nc),
                "treated_positives": float(b_yt),
                "control_positives": float(b_yc),
                "treated_response_rate": None if rt is None else float(rt),
                "control_response_rate": None if rc is None else float(rc),
                "observed_uplift": None if obs_up is None else float(obs_up),
                "incremental_conversions": None if inc_conv is None else float(inc_conv),
                "cumulative_population_share": float(Fraction(pos_cursor, n)),
                "cumulative_incremental_conversions": None
                if cum_inc_conv is None
                else float(cum_inc_conv),
                "min_score": chunk[-1][0],
                "max_score": chunk[0][0],
            }
        )

    return {
        "n_obs": n,
        "n_treated": n_t,
        "n_control": n_c,
        "treated_positives": y_t,
        "control_positives": y_c,
        "overall_treated_rate": float(overall_treated_rate),
        "overall_control_rate": float(overall_control_rate),
        "overall_uplift": float(overall_uplift),
        "total_incremental_conversions": float(total_inc_conv),
        "area_under_curve": float(area),
        "area_above_random": float(area_above),
        "share_without_estimate": float(share_without),
        "perfect_curve_area_above_random": float(perfect_above),
        "area_ratio_to_perfect_curve": None if ratio is None else float(ratio),
        # Scale of the documented error bound of the two areas.
        "area_error_scale": float(abs_area + abs(total_inc_conv) / 2),
        "points": points,
        "bins": bins_out,
    }


def ref_calibration(
    probabilities: list[float], outcomes: list[bool], n_bins: int
) -> dict:
    """Exact-rational Brier score, Murphy (1973) decomposition, ECE, and MCE."""
    n = len(probabilities)
    cp = [_canon(p) for p in probabilities]
    fp = [Fraction(p) for p in cp]
    fy = [Fraction(1 if y else 0) for y in outcomes]
    total_pos = sum(1 for y in outcomes if y)
    base_rate = Fraction(total_pos, n)

    brier = sum(((p - y) ** 2 for p, y in zip(fp, fy)), Fraction(0)) / n
    uncertainty = base_rate * (1 - base_rate)
    bss = None if (total_pos == 0 or total_pos == n) else float(1 - brier / uncertainty)

    # IEEE 754 binary64 bin assignment matching Rust exact f64 bin edges
    buckets: list[list[int]] = [[] for _ in range(n_bins)]
    n_bins_f = float(n_bins)
    for i, p in enumerate(cp):
        b_idx = min(math.floor(p * n_bins_f), n_bins - 1)
        while b_idx > 0 and p < float(b_idx) / n_bins_f:
            b_idx -= 1
        while b_idx + 1 < n_bins and p >= float(b_idx + 1) / n_bins_f:
            b_idx += 1
        buckets[b_idx].append(i)

    reliability = Fraction(0)
    resolution = Fraction(0)
    binned_brier = Fraction(0)
    within_var = Fraction(0)
    within_cov = Fraction(0)
    ece = Fraction(0)
    mce = Fraction(0)
    bins_out = []

    for k, idxs in enumerate(buckets):
        lower = float(Fraction(k, n_bins))
        upper = float(Fraction(k + 1, n_bins))
        cnt = len(idxs)
        pos = sum(1 for i in idxs if outcomes[i])
        if cnt == 0:
            bins_out.append(
                {
                    "bin": k + 1,
                    "lower": lower,
                    "upper": upper,
                    "count": 0,
                    "positives": 0,
                    "mean_predicted": None,
                    "empirical_rate": None,
                    "calibration_error": None,
                }
            )
            continue

        f_k = sum((fp[i] for i in idxs), Fraction(0)) / cnt
        o_k = Fraction(pos, cnt)
        gap = abs(o_k - f_k)

        reliability += cnt * (f_k - o_k) ** 2
        resolution += cnt * (o_k - base_rate) ** 2
        ece += cnt * gap
        if gap > mce:
            mce = gap

        for i in idxs:
            binned_brier += (f_k - fy[i]) ** 2
            dp = fp[i] - f_k
            within_var += dp ** 2
            within_cov += dp * (fy[i] - o_k)

        bins_out.append(
            {
                "bin": k + 1,
                "lower": lower,
                "upper": upper,
                "count": cnt,
                "positives": pos,
                "mean_predicted": float(f_k),
                "empirical_rate": float(o_k),
                "calibration_error": float(gap),
            }
        )

    reliability /= n
    resolution /= n
    binned_brier /= n
    within_var /= n
    within_cov /= n
    ece /= n

    # Exact rational algebraic identities must hold with zero residual
    assert binned_brier == reliability - resolution + uncertainty
    assert brier == binned_brier + within_var - 2 * within_cov

    return {
        "n_obs": n,
        "total_positives": total_pos,
        "base_rate": float(base_rate),
        "brier_score": float(brier),
        "binned_brier_score": float(binned_brier),
        "brier_skill_score": bss,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "within_bin_variance": float(within_var),
        "within_bin_covariance": float(within_cov),
        "ece": float(ece),
        "mce": float(mce),
        "bins": bins_out,
    }


def build_fixture() -> dict:
    # Synthetic medium dataset for discrimination and calibration
    u40 = _lcg_uniforms(4201, 40)
    u40_noise = _lcg_uniforms(4202, 40)
    y40 = [u40_noise[i] < u40[i] for i in range(40)]

    # Imbalanced dataset (60 obs, 5 positives)
    u60 = _lcg_uniforms(7711, 60)
    y60 = [False] * 60
    for idx in (2, 11, 25, 41, 53):
        y60[idx] = True
        u60[idx] = min(0.99, round(u60[idx] * 0.4 + 0.55, 6))

    discrimination_cases = [
        {
            "name": "perfect_separation",
            "scores": [0.95, 0.85, 0.72, 0.41, 0.25, 0.10],
            "outcomes": [True, True, True, False, False, False],
        },
        {
            "name": "inverted_ranking",
            "scores": [0.10, 0.25, 0.41, 0.72, 0.85, 0.95],
            "outcomes": [True, True, True, False, False, False],
        },
        {
            "name": "constant_scores",
            "scores": [0.5, 0.5, 0.5, 0.5, 0.5],
            "outcomes": [True, False, True, False, False],
        },
        {
            "name": "heavy_ties_and_signed_zeros",
            "scores": [2.5, 2.5, 0.0, -0.0, 0.0, -1.25, -1.25, -3.0, 2.5, -1.25],
            "outcomes": [True, False, True, False, True, False, True, False, True, False],
        },
        {
            "name": "imbalanced_60",
            "scores": u60,
            "outcomes": y60,
        },
        {
            "name": "synthetic_40",
            "scores": u40,
            "outcomes": y40,
        },
    ]
    for case in discrimination_cases:
        case["expected"] = ref_auroc_and_gini(case["scores"], case["outcomes"])

    lift_cases = [
        {
            "name": "deciles_20",
            "scores": [round(0.95 - 0.045 * i, 6) for i in range(20)],
            "outcomes": [
                True, True, True, False, True,
                False, True, False, False, True,
                False, False, False, True, False,
                False, False, False, False, False,
            ],
            "n_bins": 10,
        },
        {
            "name": "non_divisible_17_in_5",
            "scores": [round(1.0 - 0.05 * i, 6) for i in range(17)],
            "outcomes": [
                True, True, False, True,
                True, False, False, True,
                False, False, True,
                False, False, False,
                False, True, False,
            ],
            "n_bins": 5,
        },
        {
            "name": "boundary_straddling_ties",
            "scores": [0.9, 0.9, 0.6, 0.6, 0.6, 0.6, 0.3, 0.3, 0.3, 0.1, 0.1, 0.1],
            "outcomes": [True, False, True, True, False, False, True, False, False, False, True, False],
            "n_bins": 4,
        },
        {
            "name": "constant_scores_flat",
            "scores": [0.42] * 10,
            "outcomes": [True, False, False, True, False, True, False, False, False, False],
            "n_bins": 5,
        },
        {
            "name": "all_positive_outcomes",
            "scores": [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            "outcomes": [True] * 8,
            "n_bins": 4,
        },
        {
            "name": "single_bin",
            "scores": [0.9, 0.2, 0.5, 0.5, 0.1, 0.7, 0.3],
            "outcomes": [True, False, True, False, False, True, False],
            "n_bins": 1,
        },
    ]
    for case in lift_cases:
        case["expected"] = ref_lift_table(case["scores"], case["outcomes"], case["n_bins"])

    profit_cases = [
        {
            "name": "interior_optimal_and_theoretical",
            "probabilities": [0.90, 0.75, 0.60, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05, 0.02],
            "outcomes": [True, True, True, False, True, False, False, False, False, False],
            "contact_cost": 12.0,
            "positive_margin": 48.0,
        },
        {
            "name": "tied_probabilities_at_p_star",
            "probabilities": [0.82, 0.54, 0.25, 0.25, 0.25, 0.12, 0.12, 0.04],
            "outcomes": [True, True, True, False, False, False, True, False],
            "contact_cost": 9.0,
            "positive_margin": 36.0,
        },
        {
            "name": "no_profitable_threshold",
            "probabilities": [0.80, 0.60, 0.40, 0.20, 0.10],
            "outcomes": [False, False, False, True, False],
            "contact_cost": 25.0,
            "positive_margin": 50.0,
        },
        {
            "name": "zero_contact_cost",
            "probabilities": [0.70, 0.40, 0.20, 0.0],
            "outcomes": [True, False, True, False],
            "contact_cost": 0.0,
            "positive_margin": 30.0,
        },
        {
            "name": "break_even_equal_to_one",
            "probabilities": [1.0, 1.0, 0.8, 0.3],
            "outcomes": [True, False, True, False],
            "contact_cost": 20.0,
            "positive_margin": 20.0,
        },
        {
            "name": "max_prob_below_p_star",
            "probabilities": [0.40, 0.30, 0.20, 0.10],
            "outcomes": [True, True, False, False],
            "contact_cost": 25.0,
            "positive_margin": 50.0,
        },
        {
            "name": "tied_max_realized_profit_picks_smallest_depth",
            # margin=10, cost=5:
            # depth 1 (p=0.9, y=1): +5
            # depth 2 (p=0.7, y=0): 0
            # depth 3 (p=0.5, y=1): +5 (ties depth 1 -> must pick depth 1)
            # depth 4 (p=0.1, y=0): 0
            "probabilities": [0.9, 0.7, 0.5, 0.1],
            "outcomes": [True, False, True, False],
            "contact_cost": 5.0,
            "positive_margin": 10.0,
        },
    ]
    for case in profit_cases:
        case["expected"] = ref_profit_curve(
            case["probabilities"],
            case["outcomes"],
            case["contact_cost"],
            case["positive_margin"],
        )

    strong_scores = [
        0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10,
        0.05, 0.00, -0.05, -0.10, -0.15, -0.20, -0.25, -0.30,
    ]
    strong_treated = [
        True, False, True, False, True, False, True, False,
        True, False, True, False, True, False, True, False,
    ]
    strong_outcomes = [
        True, False, True, False, True, False, True, True,
        False, False, False, True, False, True, False, True,
    ]

    # Unbalanced 3:1 synthetic A/B test (40 obs: 30 treated, 10 control)
    u40_ab = _lcg_uniforms(9101, 40)
    u40_ab_y = _lcg_uniforms(9102, 40)
    ab_scores = [round(s * 2.0 - 1.0, 6) for s in u40_ab]
    ab_treated = [(i % 4) != 0 for i in range(40)]
    ab_outcomes = []
    for i in range(40):
        base_p = 0.25 + (0.35 if (ab_treated[i] and ab_scores[i] > 0.0) else 0.0)
        if (not ab_treated[i]) and ab_scores[i] < -0.2:
            base_p = 0.55
        ab_outcomes.append(u40_ab_y[i] < base_p)

    qini_cases = [
        {
            "name": "strong_positive_uplift",
            "uplift_scores": strong_scores,
            "treated": strong_treated,
            "outcomes": strong_outcomes,
            "n_bins": 4,
        },
        {
            "name": "inverted_uplift",
            "uplift_scores": [-s for s in strong_scores],
            "treated": strong_treated,
            "outcomes": strong_outcomes,
            "n_bins": 4,
        },
        {
            "name": "unbalanced_3_to_1",
            "uplift_scores": ab_scores,
            "treated": ab_treated,
            "outcomes": ab_outcomes,
            "n_bins": 5,
        },
        {
            "name": "early_bin_zero_control",
            "uplift_scores": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
            "treated": [True, True, True, False, True, False, False, False],
            "outcomes": [True, True, False, False, True, False, True, False],
            "n_bins": 4,
        },
        {
            "name": "tied_scores_straddling_bins",
            "uplift_scores": [0.8, 0.8, 0.4, 0.4, 0.4, 0.4, 0.4, 0.0, -0.0, 0.0, -0.5, -0.5, -0.5, -0.9],
            "treated": [True, False, True, True, False, True, False, True, False, True, False, True, False, False],
            "outcomes": [True, False, True, True, False, False, True, True, False, False, True, False, True, False],
            "n_bins": 4,
        },
        {
            "name": "constant_uplift_scores",
            "uplift_scores": [0.25] * 10,
            "treated": [True, True, True, True, True, False, False, False, False, False],
            "outcomes": [True, True, True, False, False, True, False, False, False, False],
            "n_bins": 5,
        },
    ]
    for case in qini_cases:
        case["expected"] = ref_qini_curve(
            case["uplift_scores"], case["treated"], case["outcomes"], case["n_bins"]
        )

    calibration_cases = [
        {
            "name": "well_calibrated_discrete",
            "probabilities": [0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75],
            "outcomes": [True, False, False, False, True, True, True, False],
            "n_bins": 4,
        },
        {
            "name": "continuous_with_empty_bins",
            "probabilities": [
                0.02, 0.07, 0.09, 0.14, 0.18,
                0.31, 0.36, 0.39, 0.44, 0.48,
                0.61, 0.65, 0.68, 0.72, 0.77,
                0.83, 0.88, 0.91, 0.95, 0.99,
            ],
            "outcomes": [
                False, False, False, True, False,
                False, True, False, True, False,
                True, True, False, True, True,
                True, True, True, True, True,
            ],
            "n_bins": 10,
        },
        {
            "name": "perfect_predictions",
            "probabilities": [1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            "outcomes": [True, True, False, False, True, False],
            "n_bins": 5,
        },
        {
            "name": "climatology_constant_forecast",
            "probabilities": [0.4] * 10,
            "outcomes": [True, True, True, True, False, False, False, False, False, False],
            "n_bins": 5,
        },
        {
            "name": "overconfident_miscalibrated",
            "probabilities": [0.98, 0.96, 0.95, 0.05, 0.04, 0.02],
            "outcomes": [False, True, False, True, False, True],
            "n_bins": 10,
        },
        {
            "name": "all_zero_outcomes_single_class",
            "probabilities": [0.05, 0.15, 0.30, 0.60],
            "outcomes": [False, False, False, False],
            "n_bins": 4,
        },
        {
            "name": "boundary_probabilities_zero_and_one",
            "probabilities": [0.0, -0.0, 0.2, 0.5, 0.8, 1.0],
            "outcomes": [False, False, False, True, True, True],
            "n_bins": 5,
        },
        {
            "name": "synthetic_40_10_bins",
            "probabilities": u40,
            "outcomes": y40,
            "n_bins": 10,
        },
    ]
    for case in calibration_cases:
        case["expected"] = ref_calibration(
            case["probabilities"], case["outcomes"], case["n_bins"]
        )

    return {
        "schema_version": 1,
        "generator": "tools/reference/targeting/generate_keys.py",
        "discrimination_cases": discrimination_cases,
        "lift_cases": lift_cases,
        "profit_cases": profit_cases,
        "qini_cases": qini_cases,
        "calibration_cases": calibration_cases,
    }


def main() -> None:
    fixture = build_fixture()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
