#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for ratings-based full-profile conjoint analysis.

Computes reference fixtures for:
  - Effects-coded design matrices and respondent-level / pooled OLS & L2 ridge
    part-worth estimation (additive model: Green & Rao 1971; OLS on ratings:
    Green & Srinivasan 1978, p. 113; Green & Srinivasan 1990).
  - Relative attribute importances and respondent / pooled R^2.
  - Market-share simulation under First Choice, BTL, and Logit choice
    simulators (Green & Srinivasan 1978, 1990), with
    respondent weights and awareness/availability reach adjustments.
  - Incumbent cannibalization / source-of-volume decomposition.
  - Exhaustive optimal product design search by market share and expected
    contribution.

Part-worths, importances, R^2 and the simulated shares, utilities and
respondent probabilities are computed by two routes that must agree to 1e-13,
relative to the larger of the value and 1, before writing
`tests/fixtures/conjoint_keys.json`:
  Route 1: NumPy (`numpy.linalg.solve`) and SciPy (`scipy.special.softmax`).
  Route 2: Exact rational arithmetic (`fractions.Fraction`) for OLS, ridge,
           importances, R^2, First Choice and BTL, and 80-digit
           `decimal.Decimal` for logit exponentials.
Source of volume and the product-design search have one calculation, in
binary64 from the route-1 shares and fits: the source-of-volume differences
and ratios, and for the search every candidate profile simulated with route 1
and ranked.

Usage:
    python3 tools/reference/conjoint/generate_keys.py
"""

from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_PATH = ROOT / "tests" / "fixtures" / "conjoint_keys.json"


# ---------------------------------------------------------------------------
# Route 2: Exact rational & arbitrary-precision Decimal reference
# ---------------------------------------------------------------------------


def frac_solve(matrix, rhs):
    """Solve A x = b exactly over Q via Gaussian elimination with partial pivoting."""
    n = len(matrix)
    aug = [
        [Fraction(matrix[i][j]) for j in range(n)] + [Fraction(rhs[i])]
        for i in range(n)
    ]
    for col in range(n):
        pivot_row = next(
            (r for r in range(col, n) if aug[r][col] != 0),
            None,
        )
        if pivot_row is None:
            raise ValueError("Singular matrix in exact rational solver")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / pivot
            if factor != 0:
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[col][c]
    x = [Fraction(0)] * n
    for r in range(n - 1, -1, -1):
        s = aug[r][n]
        for c in range(r + 1, n):
            s -= aug[r][c] * x[c]
        x[r] = s / aug[r][r]
    return x


def build_effects_design_exact(attribute_levels, profiles):
    p = 1 + sum(lv - 1 for lv in attribute_levels)
    rows = []
    for prof in profiles:
        row = [Fraction(0)] * p
        row[0] = Fraction(1)
        col = 1
        for lv, level in zip(attribute_levels, prof):
            block = lv - 1
            if level < block:
                row[col + level] = Fraction(1)
            else:
                for j in range(block):
                    row[col + j] = Fraction(-1)
            col += block
        rows.append(row)
    return rows


def fit_conjoint_exact(attribute_levels, profiles, ratings, ridge):
    design = build_effects_design_exact(attribute_levels, profiles)
    m = len(profiles)
    p = len(design[0])
    n_resp = len(ratings)
    n_attr = len(attribute_levels)
    lam = Fraction(ridge)

    gram = [[Fraction(0)] * p for _ in range(p)]
    for row in design:
        for i in range(p):
            for j in range(p):
                gram[i][j] += row[i] * row[j]
    for i in range(1, p):
        gram[i][i] += lam

    respondents = []
    pooled_intercept = Fraction(0)
    pooled_pw = [[Fraction(0)] * lv for lv in attribute_levels]
    mean_imp = [Fraction(0)] * n_attr

    for y_raw in ratings:
        y = [Fraction(v) for v in y_raw]
        rhs = [sum(design[row_i][j] * y[row_i] for row_i in range(m)) for j in range(p)]
        beta = frac_solve(gram, rhs)
        intercept = beta[0]
        pws = []
        col = 1
        for lv in attribute_levels:
            block = lv - 1
            vals = [beta[col + j] for j in range(block)]
            vals.append(-sum(vals, Fraction(0)))
            pws.append(vals)
            col += block

        ranges = [max(pw) - min(pw) for pw in pws]
        total_range = sum(ranges, Fraction(0))
        if total_range == 0:
            imps = [Fraction(0)] * n_attr
        else:
            imps = [r / total_range for r in ranges]

        preds = [
            intercept + sum((pws[a][prof[a]] for a in range(n_attr)), Fraction(0))
            for prof in profiles
        ]
        y_mean = sum(y, Fraction(0)) / m
        sst = sum((yi - y_mean) ** 2 for yi in y)
        sse = sum((yi - yh) ** 2 for yi, yh in zip(y, preds))
        r2 = Fraction(0) if sst == 0 else Fraction(1) - sse / sst

        pooled_intercept += intercept / n_resp
        for a in range(n_attr):
            for lv_i in range(attribute_levels[a]):
                pooled_pw[a][lv_i] += pws[a][lv_i] / n_resp
            mean_imp[a] += imps[a] / n_resp

        respondents.append(
            {
                "intercept": intercept,
                "part_worths": pws,
                "importances": imps,
                "r_squared": r2,
            }
        )

    pooled_preds = [
        pooled_intercept + sum((pooled_pw[a][prof[a]] for a in range(n_attr)), Fraction(0))
        for prof in profiles
    ]
    all_y = [Fraction(v) for row in ratings for v in row]
    grand_mean = sum(all_y, Fraction(0)) / len(all_y)
    sst_pool = sum((yi - grand_mean) ** 2 for yi in all_y)
    sse_pool = sum(
        (Fraction(row[m_i]) - pooled_preds[m_i]) ** 2
        for row in ratings
        for m_i in range(m)
    )
    pooled_r2 = Fraction(0) if sst_pool == 0 else Fraction(1) - sse_pool / sst_pool

    return {
        "respondents": respondents,
        "pooled_intercept": pooled_intercept,
        "pooled_part_worths": pooled_pw,
        "mean_importances": mean_imp,
        "pooled_r_squared": pooled_r2,
    }


def logit_probs_decimal(utilities, scale):
    with localcontext() as ctx:
        ctx.prec = 80
        d_scale = Decimal.from_float(float(scale))
        d_u = [Decimal(u.numerator) / Decimal(u.denominator) for u in utilities]
        u_max = max(d_u)
        ws = [(d_scale * (u - u_max)).exp() for u in d_u]
        total = sum(ws)
        return [float(w / total) for w in ws]


def simulate_shares_exact(fit_exact, products, rule, weights=None, awareness=None, availability=None):
    n_resp = len(fit_exact["respondents"])
    n_prod = len(products)
    n_attr = len(fit_exact["pooled_part_worths"])
    if weights is None:
        ws = [Fraction(1, n_resp)] * n_resp
    else:
        fw = [Fraction(w) for w in weights]
        total_w = sum(fw, Fraction(0))
        ws = [w / total_w for w in fw]

    utilities = []
    probs = []
    is_logit = rule["kind"] == "logit"

    if is_logit:
        raw_shares = [0.0] * n_prod
    else:
        raw_shares = [Fraction(0)] * n_prod

    for r_i, resp in enumerate(fit_exact["respondents"]):
        u_row = [
            resp["intercept"]
            + sum((resp["part_worths"][a][prof[a]] for a in range(n_attr)), Fraction(0))
            for prof in products
        ]
        utilities.append([float(u) for u in u_row])

        if rule["kind"] == "first_choice":
            u_max = max(u_row)
            ties = sum(1 for u in u_row if u == u_max)
            p_row = [Fraction(1, ties) if u == u_max else Fraction(0) for u in u_row]
            for j in range(n_prod):
                raw_shares[j] += ws[r_i] * p_row[j]
            probs.append([float(p) for p in p_row])
        elif rule["kind"] == "btl":
            u_min = min(u_row)
            shift = u_min if u_min < 0 else Fraction(0)
            v_row = [u - shift for u in u_row]
            v_sum = sum(v_row, Fraction(0))
            if v_sum == 0:
                p_row = [Fraction(1, n_prod)] * n_prod
            else:
                p_row = [v / v_sum for v in v_row]
            for j in range(n_prod):
                raw_shares[j] += ws[r_i] * p_row[j]
            probs.append([float(p) for p in p_row])
        elif rule["kind"] == "logit":
            p_row = logit_probs_decimal(u_row, rule["scale"])
            w_f = float(ws[r_i])
            for j in range(n_prod):
                raw_shares[j] += w_f * p_row[j]
            probs.append(p_row)
        else:
            raise ValueError(f"Unknown rule: {rule}")

    if is_logit:
        raw_f = raw_shares
        if awareness is None and availability is None:
            eff_f = list(raw_f)
            shares_f = list(raw_f)
        else:
            aw = awareness if awareness is not None else [1.0] * n_prod
            av = availability if availability is not None else [1.0] * n_prod
            eff_f = [raw_f[j] * aw[j] * av[j] for j in range(n_prod)]
            tot = sum(eff_f)
            shares_f = [e / tot for e in eff_f] if tot > 0.0 else [0.0] * n_prod
    else:
        raw_f = [float(s) for s in raw_shares]
        if awareness is None and availability is None:
            eff_f = list(raw_f)
            shares_f = list(raw_f)
        else:
            aw = [Fraction(v) for v in awareness] if awareness is not None else [Fraction(1)] * n_prod
            av = [Fraction(v) for v in availability] if availability is not None else [Fraction(1)] * n_prod
            eff = [raw_shares[j] * aw[j] * av[j] for j in range(n_prod)]
            tot = sum(eff, Fraction(0))
            shares = [e / tot for e in eff] if tot > 0 else [Fraction(0)] * n_prod
            eff_f = [float(e) for e in eff]
            shares_f = [float(s) for s in shares]

    return {
        "shares": shares_f,
        "raw_shares": raw_f,
        "effective_shares": eff_f,
        "utilities": utilities,
        "respondent_probabilities": probs,
    }


# ---------------------------------------------------------------------------
# Route 1: NumPy / SciPy reference
# ---------------------------------------------------------------------------


def build_effects_design_np(attribute_levels, profiles):
    p = 1 + sum(lv - 1 for lv in attribute_levels)
    x = np.zeros((len(profiles), p), dtype=np.float64)
    x[:, 0] = 1.0
    for m_i, prof in enumerate(profiles):
        col = 1
        for lv, level in zip(attribute_levels, prof):
            block = lv - 1
            if level < block:
                x[m_i, col + level] = 1.0
            else:
                x[m_i, col : col + block] = -1.0
            col += block
    return x


def fit_conjoint_np(attribute_levels, profiles, ratings, ridge):
    x = build_effects_design_np(attribute_levels, profiles)
    y_mat = np.asarray(ratings, dtype=np.float64)
    p = x.shape[1]
    n_resp = y_mat.shape[0]
    n_attr = len(attribute_levels)

    penalty = np.diag([0.0] + [float(ridge)] * (p - 1))
    gram = x.T @ x + penalty

    respondents = []
    betas = []
    for r in range(n_resp):
        y = y_mat[r]
        if np.all(y == y[0]):
            beta = np.zeros(p, dtype=np.float64)
            beta[0] = float(y[0])
        else:
            y_mean = float(np.mean(y))
            beta = np.linalg.solve(gram, x.T @ (y - y_mean))
            beta[0] += y_mean
        betas.append(beta)
        intercept = float(beta[0])
        pws = []
        col = 1
        for lv in attribute_levels:
            block = lv - 1
            vals = beta[col : col + block].tolist()
            vals.append(float(-np.sum(vals)))
            pws.append(vals)
            col += block
        ranges = [max(pw) - min(pw) for pw in pws]
        total_range = sum(ranges)
        imps = [0.0] * n_attr if total_range == 0.0 else [r / total_range for r in ranges]
        y_hat = x @ beta
        sst = float(np.sum((y - np.mean(y)) ** 2))
        sse = float(np.sum((y - y_hat) ** 2))
        r2 = 0.0 if sst == 0.0 else 1.0 - sse / sst
        respondents.append(
            {
                "intercept": intercept,
                "part_worths": pws,
                "importances": imps,
                "r_squared": r2,
            }
        )

    mean_beta = np.mean(betas, axis=0)
    pooled_intercept = float(mean_beta[0])
    pooled_pws = []
    col = 1
    for lv in attribute_levels:
        block = lv - 1
        vals = mean_beta[col : col + block].tolist()
        vals.append(float(-np.sum(vals)))
        pooled_pws.append(vals)
        col += block

    mean_importances = np.mean([r["importances"] for r in respondents], axis=0).tolist()
    pooled_preds = x @ mean_beta
    grand_mean = float(np.mean(y_mat))
    sst_pool = float(np.sum((y_mat - grand_mean) ** 2))
    sse_pool = float(np.sum((y_mat - pooled_preds[None, :]) ** 2))
    pooled_r2 = 0.0 if sst_pool == 0.0 else 1.0 - sse_pool / sst_pool

    return {
        "design_matrix": x.tolist(),
        "respondents": respondents,
        "pooled_intercept": pooled_intercept,
        "pooled_part_worths": pooled_pws,
        "mean_importances": mean_importances,
        "pooled_r_squared": pooled_r2,
    }


def simulate_shares_np(fit_np, products, rule, weights=None, awareness=None, availability=None):
    n_resp = len(fit_np["respondents"])
    n_prod = len(products)
    n_attr = len(fit_np["pooled_part_worths"])

    if weights is None:
        w = np.full(n_resp, 1.0 / n_resp, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)

    utilities = np.zeros((n_resp, n_prod), dtype=np.float64)
    probs = np.zeros((n_resp, n_prod), dtype=np.float64)
    for r, resp in enumerate(fit_np["respondents"]):
        for j, prof in enumerate(products):
            utilities[r, j] = resp["intercept"] + sum(
                resp["part_worths"][a][prof[a]] for a in range(n_attr)
            )
        u = utilities[r]
        if rule["kind"] == "first_choice":
            u_max = np.max(u)
            mask = u == u_max
            probs[r] = mask.astype(np.float64) / np.sum(mask)
        elif rule["kind"] == "btl":
            u_min = np.min(u)
            v = u - u_min if u_min < 0.0 else u.copy()
            v_sum = np.sum(v)
            probs[r] = np.full(n_prod, 1.0 / n_prod) if v_sum == 0.0 else v / v_sum
        elif rule["kind"] == "logit":
            probs[r] = softmax(rule["scale"] * (u - np.max(u)))
        else:
            raise ValueError(f"Unknown rule: {rule}")

    raw_shares = (w @ probs).tolist()
    if awareness is None and availability is None:
        eff_shares = list(raw_shares)
        shares = list(raw_shares)
    else:
        aw = awareness if awareness is not None else [1.0] * n_prod
        av = availability if availability is not None else [1.0] * n_prod
        eff_shares = [raw_shares[j] * aw[j] * av[j] for j in range(n_prod)]
        tot = sum(eff_shares)
        shares = [e / tot for e in eff_shares] if tot > 0.0 else [0.0] * n_prod

    return {
        "shares": shares,
        "raw_shares": raw_shares,
        "effective_shares": eff_shares,
        "utilities": utilities.tolist(),
        "respondent_probabilities": probs.tolist(),
    }


def source_of_volume_ref(baseline_shares, post_entry_shares):
    k = len(baseline_shares)
    new_share = post_entry_shares[k]
    losses = [baseline_shares[i] - post_entry_shares[i] for i in range(k)]
    total_loss = sum(losses)
    if new_share == 0.0:
        draw_frac = [0.0] * k
        draw_pct = [0.0] * k
    else:
        draw_frac = [loss / new_share for loss in losses]
        draw_pct = [100.0 * f for f in draw_frac]
    return {
        "new_product_share": new_share,
        "incumbent_share_loss": losses,
        "total_cannibalized_share": total_loss,
        "draw_fraction": draw_frac,
        "draw_percentage": draw_pct,
    }


def optimize_product_ref(
    attribute_levels,
    fit_np,
    incumbents,
    rule,
    objective,
    weights=None,
    top_k=5,
    allowed_levels=None,
    new_awareness=1.0,
    new_availability=1.0,
    inc_awareness=None,
    inc_availability=None,
):
    level_lists = (
        allowed_levels
        if allowed_levels is not None
        else [list(range(lv)) for lv in attribute_levels]
    )
    has_adj = (
        inc_awareness is not None
        or inc_availability is not None
        or new_awareness != 1.0
        or new_availability != 1.0
    )
    aw = None
    av = None
    if has_adj:
        aw = (list(inc_awareness) if inc_awareness is not None else [1.0] * len(incumbents)) + [
            new_awareness
        ]
        av = (
            list(inc_availability) if inc_availability is not None else [1.0] * len(incumbents)
        ) + [new_availability]

    candidates = []
    for prof_tuple in itertools.product(*level_lists):
        prof = list(prof_tuple)
        sim = simulate_shares_np(
            fit_np,
            incumbents + [prof],
            rule,
            weights=weights,
            awareness=aw,
            availability=av,
        )
        share = sim["shares"][-1]
        pooled_u = fit_np["pooled_intercept"] + sum(
            fit_np["pooled_part_worths"][a][prof[a]] for a in range(len(attribute_levels))
        )
        if objective["kind"] == "market_share":
            unit_margin = None
            obj_val = share
        else:
            unit_margin = objective["base_margin"] + sum(
                objective["level_margins"][a][prof[a]] for a in range(len(attribute_levels))
            )
            obj_val = share * unit_margin
        candidates.append(
            {
                "profile": prof,
                "market_share": share,
                "unit_margin": unit_margin,
                "objective_value": obj_val,
                "pooled_utility": pooled_u,
            }
        )

    candidates.sort(
        key=lambda c: (-c["objective_value"], -c["market_share"], -c["pooled_utility"], c["profile"])
    )
    return {
        "evaluated_combinations": len(candidates),
        "top_designs": candidates[:top_k],
    }


def assert_close_nested(a, b, tol=1e-13, ctx=""):
    if isinstance(a, list):
        assert len(a) == len(b), f"{ctx}: length mismatch {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            assert_close_nested(x, y, tol=tol, ctx=f"{ctx}[{i}]")
    else:
        diff = abs(float(a) - float(b))
        scale = max(1.0, abs(float(a)), abs(float(b)))
        assert diff <= tol * scale, f"{ctx}: {a} vs {b} (diff={diff})"


def cross_check_fit(fit_np, fit_exact, label):
    assert_close_nested(fit_np["pooled_intercept"], float(fit_exact["pooled_intercept"]), ctx=f"{label}.pooled_intercept")
    assert_close_nested(
        fit_np["pooled_part_worths"],
        [[float(v) for v in pw] for pw in fit_exact["pooled_part_worths"]],
        ctx=f"{label}.pooled_part_worths",
    )
    assert_close_nested(
        fit_np["mean_importances"],
        [float(v) for v in fit_exact["mean_importances"]],
        ctx=f"{label}.mean_importances",
    )
    assert_close_nested(fit_np["pooled_r_squared"], float(fit_exact["pooled_r_squared"]), ctx=f"{label}.pooled_r_squared")
    for r_i, (rn, re) in enumerate(zip(fit_np["respondents"], fit_exact["respondents"])):
        assert_close_nested(rn["intercept"], float(re["intercept"]), ctx=f"{label}.r{r_i}.intercept")
        assert_close_nested(
            rn["part_worths"],
            [[float(v) for v in pw] for pw in re["part_worths"]],
            ctx=f"{label}.r{r_i}.part_worths",
        )
        assert_close_nested(
            rn["importances"],
            [float(v) for v in re["importances"]],
            ctx=f"{label}.r{r_i}.importances",
        )
        assert_close_nested(rn["r_squared"], float(re["r_squared"]), ctx=f"{label}.r{r_i}.r_squared")


def cross_check_sim(sim_np, sim_exact, label):
    for key in ("shares", "raw_shares", "effective_shares", "utilities", "respondent_probabilities"):
        assert_close_nested(sim_np[key], sim_exact[key], ctx=f"{label}.{key}")


def build_scenarios():
    scenarios = []

    # ------------------------------------------------------------------
    # Scenario 1: Balanced 3x3x2 full-factorial design (18 profiles, 6 respondents)
    # ------------------------------------------------------------------
    levels_1 = [3, 3, 2]
    profiles_1 = [list(p) for p in itertools.product(range(3), range(3), range(2))]
    # True part-worths per respondent + deterministic residual noise
    true_intercepts_1 = [5.2, 6.0, 4.8, 5.5, 6.3, 4.9]
    true_pws_1 = [
        [[1.4, -0.2, -1.2], [0.9, 0.1, -1.0], [0.5, -0.5]],
        [[-0.6, 1.5, -0.9], [1.8, -0.3, -1.5], [-0.4, 0.4]],
        [[0.4, 0.3, -0.7], [-1.2, 0.2, 1.0], [1.6, -1.6]],
        [[1.1, 0.4, -1.5], [0.5, 0.7, -1.2], [0.3, -0.3]],
        [[-1.0, 0.2, 0.8], [1.2, 0.4, -1.6], [0.9, -0.9]],
        [[0.8, -0.1, -0.7], [0.4, -0.8, 0.4], [-1.1, 1.1]],
    ]
    noise_pattern_1 = [
        0.15, -0.20, 0.10, -0.05, 0.25, -0.15,
        -0.10, 0.20, -0.25, 0.05, -0.15, 0.10,
        0.20, -0.10, 0.15, -0.20, 0.05, -0.05,
    ]
    ratings_1 = []
    for r in range(len(true_intercepts_1)):
        row = []
        for m_i, prof in enumerate(profiles_1):
            val = (
                true_intercepts_1[r]
                + true_pws_1[r][0][prof[0]]
                + true_pws_1[r][1][prof[1]]
                + true_pws_1[r][2][prof[2]]
                + noise_pattern_1[(m_i + 3 * r) % len(noise_pattern_1)] * (0.5 + 0.1 * r)
            )
            row.append(round(val, 4))
        ratings_1.append(row)

    fit_1_np = fit_conjoint_np(levels_1, profiles_1, ratings_1, 0.0)
    fit_1_ex = fit_conjoint_exact(levels_1, profiles_1, ratings_1, 0.0)
    cross_check_fit(fit_1_np, fit_1_ex, "balanced_3x3x2_ols")

    incumbents_1 = [[1, 1, 0], [2, 0, 1], [0, 2, 0]]
    new_prod_1 = [0, 0, 0]
    post_prods_1 = incumbents_1 + [new_prod_1]
    weights_1 = [1.5, 2.0, 1.0, 2.5, 1.25, 1.75]
    awareness_post_1 = [0.9, 0.8, 0.7, 0.6]
    availability_post_1 = [0.95, 0.85, 0.9, 0.75]

    sims_1 = []
    for name, prods, rule, w, aw, av in [
        ("baseline_first_choice", incumbents_1, {"kind": "first_choice"}, None, None, None),
        ("post_first_choice", post_prods_1, {"kind": "first_choice"}, None, None, None),
        ("baseline_btl", incumbents_1, {"kind": "btl"}, None, None, None),
        ("post_btl", post_prods_1, {"kind": "btl"}, None, None, None),
        ("baseline_logit_1", incumbents_1, {"kind": "logit", "scale": 1.0}, None, None, None),
        ("post_logit_1", post_prods_1, {"kind": "logit", "scale": 1.0}, None, None, None),
        ("post_logit_weighted", post_prods_1, {"kind": "logit", "scale": 0.75}, weights_1, None, None),
        (
            "post_logit_reach_adjusted",
            post_prods_1,
            {"kind": "logit", "scale": 1.0},
            weights_1,
            awareness_post_1,
            availability_post_1,
        ),
        (
            "post_btl_reach_adjusted",
            post_prods_1,
            {"kind": "btl"},
            None,
            awareness_post_1,
            availability_post_1,
        ),
    ]:
        s_np = simulate_shares_np(fit_1_np, prods, rule, weights=w, awareness=aw, availability=av)
        s_ex = simulate_shares_exact(fit_1_ex, prods, rule, weights=w, awareness=aw, availability=av)
        cross_check_sim(s_np, s_ex, f"balanced_3x3x2_ols.{name}")
        sims_1.append(
            {
                "name": name,
                "products": prods,
                "rule": rule,
                "weights": w,
                "awareness": aw,
                "availability": av,
                "expected": s_np,
            }
        )

    sim_by_name_1 = {s["name"]: s["expected"] for s in sims_1}
    sovs_1 = [
        {
            "name": "sov_first_choice",
            "baseline_shares": sim_by_name_1["baseline_first_choice"]["shares"],
            "post_entry_shares": sim_by_name_1["post_first_choice"]["shares"],
            "expected": source_of_volume_ref(
                sim_by_name_1["baseline_first_choice"]["shares"],
                sim_by_name_1["post_first_choice"]["shares"],
            ),
        },
        {
            "name": "sov_btl",
            "baseline_shares": sim_by_name_1["baseline_btl"]["shares"],
            "post_entry_shares": sim_by_name_1["post_btl"]["shares"],
            "expected": source_of_volume_ref(
                sim_by_name_1["baseline_btl"]["shares"],
                sim_by_name_1["post_btl"]["shares"],
            ),
        },
        {
            "name": "sov_logit_1",
            "baseline_shares": sim_by_name_1["baseline_logit_1"]["shares"],
            "post_entry_shares": sim_by_name_1["post_logit_1"]["shares"],
            "expected": source_of_volume_ref(
                sim_by_name_1["baseline_logit_1"]["shares"],
                sim_by_name_1["post_logit_1"]["shares"],
            ),
        },
    ]

    contrib_obj_1 = {
        "kind": "expected_contribution",
        "base_margin": 12.0,
        "level_margins": [[-4.0, 2.0, 6.0], [-3.0, 1.5, 4.5], [-1.0, 2.5]],
    }
    opts_1 = [
        {
            "name": "opt_market_share_logit",
            "incumbents": incumbents_1,
            "rule": {"kind": "logit", "scale": 1.0},
            "objective": {"kind": "market_share"},
            "weights": None,
            "top_k": 5,
            "allowed_levels": None,
            "new_awareness": 1.0,
            "new_availability": 1.0,
            "inc_awareness": None,
            "inc_availability": None,
            "expected": optimize_product_ref(
                levels_1,
                fit_1_np,
                incumbents_1,
                {"kind": "logit", "scale": 1.0},
                {"kind": "market_share"},
                top_k=5,
            ),
        },
        {
            "name": "opt_expected_contribution_logit",
            "incumbents": incumbents_1,
            "rule": {"kind": "logit", "scale": 1.0},
            "objective": contrib_obj_1,
            "weights": weights_1,
            "top_k": 5,
            "allowed_levels": None,
            "new_awareness": 0.7,
            "new_availability": 0.85,
            "inc_awareness": [0.9, 0.8, 0.7],
            "inc_availability": [0.95, 0.85, 0.9],
            "expected": optimize_product_ref(
                levels_1,
                fit_1_np,
                incumbents_1,
                {"kind": "logit", "scale": 1.0},
                contrib_obj_1,
                weights=weights_1,
                top_k=5,
                new_awareness=0.7,
                new_availability=0.85,
                inc_awareness=[0.9, 0.8, 0.7],
                inc_availability=[0.95, 0.85, 0.9],
            ),
        },
        {
            "name": "opt_restricted_levels_first_choice",
            "incumbents": incumbents_1,
            "rule": {"kind": "first_choice"},
            "objective": contrib_obj_1,
            "weights": None,
            "top_k": 4,
            "allowed_levels": [[0, 2], [0, 1], [0, 1]],
            "new_awareness": 1.0,
            "new_availability": 1.0,
            "inc_awareness": None,
            "inc_availability": None,
            "expected": optimize_product_ref(
                levels_1,
                fit_1_np,
                incumbents_1,
                {"kind": "first_choice"},
                contrib_obj_1,
                top_k=4,
                allowed_levels=[[0, 2], [0, 1], [0, 1]],
            ),
        },
    ]

    scenarios.append(
        {
            "name": "balanced_3x3x2_ols",
            "attribute_levels": levels_1,
            "profiles": profiles_1,
            "ratings": ratings_1,
            "ridge": 0.0,
            "expected_fit": fit_1_np,
            "simulations": sims_1,
            "source_of_volume": sovs_1,
            "optimizations": opts_1,
        }
    )

    # ------------------------------------------------------------------
    # Scenario 2: Unbalanced fractional 4-attribute design, OLS and Ridge
    # ------------------------------------------------------------------
    levels_2 = [3, 2, 4, 2]
    profiles_2 = [
        [0, 0, 0, 0],
        [0, 1, 1, 1],
        [0, 0, 2, 1],
        [0, 1, 3, 0],
        [1, 0, 1, 0],
        [1, 1, 0, 1],
        [1, 0, 3, 1],
        [1, 1, 2, 0],
        [2, 0, 2, 0],
        [2, 1, 3, 1],
        [2, 0, 0, 1],
        [2, 1, 1, 0],
    ]
    ratings_2 = [
        [7.2, 5.1, 4.8, 3.3, 6.0, 4.2, 2.5, 5.4, 3.8, 1.9, 4.7, 5.5],
        [3.1, 6.4, 5.9, 7.0, 4.5, 5.2, 6.8, 4.9, 5.7, 8.1, 3.6, 5.0],
        [-1.5, 0.8, 1.4, -2.2, 2.1, -0.4, -1.8, 1.9, 0.6, -2.5, -0.9, 1.2],
        [8.5, 7.1, 6.4, 5.0, 7.6, 6.9, 4.4, 5.8, 5.1, 3.9, 6.7, 6.0],
        [4.0, 4.8, 5.2, 3.9, 5.6, 4.1, 4.9, 5.5, 6.2, 4.7, 3.8, 5.1],
    ]
    for ridge_val, name in [(0.0, "fractional_4attr_ols"), (1.5, "fractional_4attr_ridge")]:
        f_np = fit_conjoint_np(levels_2, profiles_2, ratings_2, ridge_val)
        f_ex = fit_conjoint_exact(levels_2, profiles_2, ratings_2, ridge_val)
        cross_check_fit(f_np, f_ex, name)
        prods_2 = [[0, 0, 0, 0], [1, 1, 2, 0], [2, 1, 3, 1]]
        sims_2 = []
        for s_name, rule in [
            ("btl_with_negative_utilities", {"kind": "btl"}),
            ("logit_scale_0_5", {"kind": "logit", "scale": 0.5}),
        ]:
            s_np = simulate_shares_np(f_np, prods_2, rule)
            s_ex = simulate_shares_exact(f_ex, prods_2, rule)
            cross_check_sim(s_np, s_ex, f"{name}.{s_name}")
            sims_2.append(
                {
                    "name": s_name,
                    "products": prods_2,
                    "rule": rule,
                    "weights": None,
                    "awareness": None,
                    "availability": None,
                    "expected": s_np,
                }
            )
        scenarios.append(
            {
                "name": name,
                "attribute_levels": levels_2,
                "profiles": profiles_2,
                "ratings": ratings_2,
                "ridge": ridge_val,
                "expected_fit": f_np,
                "simulations": sims_2,
                "source_of_volume": [],
                "optimizations": [],
            }
        )

    # ------------------------------------------------------------------
    # Scenario 3: Underdetermined design (5 profiles < 7 params) with ridge
    # ------------------------------------------------------------------
    levels_3 = [3, 3, 3]
    profiles_3 = [[0, 0, 0], [0, 1, 2], [1, 2, 1], [2, 0, 2], [2, 2, 0]]
    ratings_3 = [
        [8.0, 5.5, 4.0, 3.5, 6.0],
        [2.0, 6.5, 7.5, 4.5, 5.0],
        [5.0, 5.0, 5.0, 5.0, 5.0],
    ]
    fit_3_np = fit_conjoint_np(levels_3, profiles_3, ratings_3, 2.0)
    fit_3_ex = fit_conjoint_exact(levels_3, profiles_3, ratings_3, 2.0)
    cross_check_fit(fit_3_np, fit_3_ex, "underdetermined_ridge")
    scenarios.append(
        {
            "name": "underdetermined_ridge",
            "attribute_levels": levels_3,
            "profiles": profiles_3,
            "ratings": ratings_3,
            "ridge": 2.0,
            "expected_fit": fit_3_np,
            "simulations": [],
            "source_of_volume": [],
            "optimizations": [],
        }
    )

    # ------------------------------------------------------------------
    # Scenario 4: Ties, flat respondent, negative-utility BTL, and extreme logit
    # ------------------------------------------------------------------
    levels_4 = [2, 2]
    profiles_4 = [[0, 0], [0, 1], [1, 0], [1, 1]]
    ratings_4 = [
        [5.0, 5.0, 5.0, 5.0],       # flat respondent -> zero importances, R^2 = 0
        [10.0, 6.0, 6.0, 2.0],      # exact tie between [0,1] and [1,0]
        [-1.0, -3.0, -5.0, -7.0],   # all-negative utilities -> BTL shift
        [9.0, 7.0, 3.0, 1.0],       # strict preference order
    ]
    fit_4_np = fit_conjoint_np(levels_4, profiles_4, ratings_4, 0.0)
    fit_4_ex = fit_conjoint_exact(levels_4, profiles_4, ratings_4, 0.0)
    cross_check_fit(fit_4_np, fit_4_ex, "ties_and_flat_respondent")

    prods_4 = [[0, 1], [1, 0], [1, 1]]
    sims_4 = []
    for s_name, rule in [
        ("first_choice_ties", {"kind": "first_choice"}),
        ("btl_negative_and_flat", {"kind": "btl"}),
        ("logit_scale_2", {"kind": "logit", "scale": 2.0}),
    ]:
        s_np = simulate_shares_np(fit_4_np, prods_4, rule)
        s_ex = simulate_shares_exact(fit_4_ex, prods_4, rule)
        cross_check_sim(s_np, s_ex, f"ties_and_flat_respondent.{s_name}")
        sims_4.append(
            {
                "name": s_name,
                "products": prods_4,
                "rule": rule,
                "weights": None,
                "awareness": None,
                "availability": None,
                "expected": s_np,
            }
        )
    scenarios.append(
        {
            "name": "ties_and_flat_respondent",
            "attribute_levels": levels_4,
            "profiles": profiles_4,
            "ratings": ratings_4,
            "ridge": 0.0,
            "expected_fit": fit_4_np,
            "simulations": sims_4,
            "source_of_volume": [],
            "optimizations": [],
        }
    )

    # ------------------------------------------------------------------
    # Scenario 5: Large-scale ratings + high logit scale (overflow stability)
    # ------------------------------------------------------------------
    levels_5 = [2, 2]
    profiles_5 = [[0, 0], [0, 1], [1, 0], [1, 1]]
    ratings_5 = [
        [1000.8, 1000.4, 1000.2, 999.8],
        [999.6, 1000.2, 1000.0, 1000.6],
    ]
    fit_5_np = fit_conjoint_np(levels_5, profiles_5, ratings_5, 0.0)
    fit_5_ex = fit_conjoint_exact(levels_5, profiles_5, ratings_5, 0.0)
    cross_check_fit(fit_5_np, fit_5_ex, "logit_extreme_scale")
    prods_5 = [[0, 0], [0, 1], [1, 1]]
    s5_np = simulate_shares_np(fit_5_np, prods_5, {"kind": "logit", "scale": 5.0})
    s5_ex = simulate_shares_exact(fit_5_ex, prods_5, {"kind": "logit", "scale": 5.0})
    cross_check_sim(s5_np, s5_ex, "logit_extreme_scale.logit_scale_5")
    scenarios.append(
        {
            "name": "logit_extreme_scale",
            "attribute_levels": levels_5,
            "profiles": profiles_5,
            "ratings": ratings_5,
            "ridge": 0.0,
            "expected_fit": fit_5_np,
            "simulations": [
                {
                    "name": "logit_scale_5",
                    "products": prods_5,
                    "rule": {"kind": "logit", "scale": 5.0},
                    "weights": None,
                    "awareness": None,
                    "availability": None,
                    "expected": s5_np,
                }
            ],
            "source_of_volume": [],
            "optimizations": [],
        }
    )

    return scenarios


def main():
    scenarios = build_scenarios()
    payload = {
        "schema_version": 1,
        "description": (
            "Synthetic reference answer keys for ratings-based full-profile conjoint "
            "analysis, market-share simulation, source-of-volume cannibalization, and "
            "exhaustive product optimization. Part-worths, importances, R^2 and simulated "
            "shares are computed with NumPy/SciPy and again with exact fractions and "
            "80-digit decimals. Source of volume and the product search have one calculation."
        ),
        "sources": [
            "Green & Rao (1971), Journal of Marketing Research 8(3), 355-363",
            "Green & Srinivasan (1978), Journal of Consumer Research 5(2), 103-123",
            "Green & Srinivasan (1990), Journal of Marketing 54(4), 3-19",
        ],
        "scenarios": scenarios,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(encoded, encoding="utf-8")
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)} ({len(scenarios)} scenarios, sha256={digest})")


if __name__ == "__main__":
    main()
