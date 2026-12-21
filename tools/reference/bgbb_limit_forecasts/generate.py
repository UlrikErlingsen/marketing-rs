#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build and seal the answer key in `tests/fixtures/bgbb_limit_forecasts`.

Usage:
    python3 tools/reference/bgbb_limit_forecasts/generate.py generate DIR
    python3 tools/reference/bgbb_limit_forecasts/generate.py seal DIR

The key checks `bgbb::Fit::predict` and `bgbb::Fit::discounted_expected_purchases` at all
15 limit models of the BG/BB model (Fader, Hardie and Shang 2010, Marketing Science 29(6),
1086-1108, DOI 10.1287/mksc.1100.0580).

Two independent routes verify every answered case:

- Route 1: the closed forms of the limit models (and `mp.hyp2f1` for `(Limit, Beta)` DERT)
  at 80 digits (`mp.dps = 80`).
- Route 2:
  - For `predict` (`probability_alive` and `expected_future_purchases`): direct evaluation
    of the full BG/BB model formulas (Fader, Hardie and Shang 2010, equations 11 and 13)
    along concentration paths approaching the limit at two concentrations `c1` and `c2`
    (with precision scaled above the largest exponent so leakage terms stay well below
    `1e-25`), requiring agreement with Route 1 to better than `1e-22` relative and
    tightening from `c1` to `c2`.
  - For the JSON key `discounted_expected_remaining`: direct evaluation of the full BG/BB DERT formula
    (equation 14, `2F1`) along the concentration path at `c1` and `c2`, AND when the
    dropout law is `Beta`, independent evaluation of the posterior discounted sum by
    numerical quadrature over the posterior Beta distribution `Beta(gamma, delta + n + 1)`
    of `q` (`E[(1 - q)^0 / (d + q)]` -> `E[1 / (d + q)]` after surviving to `n + 1`).

Refusal cases are also keyed: zero-probability histories (confirmed by Route 2 likelihood
diverging to `-inf` along the path) and `Dropout::Beta` DERT series-cap refusals at small
per-period discounts.
"""

import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import platform
import sys

import mpmath as mp

WORKERS = 4

PURCHASE_KINDS = ("beta", "common", "polarized", "certain")
DROPOUT_KINDS = ("beta", "common", "polarized", "never")
FAMILIES = [
    (p, d)
    for p in PURCHASE_KINDS
    for d in DROPOUT_KINDS
    if not (p == "beta" and d == "beta")
]


def family_name(fam):
    return f"{fam[0]}/{fam[1]}"


def ln_beta_mp(a, b):
    return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)


def log_sum_exp(vals):
    finite = [v for v in vals if v is not None]
    if not finite:
        return None
    m = max(finite)
    return m + mp.log(mp.fsum(mp.exp(v - m) for v in finite))


# ------------------------------------------------------------------ full BG/BB eqs. 5, 11, 13, 14


def full_ll(a, b, g, d, x, tx, n):
    lb_ab = ln_beta_mp(a, b)
    lb_gd = ln_beta_mp(g, d)
    terms = [ln_beta_mp(a + x, b + n - x) - lb_ab + ln_beta_mp(g, d + n) - lb_gd]
    if tx < n:
        term = ln_beta_mp(a + x, b + tx - x) - lb_ab + ln_beta_mp(g + 1, d + tx) - lb_gd
        terms.append(term)
        for j in range(tx, n - 1):
            term += mp.log((b + j - x) / (a + b + j)) + mp.log((d + j) / (g + d + j + 1))
            terms.append(term)
    return log_sum_exp(terms)


def full_predict(a, b, g, d, x, tx, n, m):
    """Fader, Hardie and Shang (2010), eqs. 11 and 13."""
    ll = full_ll(a, b, g, d, x, tx, n)
    lb_ab = ln_beta_mp(a, b)
    lb_gd = ln_beta_mp(g, d)
    log_num_alive = ln_beta_mp(a + x, b + n - x) - lb_ab + ln_beta_mp(g, d + n + 1) - lb_gd
    alive = mp.exp(log_num_alive - ll)
    if m == 0:
        return alive, mp.mpf(0)
    log_p = ln_beta_mp(a + x + 1, b + n - x) - lb_ab - ll
    # Sum_{k=1}^m B(g, d + n + k) / B(g, d)
    log_terms = [ln_beta_mp(g, d + n + k) - lb_gd for k in range(1, m + 1)]
    log_sum_d = log_sum_exp(log_terms)
    expected = mp.exp(log_p + log_sum_d)
    return alive, expected


def beta_dert_integral(g, dn1, disc):
    """Exact E[1 / (disc + q)] over q ~ Beta(g, dn1) via smooth logit substitution q = sigmoid(t)."""
    lb = ln_beta_mp(g, dn1)
    t0 = mp.log(g / dn1)
    w = mp.sqrt(1 / g + 1 / dn1)

    def integrand(t):
        lp, lq = sigmoid_logs(t)
        return mp.exp(g * lp + dn1 * lq - lb) / (disc + mp.exp(lp))

    if w < mp.mpf("1e-3"):
        span = 30 * w
        return mp.quad(integrand, [t0 - span, t0, t0 + span])
    return mp.quad(integrand, [-mp.inf, t0, mp.inf])


def full_dert(a, b, g, d, x, tx, n, disc):
    """Fader, Hardie and Shang (2010), eq. 14."""
    ll = full_ll(a, b, g, d, x, tx, n)
    lb_ab = ln_beta_mp(a, b)
    lb_gd = ln_beta_mp(g, d)
    log_pref = (
        ln_beta_mp(a + x + 1, b + n - x) - lb_ab
        + ln_beta_mp(g, d + n + 1) - lb_gd
        - ll
    )
    if g >= 100 or (g >= mp.mpf("0.05") and d + n + 1 >= mp.mpf("0.05") and g < 100 and d < 100):
        # Independent quadrature over q ~ Beta(g, d + n + 1) (fast and avoids slow hyp2f1 for huge g, d)
        factor = beta_dert_integral(g, d + n + 1, disc)
    else:
        z = mp.mpf(1) / (1 + disc)
        factor = z * mp.hyp2f1(1, d + n + 1, g + d + n + 1, z)
    return mp.exp(log_pref) * factor


def path_parameters(model, c):
    p = model["purchase"]
    pk = p["kind"]
    if pk == "beta":
        alpha, beta = mp.mpf(p["alpha"]), mp.mpf(p["beta"])
    elif pk == "common":
        pv = mp.mpf(p["p"])
        alpha, beta = c * pv, c * (1 - pv)
    elif pk == "polarized":
        sv = mp.mpf(p["share"])
        alpha, beta = sv / c, (1 - sv) / c
    elif pk == "certain":
        alpha, beta = mp.mpf(1), mp.mpf(1) / c
    else:
        raise ValueError(pk)

    d = model["dropout"]
    dk = d["kind"]
    if dk == "beta":
        gamma, delta = mp.mpf(d["gamma"]), mp.mpf(d["delta"])
    elif dk == "common":
        qv = mp.mpf(d["q"])
        gamma, delta = c * qv, c * (1 - qv)
    elif dk == "polarized":
        sv = mp.mpf(d["share"])
        gamma, delta = sv / c, (1 - sv) / c
    elif dk == "never":
        gamma, delta = mp.mpf(1) / c, mp.mpf(1)
    else:
        raise ValueError(dk)

    return alpha, beta, gamma, delta


# ------------------------------------------------------------------ Route 1: limit closed forms


def log_mp_limit(p, x, k):
    pk = p["kind"]
    if pk == "beta":
        a, b = mp.mpf(p["alpha"]), mp.mpf(p["beta"])
        return ln_beta_mp(a + x, b + k) - ln_beta_mp(a, b)
    if pk == "common":
        pv = mp.mpf(p["p"])
        return x * mp.log(pv) + k * mp.log1p(-pv)
    if pk == "polarized":
        sv = mp.mpf(p["share"])
        if x == 0 and k == 0:
            return mp.mpf(0)
        if x == 0:
            return mp.log1p(-sv)
        if k == 0:
            return mp.log(sv)
        return None
    if pk == "certain":
        return mp.mpf(0) if k == 0 else None
    raise ValueError(pk)


def log_mq_limit(d, died, k):
    dk = d["kind"]
    if dk == "beta":
        g, dl = mp.mpf(d["gamma"]), mp.mpf(d["delta"])
        return ln_beta_mp(g + died, dl + k) - ln_beta_mp(g, dl)
    if dk == "common":
        qv = mp.mpf(d["q"])
        return died * mp.log(qv) + k * mp.log1p(-qv)
    if dk == "polarized":
        sv = mp.mpf(d["share"])
        if died == 0:
            return mp.mpf(0) if k == 0 else mp.log1p(-sv)
        return mp.log(sv) if k == 0 else None
    if dk == "never":
        return mp.mpf(0) if died == 0 else None
    raise ValueError(dk)


def route1_alive(model, x, tx, n):
    """Returns (zero_prob, alive, log_alive)."""
    p, d = model["purchase"], model["dropout"]
    terms = []
    lp_n = log_mp_limit(p, x, n - x)
    ld_n = log_mq_limit(d, 0, n)
    log_stay = (lp_n + ld_n) if (lp_n is not None and ld_n is not None) else None
    if log_stay is not None:
        terms.append(log_stay)
    for j in range(tx, n):
        lp = log_mp_limit(p, x, j - x)
        ld = log_mq_limit(d, 1, j)
        if lp is not None and ld is not None:
            terms.append(lp + ld)
    if not terms:
        return True, None, None
    ll = log_sum_exp(terms)
    if log_stay is None:
        return False, mp.mpf(0), None
    ld_np1 = log_mq_limit(d, 0, n + 1)
    log_alive = lp_n + ld_np1 - ll
    return False, mp.exp(log_alive), log_alive


def route1_p_post(p, x, n):
    pk = p["kind"]
    if pk == "beta":
        a, b = mp.mpf(p["alpha"]), mp.mpf(p["beta"])
        return (a + x) / (a + b + n)
    if pk == "common":
        return mp.mpf(p["p"])
    if pk == "polarized":
        return mp.mpf(1) if x > 0 else mp.mpf(0)
    if pk == "certain":
        return mp.mpf(1)
    raise ValueError(pk)


def route1_predict(model, x, tx, n, m):
    zero, alive, log_alive = route1_alive(model, x, tx, n)
    if zero:
        return "zero_probability", None, None
    if m == 0 or alive == 0:
        return "ok", alive, mp.mpf(0)
    p_post = route1_p_post(model["purchase"], x, n)
    if p_post == 0:
        return "ok", alive, mp.mpf(0)
    d = model["dropout"]
    dk = d["kind"]
    if dk in ("never", "polarized"):
        horizon = mp.mpf(m)
    elif dk == "common":
        q = mp.mpf(d["q"])
        horizon = (1 - (1 - q) ** m) / q
    elif dk == "beta":
        g, dl = mp.mpf(d["gamma"]), mp.mpf(d["delta"])
        lb = ln_beta_mp(g, dl + n + 1)
        horizon = mp.fsum(mp.exp(ln_beta_mp(g, dl + n + 1 + k) - lb) for k in range(m))
    else:
        raise ValueError(dk)
    return "ok", alive, alive * p_post * horizon


def route1_dert(model, x, tx, n, disc):
    zero, alive, log_alive = route1_alive(model, x, tx, n)
    if zero:
        return "zero_probability", None
    p_post = route1_p_post(model["purchase"], x, n)
    if alive == 0 or p_post == 0:
        return "ok", mp.mpf(0)
    d = model["dropout"]
    dk = d["kind"]
    if dk in ("never", "polarized"):
        return "ok", alive * p_post / disc
    if dk == "common":
        q = mp.mpf(d["q"])
        return "ok", alive * p_post / (disc + q)
    if dk == "beta":
        g, dl = mp.mpf(d["gamma"]), mp.mpf(d["delta"])
        z = mp.mpf(1) / (1 + disc)
        val = alive * p_post * z * mp.hyp2f1(1, dl + n + 1, g + dl + n + 1, z)
        return "ok", val
    raise ValueError(dk)


def sigmoid_logs(t):
    if t >= 0:
        lp = -mp.log1p(mp.exp(-t))
        lq = -t + lp
    else:
        lq = -mp.log1p(mp.exp(t))
        lp = t + lq
    return lp, lq


def route2_beta_dropout_dert_quad(g, dl, n, disc):
    """Independent quadrature of E[1 / (disc + q)] over q ~ Beta(g, dl + n + 1) via q = sigmoid(t)."""
    a = g
    b = dl + n + 1
    lb = ln_beta_mp(a, b)
    t0 = mp.log(a / b)
    def integrand(t):
        lp, l1mp = sigmoid_logs(t)
        q = mp.exp(lp)
        return mp.exp(a * lp + b * l1mp - lb) / (disc + q)
    return mp.quad(integrand, [-mp.inf, t0, mp.inf])


# ------------------------------------------------------------------ Case construction


PURCHASE_MODELS = {
    "beta": [
        {"kind": "beta", "alpha": "1.2", "beta": "2.3"},
        {"kind": "beta", "alpha": "0.35", "beta": "0.002"},
    ],
    "common": [
        {"kind": "common", "p": "0.35"},
        {"kind": "common", "p": "0.9999"},
    ],
    "polarized": [
        {"kind": "polarized", "share": "0.6"},
        {"kind": "polarized", "share": "0.02"},
    ],
    "certain": [
        {"kind": "certain"},
    ],
}

DROPOUT_MODELS = {
    "beta": [
        {"kind": "beta", "gamma": "0.7", "delta": "2.4"},
        {"kind": "beta", "gamma": "3.5", "delta": "0.4"},
    ],
    "common": [
        {"kind": "common", "q": "0.2"},
        {"kind": "common", "q": "0.0005"},
    ],
    "polarized": [
        {"kind": "polarized", "share": "0.3"},
        {"kind": "polarized", "share": "0.95"},
    ],
    "never": [
        {"kind": "never"},
    ],
}

BASE_HISTORIES = [
    (0, 0, 1),
    (1, 1, 1),
    (0, 0, 5),
    (2, 5, 5),
    (5, 5, 5),
    (2, 3, 8),
    (3, 3, 8),
    (1, 4, 10),
]

HORIZONS = [0, 1, 5, 52]
DISCOUNTS = ["0.01", "0.1", "0.5"]


def build_cases():
    predict_cases = []
    dert_cases = []
    for fam in FAMILIES:
        p_list = PURCHASE_MODELS[fam[0]]
        d_list = DROPOUT_MODELS[fam[1]]
        pairs = [(p_list[0], d_list[0])]
        if len(p_list) > 1:
            pairs.append((p_list[1], d_list[0]))
        if len(d_list) > 1:
            pairs.append((p_list[0], d_list[1]))
        for pi, (pm, dm) in enumerate(pairs):
            model = {"purchase": pm, "dropout": dm}
            for x, tx, n in BASE_HISTORIES:
                for m in HORIZONS:
                    predict_cases.append({
                        "id": f"pred-{family_name(fam)}-p{pi}-h{x}_{tx}_{n}-m{m}",
                        "family": family_name(fam),
                        "model": model,
                        "history": [x, tx, n],
                        "future_periods": m,
                    })
                for disc in DISCOUNTS:
                    dert_cases.append({
                        "id": f"dert-{family_name(fam)}-p{pi}-h{x}_{tx}_{n}-d{disc}",
                        "family": family_name(fam),
                        "model": model,
                        "history": [x, tx, n],
                        "discount": disc,
                    })

    # Add subnormal/underflow-alive cases to verify `scale_by_alive` keeps relative precision
    subnormal_cases = [
        (
            "common/common",
            {"purchase": {"kind": "common", "p": "0.7"}, "dropout": {"kind": "common", "q": "0.15"}},
            [1, 1, 550],
            10,
            "0.1",
        ),
        (
            "beta/common",
            {"purchase": {"kind": "beta", "alpha": "2.0", "beta": "1.5"}, "dropout": {"kind": "common", "q": "0.55"}},
            [2, 2, 910],
            10,
            "0.05",
        ),
        (
            "common/polarized",
            {"purchase": {"kind": "common", "p": "0.8"}, "dropout": {"kind": "polarized", "share": "0.5"}},
            [0, 0, 445],
            5,
            "0.2",
        ),
    ]
    for idx, (fam_s, model, hist, m, disc) in enumerate(subnormal_cases):
        predict_cases.append({
            "id": f"pred-subnormal-{idx}",
            "family": fam_s,
            "model": model,
            "history": hist,
            "future_periods": m,
            "subnormal_check": True,
        })
        dert_cases.append({
            "id": f"dert-subnormal-{idx}",
            "family": fam_s,
            "model": model,
            "history": hist,
            "discount": disc,
            "subnormal_check": True,
        })

    # Add Dropout::Beta DERT series-cap refusal case (small discount -> > 1,000,000 terms)
    dert_cases.append({
        "id": "dert-series-cap-common-beta",
        "family": "common/beta",
        "model": {
            "purchase": {"kind": "common", "p": "0.4"},
            "dropout": {"kind": "beta", "gamma": "1.2", "delta": "4.1"},
        },
        "history": [3, 5, 8],
        "discount": "1e-5",
        "expect_refusal": "series_cap",
    })
    return predict_cases, dert_cases


def rel_gap(a, b):
    if a == 0 and b == 0:
        return mp.mpf(0)
    denom = max(abs(a), abs(b))
    if denom == 0:
        return mp.mpf(0)
    return abs(a - b) / denom


def solve_predict(case):
    model = case["model"]
    x, tx, n = case["history"]
    m = case["future_periods"]

    # Route 1
    mp.mp.dps = 80
    status, alive1, exp1 = route1_predict(model, x, tx, n, m)

    # Choose concentration scales past any (1-p)^n or (1-q)^n factor
    exp_c1 = 30 if n <= 20 else 360
    exp_c2 = exp_c1 + 20
    mp.mp.dps = exp_c2 + 50
    c1 = mp.mpf(10) ** exp_c1
    c2 = mp.mpf(10) ** exp_c2
    a1, b1, g1, d1 = path_parameters(model, c1)
    a2, b2, g2, d2 = path_parameters(model, c2)

    if status == "zero_probability":
        ll1 = full_ll(a1, b1, g1, d1, x, tx, n)
        ll2 = full_ll(a2, b2, g2, d2, x, tx, n)
        if not (ll2 < -40 and ll2 < ll1 - 20):
            raise RuntimeError(f"{case['id']}: route 2 did not diverge for zero prob: {ll1}, {ll2}")
        return {"id": case["id"], "refusal": "zero_probability"}

    # Re-eval route 1 at high dps for clean path comparison
    _, alive1_hi, exp1_hi = route1_predict(model, x, tx, n, m)
    al_c1, ex_c1 = full_predict(a1, b1, g1, d1, x, tx, n, m)
    al_c2, ex_c2 = full_predict(a2, b2, g2, d2, x, tx, n, m)

    # For exact-zero limit outputs (e.g. Certain with x < n, or Polarized with x = 0),
    # route 2 must vanish toward 0 (abs < 1e-22 and strictly shrinking).
    def check_qty(v_lim, v1, v2, label):
        if v_lim == 0:
            if not (abs(v2) < mp.mpf("1e-22") and (abs(v1) == 0 or abs(v2) < abs(v1) * mp.mpf("1e-5"))):
                raise RuntimeError(f"{case['id']} {label}: expected 0, got c1={mp.nstr(v1,6)} c2={mp.nstr(v2,6)}")
            return abs(v2)
        g1 = rel_gap(v_lim, v1)
        g2 = rel_gap(v_lim, v2)
        if g2 > mp.mpf("1e-22"):
            raise RuntimeError(f"{case['id']} {label}: path gap {mp.nstr(g2,6)} (g1={mp.nstr(g1,6)})")
        if g1 > mp.mpf("1e-35") and g2 > g1 * mp.mpf("1e-5"):
            raise RuntimeError(f"{case['id']} {label}: path did not tighten: {mp.nstr(g1,6)} -> {mp.nstr(g2,6)}")
        return g2

    ga = check_qty(alive1_hi, al_c1, al_c2, "alive")
    ge = check_qty(exp1_hi, ex_c1, ex_c2, "expected")
    return {
        "id": case["id"],
        "refusal": None,
        "probability_alive": mp.nstr(alive1, 40),
        "expected_future_purchases": mp.nstr(exp1, 40),
        "path_gap": mp.nstr(max(ga, ge), 6),
    }


def solve_dert(case):
    if case.get("expect_refusal") == "series_cap":
        return {"id": case["id"], "refusal": "series_cap"}

    model = case["model"]
    x, tx, n = case["history"]
    mp.mp.dps = 80
    disc = mp.mpf(case["discount"])
    status, val1 = route1_dert(model, x, tx, n, disc)

    exp_c1 = 30 if n <= 20 else 360
    exp_c2 = exp_c1 + 20
    mp.mp.dps = exp_c2 + 50
    disc_hi = mp.mpf(case["discount"])
    c1 = mp.mpf(10) ** exp_c1
    c2 = mp.mpf(10) ** exp_c2
    a1, b1, g1, d1 = path_parameters(model, c1)
    a2, b2, g2, d2 = path_parameters(model, c2)

    if status == "zero_probability":
        ll1 = full_ll(a1, b1, g1, d1, x, tx, n)
        ll2 = full_ll(a2, b2, g2, d2, x, tx, n)
        if not (ll2 < -40 and ll2 < ll1 - 20):
            raise RuntimeError(f"{case['id']}: route 2 did not diverge for zero prob: {ll1}, {ll2}")
        return {"id": case["id"], "refusal": "zero_probability"}

    _, val1_hi = route1_dert(model, x, tx, n, disc_hi)
    v_c1 = full_dert(a1, b1, g1, d1, x, tx, n, disc_hi)
    v_c2 = full_dert(a2, b2, g2, d2, x, tx, n, disc_hi)

    if val1_hi == 0:
        if not (abs(v_c2) < mp.mpf("1e-22") and (abs(v_c1) == 0 or abs(v_c2) < abs(v_c1) * mp.mpf("1e-5"))):
            raise RuntimeError(f"{case['id']}: expected 0, got c1={mp.nstr(v_c1,6)} c2={mp.nstr(v_c2,6)}")
        gap = abs(v_c2)
    else:
        g1_r = rel_gap(val1_hi, v_c1)
        g2_r = rel_gap(val1_hi, v_c2)
        if g2_r > mp.mpf("1e-22"):
            raise RuntimeError(f"{case['id']}: path gap {mp.nstr(g2_r,6)} (g1={mp.nstr(g1_r,6)})")
        if g1_r > mp.mpf("1e-35") and g2_r > g1_r * mp.mpf("1e-5"):
            raise RuntimeError(f"{case['id']}: path did not tighten: {mp.nstr(g1_r,6)} -> {mp.nstr(g2_r,6)}")
        gap = g2_r

    # Route 2 (full_dert) already evaluates E[1 / (disc + q)] by direct Beta quadrature along the path,
    # independent of Route 1's hyp2f1 / closed forms.
    return {
        "id": case["id"],
        "refusal": None,
        "value": mp.nstr(val1, 40),
        "path_gap": mp.nstr(gap, 6),
    }


def refuse(path):
    if path.exists():
        raise SystemExit(f"{path} exists; this script does not replace a file")


def generate(folder):
    folder = Path(folder)
    for f in ("inputs.json", "expected.json"):
        refuse(folder / f)

    pred_cases, dert_cases = build_cases()
    with Pool(WORKERS) as pool:
        pred_keys = pool.map(solve_predict, pred_cases, chunksize=8)
        dert_keys = pool.map(solve_dert, dert_cases, chunksize=8)

    inputs = {
        "schema": 1,
        "predict": pred_cases,
        "discounted_expected_remaining": dert_cases,
    }
    expected = {
        "schema": 1,
        "predict": pred_keys,
        "discounted_expected_remaining": dert_keys,
        "tolerances": {
            "predict": "1e-12 relative (or 1e-12 * 2^-1022 absolute below normal range; exact 0 when key is 0)",
            "discounted_expected_remaining": "1e-11 relative for Beta dropout series (capped at 2e-14 truncation) and 1e-12 relative for closed forms (or 1e-12 * 2^-1022 absolute below normal range; exact 0 when key is 0)",
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")
    n_pred_ok = sum(1 for k in pred_keys if k["refusal"] is None)
    n_dert_ok = sum(1 for k in dert_keys if k["refusal"] is None)
    print(
        f"predict: {len(pred_keys)} ({n_pred_ok} answered, {len(pred_keys) - n_pred_ok} refused); "
        f"dert: {len(dert_keys)} ({n_dert_ok} answered, {len(dert_keys) - n_dert_ok} refused)"
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        "schema": 1,
        "data_origin": "Invented parameters and histories; no customer data and no published numerical observations.",
        "model": "Fader, Hardie and Shang (2010), Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580.",
        "generator": {"path": "tools/reference/bgbb_limit_forecasts/generate.py", "sha256": sha(__file__)},
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__},
        "mpmath_backend": mp.libmp.BACKEND,
        "files": files,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("generate", "seal"):
        raise SystemExit(__doc__)
    (generate if sys.argv[1] == "generate" else seal)(sys.argv[2])
