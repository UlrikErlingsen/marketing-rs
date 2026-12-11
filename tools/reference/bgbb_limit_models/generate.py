#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build and seal the answer key in `tests/fixtures/bgbb_limit_models`.

Usage:
    python3 tools/reference/bgbb_limit_models/generate.py generate DIR
    python3 tools/reference/bgbb_limit_models/generate.py seal DIR

The key checks the 15 limit models of the BG/BB model (Fader, Hardie and Shang 2010,
Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580), the exact score and
Hessian of the full model in `(ln alpha, ln beta, ln gamma, ln delta)`, the maxima of
the limit models on synthetic customer bases, and the fit status of those bases.

Three parts, each verified by two independent routes:

1. `likelihoods`: one history `(x, tx, n)` at one parameter point of each of the 15 limit
   models on identified data (all combinations of purchase in {beta, common, polarized,
   certain} and dropout in {beta, common, polarized, never} except beta/beta).
   - Route 1: closed-form limit moments at 80 digits (`mp.dps = 80`), recording the log
     likelihood and a `magnitude` scale (or `zero: true` when the history has probability
     zero under that limit).
   - Route 2: the full BG/BB log likelihood (equation 5 of Fader, Hardie and Shang 2010)
     along concentration paths approaching each limit at `c1 = 10^25, c2 = 10^45` (`n <= 50`,
     145 working digits) or `c1 = 10^120, c2 = 10^140` (`n > 50`, 240 working digits).
     Positive-probability cases must close in on route 1 to better than
     `1e-20 * (1 + |ll|)` and tighten between `c1` and `c2`; zero-probability cases must
     drop below `-40` and fall by at least 20 nats from `c1` to `c2`.

2. `derivatives`: score (length 4) and symmetric Hessian (4x4) of the weighted mean log
   likelihood of the full model in `z = (ln alpha, ln beta, ln gamma, ln delta)` across
   ordinary, wall, small-beta, ridge, and large-`n` (`n > 1024`) histories.
   - Route 1: analytical closed-form derivatives using `mp.digamma` and `mp.polygamma(1, .)`
     at 65 digits.
   - Route 2: numerical differentiation of the full-model log likelihood (equation 5) using
     Richardson-extrapolated central differences at 90 digits. Both routes must agree to
     better than `1e-35 * (1 + max_entry)`.

3. `bases`: 12 synthetic customer bases generated with pure integer arithmetic (no real
   customer data and no published numerical observations), covering `InteriorMaximum`,
   `NotIdentified` (both `all x == 0` and `all n <= 2`), and all 6 BG/BB `ModelLimit`
   outcomes (`NoDropout`, `CommonDropout`, `PolarizedDropout`, `CommonPurchaseRate`,
   `PolarizedPurchase`, `CertainPurchase`), plus a nested `(certain, never)` base.
   - Route 1: high-precision bounded Newton maximization of each possible limit model's
     closed-form mean log likelihood at 55 digits (a limit model without free parameters is
     evaluated at 50 digits), and full-model maximization inside the search box `[-12, 12]^4`
     at 55 digits for status labels.
   - Route 2: independent evaluation of each keyed limit maximum by direct numerical
     integration (`mp.quad`) over Beta mixing densities or exact finite-mixture summation
     at 45 digits, agreeing to `1e-28 * (1 + |ll|)` (`1e-30 * (1 + |ll|)` for a limit model
     without free parameters).
"""

import hashlib
import json
import math
from multiprocessing import Pool
from pathlib import Path
import platform
import sys

import mpmath as mp

WORKERS = 4
BOX = (-12.0, 12.0)
LOGIT_BOX = (-28.0, 28.0)

PURCHASE_KINDS = ("beta", "common", "polarized", "certain")
DROPOUT_KINDS = ("beta", "common", "polarized", "never")
FAMILIES = [
    (p, d)
    for p in PURCHASE_KINDS
    for d in DROPOUT_KINDS
    if not (p == "beta" and d == "beta")
]

LIMIT_NAME = {
    "never": "NoDropout",
    "common_d": "CommonDropout",
    "polarized_d": "PolarizedDropout",
    "common_p": "CommonPurchaseRate",
    "polarized_p": "PolarizedPurchase",
    "certain": "CertainPurchase",
}


def family_name(fam):
    return f"{fam[0]}/{fam[1]}"


def family_limit(fam):
    p, d = fam
    if d == "never":
        return "NoDropout"
    if d == "common":
        return "CommonDropout"
    if d == "polarized":
        return "PolarizedDropout"
    if p == "common":
        return "CommonPurchaseRate"
    if p == "polarized":
        return "PolarizedPurchase"
    if p == "certain":
        return "CertainPurchase"
    raise ValueError(fam)


def dims_of(fam):
    n = 0
    if fam[0] == "beta":
        n += 2
    elif fam[0] in ("common", "polarized"):
        n += 1
    if fam[1] == "beta":
        n += 2
    elif fam[1] in ("common", "polarized"):
        n += 1
    return n


def ranges_of(fam):
    out = []
    if fam[0] == "beta":
        out.extend([BOX, BOX])
    elif fam[0] in ("common", "polarized"):
        out.append(LOGIT_BOX)
    if fam[1] == "beta":
        out.extend([BOX, BOX])
    elif fam[1] in ("common", "polarized"):
        out.append(LOGIT_BOX)
    return out


# ------------------------------------------------------------------ exact log-space helpers


def ln_beta_mp(a, b):
    return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)


def log_sum_exp(vals):
    finite = [v for v in vals if v is not None]
    if not finite:
        return None
    m = max(finite)
    s = mp.fsum(mp.exp(v - m) for v in finite)
    return m + mp.log(s)


def sigmoid_logs(u):
    """Return (ln(sigmoid(u)), ln(1 - sigmoid(u))) accurately for mpmath u."""
    if u >= 0:
        lp = -mp.log1p(mp.exp(-u))
        lq = -u - mp.log1p(mp.exp(-u))
    else:
        lp = u - mp.log1p(mp.exp(u))
        lq = -mp.log1p(mp.exp(u))
    return lp, lq


# ------------------------------------------------------------------ full BG/BB eq. 5


def full_history_ll(alpha, beta, gamma, delta, x, tx, n):
    """Fader, Hardie and Shang (2010), eq. 5, log likelihood of one history (x, tx, n)."""
    lb_ab = ln_beta_mp(alpha, beta)
    lb_gd = ln_beta_mp(gamma, delta)
    terms = [
        ln_beta_mp(alpha + x, beta + (n - x)) - lb_ab
        + ln_beta_mp(gamma, delta + n) - lb_gd
    ]
    for j in range(tx, n):
        terms.append(
            ln_beta_mp(alpha + x, beta + (j - x)) - lb_ab
            + ln_beta_mp(gamma + 1, delta + j) - lb_gd
        )
    return log_sum_exp(terms)


def full_mean_ll(z, rows):
    alpha, beta, gamma, delta = (mp.exp(v) for v in z)
    tot = mp.mpf(0)
    wsum = mp.mpf(0)
    for x, tx, n, w in rows:
        wm = mp.mpf(w)
        tot += wm * full_history_ll(alpha, beta, gamma, delta, x, tx, n)
        wsum += wm
    return tot / wsum


# ------------------------------------------------------------------ limit-model closed forms


def split_theta(fam, theta):
    i = 0
    if fam[0] == "beta":
        p_par = (theta[i], theta[i + 1])
        i += 2
    elif fam[0] in ("common", "polarized"):
        p_par = (theta[i],)
        i += 1
    else:
        p_par = ()
    if fam[1] == "beta":
        d_par = (theta[i], theta[i + 1])
    elif fam[1] in ("common", "polarized"):
        d_par = (theta[i],)
    else:
        d_par = ()
    return p_par, d_par


def log_purchase_moment(kind, par, x, m):
    """ln E[p^x (1 - p)^m], or None when zero."""
    if kind == "beta":
        a, b = mp.exp(par[0]), mp.exp(par[1])
        return ln_beta_mp(a + x, b + m) - ln_beta_mp(a, b)
    if kind == "common":
        lp, l1mp = sigmoid_logs(par[0])
        return x * lp + m * l1mp
    if kind == "polarized":
        ls, l1ms = sigmoid_logs(par[0])
        if x == 0 and m == 0:
            return mp.mpf(0)
        if x == 0:
            return l1ms
        if m == 0:
            return ls
        return None
    if kind == "certain":
        return mp.mpf(0) if m == 0 else None
    raise ValueError(kind)


def log_dropout_moment(kind, par, died, k):
    """ln E[q^died (1 - q)^k] for died in {0, 1}, or None when zero."""
    if kind == "beta":
        g, d = mp.exp(par[0]), mp.exp(par[1])
        return ln_beta_mp(g + died, d + k) - ln_beta_mp(g, d)
    if kind == "common":
        lq, l1mq = sigmoid_logs(par[0])
        return died * lq + k * l1mq
    if kind == "polarized":
        ls, l1ms = sigmoid_logs(par[0])
        if died == 0:
            return mp.mpf(0) if k == 0 else l1ms
        else:
            return ls if k == 0 else None
    if kind == "never":
        return mp.mpf(0) if died == 0 else None
    raise ValueError(kind)


def limit_history_ll(fam, theta, x, tx, n):
    """Route 1: closed-form log likelihood and additive magnitude for one history."""
    p_par, d_par = split_theta(fam, theta)
    terms = []
    # Alive at n
    lp = log_purchase_moment(fam[0], p_par, x, n - x)
    ld = log_dropout_moment(fam[1], d_par, 0, n)
    if lp is not None and ld is not None:
        terms.append((lp + ld, abs(lp) + abs(ld)))
    # Dropped out after j, j = tx .. n-1
    for j in range(tx, n):
        lp = log_purchase_moment(fam[0], p_par, x, j - x)
        ld = log_dropout_moment(fam[1], d_par, 1, j)
        if lp is not None and ld is not None:
            terms.append((lp + ld, abs(lp) + abs(ld)))
    if not terms:
        return None, mp.mpf(0)
    vals = [v for v, _ in terms]
    mags = [mg for _, mg in terms]
    ll = log_sum_exp(vals)
    mag = max(mags) + abs(ll) + mp.log(len(terms))
    return ll, mag


def limit_mean_ll(fam, theta, rows):
    tot = mp.mpf(0)
    wsum = mp.mpf(0)
    for x, tx, n, w in rows:
        ll, _ = limit_history_ll(fam, theta, x, tx, n)
        if ll is None:
            return None
        wm = mp.mpf(w)
        tot += wm * ll
        wsum += wm
    return tot / wsum


def path_parameters(fam, theta, c):
    """Full-model (alpha, beta, gamma, delta) along concentration path at scale c."""
    p_par, d_par = split_theta(fam, theta)
    if fam[0] == "beta":
        alpha, beta = mp.exp(p_par[0]), mp.exp(p_par[1])
    elif fam[0] == "common":
        lp, l1mp = sigmoid_logs(p_par[0])
        alpha, beta = c * mp.exp(lp), c * mp.exp(l1mp)
    elif fam[0] == "polarized":
        lp, l1mp = sigmoid_logs(p_par[0])
        alpha, beta = mp.exp(lp) / c, mp.exp(l1mp) / c
    elif fam[0] == "certain":
        alpha, beta = mp.mpf(1), mp.mpf(1) / c
    else:
        raise ValueError(fam[0])

    if fam[1] == "beta":
        gamma, delta = mp.exp(d_par[0]), mp.exp(d_par[1])
    elif fam[1] == "common":
        lq, l1mq = sigmoid_logs(d_par[0])
        gamma, delta = c * mp.exp(lq), c * mp.exp(l1mq)
    elif fam[1] == "polarized":
        lq, l1mq = sigmoid_logs(d_par[0])
        gamma, delta = mp.exp(lq) / c, mp.exp(l1mq) / c
    elif fam[1] == "never":
        gamma, delta = mp.mpf(1) / c, mp.mpf(1)
    else:
        raise ValueError(fam[1])

    return alpha, beta, gamma, delta


# ------------------------------------------------------------------ Part 1: likelihoods


LIKELIHOOD_HISTORIES = [
    (0, 0, 1),
    (1, 1, 1),
    (0, 0, 5),
    (2, 5, 5),
    (5, 5, 5),
    (2, 3, 8),
    (3, 3, 8),
    (1, 4, 10),
    (40, 1200, 1250),
    (1200, 1200, 1200),
]

PURCHASE_POINTS = {
    "beta": [(-0.4, 0.7), (2.2, -5.5)],
    "common": [(-0.8,), (3.5,)],
    "polarized": [(0.2,), (-4.0,)],
    "certain": [()],
}

DROPOUT_POINTS = {
    "beta": [(-0.9, 1.1), (-4.0, 2.5)],
    "common": [(-1.5,), (2.4,)],
    "polarized": [(-0.5,), (3.2,)],
    "never": [()],
}


def likelihood_cases():
    cases = []
    for fam in FAMILIES:
        p_pts = PURCHASE_POINTS[fam[0]]
        d_pts = DROPOUT_POINTS[fam[1]]
        # Pair first with all, plus second-second to keep count crisp (~270 cases)
        pairs = [(p_pts[0], d_pts[0])]
        if len(p_pts) > 1:
            pairs.append((p_pts[1], d_pts[0]))
        if len(d_pts) > 1:
            pairs.append((p_pts[0], d_pts[1]))
        if len(p_pts) > 1 and len(d_pts) > 1:
            pairs.append((p_pts[1], d_pts[1]))
        for pi, (pp, dp) in enumerate(pairs):
            theta = list(pp) + list(dp)
            for x, tx, n in LIKELIHOOD_HISTORIES:
                cases.append({
                    "id": f"{family_name(fam)}-p{pi}-h{x}_{tx}_{n}",
                    "family": family_name(fam),
                    "theta": theta,
                    "history": [x, tx, n],
                })
    return cases


def likelihood_key(case):
    fam = tuple(case["family"].split("/"))
    x, tx, n = case["history"]

    # Route 1: closed form at 80 digits
    mp.mp.dps = 80
    theta_mp = [mp.mpf(v) for v in case["theta"]]
    ll1, mag = limit_history_ll(fam, theta_mp, x, tx, n)

    # Route 2: full model eq. 5 along concentration path.
    # For large n, (1-p)^(n-tx) can be as small as ~10^-80 while polarized/never
    # leakage is O(1/c), so choose c well past that scale and raise precision accordingly.
    exp1 = 25 if n <= 50 else 120
    exp2 = exp1 + 20
    mp.mp.dps = exp2 + 100
    theta_hi = [mp.mpf(v) for v in case["theta"]]
    c1 = mp.mpf(10) ** exp1
    c2 = mp.mpf(10) ** exp2
    a1, b1, g1, d1 = path_parameters(fam, theta_hi, c1)
    a2, b2, g2, d2 = path_parameters(fam, theta_hi, c2)
    ll_c1 = full_history_ll(a1, b1, g1, d1, x, tx, n)
    ll_c2 = full_history_ll(a2, b2, g2, d2, x, tx, n)

    if ll1 is None:
        if not (ll_c2 < -40 and ll_c2 < ll_c1 - 20):
            raise RuntimeError(
                f"{case['id']}: route 2 did not diverge to -inf: {mp.nstr(ll_c1, 8)}, {mp.nstr(ll_c2, 8)}"
            )
        return {
            "id": case["id"],
            "zero": True,
            "path_c1": mp.nstr(ll_c1, 10),
            "path_c2": mp.nstr(ll_c2, 10),
        }

    # Re-evaluate route 1 at exp2 + 100 digits to compare accurately against c1, c2
    ll1_hi, _ = limit_history_ll(fam, theta_hi, x, tx, n)
    gap1 = abs(ll_c1 - ll1_hi)
    gap2 = abs(ll_c2 - ll1_hi)
    scale = 1 + abs(ll1_hi)
    if gap2 > mp.mpf("1e-20") * scale:
        raise RuntimeError(
            f"{case['id']}: route 2 gap {mp.nstr(gap2, 6)} too large (gap1={mp.nstr(gap1, 6)})"
        )
    if gap1 > mp.mpf("1e-35") * scale and gap2 > gap1 * mp.mpf("1e-5"):
        raise RuntimeError(
            f"{case['id']}: route 2 did not tighten: gap1={mp.nstr(gap1, 6)}, gap2={mp.nstr(gap2, 6)}"
        )
    return {
        "id": case["id"],
        "zero": False,
        "log_likelihood": mp.nstr(ll1, 40),
        "magnitude": float(mag),
        "path_gap": mp.nstr(gap2, 6),
    }


# ------------------------------------------------------------------ Part 2: derivatives


def analytical_beta_derivs(a, b, i, k):
    """Exact (v, d_ln_a, d_ln_b, d2_aa, d2_ab, d2_bb) of ln(B(a+i, b+k)/B(a, b)) wrt (ln a, ln b)."""
    v = ln_beta_mp(a + i, b + k) - ln_beta_mp(a, b)
    s = a + b
    sn = s + i + k
    ga = mp.digamma(a + i) - mp.digamma(a) - (mp.digamma(sn) - mp.digamma(s))
    gb = mp.digamma(b + k) - mp.digamma(b) - (mp.digamma(sn) - mp.digamma(s))
    haa = mp.polygamma(1, a + i) - mp.polygamma(1, a) - (mp.polygamma(1, sn) - mp.polygamma(1, s))
    hbb = mp.polygamma(1, b + k) - mp.polygamma(1, b) - (mp.polygamma(1, sn) - mp.polygamma(1, s))
    hab = -(mp.polygamma(1, sn) - mp.polygamma(1, s))

    # Chain rule to (ln a, ln b): d/d(ln a) = a d/da, d2/d(ln a)^2 = a d/da + a^2 d2/da^2
    da = a * ga
    db = b * gb
    daa = da + a * a * haa
    dbb = db + b * b * hbb
    dab = a * b * hab
    return v, da, db, daa, dab, dbb


def analytical_full_derivatives(z, rows):
    """Route 1: closed-form score and Hessian of weighted mean log likelihood in z."""
    a, b, g, d = (mp.exp(v) for v in z)
    score = [mp.mpf(0)] * 4
    hess = [[mp.mpf(0)] * 4 for _ in range(4)]
    wsum = mp.mpf(0)
    for x, tx, n, w in rows:
        wm = mp.mpf(w)
        wsum += wm
        # Collect path terms: each has log weight, grad[4], hess[4][4]
        path_l = []
        path_g = []
        path_h = []

        # Alive term
        vp, pa, pb, paa, pab, pbb = analytical_beta_derivs(a, b, x, n - x)
        vd, dg, dd, dgg, dgd, ddd = analytical_beta_derivs(g, d, 0, n)
        path_l.append(vp + vd)
        path_g.append([pa, pb, dg, dd])
        path_h.append([
            [paa, pab, mp.mpf(0), mp.mpf(0)],
            [pab, pbb, mp.mpf(0), mp.mpf(0)],
            [mp.mpf(0), mp.mpf(0), dgg, dgd],
            [mp.mpf(0), mp.mpf(0), dgd, ddd],
        ])

        for j in range(tx, n):
            vp, pa, pb, paa, pab, pbb = analytical_beta_derivs(a, b, x, j - x)
            vd, dg, dd, dgg, dgd, ddd = analytical_beta_derivs(g, d, 1, j)
            path_l.append(vp + vd)
            path_g.append([pa, pb, dg, dd])
            path_h.append([
                [paa, pab, mp.mpf(0), mp.mpf(0)],
                [pab, pbb, mp.mpf(0), mp.mpf(0)],
                [mp.mpf(0), mp.mpf(0), dgg, dgd],
                [mp.mpf(0), mp.mpf(0), dgd, ddd],
            ])

        m = max(path_l)
        ws = [mp.exp(lv - m) for lv in path_l]
        zsum = mp.fsum(ws)
        probs = [wv / zsum for wv in ws]

        # Score = E[g_k], Hessian = E[H_k] + Cov(g_k)
        eg = [mp.fsum(probs[k] * path_g[k][i] for k in range(len(probs))) for i in range(4)]
        for i in range(4):
            score[i] += wm * eg[i]
            for j in range(4):
                eh = mp.fsum(probs[k] * path_h[k][i][j] for k in range(len(probs)))
                cov = mp.fsum(
                    probs[k] * (path_g[k][i] - eg[i]) * (path_g[k][j] - eg[j])
                    for k in range(len(probs))
                )
                hess[i][j] += wm * (eh + cov)

    score = [v / wsum for v in score]
    hess = [[v / wsum for v in row] for row in hess]
    return score, hess


def numerical_full_derivatives(z, rows):
    """Route 2: high-order central differences of full_mean_ll at 90 digits."""
    mp.mp.dps = 90
    zmp = [mp.mpf(v) for v in z]
    h = mp.mpf("1e-18")
    f0 = full_mean_ll(zmp, rows)

    def eval_at(dz):
        return full_mean_ll([zmp[k] + dz[k] for k in range(4)], rows)

    score = [mp.mpf(0)] * 4
    hess = [[mp.mpf(0)] * 4 for _ in range(4)]
    for i in range(4):
        e1 = [h if k == i else mp.mpf(0) for k in range(4)]
        e2 = [2 * h if k == i else mp.mpf(0) for k in range(4)]
        fp1 = eval_at(e1)
        fm1 = eval_at([-v for v in e1])
        fp2 = eval_at(e2)
        fm2 = eval_at([-v for v in e2])
        # 4th-order central difference for 1st and 2nd derivatives
        score[i] = (-fp2 + 8 * fp1 - 8 * fm1 + fm2) / (12 * h)
        hess[i][i] = (-fp2 + 16 * fp1 - 30 * f0 + 16 * fm1 - fm2) / (12 * h * h)

    for i in range(4):
        for j in range(i + 1, 4):
            # 2nd-order mixed partial with step h and h/2 Richardson extrapolated to 4th order
            def mixed(step):
                def dvec(si, sj):
                    v = [mp.mpf(0)] * 4
                    v[i] = si * step
                    v[j] = sj * step
                    return v
                return (
                    eval_at(dvec(1, 1))
                    - eval_at(dvec(1, -1))
                    - eval_at(dvec(-1, 1))
                    + eval_at(dvec(-1, -1))
                ) / (4 * step * step)

            m1 = mixed(h)
            m2 = mixed(h / 2)
            val = (4 * m2 - m1) / 3
            hess[i][j] = val
            hess[j][i] = val
    return score, hess


DERIVATIVE_POINTS = [
    [0.2, 0.5, -0.4, 0.7],
    [1.0, -7.5, -0.5, 0.8],
    [-11.99997, 0.3, -1.0, 2.0],
    [0.4, 11.99997, 1.2, -0.3],
    [0.2, 0.8, 11.5, 11.8],
    [-9.5, -9.0, 0.4, 1.2],
    [9.0, -4.0, -10.0, 3.0],
]


def derivative_key(case):
    rows = case["histories"]
    z = case["z"]
    mp.mp.dps = 65
    zmp = [mp.mpf(v) for v in z]
    g1, h1 = analytical_full_derivatives(zmp, rows)
    g2, h2 = numerical_full_derivatives(z, rows)

    mp.mp.dps = 65
    scale = max(
        [abs(v) for v in g1] + [abs(h1[i][j]) for i in range(4) for j in range(4)] + [mp.mpf(1)]
    )
    max_gap = max(
        [abs(g1[i] - g2[i]) for i in range(4)]
        + [abs(h1[i][j] - h2[i][j]) for i in range(4) for j in range(4)]
    )
    rel_gap = max_gap / scale
    if rel_gap > mp.mpf("1e-35"):
        raise RuntimeError(f"{case['id']}: derivative route gap {mp.nstr(rel_gap, 6)}")
    return {
        "id": case["id"],
        "score": [mp.nstr(v, 30) for v in g1],
        "hessian": [[mp.nstr(h1[i][j], 30) for j in range(4)] for i in range(4)],
        "route_two_gap": mp.nstr(rel_gap, 6),
    }


# ------------------------------------------------------------------ Part 3: synthetic bases


class IntRng:
    """Deterministic integer-only PRNG (64-bit LCG) so synthetic bases never depend on platform RNG."""

    def __init__(self, seed):
        self.state = seed & ((1 << 64) - 1)

    def next_u64(self):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return self.state

    def uniform_q(self, denom=1_000_000):
        return (self.next_u64() % denom) / denom

    def bernoulli(self, p_num, p_den):
        return (self.next_u64() % p_den) < p_num


def simulate_base(seed, count, n_periods, draw_pq, weight_mod=1):
    """Simulate `count` histories `(x, tx, n, w)` using pure integer decisions."""
    rng = IntRng(seed)
    counts = {}
    for idx in range(count):
        n = n_periods[idx % len(n_periods)]
        p_num, p_den, q_num, q_den = draw_pq(rng, idx)
        alive = True
        x = 0
        tx = 0
        for t in range(1, n + 1):
            if rng.bernoulli(q_num, q_den):
                alive = False
            if not alive:
                break
            if rng.bernoulli(p_num, p_den):
                x += 1
                tx = t
        w = 1 + (idx % weight_mod)
        key = (x, tx, n)
        counts[key] = counts.get(key, 0) + w
    return [[x, tx, n, w] for (x, tx, n), w in sorted(counts.items())]


def discrete_beta_draw(rng, grid):
    """Pick a numerator from a fixed discrete approximation of a Beta distribution (pure integer)."""
    return grid[rng.next_u64() % len(grid)]


def synthetic_bases():
    # Discrete grids over 0..1000 approximating Beta shapes (pure integer tables)
    # Beta(1.2, 1.8)-like: wide spread around 0.4
    p_beta_wide = [80, 140, 210, 280, 350, 420, 500, 580, 670, 770]
    # Beta(0.8, 2.2)-like: wide spread around 0.25
    q_beta_wide = [20, 45, 75, 110, 160, 220, 300, 400, 540, 720]
    # Beta(0.6, 1.2)-like: strongly heterogeneous
    p_beta_hetero = [30, 70, 130, 220, 330, 460, 600, 750, 880, 950]
    q_beta_hetero = [10, 25, 50, 90, 150, 240, 360, 510, 690, 860]

    out = [
        {
            "id": "interior_ordinary",
            "histories": simulate_base(
                101, 400, [6],
                lambda r, _: (discrete_beta_draw(r, p_beta_wide), 1000,
                              discrete_beta_draw(r, q_beta_wide), 1000),
            ),
        },
        {
            "id": "interior_weighted",
            "histories": simulate_base(
                202, 350, [5, 6, 8],
                lambda r, _: (discrete_beta_draw(r, p_beta_hetero), 1000,
                              discrete_beta_draw(r, q_beta_wide), 1000),
                weight_mod=5,
            ),
        },
        {
            "id": "interior_hetero",
            "histories": simulate_base(
                303, 500, [8],
                lambda r, _: (discrete_beta_draw(r, p_beta_hetero), 1000,
                              discrete_beta_draw(r, q_beta_hetero), 1000),
            ),
        },
        {
            "id": "limit_no_dropout",
            "histories": [
                [1, 10, 10, 40],
                [2, 10, 10, 30],
                [3, 10, 10, 20],
                [5, 10, 10, 15],
                [8, 10, 10, 25],
                [9, 10, 10, 35],
                [10, 10, 10, 45],
            ],
        },
        {
            "id": "limit_common_dropout",
            "histories": simulate_base(
                505, 400, [8],
                lambda r, _: (discrete_beta_draw(r, p_beta_hetero), 1000, 250, 1000),
            ),
        },
        {
            "id": "limit_polarized_dropout",
            "histories": simulate_base(
                606, 400, [8],
                lambda r, i: (discrete_beta_draw(r, p_beta_wide), 1000,
                              1000 if (i % 5) < 2 else 0, 1000),
            ),
        },
        {
            "id": "limit_common_purchase",
            "histories": [
                [0, 0, 8, 45],
                [1, 1, 8, 12],
                [1, 2, 8, 10],
                [2, 4, 8, 14],
                [3, 6, 8, 16],
                [3, 8, 8, 20],
                [4, 8, 8, 45],
                [5, 8, 8, 22],
                [2, 5, 8, 12],
                [4, 7, 8, 14],
            ],
        },
        {
            "id": "limit_polarized_purchase",
            "histories": simulate_base(
                808, 400, [8],
                lambda r, i: (1000 if (i % 20) < 11 else 0, 1000,
                              discrete_beta_draw(r, q_beta_hetero), 1000),
            ),
        },
        {
            "id": "limit_certain_purchase",
            "histories": [
                [1, 1, 8, 55],
                [2, 2, 8, 22],
                [3, 3, 8, 12],
                [4, 4, 8, 7],
                [5, 5, 8, 5],
                [6, 6, 8, 4],
                [7, 7, 8, 3],
                [8, 8, 8, 92],
            ],
        },
        {
            "id": "limit_certain_never",
            "histories": [[4, 4, 4, 20], [6, 6, 6, 20]],
        },
        {
            "id": "not_identified_zero_x",
            "histories": [[0, 0, 5, 12], [0, 0, 8, 9]],
        },
        {
            "id": "not_identified_short_n",
            "histories": [[0, 0, 2, 10], [1, 1, 2, 7], [1, 2, 2, 5], [2, 2, 2, 8]],
        },
    ]
    return out


# ------------------------------------------------------------------ float + high-precision optimizer


def float_sigmoid_logs(u):
    if u >= 0.0:
        lp = -math.log1p(math.exp(-u))
        lq = -u + lp
    else:
        lq = -math.log1p(math.exp(u))
        lp = u + lq
    return lp, lq


def float_ln_beta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def float_limit_mean_ll(fam, theta, rows):
    p_par, d_par = split_theta(fam, theta)
    tot = 0.0
    wsum = 0.0
    if fam[0] == "beta":
        a, b = math.exp(p_par[0]), math.exp(p_par[1])
        lb_ab = float_ln_beta(a, b)
    elif fam[0] in ("common", "polarized"):
        lp_s, l1mp_s = float_sigmoid_logs(p_par[0])
    if fam[1] == "beta":
        g, d = math.exp(d_par[0]), math.exp(d_par[1])
        lb_gd = float_ln_beta(g, d)
    elif fam[1] in ("common", "polarized"):
        lq_s, l1mq_s = float_sigmoid_logs(d_par[0])

    def log_p(x, m):
        if fam[0] == "beta":
            return float_ln_beta(a + x, b + m) - lb_ab
        if fam[0] == "common":
            return x * lp_s + m * l1mp_s
        if fam[0] == "polarized":
            if x == 0 and m == 0:
                return 0.0
            if x == 0:
                return l1mp_s
            if m == 0:
                return lp_s
            return None
        return 0.0 if m == 0 else None

    def log_d(died, k):
        if fam[1] == "beta":
            return float_ln_beta(g + died, d + k) - lb_gd
        if fam[1] == "common":
            return died * lq_s + k * l1mq_s
        if fam[1] == "polarized":
            if died == 0:
                return 0.0 if k == 0 else l1mq_s
            return lq_s if k == 0 else None
        return 0.0 if died == 0 else None

    for x, tx, n, w in rows:
        vals = []
        lp = log_p(x, n - x)
        ld = log_d(0, n)
        if lp is not None and ld is not None:
            vals.append(lp + ld)
        for j in range(tx, n):
            lp = log_p(x, j - x)
            ld = log_d(1, j)
            if lp is not None and ld is not None:
                vals.append(lp + ld)
        if not vals:
            return float("-inf")
        m = max(vals)
        ll = m + math.log(sum(math.exp(v - m) for v in vals))
        tot += w * ll
        wsum += w
    return tot / wsum


def float_full_mean_ll(z, rows):
    a, b, g, d = (math.exp(v) for v in z)
    lb_ab = float_ln_beta(a, b)
    lb_gd = float_ln_beta(g, d)
    tot = 0.0
    wsum = 0.0
    for x, tx, n, w in rows:
        vals = [
            float_ln_beta(a + x, b + n - x) - lb_ab
            + float_ln_beta(g, d + n) - lb_gd
        ]
        for j in range(tx, n):
            vals.append(
                float_ln_beta(a + x, b + j - x) - lb_ab
                + float_ln_beta(g + 1.0, d + j) - lb_gd
            )
        m = max(vals)
        tot += w * (m + math.log(sum(math.exp(v - m) for v in vals)))
        wsum += w
    return tot / wsum


def nelder_mead_box(fn, start, bounds, max_iter=1500):
    """Simple bounded Nelder-Mead maximizer returning (best_x, best_val)."""
    d = len(start)
    if d == 0:
        return [], fn([])

    def clip(x):
        return [min(max(v, lo), hi) for v, (lo, hi) in zip(x, bounds)]

    def eval_fn(x):
        xc = clip(x)
        v = fn(xc)
        return v if math.isfinite(v) else -1e300

    s0 = clip(start)
    simplex = [(eval_fn(s0), s0)]
    for i in range(d):
        pt = list(s0)
        lo, hi = bounds[i]
        step = 0.5 if pt[i] + 0.5 <= hi else -0.5
        pt[i] = min(max(pt[i] + step, lo), hi)
        simplex.append((eval_fn(pt), pt))

    for _ in range(max_iter):
        simplex.sort(key=lambda item: -item[0])
        if simplex[0][0] - simplex[-1][0] < 1e-13 * (1.0 + abs(simplex[0][0])):
            spread = max(
                abs(simplex[k][1][i] - simplex[0][1][i])
                for k in range(1, d + 1)
                for i in range(d)
            )
            if spread < 1e-8:
                break
        cent = [sum(simplex[k][1][i] for k in range(d)) / d for i in range(d)]
        worst = simplex[-1][1]
        xr = clip([cent[i] + (cent[i] - worst[i]) for i in range(d)])
        fr = eval_fn(xr)
        if simplex[0][0] >= fr > simplex[-2][0]:
            simplex[-1] = (fr, xr)
            continue
        if fr > simplex[0][0]:
            xe = clip([cent[i] + 2.0 * (xr[i] - cent[i]) for i in range(d)])
            fe = eval_fn(xe)
            simplex[-1] = (fe, xe) if fe > fr else (fr, xr)
            continue
        xc = clip([cent[i] + 0.5 * (worst[i] - cent[i]) for i in range(d)])
        fc = eval_fn(xc)
        if fc > simplex[-1][0]:
            simplex[-1] = (fc, xc)
            continue
        best_pt = simplex[0][1]
        for k in range(1, d + 1):
            pt = clip([best_pt[i] + 0.5 * (simplex[k][1][i] - best_pt[i]) for i in range(d)])
            simplex[k] = (eval_fn(pt), pt)
    simplex.sort(key=lambda item: -item[0])
    return simplex[0][1], simplex[0][0]


def mp_grad_hess(fn, x):
    """4th-order finite-difference gradient and Hessian at current mp.dps."""
    d = len(x)
    h = mp.mpf("1e-12")
    f0 = fn(x)
    g = [mp.mpf(0)] * d
    H = mp.zeros(d, d)
    for i in range(d):
        xp = list(x)
        xm = list(x)
        xp[i] += h
        xm[i] -= h
        fp = fn(xp)
        fm = fn(xm)
        g[i] = (fp - fm) / (2 * h)
        H[i, i] = (fp - 2 * f0 + fm) / (h * h)
    for i in range(d):
        for j in range(i + 1, d):
            def at(si, sj):
                p = list(x)
                p[i] += si * h
                p[j] += sj * h
                return fn(p)
            v = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (4 * h * h)
            H[i, j] = v
            H[j, i] = v
    return f0, g, H


def mp_newton_polish(fn, x0, bounds, max_iter=35):
    """High-precision Newton polish of an interior maximum at the caller's precision (55 digits here)."""
    d = len(x0)
    if d == 0:
        return [], fn([])
    x = [mp.mpf(v) for v in x0]
    for _ in range(max_iter):
        f0, g, H = mp_grad_hess(fn, x)
        # Want H negative definite (maximizing fn)
        try:
            eigs = mp.eigsy(H)[0]
        except Exception:
            return None
        if max(eigs) >= 0:
            return None
        try:
            step = mp.lu_solve(H, mp.matrix(g))
        except Exception:
            return None
        xn = [x[i] - step[i] for i in range(d)]
        if any(not (lo + 1e-6 < v < hi - 1e-6) for v, (lo, hi) in zip(xn, bounds)):
            return None
        x = xn
        if max(abs(step[i]) for i in range(d)) < mp.mpf("1e-32"):
            f1, g1, H1 = mp_grad_hess(fn, x)
            if max(mp.eigsy(H1)[0]) >= 0:
                return None
            if max(abs(v) for v in g1) > mp.mpf("1e-22") * (1 + abs(f1)):
                return None
            return x, f1
    return None


def beta_density_norm(a, b, t):
    return mp.exp((a - 1) * mp.log(t) + (b - 1) * mp.log(1 - t) - ln_beta_mp(a, b))


def route_two_limit_mean_ll(fam, theta, rows):
    """Route 2 for Part 3: independent evaluation via direct quadrature over Beta densities or
    direct finite-mixture summation at 45 digits (no closed-form Beta ratios!)."""
    mp.mp.dps = 45
    p_par, d_par = split_theta(fam, theta)

    def hist_cond_p(p, x, m):
        return (p ** x) * ((1 - p) ** m)

    def hist_cond_d(q, died, k):
        return (q ** died) * ((1 - q) ** k)

    def beta_moment_quad(a, b, i, k):
        # Substitute p = sigmoid(t): dp = p (1 - p) dt removes endpoint singularities for a, b < 1.
        lb = ln_beta_mp(a, b)
        ai = a + i
        bk = b + k
        t0 = mp.log(ai / bk)
        def integrand(t):
            lp, l1mp = sigmoid_logs(t)
            return mp.exp(ai * lp + bk * l1mp - lb)
        return mp.quad(integrand, [-mp.inf, t0, mp.inf])

    def eval_p_moment(x, m):
        if fam[0] == "beta":
            a, b = mp.exp(p_par[0]), mp.exp(p_par[1])
            return beta_moment_quad(a, b, x, m)
        if fam[0] == "common":
            lp, l1mp = sigmoid_logs(p_par[0])
            p = mp.exp(lp)
            q = mp.exp(l1mp)
            return (p ** x) * (q ** m)
        if fam[0] == "polarized":
            lp, l1mp = sigmoid_logs(p_par[0])
            s, t = mp.exp(lp), mp.exp(l1mp)
            return (s if m == 0 else mp.mpf(0)) + (t if x == 0 else mp.mpf(0))
        return mp.mpf(1) if m == 0 else mp.mpf(0)

    def eval_d_moment(died, k):
        if fam[1] == "beta":
            g, d = mp.exp(d_par[0]), mp.exp(d_par[1])
            return beta_moment_quad(g, d, died, k)
        if fam[1] == "common":
            lq, l1mq = sigmoid_logs(d_par[0])
            q, r = mp.exp(lq), mp.exp(l1mq)
            return (q ** died) * (r ** k)
        if fam[1] == "polarized":
            lq, l1mq = sigmoid_logs(d_par[0])
            s, t = mp.exp(lq), mp.exp(l1mq)
            return (s if k == 0 else mp.mpf(0)) + (t if died == 0 else mp.mpf(0))
        return mp.mpf(1) if died == 0 else mp.mpf(0)

    # Memoize moments per base so quadrature runs fast
    p_cache = {}
    d_cache = {}
    tot = mp.mpf(0)
    wsum = mp.mpf(0)
    for x, tx, n, w in rows:
        pk = (x, n - x)
        if pk not in p_cache:
            p_cache[pk] = eval_p_moment(x, n - x)
        dk = (0, n)
        if dk not in d_cache:
            d_cache[dk] = eval_d_moment(0, n)
        prob = p_cache[pk] * d_cache[dk]
        for j in range(tx, n):
            pk = (x, j - x)
            if pk not in p_cache:
                p_cache[pk] = eval_p_moment(x, j - x)
            dk = (1, j)
            if dk not in d_cache:
                d_cache[dk] = eval_d_moment(1, j)
            prob += p_cache[pk] * d_cache[dk]
        tot += mp.mpf(w) * mp.log(prob)
        wsum += mp.mpf(w)
    return tot / wsum


def starts_for_family(fam):
    raw = []
    if fam[0] == "beta":
        p_starts = [(0.0, 0.0), (-1.0, 0.5), (1.0, 1.0)]
    elif fam[0] in ("common", "polarized"):
        p_starts = [(0.0,), (-1.5,), (1.5,)]
    else:
        p_starts = [()]

    if fam[1] == "beta":
        d_starts = [(0.0, 0.0), (-1.0, 1.0), (0.5, 1.5)]
    elif fam[1] in ("common", "polarized"):
        d_starts = [(0.0,), (-1.5,), (1.5,)]
    else:
        d_starts = [()]

    for ps in p_starts:
        for ds in d_starts:
            raw.append(list(ps) + list(ds))
    return raw


def family_possible(fam, rows):
    p, d = fam
    if p == "certain" and any(x < tx for x, tx, _, w in rows if w > 0):
        return False
    if p == "polarized" and any(0 < x < tx for x, tx, _, w in rows if w > 0):
        return False
    if p == "certain" and d == "never" and any(x < n for x, _, n, w in rows if w > 0):
        return False
    if p == "polarized" and d == "never" and any(0 < x < n for x, _, n, w in rows if w > 0):
        return False
    if p == "certain" and d == "polarized" and any(0 < x < n for x, _, n, w in rows if w > 0):
        return False
    if p == "polarized" and d == "polarized" and any(0 < x < n for x, _, n, w in rows if w > 0):
        return False
    return True


def limit_key_for_base(task):
    base, fam = task
    rows = base["histories"]
    if not family_possible(fam, rows):
        return {"edge": False, "zero": True}

    bounds = ranges_of(fam)
    d = dims_of(fam)
    if d == 0:
        mp.mp.dps = 50
        v1 = limit_mean_ll(fam, [], rows)
        v2 = route_two_limit_mean_ll(fam, [], rows)
        if abs(v1 - v2) > mp.mpf("1e-30") * (1 + abs(v1)):
            raise RuntimeError(f"{base['id']} {fam}: route 2 mismatch")
        return {
            "edge": False,
            "zero": False,
            "mean_log_likelihood": mp.nstr(v1, 40),
            "theta": [],
        }

    fl = lambda th: float_limit_mean_ll(fam, th, rows)
    found = []
    edges = []
    mp.mp.dps = 55
    fn_mp = lambda th: limit_mean_ll(fam, th, rows)

    for s in starts_for_family(fam):
        th0, fv = nelder_mead_box(fl, s, bounds)
        if not math.isfinite(fv) or fv <= -1e200:
            continue
        if any(not (lo + 0.5 < v < hi - 0.5) for v, (lo, hi) in zip(th0, bounds)):
            edges.append(fv)
            continue
        res = mp_newton_polish(fn_mp, th0, bounds)
        if res is None:
            edges.append(fv)
            continue
        found.append(res)

    if not found:
        return {"edge": True, "zero": False}
    found.sort(key=lambda item: -item[1])
    th, value = found[0]
    if any(not (lo + 1.0 <= float(v) <= hi - 1.0) for v, (lo, hi) in zip(th, bounds)):
        return {"edge": True, "zero": False}
    if any(e > float(value) - 1e-9 * (1 + abs(float(value))) for e in edges):
        return {"edge": True, "zero": False}

    # Route 2 verification: direct Beta quadrature / finite mixture
    v2 = route_two_limit_mean_ll(fam, th, rows)
    mp.mp.dps = 55
    if abs(v2 - value) > mp.mpf("1e-28") * (1 + abs(value)):
        raise RuntimeError(
            f"{base['id']} {fam}: route 2 disagrees by {mp.nstr(abs(v2 - value), 5)}"
        )
    return {
        "edge": False,
        "zero": False,
        "mean_log_likelihood": mp.nstr(value, 40),
        "theta": [mp.nstr(v, 25) for v in th],
    }


def best_full_in_box(rows, limits):
    """Find best full-model point in [-12, 12]^4 from fixed + limit-derived starts."""
    bounds = [BOX] * 4
    starts = [
        [0.0, 0.0, 0.0, 0.0],
        [-0.7, 0.7, -1.2, 1.1],
        [0.7, -0.7, -0.5, 0.5],
        [-1.5, -1.5, -1.5, -1.5],
        [2.0, 2.0, 2.0, 2.0],
    ]
    lo, hi = BOX
    for fam_str, key in limits.items():
        if key.get("edge") or key.get("zero"):
            continue
        fam = tuple(fam_str.split("/"))
        th = [float(v) for v in key["theta"]]
        p_par, d_par = split_theta(fam, th)
        if fam[0] == "beta":
            p_z = list(p_par)
        elif fam[0] == "common":
            u = p_par[0]
            p_z = [hi, hi - u] if u >= 0 else [hi + u, hi]
        elif fam[0] == "polarized":
            u = p_par[0]
            p_z = [lo + u, lo] if u >= 0 else [lo, lo - u]
        else:
            p_z = [1.0, lo]
        if fam[1] == "beta":
            d_z = list(d_par)
        elif fam[1] == "common":
            u = d_par[0]
            d_z = [hi, hi - u] if u >= 0 else [hi + u, hi]
        elif fam[1] == "polarized":
            u = d_par[0]
            d_z = [lo + u, lo] if u >= 0 else [lo, lo - u]
        else:
            d_z = [lo, 1.0]
        starts.append([min(max(v, lo), hi) for v in p_z + d_z])

    fl = lambda z: float_full_mean_ll(z, rows)
    best_fl = None
    polished = []
    mp.mp.dps = 55
    fn_mp = lambda z: full_mean_ll(z, rows)

    for s in starts:
        z0, fv = nelder_mead_box(fl, s, bounds, max_iter=2000)
        if best_fl is None or fv > best_fl[0]:
            best_fl = (fv, z0)
        if all(lo + 0.05 < v < hi - 0.05 for v in z0):
            res = mp_newton_polish(fn_mp, z0, bounds)
            if res is not None:
                polished.append(res)

    if polished:
        polished.sort(key=lambda item: -item[1])
        zp, vp = polished[0]
        if float(vp) >= best_fl[0] - 1e-8 * (1 + abs(best_fl[0])):
            return vp, True, zp

    # Otherwise highest point is on/near a wall
    zv = [mp.mpf(v) for v in best_fl[1]]
    return full_mean_ll(zv, rows), False, zv


def status_key_for_base(task):
    base, limits = task
    rows = base["histories"]
    if not (any(n >= 3 for _, _, n, w in rows if w > 0) and any(x >= 1 for x, _, _, w in rows if w > 0)):
        return {"label": "NotIdentified"}

    best_lim = None
    for fam in FAMILIES:
        name = family_name(fam)
        key = limits[name]
        if key.get("edge") or key.get("zero"):
            continue
        val = mp.mpf(key["mean_log_likelihood"])
        if best_lim is None or val > best_lim[1] + mp.mpf("1e-12") * (1 + abs(val)):
            best_lim = (fam, val)
        elif abs(val - best_lim[1]) <= mp.mpf("1e-12") * (1 + abs(val)):
            if dims_of(fam) < dims_of(best_lim[0]):
                best_lim = (fam, val)

    F, interior, z = best_full_in_box(rows, limits)
    margin_interior = mp.mpf("1e-7") * (1 + abs(F))
    margin_wall = mp.mpf("1e-13") * (1 + abs(F))
    out = {
        "finite_mean_log_likelihood": mp.nstr(F, 40),
        "finite_interior": interior,
        "finite_z": [mp.nstr(v, 20) for v in z],
    }
    if best_lim is not None and (
        (not interior and best_lim[1] > F + margin_wall)
        or (interior and best_lim[1] > F + margin_interior)
    ):
        out.update(
            label="AtModelLimit",
            limit=family_limit(best_lim[0]),
            kept=family_name(best_lim[0]),
            kept_mean_log_likelihood=mp.nstr(best_lim[1], 40),
        )
    elif interior and (best_lim is None or best_lim[1] < F - margin_interior):
        out.update(label="InteriorMaximum")
    else:
        out.update(label=None, reason="tie or wall maximum")
    return out


# ------------------------------------------------------------------ generate & seal


def refuse(path):
    if path.exists():
        raise SystemExit(f"{path} exists; this script does not replace a file")


def derivative_cases(all_bases):
    # Two ordinary bases plus two large-n bases exercising the n > 1024 Euler-Maclaurin fallback
    deriv_bases = [
        all_bases[0],
        all_bases[1],
        {
            "id": "large_n_fallback",
            "histories": [
                [40, 1480, 1500, 3],
                [0, 0, 1300, 2],
                [1200, 1200, 1200, 1],
            ],
        },
        {
            "id": "compact_extreme_n",
            "histories": [
                [500, 9995, 10000, 4],
                [9990, 9990, 10000, 1],
            ],
        },
    ]
    cases = []
    for base in deriv_bases:
        for k, z in enumerate(DERIVATIVE_POINTS):
            cases.append({
                "id": f"{base['id']}-point-{k}",
                "base": base["id"],
                "histories": base["histories"],
                "z": list(z),
            })
    return deriv_bases, cases


def generate(folder):
    folder = Path(folder)
    for f in ("inputs.json", "expected.json"):
        refuse(folder / f)

    all_bases = synthetic_bases()
    lcases = likelihood_cases()
    deriv_bases, dcases = derivative_cases(all_bases)

    with Pool(WORKERS) as pool:
        lkeys = pool.map(likelihood_key, lcases, chunksize=4)
        dkeys = pool.map(derivative_key, dcases, chunksize=1)
        tasks = [(b, f) for b in all_bases for f in FAMILIES]
        found = pool.map(limit_key_for_base, tasks, chunksize=1)
        limits = [
            {family_name(f): found[i * len(FAMILIES) + j] for j, f in enumerate(FAMILIES)}
            for i in range(len(all_bases))
        ]
        statuses = pool.map(status_key_for_base, list(zip(all_bases, limits)), chunksize=1)
        bkeys = [{"limits": lim, "status": st} for lim, st in zip(limits, statuses)]

    inputs = {
        "schema": 1,
        "likelihoods": lcases,
        "derivative_bases": deriv_bases,
        "derivatives": [
            {"id": c["id"], "base": c["base"], "z": c["z"]}
            for c in dcases
        ],
        "bases": all_bases,
    }
    expected = {
        "schema": 1,
        "likelihoods": lkeys,
        "derivatives": dkeys,
        "bases": [{"id": b["id"], **k} for b, k in zip(all_bases, bkeys)],
        "tolerances": {
            "likelihood": "1e-12 times (1 + magnitude), the magnitude being the scale of the additive terms recorded with each case",
            "derivatives": "1e-10 times (1 + the largest absolute entry of the case's score and Hessian)",
            "limit_maximum": "the crate's mean is at most the key plus 1e-11 * (1 + |key|) and at least the key less 1e-8 * (1 + |key|)",
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")
    labels = [(b["id"], k["status"].get("label"), k["status"].get("limit")) for b, k in zip(all_bases, bkeys)]
    print(json.dumps(labels, indent=2))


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
        "data_origin": (
            "Invented single histories and synthetic histories from discrete-time simulations "
            "with integer arithmetic only; no customer data and no published numerical observations."
        ),
        "model": "Fader, Hardie and Shang (2010), Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580.",
        "generator": {"path": "tools/reference/bgbb_limit_models/generate.py", "sha256": sha(__file__)},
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
