#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent multi-start high-precision oracle for gamma-gamma fit statuses on an unseen sample.

    python3 tools/reference/gamma_gamma_limit_forecasts/oracle.py INPUT FITS [EVERY]

INPUT is a TSV from `unseen_bases.py study`, FITS is the output of `study.rs fit` on INPUT.
Takes every EVERY-th base (default 1 = all bases, or e.g. 2 or 4). For each base:
1. Computes both limit models (common spend rate and no spend variation) at 40 digits in mpmath: exact center,
   exact shape root in (-40, 40) by bisection, exact total log likelihood, and exact local-maximum term T.
2. Runs a 24-start bounded Nelder-Mead search in [-12, 12]^3 (normalized amounts) from the 4 crate starts plus
   20 seeded random starts in [-8, 8]^3, using Python's binary64 evaluation of equation 1b.
3. For the best interior multi-start candidate (and also the crate's search point if the crate reported
   InteriorMaximum), runs 40-digit mpmath Newton polish on exact equation 1b and checks whether minus the 40-digit
   Hessian is positive definite (a verified strict local maximum inside (-12, 12)^3).
4. Flags any wrong status:
   - a verified interior maximum strictly higher than the crate's kept total by more than 1e-6 * (W + |total|),
   - a verified local-maximum limit model (in (-40, 40) with T < 0) strictly higher than an InteriorMaximum fit's
     total by more than 1e-6 * (W + |total|),
   - an AtModelLimit fit whose kept limit model has T >= 0 at 40 digits, lies at a wall of (-40, 40), or loses to
     the other limit model by more than 1e-6 * (W + |t|),
   - an InteriorMaximum fit whose search point is not a strict local maximum at 40 digits (gradient > 1e-5 or
     minus-Hessian not positive definite),
   - a NotIdentified mismatch (all averages equal vs not).

Reports wrong-status counts by status and lists every discrepancy. Original code and prose are MIT OR Apache-2.0.
"""
import collections
import math
import random
import sys
from multiprocessing import Pool

import mpmath as mp

WORKERS = 3
BOX = (-12.0, 12.0)
LIMIT_RANGE = 40.0
DIGITS = 40
GAP_MARGIN = 1e-6
FIXED_STARTS = [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [0.5, 0.5, 1.0], [4.0, 1.0, 0.5]]


def read_input(path):
    bases = {}
    families = {}
    with open(path) as f:
        next(f)
        for line in f:
            bid, fam, x, m, w = line.rstrip("\n").split("\t")
            bases.setdefault(bid, []).append((int(x), float(m), float(w)))
            families[bid] = fam
    return bases, families


def read_fits(path):
    fits = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("FIT\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            if parts[3] == "ERR":
                continue
            _, bid, fam, status, conv, p, q, v, ll, sll, lm, pop, spop = parts
            fits[bid] = {
                "family": fam,
                "status": status,
                "p": float(p),
                "q": float(q),
                "v": float(v),
                "ll": None if ll == "None" else float(ll),
                "sll": None if sll == "None" else float(sll),
            }
    return fits


# ---------------------------------------------------------------------------- fast binary64 stable log density + NM

def ll_gg_float(z, norm_rows):
    p = math.exp(z[0])
    q = math.exp(z[1])
    v = math.exp(z[2])
    lg_q = math.lgamma(q)
    log_v = math.log(v)
    total = 0.0
    for x, m, log_m, log_x, f in norm_rows:
        a = p * x
        s = a + q
        if not math.isfinite(s):
            return -1e300
        val = (
            math.lgamma(s)
            - math.lgamma(a)
            - lg_q
            + q * log_v
            + (a - 1.0) * log_m
            + a * log_x
            - s * math.log(v + x * m)
        )
        if not math.isfinite(val):
            return -1e300
        total += f * val
    return total


def nelder_mead_box(cost, start, lo, hi, max_iter=600):
    n = len(start)
    clamp = lambda pt: [min(max(v, lo), hi) for v in pt]
    simplex = [clamp(start)]
    for i in range(n):
        pt = list(simplex[0])
        pt[i] = min(max(pt[i] + 0.25, lo), hi)
        if pt[i] == simplex[0][i]:
            pt[i] -= 0.25
        simplex.append(pt)
    vals = [cost(pt) for pt in simplex]
    for _ in range(max_iter):
        order = sorted(range(n + 1), key=vals.__getitem__)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if (
            max(max(abs(simplex[i][j] - simplex[0][j]) for j in range(n)) for i in range(1, n + 1)) < 1e-6
            and abs(vals[-1] - vals[0]) < 1e-10 * (1.0 + abs(vals[0]))
        ):
            break
        cent = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        xr = clamp([cent[j] + (cent[j] - simplex[-1][j]) for j in range(n)])
        vr = cost(xr)
        if vals[0] <= vr < vals[-2]:
            simplex[-1], vals[-1] = xr, vr
        elif vr < vals[0]:
            xe = clamp([cent[j] + 2.0 * (xr[j] - cent[j]) for j in range(n)])
            ve = cost(xe)
            if ve < vr:
                simplex[-1], vals[-1] = xe, ve
            else:
                simplex[-1], vals[-1] = xr, vr
        else:
            if vr < vals[-1]:
                xc = clamp([cent[j] + 0.5 * (xr[j] - cent[j]) for j in range(n)])
            else:
                xc = clamp([cent[j] + 0.5 * (simplex[-1][j] - cent[j]) for j in range(n)])
            vc = cost(xc)
            if vc < min(vr, vals[-1]):
                simplex[-1], vals[-1] = xc, vc
            else:
                for i in range(1, n + 1):
                    simplex[i] = clamp([simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j]) for j in range(n)])
                    vals[i] = cost(simplex[i])
    return simplex[0], -vals[0]


# --------------------------------------------------------------------------------- 40-digit mpmath exact verification

def exact_limit(kind, mp_rows):
    if kind == "common":
        c = mp.fsum(f * x * m for x, m, f in mp_rows) / mp.fsum(f * x for x, m, f in mp_rows)
        d = mp.fsum(f * x * (m / c - 1 - mp.log(m / c)) for x, m, f in mp_rows)
        def h(u):
            s = mp.exp(u)
            return mp.fsum(f * x * (mp.log(s * x) - mp.digamma(s * x)) for x, m, f in mp_rows) - d
    else:
        c = mp.fsum(f for _, _, f in mp_rows) / mp.fsum(f / m for _, m, f in mp_rows)
        d = mp.fsum(f * (c / m - 1 - mp.log(c / m)) for _, m, f in mp_rows)
        def h(u):
            s = mp.exp(u)
            return mp.fsum(f * (mp.log(s) - mp.digamma(s)) for _, _, f in mp_rows) - d

    if h(mp.mpf(-LIMIT_RANGE)) <= 0:
        wall, u = "lower", mp.mpf(-LIMIT_RANGE)
    elif h(mp.mpf(LIMIT_RANGE)) >= 0:
        wall, u = "upper", mp.mpf(LIMIT_RANGE)
    else:
        wall = None
        lo, hi = mp.mpf(-LIMIT_RANGE), mp.mpf(LIMIT_RANGE)
        for _ in range(140):
            mid = (lo + hi) / 2
            if h(mid) > 0:
                lo = mid
            else:
                hi = mid
        u = (lo + hi) / 2
    s = mp.exp(u)
    if kind == "common":
        mean = mp.fsum(
            f * (s * x * mp.log(s * x * m / c) - s * x * m / c - mp.loggamma(s * x) - mp.log(m))
            for x, m, f in mp_rows
        )
        a_sum = mp.fsum(f * x * x * (m / c - 1) ** 2 for x, m, f in mp_rows)
        b_sum = mp.fsum(f * x for x, m, f in mp_rows)
    else:
        mean = mp.fsum(
            f * (s * mp.log(s * c / m) - s * c / m - mp.loggamma(s) - mp.log(m))
            for _, m, f in mp_rows
        )
        a_sum = mp.fsum(f * (c / m - 1) ** 2 / x for x, m, f in mp_rows)
        b_sum = mp.fsum(f / x for x, m, f in mp_rows)
    inward = s / 2 * (s * a_sum - b_sum)
    return {"wall": wall, "u": u, "c": c, "mean": mean, "inward": inward}


def exact_ll_score_hess(z, mp_norm_rows):
    """Exact mean log density, score and Hessian in log parameters (ln p, ln q, ln v) at 40 digits."""
    p, q, v = mp.exp(z[0]), mp.exp(z[1]), mp.exp(z[2])
    lg_q = mp.loggamma(q)
    dg_q = mp.digamma(q)
    tg_q = mp.psi(1, q)
    log_v = mp.log(v)
    mean = mp.mpf(0)
    g = [mp.mpf(0), mp.mpf(0), mp.mpf(0)]
    h = mp.matrix(3, 3)
    for x, m, log_m, log_x, f in mp_norm_rows:
        a = p * x
        s = a + q
        xm = x * m
        denom = v + xm
        t = xm / denom
        one_m_t = v / denom
        mean += f * (
            mp.loggamma(s) - mp.loggamma(a) - lg_q + q * log_v + (a - 1) * log_m + a * log_x - s * mp.log(denom)
        )
        dg_s = mp.digamma(s)
        dg_a = mp.digamma(a)
        tg_s = mp.psi(1, s)
        tg_a = mp.psi(1, a)
        gp = a * (dg_s - dg_a + mp.log(t))
        gq = q * (dg_s - dg_q + mp.log(one_m_t))
        gv = q - s * one_m_t  # = q * t - a * (1 - t)
        g[0] += f * gp
        g[1] += f * gq
        g[2] += f * gv
        # Hessian in (ln p, ln q, ln v):
        # d gp / d ln p = gp + a^2 (tg_s - tg_a)
        # d gp / d ln q = a * q * tg_s
        # d gp / d ln v = -a * one_m_t
        # d gq / d ln q = gq + q^2 (tg_s - tg_q)
        # d gq / d ln v = q * t
        # d gv / d ln v = -s * t * one_m_t
        h[0, 0] += f * (gp + a * a * (tg_s - tg_a))
        h[0, 1] += f * (a * q * tg_s)
        h[0, 2] += f * (-a * one_m_t)
        h[1, 1] += f * (gq + q * q * (tg_s - tg_q))
        h[1, 2] += f * (q * t)
        h[2, 2] += f * (-s * t * one_m_t)
    h[1, 0] = h[0, 1]
    h[2, 0] = h[0, 2]
    h[2, 1] = h[1, 2]
    return mean, g, h


def polish_interior_40(z_start, mp_norm_rows, lo, hi):
    """Newton polish at 40 digits; returns (mean_norm, z) if it converges to a strict interior local maximum."""
    z = [mp.mpf(v) for v in z_start]
    for _ in range(50):
        mean, g, h = exact_ll_score_hess(z, mp_norm_rows)
        if max(abs(v) for v in g) < mp.mpf("1e-26"):
            break
        try:
            step = mp.lu_solve(h, mp.matrix(g))
        except ZeroDivisionError:
            return None
        # Maximize: step moves z -> z - H^-1 g (since H is negative definite at max)
        alpha = mp.mpf(1)
        accepted = False
        for _ in range(30):
            cand = [z[i] - alpha * step[i] for i in range(3)]
            if all(lo < c < hi for c in cand):
                c_mean, _, _ = exact_ll_score_hess(cand, mp_norm_rows)
                if c_mean >= mean - mp.mpf("1e-30"):
                    z = cand
                    accepted = True
                    break
            alpha /= 2
        if not accepted:
            return None
        if max(abs(alpha * step[i]) for i in range(3)) < mp.mpf("1e-24"):
            break
    mean, g, h = exact_ll_score_hess(z, mp_norm_rows)
    if not all(lo < c < hi for c in z):
        return None
    if max(abs(v) for v in g) > mp.mpf("1e-18"):
        return None
    eigs = mp.eigsy(h)[0]
    if max(eigs) >= 0:
        return None
    return mean, z


def examine(task):
    pos, bid, rows, fit = task
    counted = [(x, m, w) for x, m, w in rows if w > 0]
    all_eq = len({m for _, m, _ in counted}) == 1
    status = fit["status"]
    if all_eq:
        if status != "NotIdentified":
            return (bid, fit["family"], status, f"all averages equal, expected NotIdentified, got {status}")
        return (bid, fit["family"], status, None)
    if status == "NotIdentified":
        return (bid, fit["family"], status, "distinct averages, got NotIdentified")

    total_w = sum(w for _, _, w in counted)
    log_scale = sum((w / total_w) * math.log(m) for _, m, w in counted)
    scale = math.exp(log_scale)
    norm_rows = [(x, m / scale, math.log(m / scale), math.log(x), w / total_w) for x, m, w in counted]

    # Multi-start binary64 search in [-12, 12]^3
    rnd = random.Random(2026120600 + pos)
    starts = [[math.log(v) for v in s] for s in FIXED_STARTS]
    starts += [[rnd.uniform(-8.0, 8.0) for _ in range(3)] for _ in range(20)]
    cost = lambda z: -ll_gg_float(z, norm_rows)
    best_z, best_val = None, -1e300
    for s in starts:
        z, val = nelder_mead_box(cost, s, BOX[0], BOX[1])
        if val > best_val:
            best_val, best_z = val, z

    # 40-digit verification
    with mp.workdps(DIGITS):
        mp_w = mp.fsum(mp.mpf(w) for _, _, w in counted)
        mp_rows = [(mp.mpf(x), mp.mpf(m), mp.mpf(w) / mp_w) for x, m, w in counted]
        mp_scale = mp.mpf(scale)
        mp_log_scale = mp.log(mp_scale)
        mp_norm_rows = [
            (x, m / mp_scale, mp.log(m / mp_scale), mp.log(x), f) for x, m, f in mp_rows
        ]

        lim_c = exact_limit("common", mp_rows)
        lim_n = exact_limit("none", mp_rows)

        # Check best multi-start candidate if inside box
        oracle_int = None
        if all(BOX[0] + 1e-4 < v < BOX[1] - 1e-4 for v in best_z):
            res = polish_interior_40(best_z, mp_norm_rows, mp.mpf(BOX[0]), mp.mpf(BOX[1]))
            if res is not None:
                oracle_int = (res[0] - mp_log_scale, res[1])

        kept_mean = mp.mpf(fit["ll"]) / mp_w if fit["ll"] is not None else mp.mpf("-inf")
        gap_tol = mp.mpf(GAP_MARGIN) * (1 + abs(kept_mean))

        # 1. Does oracle find a strictly higher verified interior maximum than what the crate kept?
        if oracle_int is not None and oracle_int[0] > kept_mean + gap_tol:
            gap = float((oracle_int[0] - kept_mean) * mp_w)
            return (
                bid,
                fit["family"],
                status,
                f"higher interior maximum missed: gap={gap:.4g} in total ll, z={[round(float(v), 3) for v in oracle_int[1]]}",
            )

        # 2. If crate says InteriorMaximum, verify the crate's point is a local maximum and no limit beats it
        if status == "InteriorMaximum":
            crate_z = [mp.log(mp.mpf(fit["p"])), mp.log(mp.mpf(fit["q"])), mp.log(mp.mpf(fit["v"])) - mp_log_scale]
            c_mean, g, h = exact_ll_score_hess(crate_z, mp_norm_rows)
            if max(abs(v) for v in g) > mp.mpf("1e-5") or max(mp.eigsy(h)[0]) >= 0:
                return (
                    bid,
                    fit["family"],
                    status,
                    f"InteriorMaximum not stationary/PD at 40 digits: |g|={float(max(abs(v) for v in g)):.3e}, max_eig={float(max(mp.eigsy(h)[0])):.3e}",
                )
            for name, lim in (("CommonSpendRate", lim_c), ("NoSpendVariation", lim_n)):
                if lim["wall"] is None and lim["inward"] < 0 and lim["mean"] > kept_mean + gap_tol:
                    gap = float((lim["mean"] - kept_mean) * mp_w)
                    return (bid, fit["family"], status, f"InteriorMaximum beaten by {name} by {gap:.4g}")

        # 3. If crate says AtModelLimit(L), verify L is inside (-40, 40), T < 0, and is the leader
        if status.startswith("AtModelLimit("):
            kind = "common" if "CommonSpendRate" in status else "none"
            chosen = lim_c if kind == "common" else lim_n
            other = lim_n if kind == "common" else lim_c
            if chosen["wall"] is not None:
                return (bid, fit["family"], status, f"{status} is at wall {chosen['wall']} at 40 digits")
            if chosen["inward"] >= 0:
                return (bid, fit["family"], status, f"{status} has T={float(chosen['inward']):.3e} >= 0 at 40 digits")
            if other["wall"] is None and other["mean"] > chosen["mean"] + mp.mpf(GAP_MARGIN) * (1 + abs(chosen["mean"])):
                gap = float((other["mean"] - chosen["mean"]) * mp_w)
                return (bid, fit["family"], status, f"{status} beaten by other limit by {gap:.4g}")

        return (bid, fit["family"], status, None)


def main():
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    bases, _ = read_input(sys.argv[1])
    fits = read_fits(sys.argv[2])
    every = int(sys.argv[3]) if len(sys.argv) == 4 else 1
    tasks = [(i, b, rows, fits[b]) for i, (b, rows) in enumerate(bases.items()) if i % every == 0 and b in fits]
    with Pool(WORKERS) as pool:
        results = pool.map(examine, tasks, chunksize=4)
    by_status = collections.Counter()
    wrong_by_status = collections.defaultdict(list)
    for bid, fam, status, err in results:
        by_status[status] += 1
        if err is not None:
            wrong_by_status[status].append((bid, fam, err))
    total_wrong = sum(len(v) for v in wrong_by_status.values())
    print(f"Oracle checked {len(results)} of {len(bases)} bases (every {every}-th): {total_wrong} wrong status(es)")
    for s in sorted(by_status):
        w = wrong_by_status[s]
        print(f"  {s}: {len(w)} / {by_status[s]} wrong")
    for s in sorted(wrong_by_status):
        for bid, fam, err in wrong_by_status[s]:
            print(f"    {bid} ({fam}) [{s}]: {err}")


if __name__ == "__main__":
    main()
