# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""The multi-start oracle of the sBG likelihood (README.md beside this file, section "The oracle").

    python3 -I oracle.py SAMPLE FITS OUT [WORKER WORKERS]

SAMPLE is the output of generate.py, FITS the output of fit_print.rs for the library under test on that sample (its
returned point is one more start of the oracle). The program writes one JSON line per cohort to OUT; with WORKER and
WORKERS it takes only the cohorts whose position in SAMPLE is WORKER modulo WORKERS.

Notation (DERIVATION in README.md): counts s_0, ..., s_n, d_t = s_(t-1) - s_t, D = s_0 - s_n,
X = s_0 + ... + s_(n-1). The total log likelihood of the shifted beta-geometric law with shapes alpha, beta is

    LL = D ln alpha + sum_{i=0}^{n-1} [ s_(i+1) ln(beta + i) - s_i ln(alpha + beta + i) ].
"""
import json
import math
import sys

from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fits import parse_fit, read_sample  # noqa: E402

DPS = 50
mp.mp.dps = DPS
RANGE = (-30.0, 40.0)  # the oracle's range in ln alpha and ln beta, wider than the box
BOX = 12.0  # the fit's search box is (-BOX, BOX) in ln alpha and ln beta
WALL_MARGIN = 1e-4
FAR = 34.0  # beyond this in a log parameter, a polish run below every limit model's total stops


# ----------------------------------------------------------------------------------------------------------------
# binary64, vectorised over starts: finds the basins
# ----------------------------------------------------------------------------------------------------------------
class F64:
    def __init__(self, s):
        s = np.asarray(s, dtype=np.float64)
        self.n = len(s) - 1
        self.head = s[:-1]  # s_i, i = 0..n-1
        self.tail = s[1:]  # s_(i+1)
        self.dep = self.head - self.tail  # d_(i+1)
        self.i = np.arange(self.n, dtype=np.float64)

    def value(self, z):
        """LL at the rows of z (K x 2), in forms that keep binary64 accuracy: ln alpha - ln(alpha + beta + i) =
        -log1p((beta + i) / alpha) and ln(beta + i) - ln(alpha + beta + i) = -log1p(alpha / (beta + i))."""
        a = np.exp(z[:, :1])
        b = np.exp(z[:, 1:])
        bi = b + self.i
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            t1 = np.where(self.dep > 0, -self.dep * np.log1p(bi / a), 0.0)
            t2 = np.where(self.tail > 0, -self.tail * np.log1p(a / bi), 0.0)
        return (t1 + t2).sum(axis=1)

    def derivatives(self, z):
        """Score and Hessian of LL in (ln alpha, ln beta) at the rows of z."""
        a = np.exp(z[:, :1])
        b = np.exp(z[:, 1:])
        bi = b + self.i
        abi = a + bi
        # alpha dLL/dalpha = sum (d_(i+1) (beta + i) - s_(i+1) alpha) / (alpha + beta + i)
        ga = ((self.dep * bi - self.tail * a) / abi).sum(axis=1)
        gb = (self.tail * b / bi - self.head * b / abi).sum(axis=1)
        q = (self.head / abi**2).sum(axis=1)
        D = self.dep.sum()
        a1 = a[:, 0]
        b1 = b[:, 0]
        laa = -D / a1**2 + q
        lbb = -(self.tail / bi**2).sum(axis=1) + q
        hab = a1 * b1 * q
        haa = a1**2 * laa + ga
        hbb = b1**2 * lbb + gb
        return np.stack([ga, gb], axis=1), haa, hab, hbb


def search_f64(f, starts, iterations=500):
    """Saddle-free Newton with backtracking from every start at once, kept inside RANGE."""
    z = np.clip(np.array(starts, dtype=np.float64), *RANGE)
    val = f.value(z)
    active = np.isfinite(val)
    tries = 2.0 ** -np.arange(0, 40)
    for _ in range(iterations):
        with np.errstate(all="ignore"):
            g, haa, hab, hbb = f.derivatives(z)
            step = saddle_free(g[:, 0], g[:, 1], haa, hab, hbb, np)
            step = np.where(np.isfinite(step), step, 0.0)
            moved = np.zeros(len(z), dtype=bool)
            for t in tries:
                pending = active & ~moved
                if not pending.any():
                    break
                trial = np.clip(z + t * step, *RANGE)
                tv = f.value(trial)
                ok = pending & np.isfinite(tv) & (tv > val)
                z = np.where(ok[:, None], trial, z)
                val = np.where(ok, tv, val)
                moved |= ok
        active &= moved
        if not active.any():
            break
    return z, val


def saddle_free(g0, g1, haa, hab, hbb, lib):
    m11, m12, m22 = -haa, -hab, -hbb
    tr = (m11 + m22) / 2
    dif = (m11 - m22) / 2
    rad = lib.sqrt(dif * dif + m12 * m12)
    l1, l2 = tr + rad, tr - rad
    # unit eigenvector (c, s) of l1 by the angle formula
    theta = lib.atan2(m12, dif) / 2 if lib is not np else np.arctan2(m12, dif) / 2
    c, s = lib.cos(theta), lib.sin(theta)
    scale = abs(l1) + abs(l2)
    floor = 1e-12 * scale + 1e-300 if lib is np else scale * mp.mpf("1e-12") + mp.mpf("1e-300")
    if lib is np:
        e1 = np.maximum(np.abs(l1), floor)
        e2 = np.maximum(np.abs(l2), floor)
    else:
        e1 = max(abs(l1), floor)
        e2 = max(abs(l2), floor)
    p1 = (c * g0 + s * g1) / e1
    p2 = (-s * g0 + c * g1) / e2
    # each component in the eigenbasis capped at 2, so that a long step along a flat ridge keeps its Newton
    # correction across the ridge
    if lib is np:
        p1, p2 = np.clip(p1, -2, 2), np.clip(p2, -2, 2)
        return np.stack([c * p1 - s * p2, s * p1 + c * p2], axis=1)
    p1, p2 = min(max(p1, -2), 2), min(max(p2, -2), 2)
    return c * p1 - s * p2, s * p1 + c * p2


# ----------------------------------------------------------------------------------------------------------------
# 50 digits: the polish and the check
# ----------------------------------------------------------------------------------------------------------------
class MP:
    def __init__(self, s):
        self.s = [int(v) for v in s]
        self.n = len(s) - 1
        self.D = self.s[0] - self.s[-1]

    def value(self, u, v):
        a, b = mp.exp(u), mp.exp(v)
        s = self.s
        total = self.D * mp.log(a) if self.D else mp.mpf(0)
        for i in range(self.n):
            if s[i + 1]:
                total += s[i + 1] * mp.log(b + i)
            total -= s[i] * mp.log(a + b + i)
        return total

    def derivatives(self, u, v):
        a, b = mp.exp(u), mp.exp(v)
        s = self.s
        sa = mp.mpf(0)
        sa2 = mp.mpf(0)
        sb = mp.mpf(0)
        sb2 = mp.mpf(0)
        for i in range(self.n):
            r = 1 / (a + b + i)
            sa += s[i] * r
            sa2 += s[i] * r * r
            if s[i + 1]:
                q = 1 / (b + i)
                sb += s[i + 1] * q
                sb2 += s[i + 1] * q * q
        la = self.D / a - sa
        lb = sb - sa
        laa = -self.D / a**2 + sa2
        lbb = -sb2 + sa2
        lab = sa2
        ga, gb = a * la, b * lb
        return (ga, gb), a * a * laa + ga, a * b * lab, b * b * lbb + gb


def newton_short(f, c, limit=1e-3):
    with np.errstate(all="ignore"):
        g, haa, hab, hbb = f.derivatives(np.array([c]))
        m11, m12, m22 = -haa[0], -hab[0], -hbb[0]
        det = m11 * m22 - m12 * m12
        if not (m11 > 0 and det > 0):
            return True  # not concave there: polish it
        du = (m22 * g[0, 0] - m12 * g[0, 1]) / det
        dv = (m11 * g[0, 1] - m12 * g[0, 0]) / det
        return bool(max(abs(du), abs(dv)) < limit)


def polish_mp(f, u, v, best_limit, iterations=100):
    """Saddle-free Newton with backtracking at 50 digits from (u, v), kept inside RANGE. Returns the end point, its
    total, whether it is a stationary maximum (minus the Hessian positive definite and the Newton decrement below
    1e-40 (1 + |LL|)), and whether it ended on the edge of RANGE. A run stops early when it lies beyond FAR in a log
    parameter with a total at most `best_limit`, the highest closed-form total of the limit models: it is then on its
    way to a limit model and counts as ended on the edge."""
    lo, hi = mp.mpf(RANGE[0]), mp.mpf(RANGE[1])
    u, v = mp.mpf(u), mp.mpf(v)
    val = f.value(u, v)
    for _ in range(iterations):
        (ga, gb), haa, hab, hbb = f.derivatives(u, v)
        m11, m22, m12 = -haa, -hbb, -hab
        det = m11 * m22 - m12 * m12
        if m11 > 0 and det > 0 and lo < u < hi and lo < v < hi:
            nu = (m22 * ga - m12 * gb) / det
            nv = (m11 * gb - m12 * ga) / det
            if (ga * nu + gb * nv) / 2 < mp.mpf("1e-40") * (1 + abs(val)):
                return u, v, val, True, False
        if max(abs(u), abs(v)) > FAR and val <= best_limit:
            break  # on the way to a limit model, below its closed-form total
        du, dv = saddle_free(ga, gb, haa, hab, hbb, mp)
        t = mp.mpf(1)
        moved = False
        for _ in range(40):
            tu = min(max(u + t * du, lo), hi)
            tv_ = min(max(v + t * dv, lo), hi)
            trial = f.value(tu, tv_)
            if trial > val:
                u, v, val, moved = tu, tv_, trial, True
                # a full step that rises: try longer ones in the same direction while they rise further
                while t == 1 and lo < u < hi and lo < v < hi:
                    eu = min(max(u + du, lo), hi)
                    ev = min(max(v + dv, lo), hi)
                    further = f.value(eu, ev)
                    if further > val:
                        u, v, val = eu, ev, further
                        du, dv = 2 * du, 2 * dv
                    else:
                        break
                break
            t /= 2
        if not moved:
            break
    edge = not (lo < u < hi and lo < v < hi) or (max(abs(u), abs(v)) > FAR and val <= best_limit)
    return u, v, val, False, edge


# ----------------------------------------------------------------------------------------------------------------
# the four limit models in closed form (README.md, section "The limit models")
# ----------------------------------------------------------------------------------------------------------------
def xlogy(x, y):
    return mp.mpf(0) if x == 0 else x * mp.log(y)


def limit_totals(s):
    """The highest total of each limit model, at 50 digits, or None when the model gives the cohort likelihood 0."""
    s = [int(v) for v in s]
    n = len(s) - 1
    D = s[0] - s[-1]
    X = sum(s[:-1])
    d1 = s[0] - s[1]
    out = {}
    out["NoDropout"] = mp.mpf(0) if D == 0 else None
    out["ImmediateDropout"] = mp.mpf(0) if s[1] == 0 else None
    p = mp.mpf(D) / X
    out["CommonDropout"] = xlogy(D, p) + xlogy(X - D, 1 - p)
    if s[1] == s[n]:
        q = mp.mpf(d1) / s[0]
        out["PolarizedDropout"] = xlogy(d1, q) + xlogy(s[1], 1 - q)
    else:
        out["PolarizedDropout"] = None
    return out


def limit_total_at(s, model, param):
    """The total of a limit model at a given parameter (the common p or the polarized share), at 50 digits."""
    s = [int(v) for v in s]
    n = len(s) - 1
    D = s[0] - s[-1]
    X = sum(s[:-1])
    if model == "NoDropout":
        return mp.mpf(0) if D == 0 else None
    if model == "ImmediateDropout":
        return mp.mpf(0) if s[1] == 0 else None
    if model == "CommonDropout":
        p = mp.mpf(param)
        if (p == 0 and D > 0) or (p == 1 and X - D > 0):
            return None
        return xlogy(D, p) + xlogy(X - D, 1 - p)
    if model == "PolarizedDropout":
        if s[1] != s[n]:
            return None
        q = mp.mpf(param)
        d1 = s[0] - s[1]
        if (q == 0 and d1 > 0) or (q == 1 and s[1] > 0):
            return None
        return xlogy(d1, q) + xlogy(s[1], 1 - q)
    raise ValueError(model)


def path_check(s, f, limits):
    """The likelihood far along the path into each limit model, at 50 digits, minus that model's closed form: the
    check that the closed forms are the limits of the beta laws. Common churn: alpha + beta = 1e40 at p = D / X;
    polarized: alpha + beta = 1e-40 at the share d_1 / s_0; no churn: alpha = 1e-40, beta = 1; churn at once:
    beta = 1e-40, alpha = 1. Each difference must fall below 1e-30 (1 + |total|) in size."""
    s = [int(v) for v in s]
    D = s[0] - s[-1]
    X = sum(s[:-1])
    out = {}
    far = mp.mpf(10) ** 40

    def at(a, b):
        return f.value(mp.log(a), mp.log(b))

    p = mp.mpf(D) / X
    if 0 < p < 1:
        out["CommonDropout"] = at(far * p, far * (1 - p)) - limits["CommonDropout"]
    if limits["PolarizedDropout"] is not None:
        q = mp.mpf(s[0] - s[1]) / s[0]
        if 0 < q < 1:
            out["PolarizedDropout"] = at(q / far, (1 - q) / far) - limits["PolarizedDropout"]
    if limits["NoDropout"] is not None:
        out["NoDropout"] = at(1 / far, mp.mpf(1)) - limits["NoDropout"]
    if limits["ImmediateDropout"] is not None:
        out["ImmediateDropout"] = at(mp.mpf(1), 1 / far) - limits["ImmediateDropout"]
    return {k: float(v) for k, v in out.items()}


def starts_for(s, crate_point):
    D = s[0] - s[-1]
    X = sum(s[:-1])
    p = min(max(D / X, 1e-9), 1 - 1e-9)
    q = min(max((s[0] - s[1]) / s[0], 1e-9), 1 - 1e-9)
    grid = np.linspace(-28.0, 38.0, 9)
    starts = [(u, v) for u in grid for v in grid]
    for k in (1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14):  # into common churn
        starts.append((math.log(k * p), math.log(k * (1 - p))))
    for k in (1e-2, 1e-4, 1e-6, 1e-8):  # into polarized churn
        starts.append((math.log(k * q), math.log(k * (1 - q))))
    for a, b in ((1e-4, 1.0), (1e-8, 100.0), (1.0, 1e-4), (100.0, 1e-8)):  # into no churn, churn at once
        starts.append((math.log(a), math.log(b)))
    for a, b in ((1.0, 1.0), (0.5, 2.0), (2.0, 5.0), (0.2, 0.8)):
        starts.append((math.log(a), math.log(b)))
    if crate_point is not None:
        starts.append(crate_point)
    mp_starts = [(math.log(k * p), math.log(k * (1 - p))) for k in (1e6,)]
    return starts, mp_starts


def oracle(s, crate_point):
    f64 = F64(s)
    fmp = MP(s)
    starts, mp_starts = starts_for(s, crate_point)
    z, val = search_f64(f64, starts)
    # distinct end points, best first; at most 10 of them, and every distinct one that is not on the range's edge
    order = np.argsort(-np.where(np.isfinite(val), val, -np.inf))
    chosen = []
    for k in order:
        if not np.all(np.isfinite(z[k])):
            continue
        if any(np.max(np.abs(z[k] - c)) < 1e-3 for c in chosen):
            continue
        chosen.append(z[k])
        if len(chosen) >= 10:
            break
    # an end point is polished at 50 digits when it lies 2 inside the range's edge and the binary64 Newton step from
    # it (minus the Hessian positive definite) is shorter than 1e-3 in each log parameter; the others are end points on
    # the way to a limit, where the likelihood still rises by less than binary64 resolves, and only their totals are
    # taken at 50 digits
    inner = [bool(np.all((c > RANGE[0] + 2) & (c < RANGE[1] - 2))) and newton_short(f64, c) for c in chosen]
    interior_ends = [c for c, i in zip(chosen, inner) if i][:6]
    edge_ends = [c for c, i in zip(chosen, inner) if not i][:3]
    candidates = [tuple(map(float, c)) for c in interior_ends] + mp_starts
    if crate_point is not None:
        candidates.append(tuple(crate_point))
    runs = []  # (total, u, v, kind) with kind "stationary", "range_edge" or "other"
    lo, hi = RANGE
    limits = limit_totals(s)
    best_limit = max(t for t in limits.values() if t is not None)
    for u, v in candidates:
        if not all(math.isfinite(t) for t in (u, v)):
            continue
        pu, pv, pval, stationary, edge = polish_mp(fmp, u, v, best_limit)
        runs.append((pval, pu, pv, "stationary" if stationary else "range_edge" if edge else "other"))
    for c in edge_ends:  # end points that are not polished: their totals at 50 digits
        u, v = mp.mpf(float(c[0])), mp.mpf(float(c[1]))
        on_edge = not (lo < c[0] < hi and lo < c[1] < hi)
        runs.append((fmp.value(u, v), u, v, "range_edge" if on_edge else "other"))
    maxima = []  # distinct stationary maxima, best first
    for r in sorted((r for r in runs if r[3] == "stationary"), key=lambda r: -r[0]):
        if all(abs(r[1] - m[1]) > 1e-6 or abs(r[2] - m[2]) > 1e-6 for m in maxima):
            maxima.append(r)

    def best(kind):
        found = [r for r in runs if r[3] == kind]
        if not found:
            return None
        r = max(found, key=lambda r: r[0])
        return {"u": mp.nstr(r[1], 30), "v": mp.nstr(r[2], 30), "ll": mp.nstr(r[0], 45)}

    return {
        "limits": {k: (None if v is None else mp.nstr(v, 45)) for k, v in limits.items()},
        "maxima": [{"u": mp.nstr(r[1], 30), "v": mp.nstr(r[2], 30), "ll": mp.nstr(r[0], 45)} for r in maxima],
        "range_edge": best("range_edge"),
        "other": best("other"),
        "path_check": path_check(s, fmp, limits),
    }


def ll_at(s, alpha, beta):
    """The total at a binary64 point, at 50 digits."""
    if not (alpha > 0 and beta > 0 and math.isfinite(alpha) and math.isfinite(beta)):
        return None
    return MP(s).value(mp.log(mp.mpf(alpha)), mp.log(mp.mpf(beta)))


def main():
    sample_path, fits_path, out_path = sys.argv[1:4]
    worker, workers = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
    sample = read_sample(sample_path)
    fits = {}
    with open(fits_path) as fh:
        for line in fh:
            cid, text = line.rstrip("\n").split("\t", 1)
            fits[cid] = parse_fit(text)
    with open(out_path, "w") as out:
        for k, row in enumerate(sample):
            if k % workers != worker:
                continue
            s = row["counts"]
            fit = fits.get(row["id"])
            point = None
            if fit and "alpha" in fit and fit["alpha"] > 0 and fit["beta"] > 0:
                point = (math.log(fit["alpha"]), math.log(fit["beta"]))
            result = oracle(s, point)
            result["id"] = row["id"]
            out.write(json.dumps(result) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
