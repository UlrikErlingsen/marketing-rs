# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the limit models of sBG and the rules that decide where a cohort's likelihood is highest.

Model: Peter S. Fader and Bruce G. S. Hardie (2007), "How to Project Customer Retention", Journal of Interactive
Marketing 21(1), 76-90, DOI 10.1002/dir.20074: each customer churns at every renewal opportunity with a constant
probability theta, and theta has a beta law with shapes alpha and beta. For survivor counts s_0 >= ... >= s_n and
departures d_t = s_(t-1) - s_t, the log likelihood is sum_t d_t ln P(T = t) + s_n ln S(n), with
P(T = t) = B(alpha + 1, beta + t - 1) / B(alpha, beta) and S(n) = B(alpha, beta + n) / B(alpha, beta). The limit
models, the rules and their proofs are derived in DERIVATION.md beside this file.

For every cohort the key holds:

1. The number of periods with anyone at risk.
2. Each limit model's fitted parameter and highest total log likelihood, or "zero" where the model gives the cohort
   probability zero at every parameter. Route one: the closed forms of DERIVATION.md in exact rational arithmetic
   (Python fractions), the logarithms at 60 digits. Route two: the limit law's own likelihood, written period by
   period as sum_t d_t ln P_t + s_n ln S_n with the law's P_t and S_n (no summation by parts), maximised by bisection
   on the sign of its derivative, also written period by period, at 60 digits from a bracket on a grid; it must agree
   with route one to 1e-40 relative in the parameter and the total. A third check: the full model's log-beta
   likelihood at a point of the path into the limit model (common churn: alpha = p c, beta = (1 - p) c; polarized
   churn: alpha = m / c, beta = (1 - m) / c) at c = 1e40, at 130 digits, must lie within 1e-20 (1 + |total|) of the
   total, and its distance from the total must equal the one-sided derivative of part 4 divided by c to within
   1e-60 (1 + |total|).
3. The kept limit model: the highest total, on a tie the one with fewer parameters, then the order no churn, common,
   polarized, churn at once.
4. The head-rate condition and the sign and value of the one-sided derivative of the log likelihood along the path
   into common churn, in kappa = 1 / (alpha + beta) at kappa = 0 with alpha / (alpha + beta) at the fitted p. Route
   one: the closed form (D S_1 - E S_2) / E of DERIVATION.md in fractions. Route two: mpmath's numerical derivative
   at kappa = 0 of the period-by-period log likelihood with the conditional churn probabilities p / (1 + (t - 1) kappa),
   which is analytic around kappa = 0; they must agree to 1e-30 relative (route two runs on cohorts of at most 200
   periods; the path check of part 2 covers every cohort). Where polarized churn is possible, the same for the path
   alpha + beta = nu -> 0, closed form -m sum_(t >= 2) s_t / (t - 1).
5. The decision of the rules (DERIVATION.md, "The rules"), from exact integer comparisons. For an interior maximum of
   a cohort with two periods at risk: the shapes alpha = d_1 d_2 / Delta, beta = s_1 d_2 / Delta in fractions, and
   the total; route two is Newton's method on the full model's log-beta likelihood in (ln alpha, ln beta) at 150
   digits, with mpmath's numerical derivatives, from the best point of a binary64 grid (for a maximum outside the
   box, from route one's point moved by 0.5 in each log shape); it must reach a point with a negative
   definite Hessian that agrees with route one to 1e-30 relative. Numerical evidence for every decision (not a
   proof, and not part of the key's comparison with the crate): the highest full-model total on a binary64 grid of
   (ln alpha, ln beta) in [-14, 30]^2 must not exceed a limit's total by more than 1e-9 (1 + |total|) where the rules
   name a limit; where they say that a finite maximum exists, the full model's log-beta likelihood at the first point
   alpha = p / kappa, beta = (1 - p) / kappa with kappa = 10^-k, k = 1, 2, ..., must exceed common churn's total; and
   where they decide nothing, the grid's gain over common churn is recorded, and where that gain exceeds
   1e-9 (1 + |total|), Newton's method as in route two, from the grid's best point, must reach a point with a negative
   definite Hessian above common churn's total; its log shapes, total and gain are recorded.

Cohorts: invented edge cohorts, and synthetic cohorts built in exact integer and rational arithmetic only: departures
round(s_(t-1) alpha / (alpha + beta + t - 1)) for rational shapes, with integer pseudo-random noise from Python's
random.Random(seed).randint. No customer data and no published observations or estimates; the shapes are chosen
here. Every JSON number is an integer; every real number in the key is a decimal string.

    python3 tools/reference/sbg_limit_models/generate.py generate DIR
    python3 tools/reference/sbg_limit_models/generate.py seal DIR

"generate" writes inputs.json and expected.json; "seal" writes manifest.json with the SHA-256 of every other file in
DIR and of this script. Neither replaces an existing file.
"""

import hashlib
import json
import math
import platform
import random
import sys
from fractions import Fraction as Q
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

DIGITS = 60
WORKERS = 3
U64 = 2 ** 64 - 1
BOX = 12


def refuse(path):
    if Path(path).exists():
        raise SystemExit(f"{path} exists; this script does not replace it")


def s_str(x, digits=40):
    return mp.nstr(mp.mpf(x), digits, min_fixed=-mp.inf, max_fixed=mp.inf) if x != 0 else "0"


def mpq(q):
    return mp.mpf(q.numerator) / q.denominator


# ---------------------------------------------------------------------------------------------------------------------
# Cohorts.

def synthetic(alpha, beta, s0, n, seed, noise):
    """Departures round(s alpha / (alpha + beta + t - 1)) in exact rationals, plus integer noise up to `noise` per mille
    of the expected departures."""
    rng = random.Random(seed)
    s = [s0]
    for t in range(1, n + 1):
        prev = s[-1]
        expected = Q(prev) * alpha / (alpha + beta + t - 1)
        d = round(expected)
        if noise:
            spread = max(1, (d * noise) // 1000)
            d += rng.randint(-spread, spread)
        s.append(prev - min(max(d, 0), prev))
    return s


def geometric(p, s0, n, seed, noise):
    rng = random.Random(seed)
    s = [s0]
    for _ in range(n):
        prev = s[-1]
        d = round(Q(prev) * p)
        if noise:
            spread = max(1, (d * noise) // 1000)
            d += rng.randint(-spread, spread)
        s.append(prev - min(max(d, 0), prev))
    return s


def cohorts():
    out = []

    def add(cid, counts, kind):
        out.append({"id": cid, "kind": kind, "counts": counts})

    # Edge cohorts.
    add("never-3", [1, 1, 1], "edge")
    add("never-5", [5, 5, 5, 5, 5], "edge")
    add("immediate-3", [1, 0, 0], "edge")
    add("immediate-4", [7, 0, 0, 0], "edge")
    add("immediate-max", [U64, 0, 0], "edge")
    add("polarized-3", [10, 4, 4], "edge")
    add("polarized-2-1", [2, 1, 1], "edge")
    add("polarized-5", [100, 60, 60, 60, 60], "edge")
    add("polarized-one-leaves", [1000000] + [999999] * 12, "edge")
    add("polarized-one-stays", [1000000] + [1] * 12, "edge")
    add("equal-rates", [100, 50, 25], "edge")
    add("rising-rate", [100, 80, 40], "edge")
    add("second-all-leave", [10, 5, 0], "edge")
    add("second-all-leave-zeros", [10, 5, 0, 0, 0], "edge")
    add("first-none-leave", [10, 10, 5], "edge")
    add("first-none-leave-long", [10, 10, 10, 9], "edge")
    add("interior-1-4", [15, 12, 10], "edge")
    add("interior-2-3", [100, 60, 40], "edge")
    add("third-all-leave", [100, 60, 40, 0, 0], "edge")
    add("interior-inside-large", [1000000, 500000, 250001], "edge")
    add("interior-beyond-alpha", [10 ** 9, 5 * 10 ** 8, 250000001], "edge")
    add("interior-beyond-beta", [10 ** 7, 2, 1], "edge")
    add("interior-max-counts", [U64, U64 // 2, U64 // 4 + 1], "edge")
    add("common-max-counts", [U64, U64 - 1, U64 - 3], "edge")
    add("common-max-one", [U64, 1, 0], "edge")
    add("one-period-split", [10, 4], "edge")
    add("one-period-never", [10, 10], "edge")
    add("one-period-all", [10, 0], "edge")
    add("constant-rate-12", [4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1], "edge")
    add("constant-rate-zero-end", [64, 32, 16, 8, 4, 2, 1, 0, 0], "edge")
    add("declining-3", [1000, 500, 300, 200], "edge")
    add("gap-open-5", [81, 57, 34, 21, 15], "edge")
    add("gap-open-7", [73, 59, 45, 33, 25, 18, 15], "edge")
    add("late-rise", [1000, 900, 810, 729, 400], "edge")
    add("zero-slope-open-3", [7, 4, 4, 2], "edge")
    add("zero-slope-open-4", [20, 13, 10, 5, 4], "edge")
    add("single-customer-leaves-3", [1, 1, 0], "edge")
    add("single-customer-leaves-10", [1] * 10 + [0], "edge")
    add("two-customers", [2, 1, 0], "edge")
    # Realistic synthetic cohorts: monthly and yearly renewals.
    fams = [("a075-b125", (Q(3, 4), Q(5, 4))), ("a2-b7", (Q(2), Q(7))), ("a05-b2", (Q(1, 2), Q(2))),
            ("a55-b075", (Q(11, 2), Q(3, 4))), ("a40-b160", (Q(40), Q(160)))]
    sizes = [10, 100, 1000, 10000, 100000, 1000000]
    seed = 20261205
    i = 0
    for fname, (a, b) in fams:
        for n, unit in ((3, "yearly"), (5, "yearly"), (10, "yearly"), (12, "monthly"), (36, "monthly"),
                        (120, "monthly")):
            s0 = sizes[i % len(sizes)]
            i += 1
            add(f"{fname}-{unit}-{n}-{s0}", synthetic(a, b, s0, n, seed + i, 20), "realistic")
    for p, pname in ((Q(1, 20), "p005"), (Q(1, 4), "p025")):
        for n, s0 in ((12, 1000), (36, 100000), (10, 1000000)):
            i += 1
            add(f"constant-{pname}-monthly-{n}-{s0}", geometric(p, s0, n, seed + i, 20), "realistic")
    # Long cohorts: daily renewals up to 10,000 periods.
    add("a075-b125-daily-1000-1000000", synthetic(Q(3, 4), Q(5, 4), 1000000, 1000, seed + 101, 20),
        "realistic")
    add("a40-b160-daily-10000-1000000", synthetic(Q(40), Q(160) * 50, 1000000, 10000, seed + 102, 0), "realistic")
    add("constant-daily-10000-1000000", geometric(Q(1, 5000), 1000000, 10000, seed + 103, 20), "realistic")
    # Interior maxima of two-period cohorts with one log shape outside the search box and the other inside: ln alpha
    # above the box with ln beta inside, and ln alpha below the box with ln beta inside.
    add("interior-beyond-alpha-only", [3000000, 1000000, 333336], "edge")
    add("interior-below-alpha-only", [101000000, 100000000, 99999900], "edge")
    # Cohorts that the rules leave open on which a beta law is higher than common churn: the derivative (8) of
    # DERIVATION.md along the path into common churn is zero in the first and negative in the other two.
    add("open-above-common-zero-slope", [5, 2, 2, 2, 2, 2, 0], "edge")
    add("open-above-common-negative-slope", [3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1], "edge")
    add("open-above-common-monthly", [24] + [23] * 10 + [22], "edge")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Exact summaries.

def at_risk(s):
    for k in range(1, len(s)):
        if s[k] == 0:
            return k
    return len(s) - 1


def sums(s):
    n = len(s) - 1
    D = s[0] - s[n]
    X = sum(s[:n])
    E = X - D
    return D, X, E


def binent(a, b):
    """a ln(a / (a + b)) + b ln(b / (a + b)) at the working precision, zero counts adding nothing. The differences of
    logarithms cancel up to about 2 log10(a + b) digits, so they are formed with 60 more digits."""
    with mp.workdps(mp.mp.dps + 60):
        total = mp.mpf(0)
        if a:
            total += a * (mp.log(a) - mp.log(a + b))
        if b:
            total += b * (mp.log(b) - mp.log(a + b))
    return +total


def head_condition(s):
    D, X, _ = sums(s)
    hx = 0
    for k in range(1, len(s) - 1):
        hx += s[k - 1]
        if (s[0] - s[k]) * X > D * hx:
            return False
    return True


def common_slope_exact(s):
    D, X, E = sums(s)
    if D == 0 or E == 0:
        return None
    S1 = sum((t - 1) * s[t] for t in range(1, len(s)))
    S2 = sum((t - 1) * (s[t - 1] - s[t]) for t in range(1, len(s)))
    return Q(D * S1 - E * S2, E)


def polarized_slope_exact(s):
    if s[1] != s[-1] or s[0] == s[1] or s[1] == 0:
        return None
    m = Q(s[0] - s[1], s[0])
    return -m * sum(Q(s[t], t - 1) for t in range(2, len(s)))


# ---------------------------------------------------------------------------------------------------------------------
# Route one: closed forms.

def route_one_limits(s):
    D, X, E = sums(s)
    d1, s1 = s[0] - s[1], s[1]
    out = {}
    out["never"] = {"total": mp.mpf(0)} if D == 0 else None
    out["common"] = {"p": Q(D, X), "total": binent(D, E)}
    out["polarized"] = {"share": Q(d1, s[0]), "total": binent(d1, s1)} if s[1] == s[-1] else None
    out["immediate"] = {"total": mp.mpf(0)} if s[1] == 0 else None
    return out


ORDER = ["never", "common", "polarized", "immediate"]
DIM = {"never": 0, "immediate": 0, "common": 1, "polarized": 1}


def kept(limits):
    best = None
    for name in ORDER:
        f = limits[name]
        if f is None:
            continue
        if best is None or f["total"] > limits[best]["total"] or (
                f["total"] == limits[best]["total"] and DIM[name] < DIM[best]):
            best = name
    return best


def decide(s, limits):
    """The rules of DERIVATION.md, in order, by exact comparisons."""
    D, X, E = sums(s)
    if D == 0:
        return {"rule": "limit", "limit": "never"}
    if s[1] == 0:
        return {"rule": "limit", "limit": "immediate"}
    if len(s) == 2:
        return {"rule": "not_identified", "mean_churn": Q(s[0] - s[1], s[0])}
    if s[1] == s[-1]:
        return {"rule": "limit", "limit": "polarized"}
    if head_condition(s):
        return {"rule": "limit", "limit": "common"}
    k = at_risk(s)
    if k == 2:
        s0, s1, s2 = s[0], s[1], s[2]
        d1, d2 = s0 - s1, s1 - s2
        delta = d1 * s1 - d2 * s0
        assert d2 > 0 and delta > 0
        alpha, beta = Q(d1 * d2, delta), Q(s1 * d2, delta)
        inside = all(-BOX < mp.log(mpq(v)) < BOX for v in (alpha, beta))
        return {"rule": "interior", "alpha": alpha, "beta": beta, "total": binent(d1, s1) + binent(d2, s2),
                "inside_box": bool(inside)}
    if common_slope_exact(s) > 0:
        return {"rule": "interior_exists"}
    return {"rule": "open"}


# ---------------------------------------------------------------------------------------------------------------------
# Route two and the checks.

def limit_law_ll(s, kind, q):
    """The limit law's log likelihood period by period: sum_t d_t ln P_t + s_n ln S_n."""
    n = len(s) - 1
    total = mp.mpf(0)
    for t in range(1, n + 1):
        d = s[t - 1] - s[t]
        if d == 0:
            continue
        if kind == "common":
            pt = q * (1 - q) ** (t - 1)
        else:
            pt = q if t == 1 else mp.mpf(0)
        if pt == 0:
            return -mp.inf
        total += d * mp.log(pt)
    if s[n]:
        sn = (1 - q) ** n if kind == "common" else 1 - q
        total += s[n] * mp.log(sn)
    return total


def limit_law_score(s, kind, q):
    n = len(s) - 1
    g = mp.mpf(0)
    for t in range(1, n + 1):
        d = s[t - 1] - s[t]
        if d == 0:
            continue
        if kind == "common":
            g += d * (1 / q - (t - 1) / (1 - q))
        else:
            g += d / q if t == 1 else 0
    if s[n]:
        g += -s[n] * (n if kind == "common" else 1) / (1 - q)
    return g


def route_two_limit(s, kind):
    """The maximum of the limit law's likelihood over its parameter in (0, 1): the score is decreasing in the
    parameter, so a bracket of two neighbouring points of a grid of rationals, where the score changes sign at 60 digits,
    found by bisection over the grid, is narrowed by bisection."""
    grid = sorted({Q(i, 1000) for i in range(1, 1000)} | {Q(1, 10 ** k) for k in range(4, 50)}
                  | {1 - Q(1, 10 ** k) for k in range(4, 50)})
    grid = [mpq(v) for v in grid]
    i, j = 0, len(grid) - 1
    assert limit_law_score(s, kind, grid[i]) > 0 >= limit_law_score(s, kind, grid[j]), kind
    while j - i > 1:
        k = (i + j) // 2
        if limit_law_score(s, kind, grid[k]) > 0:
            i = k
        else:
            j = k
    lo, hi = grid[i], grid[j]
    while hi - lo > mp.mpf(10) ** -(DIGITS - 2) * lo:
        mid = (lo + hi) / 2
        if limit_law_score(s, kind, mid) > 0:
            lo = mid
        else:
            hi = mid
    q = (lo + hi) / 2
    return q, limit_law_ll(s, kind, q)


def lbeta(a, b):
    return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)


def full_ll(s, alpha, beta):
    """The full model's log likelihood through log-beta functions."""
    n = len(s) - 1
    base = lbeta(alpha, beta)
    total = mp.mpf(0)
    for t in range(1, n + 1):
        d = s[t - 1] - s[t]
        if d:
            total += d * (lbeta(alpha + 1, beta + t - 1) - base)
    if s[n]:
        total += s[n] * (lbeta(alpha, beta + n) - base)
    return total


def hazard_ll(s, alpha, beta):
    """The full model's log likelihood through the conditional churn probabilities, in binary64 numpy arrays."""
    import numpy as np
    n = at_risk(s)
    t = np.arange(1, n + 1, dtype=float)
    d = np.array([s[i - 1] - s[i] for i in range(1, n + 1)], dtype=float)
    st = np.array(s[1:n + 1], dtype=float)
    a = alpha[..., None]
    b = beta[..., None]
    h = a / (a + b + t - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(d > 0, d * np.log(h), 0.) + np.where(st > 0, st * np.log1p(-h), 0.)
    return terms.sum(axis=-1)


def grid_maximum(s):
    import numpy as np
    g = np.linspace(-14, 30, 177)
    la, lb = np.meshgrid(g, g)
    best = -np.inf
    arg = None
    for i in range(0, len(g), 16):
        vals = hazard_ll(s, np.exp(la[i:i + 16]), np.exp(lb[i:i + 16]))
        j = np.unravel_index(np.nanargmax(vals), vals.shape)
        if vals[j] > best:
            best = float(vals[j])
            arg = (float(la[i:i + 16][j]), float(lb[i:i + 16][j]))
    return best, arg


def newton_interior(s, start):
    # The log-beta terms reach about 1e40 for counts near 2^64 and shapes near 1e18, and cancel to the total: 150
    # digits leave more than 60 for the total and its derivatives.
    mp.mp.dps = 150
    z = mp.matrix([mp.mpf(start[0]), mp.mpf(start[1])])

    def f(u, v):
        return full_ll(s, mp.exp(u), mp.exp(v))

    for _ in range(200):
        g = mp.matrix([mp.diff(f, (z[0], z[1]), (1, 0)), mp.diff(f, (z[0], z[1]), (0, 1))])
        h = mp.matrix([[mp.diff(f, (z[0], z[1]), (2, 0)), mp.diff(f, (z[0], z[1]), (1, 1))],
                       [mp.diff(f, (z[0], z[1]), (1, 1)), mp.diff(f, (z[0], z[1]), (0, 2))]])
        step = mp.lu_solve(h, g)
        # Damp long steps from a grid start.
        size = max(abs(step[0]), abs(step[1]))
        if size > 1:
            step = step / size
        z = z - step
        if size < mp.mpf(10) ** -45:
            break
    neg_def = h[0, 0] < 0 and h[0, 0] * h[1, 1] - h[0, 1] ** 2 > 0
    result = mp.exp(z[0]), mp.exp(z[1]), f(z[0], z[1]), neg_def
    mp.mp.dps = DIGITS
    return result


def key_one(cohort):
    mp.mp.dps = DIGITS
    s = cohort["counts"]
    limits = route_one_limits(s)
    out = {"id": cohort["id"], "periods_at_risk": at_risk(s), "limits": {}, "checks": {}}
    # Route two for the limit models.
    for kind, field in (("common", "p"), ("polarized", "share")):
        f = limits[kind]
        if f is None:
            continue
        one_q, one_t = mpq(f[field]), f["total"]
        if 0 < f[field] < 1:
            q, t = route_two_limit(s, kind)
            assert abs(q - one_q) <= mp.mpf(10) ** -40 * one_q, (cohort["id"], kind, q, one_q)
            assert abs(t - one_t) <= mp.mpf(10) ** -40 * (1 + abs(one_t)), (cohort["id"], kind, t, one_t)
            # The full model along the path into the limit.
            mp.mp.dps = 130
            c = mp.mpf(10) ** 40
            if kind == "common":
                a, b = one_q * c, (1 - one_q) * c
            else:
                a, b = one_q / c, (1 - one_q) / c
            path = full_ll(s, a, b)
            D, _, E = sums(s)
            precise = binent(D, E) if kind == "common" else binent(s[0] - s[1], s[1])
            gap = path - precise
            assert abs(gap) <= mp.mpf(10) ** -20 * (1 + abs(one_t)), (cohort["id"], kind, gap)
            # To first order the gap is the one-sided derivative times 1 / c.
            slope = common_slope_exact(s) if kind == "common" else polarized_slope_exact(s)
            first = mpq(slope) / c
            assert abs(gap - first) <= mp.mpf(10) ** -60 * (1 + abs(one_t)), (cohort["id"], kind, gap, first)
            out["checks"][f"{kind}_path_gap_at_1e40"] = mp.nstr(gap, 5)
            mp.mp.dps = DIGITS
    for name in ORDER:
        f = limits[name]
        if f is None:
            out["limits"][name] = "zero"
            continue
        entry = {"total": s_str(f["total"])}
        if "p" in f:
            entry["p"] = s_str(mpq(f["p"]))
        if "share" in f:
            entry["share"] = s_str(mpq(f["share"]))
        out["limits"][name] = entry
    out["kept"] = kept(limits)
    out["head_condition"] = head_condition(s)
    # The common path's slope, two routes.
    slope = common_slope_exact(s)
    if slope is None:
        out["common_slope"] = None
    else:
        p = mpq(limits["common"]["p"])
        n = len(s) - 1

        def along(kappa):
            total = mp.mpf(0)
            for t in range(1, n + 1):
                h = p / (1 + (t - 1) * kappa)
                d = s[t - 1] - s[t]
                if d:
                    total += d * mp.log(h)
                if s[t]:
                    total += s[t] * mp.log(1 - h)
            return total

        if n <= 200:
            numeric = mp.diff(along, 0)
            exact = mpq(slope)
            assert abs(numeric - exact) <= mp.mpf(10) ** -30 * (1 + abs(exact)), (cohort["id"], numeric, exact)
        out["common_slope"] = {"value": s_str(mpq(slope)), "sign": (slope > 0) - (slope < 0)}
    pslope = polarized_slope_exact(s)
    if pslope is None:
        out["polarized_slope"] = None
    else:
        m = mpq(Q(s[0] - s[1], s[0]))
        n = len(s) - 1

        def along_nu(nu):
            total = mp.mpf(0)
            for t in range(1, n + 1):
                h = m if t == 1 else m * nu / (nu + t - 1)
                d = s[t - 1] - s[t]
                if d:
                    total += d * mp.log(h)
                if s[t]:
                    total += s[t] * mp.log(1 - h)
            return total

        if n <= 200:
            numeric = mp.diff(along_nu, 0)
            assert abs(numeric - mpq(pslope)) <= mp.mpf(10) ** -30 * (1 + abs(mpq(pslope))), cohort["id"]
        out["polarized_slope"] = {"value": s_str(mpq(pslope)), "sign": (pslope > 0) - (pslope < 0)}
    # The decision.
    dec = decide(s, limits)
    rule = {"rule": dec["rule"]}
    if dec["rule"] == "limit":
        rule["limit"] = dec["limit"]
        assert dec["limit"] == out["kept"], (cohort["id"], dec, out["kept"])
    if dec["rule"] == "not_identified":
        rule["mean_churn"] = s_str(mpq(dec["mean_churn"]))
    if dec["rule"] == "interior":
        rule["alpha"] = s_str(mpq(dec["alpha"]))
        rule["beta"] = s_str(mpq(dec["beta"]))
        rule["total"] = s_str(dec["total"])
        rule["inside_box"] = dec["inside_box"]
        # Route two: Newton on the full model from a grid start.
        _, arg = grid_maximum(s)
        start = arg
        if not dec["inside_box"]:
            start = (float(mp.log(mpq(dec["alpha"]))) + 0.5, float(mp.log(mpq(dec["beta"]))) - 0.5)
        a, b, t, neg_def = newton_interior(s, start)
        assert neg_def, cohort["id"]
        for got, want in ((a, mpq(dec["alpha"])), (b, mpq(dec["beta"]))):
            assert abs(got - want) <= mp.mpf(10) ** -30 * want, (cohort["id"], got, want)
        assert abs(t - dec["total"]) <= mp.mpf(10) ** -30 * (1 + abs(dec["total"])), cohort["id"]
        assert dec["total"] > max(limits[k]["total"] for k in ORDER if limits[k] is not None), cohort["id"]
    out["rule"] = rule
    # Numerical evidence on a binary64 grid (len(s) >= 3 only: two counts are outside sbg::fit's input).
    if len(s) >= 3 and s[0] < 2 ** 53:
        best, arg = grid_maximum(s)
        if dec["rule"] == "limit":
            lim = float(limits[dec["limit"]]["total"])
            assert best <= lim + 1e-9 * (1 + abs(lim)), (cohort["id"], best, lim)
        if dec["rule"] == "open":
            common = float(limits["common"]["total"])
            out["checks"]["grid_gain_over_common"] = repr(best - common)
            if best - common > 1e-9 * (1 + abs(common)):
                # A beta law above common churn: Newton's method of route two from the grid's best point reaches a
                # local maximum with a negative definite Hessian, above common churn's total.
                a, b, t, neg_def = newton_interior(s, arg)
                gain = t - limits["common"]["total"]
                assert neg_def and gain > 0, (cohort["id"], gain)
                out["checks"]["local_maximum_above_common"] = {
                    "ln_alpha": mp.nstr(mp.log(a), 15), "ln_beta": mp.nstr(mp.log(b), 15), "total": s_str(t),
                    "gain": mp.nstr(gain, 15)}
        out["checks"]["grid_maximum"] = repr(best)
    if dec["rule"] == "interior_exists":
        # A point of finite shapes on the path into common churn above common churn's total.
        p = mpq(Q(*sums(s)[:2]))
        for k in range(1, 60):
            with mp.workdps(DIGITS + 3 * k):
                kappa = mp.mpf(10) ** -k
                gain = full_ll(s, p / kappa, (1 - p) / kappa) - binent(sums(s)[0], sums(s)[2])
            if gain > 0:
                out["checks"]["path_point_above_common"] = {"kappa": f"1e-{k}", "gain": mp.nstr(gain, 5)}
                break
        assert "path_point_above_common" in out["checks"], cohort["id"]
    return out


def generate(folder):
    folder = Path(folder)
    for f in ("inputs.json", "expected.json"):
        refuse(folder / f)
    cases = cohorts()
    with Pool(WORKERS) as pool:
        keys = pool.map(key_one, cases, chunksize=1)
    inputs = {"schema": 1, "cohorts": cases}
    expected = {
        "schema": 1,
        "cohorts": keys,
        "tolerances": {
            "parameter": "relative error at most 1e-15: the common churn probability, the polarized share, the "
                         "shapes of an interior maximum, and the mean churn of a cohort that is not identified",
            "total": "relative error at most 1e-14; exactly 0 where the key is 0; minus infinity where the key says "
                     "zero",
            "decisions": "exact",
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")
    summary = {}
    for k in keys:
        label = k["rule"]["rule"] + ("/" + k["rule"]["limit"] if "limit" in k["rule"] else "")
        summary[label] = summary.get(label, 0) + 1
    print(json.dumps(summary, sort_keys=True))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema": 1,
        "data_origin": "Invented edge cohorts, and synthetic cohorts built in exact integer and rational arithmetic; "
                       "no customer data and no published numerical observations.",
        "model": "Fader and Hardie (2007), Journal of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074.",
        "generator": {"path": "tools/reference/sbg_limit_models/generate.py", "sha256": sha(__file__)},
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__, "numpy": __import__("numpy").__version__},
        "mpmath_backend": mp.libmp.BACKEND,
        "files": files,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("generate", "seal"):
        raise SystemExit(__doc__)
    (generate if sys.argv[1] == "generate" else seal)(sys.argv[2])
