# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for weighted BG/NBD and BG/BB fits: the maximum of each weighted likelihood, by two routes.

Models: Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy Way: An
Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098 (BG/NBD); and
Peter S. Fader, Bruce G. S. Hardie and Jen Shang (2010), "Customer-Base Analysis in a Discrete-Time Noncontractual
Setting", Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580 (BG/BB).

Every case is a set of histories with weights. Its key is the point where the weighted mean log likelihood is
largest, in the logarithms of the four parameters, with the likelihood there and the Hessian of minus the mean.

Route one evaluates each history's likelihood in closed form with log-gamma and log-beta functions at 50 digits. A
float Nelder-Mead search from several starts gives starting points; Newton's method then solves for a zero of the
score, with the score and Hessian from mpmath's numerical differentiation of the closed form. The case fails unless
the starts that reach a stationary point agree, the Hessian is positive definite there and every log parameter
lies well inside the crate's search box.

Route two calls no gamma, beta or digamma function. Each history's likelihood is a sum of terms, and each term is a
product of a factor that depends on the purchase rate (BG/NBD) or purchase probability (BG/BB) and a factor that
depends on the dropout probability. Route two writes each factor as a ratio of two integrals over the mixing
density, without its normalising constant, and integrates both numerically at 40 digits; the derivative of each
factor with respect to a log parameter is an integral of the logarithm of the variable (or, for the BG/NBD rate
scale, a closed expression in the parameters). At route one's point it computes the weighted mean log likelihood
and the score. The case fails unless the likelihoods agree to 1e-30 relative and every entry of the score is below
1e-25 times (1 + |mean log likelihood|).

The histories come from a weekly simulation that uses only integer arithmetic (Python's integer random draws and
comparisons with whole numbers), so the inputs do not depend on the platform's floating-point functions. Each JSON
float is used at its exact binary64 value. The script reads no Rust code, no native output and no other answer key.

    python3 tools/reference/weighted_fits/generate.py generate DIR
    python3 tools/reference/weighted_fits/generate.py seal DIR

"generate" writes inputs.json and expected.json; "seal" writes manifest.json with the SHA-256 of every other file in
DIR and of this script. Neither replaces an existing file.
"""

import hashlib
import json
import math
import platform
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

ROUTE_ONE_DIGITS = 50
ROUTE_TWO_DIGITS = 40
AGREEMENT = mp.mpf("1e-30")
SCORE_LIMIT = mp.mpf("1e-25")
WORKERS = 4
BOX = {"bgnbd": (-12.0, 16.0), "bgbb": (-12.0, 12.0)}
NAMES = {"bgnbd": ("r", "alpha", "a", "b"), "bgbb": ("alpha", "beta", "gamma", "delta")}


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


# ------------------------------------------------------------------------------------------------------ inputs


def simulate_bgnbd(seed, customers):
    """Weekly purchases: an active customer buys in a week with probability q / 1000; after each purchase the
    customer drops out with probability p / 1000. q and p come from small integer classes. A history is
    (repeat purchases x, week of the last purchase tx, weeks observed T)."""
    rng = random.Random(seed)
    counts = {}
    for _ in range(customers):
        weeks = rng.choice((26, 52))
        q = rng.choice((15, 30, 60, 120, 250))
        p = rng.choice((40, 100, 200, 350, 600))
        x = tx = 0
        for week in range(1, weeks + 1):
            if rng.randrange(1000) < q:
                x, tx = x + 1, week
                if rng.randrange(1000) < p:
                    break
        counts[(x, tx, weeks)] = counts.get((x, tx, weeks), 0) + 1
    return [[x, tx, t, c] for (x, tx, t), c in sorted(counts.items())]


def simulate_bgbb(seed, customers):
    """Discrete opportunities: at each one an active customer first drops out with probability theta / 1000 and
    otherwise buys with probability p / 1000. A history is (opportunities n, last purchase opportunity tx,
    purchases x)."""
    rng = random.Random(seed)
    counts = {}
    for _ in range(customers):
        n = rng.choice((6, 8, 10))
        p = rng.choice((100, 250, 450, 700))
        theta = rng.choice((30, 80, 150, 300))
        x = tx = 0
        for i in range(1, n + 1):
            if rng.randrange(1000) < theta:
                break
            if rng.randrange(1000) < p:
                x, tx = x + 1, i
        counts[(n, tx, x)] = counts.get((n, tx, x), 0) + 1
    return [[n, tx, x, c] for (n, tx, x), c in sorted(counts.items())]


def weight_families(model, base):
    """The weighted cases of one base. Each returns rows [c1, c2, c3, weight]; the near-overflow case is added in
    a second pass, because its factor depends on the mean log likelihood at the maximum."""
    counts = [row[3] for row in base]
    hist = [row[:3] for row in base]
    big = max(range(len(base)), key=lambda i: counts[i])
    # The most common history with a purchase. A dominant history without one puts the maximum at the edge of the
    # parameter space (no dropout information), so the dominant case uses this one.
    buyer = max((i for i in range(len(base)) if (base[i][0] if model == "bgnbd" else base[i][2]) > 0),
                key=lambda i: counts[i])
    families = {
        # Integer counts as weights: the pooled histories.
        "counts": [h + [float(c)] for h, c in zip(hist, counts)],
        # Integer counts up to about 1e9 that no power of two relates to the counts above.
        "counts_1e9": [h + [float(c * 1999993 + i % 7)] for i, (h, c) in enumerate(zip(hist, counts))],
        # Mixed scales: the pooled histories at about 1e297 to 1e300, and copies of some histories at 1e-300 to
        # 1e200, which change the maximum by less than 1e-97 relative.
        "mixed_scales": [h + [c * 3.7e297] for h, c in zip(hist, counts)]
        + [hist[(7 * k) % len(hist)] + [w] for k, w in enumerate(
            (1e-300, 3e-250, 1e-200, 7e-150, 1e-100, 2e-50, 1.0, 5e49, 1e100, 3e150, 1e200))],
        # Every weight near 1e-300, still a normal number.
        "tiny_scale": [h + [c * 1e-300] for h, c in zip(hist, counts)],
        # Every weight an integer multiple of the smallest subnormal number, so the ratios are those of "counts".
        "subnormal": [h + [c * 5e-324] for h, c in zip(hist, counts)],
        # One dominant weight: the most common history with a purchase counted 30 times more, about a third (BG/NBD)
        # or a half (BG/BB) of the total weight. A factor of 1,000 puts the BG/BB maximum outside the search box.
        "dominant": [h + [float(c * (30 if i == buyer else 1))] for i, (h, c) in enumerate(zip(hist, counts))],
        # Many tiny weights: every history in 20 copies with weights near 1e-5 times its count, against one copy
        # of the most common history with weight 1, the largest. Together the copies weigh about 0.4 as much.
        "many_tiny": [h + [c * 1e-5 * (1 + j / 977)] for h, c in zip(hist, counts) for j in range(20)]
        + [hist[big] + [1.0]],
    }
    return families


def cases():
    out = []
    bases = {
        "bgnbd": [("A", simulate_bgnbd(20261119, 2000)), ("B", simulate_bgnbd(20261120, 3000))],
        "bgbb": [("A", simulate_bgbb(20261121, 2000)), ("B", simulate_bgbb(20261122, 3000))],
    }
    for model, items in bases.items():
        for name, base in items:
            for family, rows in weight_families(model, base).items():
                if name == "B" and family not in ("counts", "counts_1e9", "mixed_scales"):
                    continue
                out.append({"id": f"{model}-{name}-{family}", "model": model, "family": family, "histories": rows})
    return out


# ------------------------------------------------------------------------------------------------------ route one


def pooled(case):
    """The case's rows with the weights of identical histories added exactly; the weighted likelihood is the same."""
    sums = {}
    for r in case["histories"]:
        key = tuple(r[:3])
        sums[key] = sums.get(key, mp.mpf(0)) + exact(r[3])
    return [[*k, w] for k, w in sorted(sums.items())]


def ll_bgnbd(z, rows):
    r, alpha, a, b = (mp.exp(v) for v in z)
    lg, lb = mp.loggamma, lambda u, v: mp.loggamma(u) + mp.loggamma(v) - mp.loggamma(u + v)
    base = r * mp.log(alpha) - lg(r) - lb(a, b)
    per_x = {}
    total, weight = mp.mpf(0), mp.mpf(0)
    for x, tx, t, w in rows:
        if w == 0:
            continue
        if x not in per_x:
            per_x[x] = lg(r + x) + base + lb(a, b + x)
        a1 = per_x[x] - (r + x) * mp.log(alpha + t)
        ll = a1
        if x > 0:
            ll += mp.log1p(a / (b + x - 1) * mp.exp((r + x) * (mp.log(alpha + t) - mp.log(alpha + tx))))
        total += w * ll
        weight += w
    return total / weight


def ll_bgbb(z, rows):
    al, be, ga, de = (mp.exp(v) for v in z)
    lb = lambda u, v: mp.loggamma(u) + mp.loggamma(v) - mp.loggamma(u + v)
    bab, bgd = lb(al, be), lb(ga, de)
    total, weight = mp.mpf(0), mp.mpf(0)
    for n, tx, x, w in rows:
        if w == 0:
            continue
        terms = [lb(al + x, be + n - x) - bab + lb(ga, de + n) - bgd]
        terms += [lb(al + x, be + tx - x + i) - bab + lb(ga + 1, de + tx + i) - bgd for i in range(n - tx)]
        m = max(terms)
        total += w * (m + mp.log(mp.fsum(mp.exp(v - m) for v in terms)))
        weight += w
    return total / weight


def float_cost(model, rows):
    """Minus the weighted mean log likelihood in float arithmetic, for the starting search only."""
    W = sum(r[3] for r in rows)
    shares = [r[3] / W if math.isfinite(W) and W > 0 else 0 for r in rows]
    if not all(math.isfinite(s) for s in shares) or sum(shares) == 0:
        top = max(r[3] for r in rows)
        rel = [r[3] / top for r in rows]
        shares = [v / sum(rel) for v in rel]
    lg = math.lgamma

    def lb(u, v):
        return lg(u) + lg(v) - lg(u + v)

    def cost(z):
        try:
            if model == "bgnbd":
                r, alpha, a, b = (math.exp(v) for v in z)
                total = 0.0
                for (x, tx, t, _), s in zip(rows, shares):
                    if s == 0:
                        continue
                    ll = lg(r + x) - lg(r) + r * math.log(alpha) + lb(a, b + x) - lb(a, b) - (r + x) * math.log(alpha + t)
                    if x > 0:
                        ll += math.log1p(a / (b + x - 1) * math.exp((r + x) * (math.log(alpha + t) - math.log(alpha + tx))))
                    total += s * ll
            else:
                al, be, ga, de = (math.exp(v) for v in z)
                total = 0.0
                for (n, tx, x, _), s in zip(rows, shares):
                    if s == 0:
                        continue
                    terms = [lb(al + x, be + n - x) - lb(al, be) + lb(ga, de + n) - lb(ga, de)]
                    terms += [lb(al + x, be + tx - x + i) - lb(al, be) + lb(ga + 1, de + tx + i) - lb(ga, de)
                              for i in range(n - tx)]
                    m = max(terms)
                    total += s * (m + math.log(sum(math.exp(v - m) for v in terms)))
            return -total if math.isfinite(total) else 1e100
        except (OverflowError, ValueError):
            return 1e100
    return cost


def nelder_mead(f, start, step=0.3, iterations=4000):
    n = len(start)
    simplex = [list(start)] + [[v + (step if i == k else 0) for i, v in enumerate(start)] for k in range(n)]
    values = [f(p) for p in simplex]
    for _ in range(iterations):
        order = sorted(range(n + 1), key=lambda i: values[i])
        simplex, values = [simplex[i] for i in order], [values[i] for i in order]
        if max(abs(values[-1] - values[0]), max(abs(a - b) for p in simplex for a, b in zip(p, simplex[0]))) < 1e-12:
            break
        centroid = [sum(p[i] for p in simplex[:-1]) / n for i in range(n)]
        reflect = [2 * c - w for c, w in zip(centroid, simplex[-1])]
        fr = f(reflect)
        if fr < values[0]:
            expand = [3 * c - 2 * w for c, w in zip(centroid, simplex[-1])]
            fe = f(expand)
            simplex[-1], values[-1] = (expand, fe) if fe < fr else (reflect, fr)
        elif fr < values[-2]:
            simplex[-1], values[-1] = reflect, fr
        else:
            contract = [(c + w) / 2 for c, w in zip(centroid, simplex[-1])]
            fc = f(contract)
            if fc < values[-1]:
                simplex[-1], values[-1] = contract, fc
            else:
                simplex = [simplex[0]] + [[(a + b) / 2 for a, b in zip(simplex[0], p)] for p in simplex[1:]]
                values = [values[0]] + [f(p) for p in simplex[1:]]
    return simplex[0]


def derivatives(cost, z):
    n = len(z)
    g = mp.matrix(n, 1)
    h = mp.matrix(n, n)
    for i in range(n):
        order = [0] * n
        order[i] = 1
        g[i] = mp.diff(cost, z, tuple(order))
        for j in range(i + 1):
            order = [0] * n
            order[i] += 1
            order[j] += 1
            h[i, j] = h[j, i] = mp.diff(cost, z, tuple(order))
    return g, h


def route_one(case):
    mp.mp.dps = ROUTE_ONE_DIGITS
    model = case["model"]
    rows = pooled(case)
    fl = float_cost(model, [[*r[:3], float(r[3])] for r in rows])
    ll = ll_bgnbd if model == "bgnbd" else ll_bgbb
    cost = lambda *z: -ll(z, rows)
    if model == "bgnbd":
        ts = sorted(r[2] for r in case["histories"])
        med = ts[len(ts) // 2]
        starts = [[0.5, med / 2, 1.5, 3.0], [1.0, med, 2.0, 4.0], [0.2, med / 10, 0.8, 2.0], [2.0, med * 2, 3.0, 3.0]]
    else:
        # The crate's BG/BB starts. The first was chosen near the BG/BB estimates of Fader, Hardie and Shang (2010),
        # Marketing Science 29(6), 1086-1108, Table 4, p. 1093 (1.204, 0.750, 0.657, 2.783); the published article was
        # read.
        starts = [[1.2, 0.8, 0.7, 2.8], [1.0, 1.0, 1.0, 3.0], [2.0, 2.0, 0.5, 2.0], [0.5, 2.0, 2.0, 5.0]]
    found = []
    for s in starts:
        z0 = nelder_mead(fl, [math.log(v) for v in s])
        z = [mp.mpf(v) for v in z0]
        ok = False
        for _ in range(40):
            g, h = derivatives(cost, z)
            step = mp.lu_solve(h, g)
            z = [zi - step[i] for i, zi in enumerate(z)]
            if max(abs(v) for v in step) < mp.mpf(10) ** -(ROUTE_ONE_DIGITS - 12):
                ok = True
                break
        if not ok:
            continue
        g, h = derivatives(cost, z)
        eig = mp.eigsy(h)[0]
        if min(eig) > 0 and max(abs(v) for v in g) < mp.mpf(10) ** -(ROUTE_ONE_DIGITS - 15):
            found.append((cost(*z), z, h, eig))
    if not found:
        raise SystemExit(f"{case['id']}: no start reached a maximum")
    found.sort(key=lambda f: f[0])
    best = found[0]
    agree = sum(max(abs(a - b) for a, b in zip(f[1], best[1])) < mp.mpf(10) ** -20 for f in found)
    lo, hi = BOX[model]
    if any(v < lo + 1 or v > hi - 1 for v in best[1]):
        raise SystemExit(f"{case['id']}: the maximum is within 1 of the search box: {[mp.nstr(v, 5) for v in best[1]]}")
    # Every other distinct local maximum that a start reached, so that a test can tell a fit that stops at one of
    # them from a fit that stops nowhere in particular.
    others = []
    for f in found[1:]:
        if max(abs(a - b) for a, b in zip(f[1], best[1])) < mp.mpf(10) ** -20:
            continue
        if any(max(abs(a - b) for a, b in zip(f[1], o[1])) < mp.mpf(10) ** -20 for o in others):
            continue
        if any(v < lo + 1 or v > hi - 1 for v in f[1]):
            continue
        others.append(f)
    return {"cost": best[0], "z": best[1], "hessian": best[2], "eigen": best[3], "starts": len(starts),
            "starts_at_maximum": agree, "stationary_points": len(found), "others": others}


# ------------------------------------------------------------------------------------------------------ route two


def power_integral(k, g, upper):
    """Integral over 0 < t < upper of t^k g(t), and of ln(t) t^k g(t), for -1 < k < 1/2. The substitution
    u = t^(k + 1) removes the singularity of t^k at zero: t^k dt = du / (k + 1) and ln t = ln(u) / (k + 1)."""
    e = 1 / (k + 1)
    top = upper ** (k + 1)
    i0 = mp.quad(lambda u: g(u ** e), [0, top]) * e
    i1 = mp.quad(lambda u: mp.log(u) * g(u ** e), [0, top]) * e * e
    return i0, i1


def gamma_moments(k):
    """Integrals over t > 0 of t^k e^-t and of ln(t) t^k e^-t, for k > -1."""
    if k < mp.mpf(1) / 2:
        a0, a1 = power_integral(k, lambda t: mp.exp(-t), 1)
        f = lambda t: k * mp.log(t) - t
        b0 = mp.quad(lambda t: mp.exp(f(t)), [1, 30, mp.inf])
        b1 = mp.quad(lambda t: mp.log(t) * mp.exp(f(t)), [1, 30, mp.inf])
        return a0 + b0, a1 + b1
    mode = k
    f = lambda t: k * mp.log(t) - t
    hi = mode + 60 + 20 * mp.sqrt(mode + 1)
    points = [0, mode, hi, mp.inf]
    s = f(mode)
    i0 = mp.quad(lambda t: mp.exp(f(t) - s), points)
    i1 = mp.quad(lambda t: mp.log(t) * mp.exp(f(t) - s), points)
    return i0 * mp.exp(s), i1 * mp.exp(s)


def beta_moments(k1, k2):
    """Integrals over 0 < p < 1 of p^k1 (1-p)^k2, of ln(p) times it and of ln(1-p) times it, for k1, k2 > -1.
    The integral is split at 1/2. A half whose endpoint exponent is below 1/2 uses the substitution of
    power_integral there; the other halves are integrated directly, with a break point at the mode."""
    half = mp.mpf(1) / 2
    f = lambda p: k1 * mp.log(p) + k2 * mp.log1p(-p)
    mode = k1 / (k1 + k2) if k1 > 0 and k2 > 0 else half
    s = f(mode)

    def direct(lo, hi):
        points = [lo, mode, hi] if lo < mode < hi else [lo, hi]
        e = mp.exp(s)
        return [mp.quad(lambda p: h(p) * mp.exp(f(p) - s), points) * e
                for h in (lambda p: 1, mp.log, lambda p: mp.log1p(-p))]

    if k1 < half:
        # p^k1 times g(p) = (1-p)^k2 over (0, 1/2); ln(1-p) g(p) needs a third integral
        i0, i1 = power_integral(k1, lambda p: (1 - p) ** k2, half)
        i2 = mp.quad(lambda u: mp.log1p(-u ** (1 / (k1 + 1))) * (1 - u ** (1 / (k1 + 1))) ** k2,
                     [0, half ** (k1 + 1)]) / (k1 + 1)
        left = [i0, i1, i2]
    else:
        left = direct(0, half)
    if k2 < half:
        j0, j2 = power_integral(k2, lambda q: (1 - q) ** k1, half)
        j1 = mp.quad(lambda u: mp.log1p(-u ** (1 / (k2 + 1))) * (1 - u ** (1 / (k2 + 1))) ** k1,
                     [0, half ** (k2 + 1)]) / (k2 + 1)
        right = [j0, j1, j2]
    else:
        right = direct(half, 1)
    return tuple(a + b for a, b in zip(left, right))


def beta_factor(cache, u, v, s1, s2):
    """E[q^u (1-q)^v] for q ~ Beta(s1, s2), and its derivatives in ln s1 and ln s2, from the integrals alone."""
    def get(k1, k2):
        key = (k1, k2)
        if key not in cache:
            cache[key] = beta_moments(k1, k2)
        return cache[key]
    n0, n1, n2 = get(s1 - 1, s2 - 1)
    m0, m1, m2 = get(s1 + u - 1, s2 + v - 1)
    value = m0 / n0
    return value, s1 * (m1 / m0 - n1 / n0), s2 * (m2 / m0 - n2 / n0)


def route_two(case, z):
    mp.mp.dps = ROUTE_TWO_DIGITS
    z = [mp.mpf(v) for v in z]
    rows = pooled(case)
    W = mp.fsum(r[3] for r in rows)
    total = mp.mpf(0)
    score = [mp.mpf(0)] * 4
    cache = {}
    if case["model"] == "bgnbd":
        r, alpha, a, b = (mp.exp(v) for v in z)
        gm = {}

        def gamma_factor(x, s):
            """E[lambda^x e^(-lambda s)] for lambda ~ Gamma(r, rate alpha), and its derivatives in ln r, ln alpha."""
            for k in (r - 1, r + x - 1):
                if k not in gm:
                    gm[k] = gamma_moments(k)
            n0, n1 = gm[r - 1]
            m0, m1 = gm[r + x - 1]
            value = mp.exp(r * mp.log(alpha) - (r + x) * mp.log(alpha + s)) * m0 / n0
            d_r = r * (mp.log(alpha) - mp.log(alpha + s) + m1 / m0 - n1 / n0)
            d_alpha = alpha * (r / alpha - (r + x) / (alpha + s))
            return value, d_r, d_alpha

        for x, tx, t, w in rows:
            if w == 0:
                continue
            parts = [(gamma_factor(x, exact(t)), beta_factor(cache, 0, x, a, b))]
            if x > 0:
                parts.append((gamma_factor(x, exact(tx)), beta_factor(cache, 1, x - 1, a, b)))
            L = mp.fsum(g[0] * q[0] for g, q in parts)
            dL = [mp.fsum(g[0] * q[0] * d for g, q in parts for d in [(g[1], g[2], q[1], q[2])[j]]) for j in range(4)]
            total += w * mp.log(L)
            for j in range(4):
                score[j] += w * dL[j] / L
    else:
        al, be, ga, de = (mp.exp(v) for v in z)
        for n, tx, x, w in rows:
            if w == 0:
                continue
            parts = [(beta_factor(cache, x, n - x, al, be), beta_factor(cache, 0, n, ga, de))]
            parts += [(beta_factor(cache, x, tx - x + i, al, be), beta_factor(cache, 1, tx + i, ga, de))
                      for i in range(n - tx)]
            L = mp.fsum(p[0] * q[0] for p, q in parts)
            dL = [mp.fsum(p[0] * q[0] * (p[1], p[2], q[1], q[2])[j] for p, q in parts) for j in range(4)]
            total += w * mp.log(L)
            for j in range(4):
                score[j] += w * dL[j] / L
    return total / W, [s / W for s in score]


# ------------------------------------------------------------------------------------------------------ key


def cholesky_pivots(h):
    n = h.rows
    lower = mp.matrix(n, n)
    pivots = []
    for i in range(n):
        for j in range(i + 1):
            v = h[i, j] - mp.fsum(lower[i, k] * lower[j, k] for k in range(j))
            if i == j:
                pivots.append(v)
                lower[i, i] = mp.sqrt(v)
            else:
                lower[i, j] = v / lower[j, j]
    return pivots


def solve_or_report(case):
    try:
        return solve(case)
    except SystemExit as failure:
        return {"failure": str(failure)}


def solve(case):
    one = route_one(case)
    mean_two, score_two = route_two(case, one["z"])
    mp.mp.dps = ROUTE_ONE_DIGITS
    mean_one = -one["cost"]
    agreement = abs(mean_two - mean_one) / abs(mean_one)
    score_size = max(abs(v) for v in score_two) / (1 + abs(mean_one))
    if agreement > AGREEMENT or score_size > SCORE_LIMIT:
        raise SystemExit(f"{case['id']}: routes disagree: likelihood {mp.nstr(agreement, 3)}, score {mp.nstr(score_size, 3)}")
    W = mp.fsum(exact(r[3]) for r in case["histories"])
    local = []
    for cost, z, hessian, eigen in one["others"]:
        mean_two_local, score_two_local = route_two(case, z)
        mp.mp.dps = ROUTE_ONE_DIGITS
        if (abs(mean_two_local + cost) / abs(cost) > AGREEMENT
                or max(abs(v) for v in score_two_local) / (1 + abs(cost)) > SCORE_LIMIT):
            raise SystemExit(f"{case['id']}: routes disagree at a local maximum")
        window_local = mp.mpf("1e-9") * (1 + abs(cost))
        local.append({"log_parameters": [float(v) for v in z], "mean_log_likelihood": float(-cost),
                      "log_likelihood": float(-cost * W),
                      "log_parameters_absolute": float(mp.sqrt(2 * window_local / min(eigen))),
                      "log_likelihood_absolute": float(window_local * W)})
    h = one["hessian"]
    inverse = h ** -1
    smallest = min(one["eigen"])
    window = mp.mpf("1e-9") * (1 + abs(mean_one))
    names = NAMES[case["model"]]
    total_pivots = [p * W for p in cholesky_pivots(h)]
    covariance = [[float(inverse[i, j] / W) for j in range(4)] for i in range(4)]
    if not all(math.isfinite(v) for row in covariance for v in row):
        covariance = None  # the inverse of a tiny total information is outside the binary64 range
    return {
        "id": case["id"],
        "maximum": {**{n: float(mp.exp(v)) for n, v in zip(names, one["z"])},
                    "log_parameters": [float(v) for v in one["z"]],
                    "mean_log_likelihood": float(mean_one), "log_likelihood": float(mean_one * W),
                    "log_likelihood_digits": mp.nstr(mean_one * W, 40)},
        "total_weight": float(W),
        "other_local_maxima": local,
        "cost_hessian_log": [[float(h[i, j]) for j in range(4)] for i in range(4)],
        "cost_hessian_eigenvalues_log": [float(v) for v in sorted(one["eigen"])],
        "total_information_pivots": [float(p) for p in total_pivots],
        "log_covariance": covariance,
        "tolerance": {"cost_window": float(window),
                      "log_parameters_absolute": float(mp.sqrt(2 * window / smallest)),
                      "log_likelihood_absolute": float(window * W)},
        "routes": {"likelihood_disagreement": mp.nstr(agreement, 3), "route_two_score": mp.nstr(score_size, 3),
                   "starts": one["starts"], "starts_at_maximum": one["starts_at_maximum"],
                   "stationary_points": one["stationary_points"]},
    }


def near_max_case(model, base_case, key):
    """The pooled histories with every count times one factor, chosen so that the total log likelihood is about
    0.75 times the largest finite number."""
    factor = float(f"{0.75 * sys.float_info.max / abs(key['maximum']['log_likelihood']):.3g}")
    rows = [r[:3] + [r[3] * factor] for r in base_case["histories"]]
    return {"id": f"{model}-A-near_max_total", "model": model, "family": "near_max_total", "histories": rows}


def refuse(path):
    if path.exists():
        sys.exit(f"{path} exists; write to a new folder and compare")


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json"):
        refuse(folder / name)
    all_cases = cases()
    with Pool(WORKERS) as pool:
        keys = pool.map(solve_or_report, all_cases)
    failures = [k["failure"] for k in keys if "failure" in k]
    if failures:
        sys.exit("no key written:\n" + "\n".join(failures))
    extra = []
    for model in ("bgnbd", "bgbb"):
        i = next(i for i, c in enumerate(all_cases) if c["id"] == f"{model}-A-counts")
        extra.append(near_max_case(model, all_cases[i], keys[i]))
    with Pool(WORKERS) as pool:
        more = pool.map(solve_or_report, extra)
    failures = [k["failure"] for k in more if "failure" in k]
    if failures:
        sys.exit("no key written:\n" + "\n".join(failures))
    keys += more
    all_cases += extra
    for c, k in zip(all_cases, keys):
        print(json.dumps({"id": c["id"], "rows": len(c["histories"]), **k["routes"],
                          "log_parameters_tolerance": k["tolerance"]["log_parameters_absolute"]}), file=sys.stderr)
    (folder / "inputs.json").write_text(json.dumps({"schema": 1, "cases": all_cases}, indent=1, allow_nan=False) + "\n")
    (folder / "expected.json").write_text(json.dumps({"schema": 1, "cases": keys}, indent=1, allow_nan=False) + "\n")


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    script = Path(__file__).resolve()
    expected = json.loads((folder / "expected.json").read_text())["cases"]
    worst = max(expected, key=lambda k: float(k["routes"]["likelihood_disagreement"]))
    worst_score = max(expected, key=lambda k: float(k["routes"]["route_two_score"]))
    manifest = {
        "schema": 1,
        "data_origin": "Synthetic histories from an integer-arithmetic weekly simulation; no customer data and no published numerical observations.",
        "models": ["Fader, Hardie and Lee (2005), Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.",
                   "Fader, Hardie and Shang (2010), Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580."],
        "generator": {"path": "tools/reference/weighted_fits/generate.py", "sha256": hashlib.sha256(script.read_bytes()).hexdigest()},
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__},
        "mpmath_backend": mp.libmp.BACKEND,
        "route_one": f"closed forms with log-gamma at {ROUTE_ONE_DIGITS} digits, maximum by Newton's method on the score from numerical differentiation",
        "route_two": f"numerical integration over the mixing densities at {ROUTE_TWO_DIGITS} digits, likelihood and score at route one's maximum",
        "route_agreement": "likelihood relative 1e-30 or better and route two's score below 1e-25 times (1 + |mean log likelihood|) for every case",
        "max_likelihood_disagreement": {"case": worst["id"], "relative": worst["routes"]["likelihood_disagreement"]},
        "max_route_two_score": {"case": worst_score["id"], "relative": worst_score["routes"]["route_two_score"]},
        "case_count": len(expected),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in sorted(folder.iterdir()) if p.is_file() and p.name != "manifest.json"},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    command, folder = sys.argv[1], sys.argv[2]
    (generate if command == "generate" else seal)(folder)
