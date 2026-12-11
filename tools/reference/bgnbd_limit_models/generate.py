# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the limit models and the status of a BG/NBD fit.

Model: Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy Way: An
Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098. A history
`(x, tx, T)` has the likelihood `G(x, T) M(0, x) + [x > 0] G(x, tx) M(1, x - 1)`, where `G(x, t)` is the mean of
`lambda^x e^(-lambda t)` over the purchase rates and `M(i, j)` the mean of `p^i (1 - p)^j` over the dropout
probabilities (derived in the module documentation of `bgnbd`, "The limit models"). A limit model replaces the
gamma law of the rates by one common rate `mu` and/or the beta law of the dropout probabilities by one of four
simpler laws: one common probability `m`, a share `m` of customers with `p = 1` and the rest with `p = 0`
("polarized"), `p = 0` for everyone ("never") or `p = 1` for everyone ("immediate"). Coordinates: `ln r` and
`ln alpha` for gamma rates, `ln mu` for a common rate, `ln a` and `ln b` for beta dropout, and the log odds
`l = ln(m / (1 - m))` for a common or polarized probability.

The key has four parts.

1. Likelihoods. One history at one point of one limit model. Route one is the closed form of the limit law at 80
   digits. Route two is the full model's likelihood, with log-gamma functions, at a point of the full
   model that tends to the limit as a concentration `c` grows: `r = c`, `alpha = c / mu` for a common rate;
   `a = m c`, `b = (1 - m) c` for a common probability; `a = m / c`, `b = (1 - m) / c` for a polarized one;
   `a = 1 / c`, `b = 1` for never and `a = 1`, `b = 1 / c` for immediate dropout. At `c = 10^k` and `10^(k + 10)`
   route two must close in on route one (or agree with it to 1e-45 at both, where the history does not depend on the
   limit), and at `10^(k + 10)` agree with it to 1e-25 in absolute value; `k` starts at 30 and doubles until that
   holds, at `120 + k` digits, because where one branch of the likelihood is far smaller than the other the full
   model reaches the limit only once `1 / c` is far smaller still. A history with zero probability under the limit
   (immediate dropout and `x >= 2`) is keyed as such: route two must fall by more than 20 between the two
   concentrations.
2. Derivatives. The score and the Hessian of the weighted mean log likelihood of the full model in
   `(ln r, ln alpha, ln a, ln b)` at given points. Route one is the closed form of the module documentation
   ("The status of a fit"), written out here again at 50 digits. Route two is mpmath's numerical differentiation of
   the closed-form log likelihood with log-gamma functions at 50 digits, a function that shares no code with route
   one. They must agree to 1e-20 times (1 + the largest entry).
3. Limit-model maxima. For each synthetic base and each limit model that gives the base a positive likelihood, the
   largest weighted mean log likelihood of the model. Route one: a float Nelder-Mead search from several starts,
   in binary64, then Newton's method at 50 digits on the score from numerical differentiation of the closed form; the case
   needs a stationary point with a negative definite Hessian, the same point from every start that reaches one,
   and every coordinate at least 1 inside the range of the crate's search for that model (`[-12, 16]` for `ln r`,
   `ln alpha`, `ln a`, `ln b`, and `[-28, 28]` for `ln mu` and `l`). A model whose search runs to the edge of that
   range is keyed as "edge" with no value. Route two writes each gamma or beta factor as a ratio of two integrals
   over the mixing density and integrates them at 40 digits (the integrals of `tools/reference/weighted_fits`);
   at route one's point it must give the same mean log likelihood to 1e-30 relative and a score below 1e-25 times
   (1 + |mean|).
4. Status. For each base, the highest finite value `F` of the full model inside the crate's box `[-12, 16]^4` and
   whether it is an interior maximum, from a float Nelder-Mead search clamped to the box from 12 fixed starts and
   from one start on the wall nearest each keyed limit maximum of part 3 (`limit_starts`), and a Newton polish at
   50 digits on the coordinates that are not on a wall (a step that carries a coordinate out of the box puts it on
   that wall; a wall coordinate must have a score pointing out of the box); and `L`, the highest limit maximum of part 3. The starts near the limits find the highest values on the
   walls toward a limit, which can lie above every interior point and then make the base a tie. The label follows the rule "the highest
   likelihood wins, limit models included": `L > F` gives the limit (its dropout limit when two hold), otherwise an
   interior `F` gives the interior maximum. A base without a counted history with `x >= 3`, or with `x = 2` and
   `tx < T`, is "not identified": its likelihood depends on `a` and `b` only through `a / b` (derived in the module
   documentation of `bgnbd`, "The status of a fit").
   A base is used only when `|L - F|` exceeds 1e-7 times (1 + |F|), so that the label does not rest on a tie, and
   a base whose `F` lies on a wall above every limit is not used.

The bases are small synthetic customer bases from weekly simulations with integer arithmetic only (Python's
integer random draws compared with whole numbers), pooled into integer weights, and invented single histories.
Each JSON float is used at its exact binary64 value. The script reads no Rust code and no output of the crate.

    python3 tools/reference/bgnbd_limit_models/generate.py generate DIR
    python3 tools/reference/bgnbd_limit_models/generate.py seal DIR

"generate" writes inputs.json and expected.json; "seal" writes manifest.json with the SHA-256 of every other file in
DIR, of this script and of the generator it imports. Neither replaces an existing file.
"""

import hashlib
import importlib.util
import json
import math
import platform
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
WEIGHTED = HERE.parent / "weighted_fits" / "generate.py"
WORKERS = 3
DIGITS = 50
LIKELIHOOD_DIGITS = 80
APPROACH_DIGITS = 120
APPROACH_EXPONENT = 30
INTEGRAL_DIGITS = 40
BOX = (-12.0, 16.0)
ODDS = (-28.0, 28.0)


def load(path, name):
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wf = load(WEIGHTED, "weighted_fits_generate")
exact = wf.exact

FAMILIES = [
    ("gamma", "never"), ("gamma", "common"), ("gamma", "polarized"), ("gamma", "immediate"),
    ("common", "beta"), ("common", "never"), ("common", "common"), ("common", "polarized"), ("common", "immediate"),
]
DIMENSION = {"gamma": 2, "common": 1, "beta": 2, "never": 0, "immediate": 0}
LIMIT_NAME = {"never": "NoDropout", "common": "CommonDropout", "polarized": "PolarizedDropout",
              "immediate": "ImmediateDropout", "beta": "CommonPurchaseRate"}


def name(family):
    return f"{family[0]}/{family[1]}"


def ranges(family):
    """The range of each coordinate of the crate's search for the model."""
    out = [BOX, BOX] if family[0] == "gamma" else [ODDS]
    if family[1] == "beta":
        out += [BOX, BOX]
    elif family[1] in ("common", "polarized"):
        out += [ODDS]
    return out


# ------------------------------------------------------------------------------------------------ route one: laws


def odds_to_logs(l):
    """ln m and ln(1 - m) for the log odds l."""
    return -mp.log1p(mp.exp(-l)), -mp.log1p(mp.exp(l))


def log_purchase(law, th, x, t):
    if law == "gamma":
        r, alpha = mp.exp(th[0]), mp.exp(th[1])
        return mp.loggamma(r + x) - mp.loggamma(r) + r * th[1] - (r + x) * mp.log(alpha + t)
    mu = mp.exp(th[0])
    return x * th[0] - mu * t


def lbeta(u, v):
    return mp.loggamma(u) + mp.loggamma(v) - mp.loggamma(u + v)


def log_loss(law, th, x):
    """(ln M(0, x), ln M(1, x - 1)); None stands for a probability of zero."""
    if law == "beta":
        a, b = mp.exp(th[0]), mp.exp(th[1])
        first = lbeta(a, b + x) - lbeta(a, b)
        second = lbeta(a + 1, b + x - 1) - lbeta(a, b) if x > 0 else None
        return first, second
    if law == "common":
        lm, lq = odds_to_logs(th[0])
        return (x * lq, lm + (x - 1) * lq) if x > 0 else (mp.mpf(0), None)
    if law == "polarized":
        lm, lq = odds_to_logs(th[0])
        return {0: (mp.mpf(0), None), 1: (lq, lm)}.get(x, (lq, None))
    if law == "never":
        return mp.mpf(0), None
    return {0: (mp.mpf(0), None), 1: (None, mp.mpf(0))}.get(x, (None, None))


def split(family, theta):
    k = DIMENSION[family[0]]
    return theta[:k], theta[k:]


def log_row(family, theta, x, tx, t):
    """The log likelihood of one history; None for a probability of zero."""
    pt, lt = split(family, theta)
    m0, m1 = log_loss(family[1], lt, x)
    terms = []
    if m0 is not None:
        terms.append(log_purchase(family[0], pt, x, t) + m0)
    if m1 is not None:
        terms.append(log_purchase(family[0], pt, x, tx) + m1)
    if not terms:
        return None
    top = max(terms)
    return top + mp.log(mp.fsum(mp.exp(v - top) for v in terms))


def magnitude(family, theta, x, tx, t):
    """The sum of the absolute values of the additive terms of the log likelihood of one history, branch by branch:
    the scale against which the rounding of a binary64 evaluation is measured."""
    pt, lt = split(family, theta)
    total = mp.mpf(0)
    for time in (t, tx) if x > 0 else (t,):
        if family[0] == "gamma":
            r, alpha = mp.exp(pt[0]), mp.exp(pt[1])
            total += abs(mp.loggamma(r + x)) + abs(mp.loggamma(r)) + abs(r * pt[1]) + abs((r + x) * mp.log(alpha + time))
        else:
            total += abs(x * pt[0]) + mp.exp(pt[0]) * time
    if family[1] == "beta":
        a, b = mp.exp(lt[0]), mp.exp(lt[1])
        total += sum(abs(mp.loggamma(v)) for v in (a, b, a + b, b + x, a + b + x))
        if x > 0:
            total += abs(lt[0]) + abs(mp.log(b + x - 1))
    elif family[1] in ("common", "polarized"):
        total += (x + 1) * (abs(lt[0]) + 1)
    return total


def mean_ll(family, theta, rows):
    total, weight = mp.mpf(0), mp.mpf(0)
    for x, tx, t, w in rows:
        v = log_row(family, theta, x, tx, t)
        if v is None:
            return None
        total += w * v
        weight += w
    return total / weight


# ------------------------------------------------------------------------------------------------ part 1


def approach_point(family, theta, c):
    """A point (ln r, ln alpha, ln a, ln b) of the full model that tends to the limit point as c grows."""
    pt, lt = split(family, theta)
    if family[0] == "gamma":
        z = [pt[0], pt[1]]
    else:
        z = [mp.log(c), mp.log(c) - pt[0]]
    law = family[1]
    if law == "beta":
        z += [lt[0], lt[1]]
    elif law in ("common", "polarized"):
        lm, lq = odds_to_logs(lt[0])
        s = mp.log(c) if law == "common" else -mp.log(c)
        z += [lm + s, lq + s]
    elif law == "never":
        z += [-mp.log(c), mp.mpf(0)]
    else:
        z += [mp.mpf(0), -mp.log(c)]
    return z


def full_row(z, x, tx, t):
    return wf.ll_bgnbd(z, [[x, tx, t, mp.mpf(1)]])


LIKELIHOOD_HISTORIES = [
    (0, 0.0, 10.0), (1, 3.0, 10.0), (1, 10.0, 10.0), (1, 0.0, 5.0), (2, 4.0, 9.0), (3, 0.0, 2.0),
    (5, 7.5, 12.0), (30, 29.0, 31.0), (600, 400.0, 520.0),
]
LIKELIHOOD_POINTS = {
    "gamma": [(-0.5, 1.25), (2.0, 3.5), (15.0, 16.5), (-11.5, -10.0)],
    "common": [(-1.5,), (0.75,), (-20.0,), (2.0,)],
    "beta": [(-0.25, 1.0), (-11.75, 15.5), (13.0, 14.5), (2.0, -11.0)],
    "common_odds": [(-1.0,), (0.5,), (-25.0,), (24.0,)],
}


def likelihood_cases():
    cases = []
    for family in FAMILIES:
        ppoints = LIKELIHOOD_POINTS[family[0]]
        law = family[1]
        lpoints = LIKELIHOOD_POINTS["beta"] if law == "beta" else (
            LIKELIHOOD_POINTS["common_odds"] if law in ("common", "polarized") else [()])
        for i, (x, tx, t) in enumerate(LIKELIHOOD_HISTORIES):
            for j, pp in enumerate(ppoints):
                lp = lpoints[(i + j) % len(lpoints)]
                cases.append({"family": name(family), "history": [x, tx, t], "theta": list(pp) + list(lp)})
    return cases


def likelihood_key(case):
    family = tuple(case["family"].split("/"))
    x, tx, t = case["history"]
    theta = [exact(v) for v in case["theta"]]
    mp.mp.dps = LIKELIHOOD_DIGITS
    one = log_row(family, theta, x, exact(tx), exact(t))
    k = APPROACH_EXPONENT
    while True:
        mp.mp.dps = APPROACH_DIGITS + k
        two = [full_row(approach_point(family, theta, mp.mpf(10) ** e), x, exact(tx), exact(t)) for e in (k, k + 10)]
        if one is None:
            if two[1] < two[0] - 20:
                return {"zero": True, "concentration_exponent": k}
        else:
            gaps = [abs(v - one) for v in two]
            # Closing in, or already equal to 1e-45 where the history does not depend on the limit.
            if (gaps[1] < gaps[0] or gaps[1] < mp.mpf("1e-45")) and gaps[1] < mp.mpf("1e-25"):
                mp.mp.dps = DIGITS
                return {"zero": False, "log_likelihood": mp.nstr(one, 40), "route_two_gap": mp.nstr(gaps[1], 3),
                        "concentration_exponent": k,
                        "magnitude": mp.nstr(magnitude(family, theta, x, exact(tx), exact(t)), 6)}
        if k >= 4000:
            raise RuntimeError(f"{case}: route two does not close in on route one: {two}")
        k *= 2


# ------------------------------------------------------------------------------------------------ part 2


def closed_derivatives(z, rows):
    """Route one: the closed form of the module documentation, at the current precision."""
    r, alpha, a, b = (mp.exp(v) for v in z)
    s = a + b
    W = mp.fsum(w for *_, w in rows)
    g = [mp.mpf(0)] * 4
    H = [[mp.mpf(0)] * 4 for _ in range(4)]

    def purchase(x, t):
        lg = mp.log1p(t / alpha)
        r1 = mp.fsum(r / (r + j) for j in range(x))
        r2 = mp.fsum(r * j / (r + j) ** 2 for j in range(x))
        return [r1 - r * lg, (r * t - x * alpha) / (alpha + t), r2 - r * lg, r * t / (alpha + t),
                -(r + x) * alpha * t / (alpha + t) ** 2]

    for x, tx, t, w in rows:
        p1 = purchase(x, t)
        if x == 0:
            gi = [p1[0], p1[1], 0, 0]
            Hi = [[p1[2], p1[3], 0, 0], [p1[3], p1[4], 0, 0], [0] * 4, [0] * 4]
        else:
            p2 = purchase(x, tx)
            js = range(x)
            m0 = [-a * mp.fsum(1 / (s + j) for j in js),
                  a * b * mp.fsum(1 / ((b + j) * (s + j)) for j in js),
                  -a * mp.fsum((b + j) / (s + j) ** 2 for j in js),
                  a * b * mp.fsum(1 / (s + j) ** 2 for j in js),
                  a * b * mp.fsum((j * (a + j) - b * b) / ((b + j) ** 2 * (s + j) ** 2) for j in js)]
            ks, c = range(x - 1), a + 1
            q = a * b / s ** 2
            m1 = [b / s - a * mp.fsum(1 / (s + 1 + j) for j in ks),
                  -b / s + b * c * mp.fsum(1 / ((b + j) * (s + 1 + j)) for j in ks),
                  -q - a * mp.fsum((b + 1 + j) / (s + 1 + j) ** 2 for j in ks),
                  q + a * b * mp.fsum(1 / (s + 1 + j) ** 2 for j in ks),
                  -q + b * c * mp.fsum((j * (c + j) - b * b) / ((b + j) ** 2 * (s + 1 + j) ** 2) for j in ks)]
            g1, g2 = [p1[0], p1[1], m0[0], m0[1]], [p2[0], p2[1], m1[0], m1[1]]

            def block(p, m):
                return [[p[2], p[3], 0, 0], [p[3], p[4], 0, 0], [0, 0, m[2], m[3]], [0, 0, m[3], m[4]]]

            h1, h2 = block(p1, m0), block(p2, m1)
            delta = mp.log(a) - mp.log(b + x - 1) + (r + x) * mp.log1p((t - tx) / (alpha + tx))
            w1, w2 = 1 / (1 + mp.exp(delta)), 1 / (1 + mp.exp(-delta))
            d = [gi - gj for gi, gj in zip(g1, g2)]
            gi = [w1 * u + w2 * v for u, v in zip(g1, g2)]
            Hi = [[w1 * h1[i][j] + w2 * h2[i][j] + w1 * w2 * d[i] * d[j] for j in range(4)] for i in range(4)]
        for i in range(4):
            g[i] += w * gi[i]
            for j in range(4):
                H[i][j] += w * Hi[i][j]
    return [v / W for v in g], [[v / W for v in row] for row in H]


DERIVATIVE_POINTS = [
    (0.25, 2.5, -0.3, 1.0),
    (-1.5, 0.75, 1.5, 2.25),
    (15.0, 16.5, -0.5, 1.25),
    (0.5, 3.0, -11.99995, 15.99995),
    (1.0, 2.0, 14.0, 15.5),
    (-0.75, 1.5, 2.5, -11.5),
    (-11.9, -10.5, 0.0, 0.0),
]


def derivative_key(case):
    mp.mp.dps = DIGITS
    rows = [[x, exact(tx), exact(t), exact(w)] for x, tx, t, w in case["histories"]]
    z = [exact(v) for v in case["z"]]
    g1, h1 = closed_derivatives(z, rows)
    cost = lambda *v: wf.ll_bgnbd(v, rows)
    g2, h2 = wf.derivatives(cost, z)
    scale = 1 + max(max(abs(v) for v in g1), max(abs(v) for row in h1 for v in row))
    gap = max(max(abs(g1[i] - g2[i]) for i in range(4)),
              max(abs(h1[i][j] - h2[i, j]) for i in range(4) for j in range(4)))
    if gap > mp.mpf("1e-20") * scale:
        raise RuntimeError(f"{case['id']}: the two routes of the derivatives differ by {mp.nstr(gap, 5)}")
    return {"score": [mp.nstr(v, 30) for v in g1], "hessian": [[mp.nstr(v, 30) for v in row] for row in h1],
            "route_gap": mp.nstr(gap / scale, 3)}


# ------------------------------------------------------------------------------------------------ bases


def pooled(histories):
    counts = {}
    for h in histories:
        counts[h] = counts.get(h, 0) + 1
    return [[x, float(tx), float(t), float(c)] for (x, tx, t), c in sorted(counts.items())]


def simulate(seed, customers, kind):
    """Weekly purchases with integer draws only. `model`: each customer buys in a week with probability q / 1000
    and drops out after a purchase with probability p / 1000, q and p from integer classes. `regular`: one purchase
    every k weeks, k from 3 to 5, from a random first week, with dropout as in `model`. `loyal`: as `model` with
    p = 0. `common`: one q and one p for every customer. `polarized`: one q; each customer drops out at the first
    repeat purchase with probability 300 / 1000 and otherwise never. `steady`, `steady-common` and `steady-loyal`:
    one purchase every 4 weeks from a random first week over 104, 130 or 156 weeks, so that every customer buys at
    the same steady rate, with dropout after a purchase with probability p / 4000, p from the classes of `model`
    (`steady`), with p / 1000 = 30 / 1000 for every customer (`steady-common`), or never (`steady-loyal`); their
    times are in hours (168 per week)."""
    rng = random.Random(seed)
    out = []
    for _ in range(customers):
        if kind.startswith("steady"):
            weeks = rng.choice((104, 130, 156))
            p = {"steady": rng.choice((40, 100, 200, 350, 600)) // 4, "steady-common": 30, "steady-loyal": 0}[kind]
            x = tx = 0
            for week in range(rng.randrange(1, 4), weeks + 1, 4):
                x, tx = x + 1, week
                if rng.randrange(1000) < p:
                    break
            out.append((x, 168 * tx, 168 * weeks))
            continue
        weeks = rng.choice((26, 39, 52))
        if kind == "common":
            q, p = 200, 250
        elif kind == "polarized":
            q, p = 150, 1000 if rng.randrange(1000) < 300 else 0
        else:
            q = rng.choice((15, 30, 60, 120, 250))
            p = 0 if kind == "loyal" else rng.choice((40, 100, 200, 350, 600))
        x = tx = 0
        if kind == "regular":
            k, start = rng.choice((3, 4, 5)), rng.randrange(1, 4)
            for week in range(start, weeks + 1, k):
                x, tx = x + 1, week
                if rng.randrange(1000) < p // 4:
                    break
        else:
            for week in range(1, weeks + 1):
                if rng.randrange(1000) < q:
                    x, tx = x + 1, week
                    if rng.randrange(1000) < p:
                        break
        out.append((x, tx, weeks))
    return pooled(out)


BASES = [
    ("model-1", 1, 40, "model"), ("model-2", 2, 60, "model"), ("model-3", 3, 50, "model"),
    ("model-4", 4, 80, "model"), ("model-5", 5, 45, "model"), ("model-6", 6, 70, "model"),
    ("regular-1", 11, 40, "regular"), ("regular-2", 12, 60, "regular"),
    ("loyal-1", 21, 50, "loyal"), ("loyal-2", 22, 70, "loyal"),
    ("common-1", 31, 80, "common"), ("common-2", 32, 120, "common"),
    ("polarized-1", 41, 80, "polarized"), ("polarized-2", 42, 120, "polarized"),
]
SINGLES = [("single-2-8-12", [[2, 8.0, 12.0, 1.0]]), ("single-40-50-52", [[40, 50.0, 52.0, 1.0]]),
           ("single-1-1-2", [[1, 1.0, 2.0, 1.0]])]
# Bases of steady buyers in hours, added after the others so that the earlier bases keep their places. Their
# likelihood is highest at one common purchase rate. The full model in the box reaches it only to `alpha` at e^16,
# which leaves a gap of about (x - (x - mu T)^2) / (2 r) in a history's log likelihood, with mu the common rate and
# r = mu e^16 (derived here, to first order in 1 / r: the second cumulant of the gamma law, mu^2 / r, enters the log
# of the mean of lambda^x e^(-lambda T) with that factor); for a steady buyer with x near mu T that is about
# T / (2 e^16), so in hours a limit model wins by a clear margin. The seed of `steady-common-1` was chosen among 52 to 65 as the first whose drawn dropouts show no
# spread (the beta law of the dropout probabilities runs to the edge of its range), so that one dropout probability
# fits best.
STEADY = [("steady-1", 51, 60, "steady"), ("steady-common-1", 55, 60, "steady-common"),
          ("steady-loyal-1", 53, 60, "steady-loyal")]


def bases():
    out = [{"id": i, "histories": simulate(seed, n, kind)} for i, seed, n, kind in BASES]
    out += [{"id": i, "histories": h} for i, h in SINGLES]
    out += [{"id": i, "histories": simulate(seed, n, kind)} for i, seed, n, kind in STEADY]
    return out


# ------------------------------------------------------------------------------------------------ part 3


def float_row(family, theta, x, tx, t):
    """The log likelihood of one history in float arithmetic, for the starting search only; None for zero."""
    k = DIMENSION[family[0]]
    pt, lt = theta[:k], theta[k:]

    def purchase(time):
        if family[0] == "gamma":
            r, alpha = math.exp(pt[0]), math.exp(pt[1])
            return math.lgamma(r + x) - math.lgamma(r) + r * pt[1] - (r + x) * math.log(alpha + time)
        return x * pt[0] - math.exp(pt[0]) * time

    law = family[1]
    if law == "beta":
        a, b = math.exp(lt[0]), math.exp(lt[1])
        lb = lambda u, v: math.lgamma(u) + math.lgamma(v) - math.lgamma(u + v)
        m0 = lb(a, b + x) - lb(a, b)
        m1 = lb(a + 1, b + x - 1) - lb(a, b) if x > 0 else None
    elif law in ("common", "polarized"):
        lm, lq = -math.log1p(math.exp(-lt[0])), -math.log1p(math.exp(lt[0]))
        if law == "common":
            m0, m1 = (x * lq, lm + (x - 1) * lq) if x > 0 else (0.0, None)
        else:
            m0, m1 = {0: (0.0, None), 1: (lq, lm)}.get(x, (lq, None))
    elif law == "never":
        m0, m1 = 0.0, None
    else:
        m0, m1 = {0: (0.0, None), 1: (None, 0.0)}.get(x, (None, None))
    terms = []
    if m0 is not None:
        terms.append(purchase(t) + m0)
    if m1 is not None:
        terms.append(purchase(tx) + m1)
    if not terms:
        return None
    top = max(terms)
    return top + math.log(sum(math.exp(v - top) for v in terms))


def float_mean(family, rows):
    """Minus the mean log likelihood of the model in float arithmetic, for the starting search only."""
    fl = [(x, float(tx), float(t), float(w)) for x, tx, t, w in rows]
    W = sum(r[3] for r in fl)

    def cost(theta):
        try:
            total = 0.0
            for x, tx, t, w in fl:
                v = float_row(family, theta, x, tx, t)
                if v is None:
                    return 1e100
                total += w * v
            total /= W
            return -total if math.isfinite(total) else 1e100
        except (OverflowError, ValueError, ZeroDivisionError):
            return 1e100
    return cost


def model_starts(family, rows):
    ts = sorted(t for _, _, t, _ in rows)
    med = ts[len(ts) // 2]
    xs = sum(x * w for x, _, _, w in rows) / sum(w for *_, w in rows)
    rate = math.log(max(xs, 0.05) / med)
    out = []
    for z in ([0.0, math.log(med), 0.7, 1.4], [1.5, math.log(med) + 1, -0.5, 2.0], [-1.0, math.log(med / 4), 1.5, 0.5]):
        th = [z[0], z[1]] if family[0] == "gamma" else [rate]
        if family[1] == "beta":
            th += [z[2], z[3]]
        elif family[1] in ("common", "polarized"):
            th += [z[2] - z[3]]
        out.append(th)
    return out


def newton(cost, theta, iterations=40):
    """Newton's method on the score of `cost` (a function of the coordinates) by numerical differentiation; None
    when it does not converge, leaves the coordinates' range by more than 5 or meets a singular Hessian."""
    for _ in range(iterations):
        g, h = wf.derivatives(cost, theta)
        try:
            step = mp.lu_solve(h, g)
        except ZeroDivisionError:
            return None
        theta = [v - step[i] for i, v in enumerate(theta)]
        if max(abs(v) for v in step) < mp.mpf(10) ** -(DIGITS - 12):
            g, h = wf.derivatives(cost, theta)
            return theta, g, h
        if max(abs(v) for v in theta) > 33:
            return None
    return None


def integrated(family, theta, rows):
    """Route two: the mean log likelihood and its score from integrals over the mixing densities, at 40 digits."""
    mp.mp.dps = INTEGRAL_DIGITS
    pt, lt = split(family, [mp.mpf(v) for v in theta])
    gm, cache = {}, {}

    def purchase(x, t):
        if family[0] == "common":
            mu = mp.exp(pt[0])
            return mu ** x * mp.exp(-mu * t), [x - mu * t]
        r, alpha = mp.exp(pt[0]), mp.exp(pt[1])
        for k in (r - 1, r + x - 1):
            if k not in gm:
                gm[k] = wf.gamma_moments(k)
        n0, n1 = gm[r - 1]
        m0, m1 = gm[r + x - 1]
        value = mp.exp(r * pt[1] - (r + x) * mp.log(alpha + t)) * m0 / n0
        return value, [r * (pt[1] - mp.log(alpha + t) + m1 / m0 - n1 / n0), r - (r + x) * alpha / (alpha + t)]

    def loss(i, j):
        law = family[1]
        if law == "beta":
            v, da, db = wf.beta_factor(cache, i, j, mp.exp(lt[0]), mp.exp(lt[1]))
            return v, [da, db]
        if law == "never":
            return mp.mpf(int(i == 0)), []
        if law == "immediate":
            return mp.mpf(int(j == 0)), []
        m = 1 / (1 + mp.exp(-lt[0]))
        if law == "common":
            return m ** i * (1 - m) ** j, [i * (1 - m) - j * m]
        v = m * int(j == 0) + (1 - m) * int(i == 0)
        return v, [m * (1 - m) * (int(j == 0) - int(i == 0)) / v if v else mp.mpf(0)]

    total, W = mp.mpf(0), mp.mpf(0)
    score = None
    for x, tx, t, w in rows:
        parts = [(purchase(x, t), loss(0, x))]
        if x > 0:
            parts.append((purchase(x, tx), loss(1, x - 1)))
        L = mp.fsum(p[0] * q[0] for p, q in parts)
        dL = [mp.fsum(p[0] * q[0] * d for p, q in parts for d in [(p[1] + q[1])[k]])
              for k in range(len(parts[0][0][1] + parts[0][1][1]))]
        total += w * mp.log(L)
        W += w
        score = [w * v / L for v in dL] if score is None else [s + w * v / L for s, v in zip(score, dL)]
    return total / W, [s / W for s in score]


def limit_maximum(family, rows):
    """Route one and route two of part 3 for one model and one base."""
    mp.mp.dps = DIGITS
    cost = lambda *th: -mean_ll(family, list(th), rows)
    found = []
    # The float value at the end of each search whose Newton polish did not reach a maximum: such a search ran
    # toward an edge, and the model is keyed as "edge" unless its value there lies clearly below the maximum found.
    edges = []
    fl = float_mean(family, rows)
    for s in model_starts(family, rows):
        th0 = wf.nelder_mead(fl, s)
        mp.mp.dps = DIGITS
        # A float search that ends within 0.5 of the end of a coordinate's range has run toward an edge.
        if any(not (lo + 0.5 < v < hi - 0.5) for v, (lo, hi) in zip(th0, ranges(family))):
            edges.append(-fl(th0))
            continue
        res = newton(cost, [mp.mpf(v) for v in th0])
        if res is None or min(mp.eigsy(res[2])[0]) <= 0:
            edges.append(-fl(th0))
            continue
        th = res[0]
        found.append((th, -cost(*th)))
    if not found:
        return {"edge": True}
    found.sort(key=lambda f: -f[1])
    th, value = found[0]
    inside = all(lo + 1 <= v <= hi - 1 for v, (lo, hi) in zip(th, ranges(family)))
    if not inside or any(e > float(value) - 1e-9 * (1 + abs(float(value))) for e in edges):
        return {"edge": True}
    two, score = integrated(family, th, rows)
    mp.mp.dps = DIGITS
    if abs(two - value) > mp.mpf("1e-30") * abs(value) or (
            score and max(abs(v) for v in score) > mp.mpf("1e-25") * (1 + abs(value))):
        raise RuntimeError(f"{family}: route two disagrees: {mp.nstr(two - value, 5)}")
    return {"edge": False, "mean_log_likelihood": mp.nstr(value, 40), "theta": [mp.nstr(v, 25) for v in th]}


# ------------------------------------------------------------------------------------------------ part 4


def limit_starts(limits):
    """Starts of the full model at the wall of the box nearest each keyed limit maximum: the limit's own coordinates
    where the full model has them, and where the limit lets a pair of shapes run off, the pair placed on the wall so
    that it keeps the limit's ratio: `ln r - ln alpha = ln mu` with the larger of the two at 16 for one purchase rate,
    `ln a - ln b` equal to the log odds with the larger at 16 for one dropout probability and with the smaller at -12
    for polarized dropout, `ln a = -12` for no dropout and `ln b = -12` for immediate dropout. A coordinate that would
    leave the box is put on its wall."""
    lo, hi = BOX
    out = []
    for fam, key in limits.items():
        if key["edge"] or key.get("zero"):
            continue
        purchase, loss = fam.split("/")
        th = [float(v) for v in key["theta"]]
        if purchase == "gamma":
            rates, rest = th[:2], th[2:]
        else:
            m = th[0]
            rates, rest = ([hi + m, hi] if m <= 0 else [hi, hi - m]), th[1:]
        if loss == "beta":
            shapes = rest
        elif loss == "common":
            shapes = [hi + min(rest[0], 0), hi - max(rest[0], 0)]
        elif loss == "polarized":
            shapes = [lo + max(rest[0], 0), lo - min(rest[0], 0)]
        elif loss == "never":
            shapes = [lo, 1.0]
        else:
            shapes = [1.0, lo]
        out.append([min(max(v, lo), hi) for v in rates + shapes])
    return out


def finite_box_maximum(rows, limits=None):
    """The highest value of the full model in the box [-12, 16]^4, and whether it is an interior maximum. The searches
    start from 12 fixed points and from a point near each keyed limit maximum (`limit_starts`)."""
    mp.mp.dps = DIGITS
    fl_full = wf.float_cost("bgnbd", [[x, float(tx), float(t), float(w)] for x, tx, t, w in rows])
    lo, hi = BOX
    fl = lambda z: fl_full([min(max(v, lo), hi) for v in z])
    ts = sorted(t for _, _, t, _ in rows)
    med = float(ts[len(ts) // 2])
    starts = [[0.5, med / 2, 1.5, 3.0], [1.0, med, 2.0, 4.0], [0.2, med / 10, 0.8, 2.0], [2.0, med * 2, 3.0, 3.0]]
    starts = [[math.log(v) for v in s] for s in starts]
    starts += [[s[0] + 3, s[1] + 3, s[2], s[3]] for s in starts[:2]]
    starts += [[s[0], s[1], s[2] - 6, s[3] + 6] for s in starts[:2]]
    starts += [[s[0], s[1], s[2] + 6, s[3] + 6] for s in starts[:2]]
    starts += [[s[0] - 2, s[1] - 2, s[2] - 3, s[3] - 3] for s in starts[:2]]
    starts += limit_starts(limits or {})
    cost = lambda *z: -wf.ll_bgnbd(z, rows)
    best = None
    for s in starts:
        z0 = [min(max(v, lo), hi) for v in wf.nelder_mead(fl, s)]
        z = [mp.mpf(v) for v in z0]
        wall = [i for i, v in enumerate(z0) if v <= lo + 1e-3 or v >= hi - 1e-3]
        for i in wall:
            z[i] = mp.mpf(lo if z0[i] <= lo + 1e-3 else hi)
        free = [i for i in range(4) if i not in wall]
        ok = True
        for _ in range(60):
            if not free:
                break
            sub = lambda *v: cost(*[v[free.index(i)] if i in free else z[i] for i in range(4)])
            g, h = wf.derivatives(sub, [z[i] for i in free])
            step = mp.lu_solve(h, g)
            for k, i in enumerate(free):
                z[i] -= step[k]
            out = [i for i in free if not (lo < z[i] < hi)]
            if out:
                # A step that leaves the box puts each coordinate it carries out on the wall it crossed; the polish
                # goes on with the others, and the checks below decide whether the point is a maximum on the walls.
                for i in out:
                    z[i] = mp.mpf(lo if z[i] <= lo else hi)
                wall += out
                free = [i for i in free if i not in out]
                continue
            if max(abs(v) for v in step) < mp.mpf(10) ** -(DIGITS - 12):
                break
        else:
            ok = False
        if not ok:
            continue
        g, h = wf.derivatives(cost, z)
        if free:
            hf = mp.matrix([[h[i, j] for j in free] for i in free])
            if min(mp.eigsy(hf)[0]) <= 0:
                continue
        # Minus the score of the cost points out of the box at each wall coordinate.
        if any((g[i] >= 0) if z[i] == hi else (g[i] <= 0) for i in wall):
            continue
        value = -cost(*z)
        if best is None or value > best[0]:
            best = (value, not wall, z)
    return best


def status_key(base, limits):
    rows = [[x, exact(tx), exact(t), exact(w)] for x, tx, t, w in base["histories"]]
    if not any(w > 0 and (x >= 3 or (x == 2 and tx < t)) for x, tx, t, w in rows):
        return {"label": "NotIdentified"}
    best = None
    for fam, key in limits.items():
        if not key["edge"] and (best is None or mp.mpf(key["mean_log_likelihood"]) > best[1]):
            best = (fam, mp.mpf(key["mean_log_likelihood"]))
    finite = finite_box_maximum(rows, limits)
    if finite is None:
        return {"label": None, "reason": "no finite maximum found"}
    F, interior, z = finite
    margin = mp.mpf("1e-7") * (1 + abs(F))
    out = {"finite_mean_log_likelihood": mp.nstr(F, 40), "finite_interior": interior,
           "finite_z": [mp.nstr(v, 20) for v in z]}
    if best is not None and best[1] > F + margin:
        out.update(label="AtModelLimit", limit=LIMIT_NAME[best[0].split("/")[1]], kept=best[0],
                   kept_mean_log_likelihood=mp.nstr(best[1], 40))
    elif interior and (best is None or best[1] < F - margin):
        out.update(label="InteriorMaximum")
    else:
        out.update(label=None, reason="a tie, or a finite maximum on a wall")
    return out


def rows_of(base):
    return [[x, exact(tx), exact(t), exact(w)] for x, tx, t, w in base["histories"]]


def limit_key(task):
    base, family = task
    rows = rows_of(base)
    if family[1] == "immediate" and any(x >= 2 for x, *_ in rows):
        return {"edge": False, "zero": True}
    return {**limit_maximum(family, rows), "zero": False}


def base_status(task):
    base, limits = task
    usable = {k: v for k, v in limits.items() if not v.get("zero")}
    return status_key(base, usable)


# ------------------------------------------------------------------------------------------------ files


def refuse(path):
    if path.exists():
        raise SystemExit(f"{path} exists; this script does not replace a file")


def derivative_cases(all_bases):
    cases = []
    for base in all_bases[:6] + all_bases[6:8]:
        for k, z in enumerate(DERIVATIVE_POINTS):
            cases.append({"id": f"{base['id']}-point-{k}", "histories": base["histories"], "z": list(z)})
    return cases


def generate(folder):
    folder = Path(folder)
    for f in ("inputs.json", "expected.json"):
        refuse(folder / f)
    all_bases = bases()
    lcases = likelihood_cases()
    dcases = derivative_cases(all_bases)
    with Pool(WORKERS) as pool:
        lkeys = pool.map(likelihood_key, lcases)
        dkeys = pool.map(derivative_key, dcases)
        tasks = [(b, f) for b in all_bases for f in FAMILIES]
        found = pool.map(limit_key, tasks, chunksize=1)
        limits = [{name(f): found[i * len(FAMILIES) + j] for j, f in enumerate(FAMILIES)}
                  for i in range(len(all_bases))]
        statuses = pool.map(base_status, list(zip(all_bases, limits)), chunksize=1)
        bkeys = [{"limits": lim, "status": st} for lim, st in zip(limits, statuses)]
    inputs = {"schema": 1, "likelihoods": lcases, "derivatives": [{k: c[k] for k in ("id", "z")} | {
        "base": c["id"].rsplit("-point-", 1)[0]} for c in dcases], "bases": all_bases}
    expected = {
        "schema": 1,
        "likelihoods": lkeys,
        "derivatives": dkeys,
        "bases": [{"id": b["id"], **k} for b, k in zip(all_bases, bkeys)],
        "tolerances": {
            "likelihood": "1e-13 times (1 + magnitude), the magnitude being the sum of the absolute values of the "
                          "additive terms of the log likelihood that the key records with each case",
            "derivatives": "1e-10 times (1 + the largest absolute entry of the case's score and Hessian)",
            "limit_maximum": "the crate's mean is at most the key plus 1e-12 (1 + |key|) and at least the key less "
                             "1e-8 (1 + |key|)",
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")
    labels = [(b["id"], k["status"].get("label"), k["status"].get("limit")) for b, k in zip(all_bases, bkeys)]
    print(json.dumps(labels))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema": 1,
        "data_origin": "Invented single histories, and synthetic histories from weekly simulations with integer "
                       "arithmetic only; no customer data and no published numerical observations.",
        "model": "Fader, Hardie and Lee (2005), Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.",
        "generator": {"path": "tools/reference/bgnbd_limit_models/generate.py", "sha256": sha(__file__)},
        "routes_from": {"path": "tools/reference/weighted_fits/generate.py", "sha256": sha(WEIGHTED)},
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
