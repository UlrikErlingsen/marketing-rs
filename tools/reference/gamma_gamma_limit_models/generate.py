#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the two limit models of gamma-gamma, their fits and the identification rule.

Model: Peter S. Fader and Bruce G. S. Hardie (2013), "The Gamma-Gamma Model of Monetary Value", the authors' technical
note, equation 1b: the density of the average `m` of `x` repeat purchases,
`Gamma(p x + q) / (Gamma(p x) Gamma(q)) v^q m^(p x - 1) x^(p x) / (v + x m)^(p x + q)`. The two limit models (derived
in the module documentation of `src/gamma_gamma/limits.rs`):

- a common spend rate, `q -> inf` and `v -> inf` with `q / v = nu0`: `m` is gamma with shape `k = p x` and rate
  `x nu0`. The key writes it with its center `c = p / nu0`, the mean spend per purchase.
- no spend variation, `p -> inf` and `v -> 0` with `p v = kappa`: `m` is inverse gamma with shape `q` and scale
  `kappa`. The key writes it with its center `c = kappa / q`.

A base is a list of rows `(x, m, weight)`; the rows of positive weight count, with `f = weight / W`, `W` the sum of the
weights in row order, both rounded to binary64 as the crate rounds them. Each binary64 number is used at its exact value.

The key has four parts.

1. `chi_prime`: `chi'(z) = trigamma(z) - 1/z` at 47 points from `1e-6` to `1.5e15`. Route one: mpmath's polygamma at
   120 digits. Route two: mpmath's numerical derivative of digamma at 120 digits. They must agree to 1e-40 relative.
2. `points`: the weighted mean log likelihood of a limit model at a given `ln` shape `u` and center `c`. Route one:
   the gamma or inverse gamma log density with log-gamma functions at 60 digits. Route two: equation 1b far along the
   limit's path, at `q = 10^80` (a common rate: `p = e^u`, `v = q c / p`) or `p = 10^80` (no spend variation:
   `q = e^u`, `v = q c / p`), at 240 digits. They must agree to 1e-30 (1 + M), with `M` the magnitude of the mean (the
   key's README).
3. `fits`: each limit model fitted to each base inside the shape's box `(-12, 12)` in `u`. Route one: the closed-form
   center (the purchase-weighted mean of the amounts, or their weighted harmonic mean), the deviance `D`, and the root
   of the shape equation `sum W_x x (ln(s x) - digamma(s x)) = D` by bisection at 60 digits; a root at or beyond a wall
   gives that wall and the model at the wall's shape. Route two: a direct maximization of the mean of equation 1b along
   the limit's path (as in part 2) over `u` and `ln c` together, or over `ln c` alone on a wall, by Newton's method
   with mpmath's numerical derivatives at 240 digits, from route one's point moved by 1e-6 in each coordinate. They
   must agree to 1e-25 relative in `u` and `c` and to 1e-25 (1 + M) in the mean. Each fit also records whether its root
   lies more than 1e-9 from a wall (`clear`), its center as a significand in `[1, 2)` and a power of two
   (`center_binary`), and its public parameters at amount scale one: `p` and the rate `p / c`, or `q` and the scale
   `q c`.
4. `identification`: the checks of "The identification rule" at 60 digits. Along `p = q = 10^j`, `v` such that the
   point mass sits at the center, `j = 1, ..., 8`, the mean of equation 1b rises without bound on a base whose averages
   are all equal and on a single history, and falls on a base with two different averages. On a base in which every
   history has `x = 1` the full model has an interior maximum: Newton's method at 60 digits on `(ln p, ln q, ln v)`
   from a float grid start ends at a stationary point with a negative definite Hessian, inside the box, above both
   limit models' maxima.

The bases are invented or drawn with Python's integer random draws (seed 20261205) and divided by powers of two or ten;
the base of `x = 1` holds quantiles of a beta prime law rounded to multiples of 1/1024. No customer data and no
published observations. The script reads no Rust code and no output of the crate.

The second part of the key (`wide`, in inputs_wide.json and expected_wide.json) holds the fits over the shape's
range `(-40, 40)` in `u`, wider than the search box, and the local-maximum test.

5. `fits`: each limit model fitted to each base of the first part and to seven more, over `(-40, 40)`, by the two
   routes of part 3 with the ends of the range in place of the walls. The seven: two synthetic subscription bases
   listed literally (a price of 9.99 with a few averages a few cents above or below it), 200 histories at 9.99 with
   counts from Python's integer random draws (seed 20261206) and one history with one purchase at 10.00, two
   customers at 10.00 and 10.01, 199 histories at 9.99 and one whose purchases average 0.50 more over its count, and
   two pooled bases with weights up to 1e9 and averages one cent apart. Each fit also records the first-order term
   `T` of equation 1b in `1/q` (a common rate) or `1/p` (no spend variation) at the fit (derived in the module
   documentation of `src/gamma_gamma/limits.rs`): route one is the closed form
   `T = s/2 (s A - B)`, with `A = sum f x^2 (r - 1)^2` and `B = sum f x` (a common rate, `r = m / c`) or
   `A = sum f (r - 1)^2 / x` and `B = sum f / x` (no spend variation, `r = c / m`); route two is the mean of
   equation 1b at a concentration of `10^80` along the limit's path (part 2) less the limit model's mean, times
   `10^80`, at 240 digits, at route one's point. They must agree to `1e-30 M_T`, `M_T = s/2 (s A + B)`. The fit
   records `M_T` and `N_T = s^2 sqrt(A C)`, `C = sum f x^2 r^2` (or `sum f r^2 / x`).
6. `beyond_box`: on the two literal subscription bases, the full model's maximum: Newton's method at 60 digits on
   `(ln p, ln q, ln v)` from the leading limit model's point moved to `ln q = 13` (a common rate) or `ln p = 13` (no
   spend variation), with the eigenvalues of minus its Hessian; route two evaluates the total and the analytic
   gradient (digamma) at that point with python-flint's ball arithmetic at 400 bits. They must agree to
   `1e-30 (1 + |total|)`, the gradient of the weighted mean must be below `1e-20`, the point must lie beyond the box
   (`ln p` or `ln q` above 12), the Hessian negative definite and the total above the leading limit model's.

    python3 tools/reference/gamma_gamma_limit_models/generate.py generate DIR
    python3 tools/reference/gamma_gamma_limit_models/generate.py wide DIR
    python3 tools/reference/gamma_gamma_limit_models/generate.py seal DIR

"generate" writes inputs.json and expected.json; "wide" writes inputs_wide.json and expected_wide.json; "seal" writes
manifest.json with the SHA-256 of every other file in DIR and of this script. None replaces an existing file. "wide"
also needs python-flint.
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

WORKERS = 3
DIGITS = 60
PATH_DIGITS = 240
CONCENTRATION = mp.mpf(10) ** 80
BOX = 12
KINDS = ("common", "none")


def text(v, digits=40):
    return mp.nstr(v, digits, min_fixed=1, max_fixed=0) if v != 0 else "0"


def binary(v):
    """`v` as a significand in [1, 2) and a power of two, so that a center beyond the binary64 range is keyed too."""
    y, n = mp.frexp(v)
    return [text(2 * y), int(n) - 1]


def exact(v):
    """The exact value of a binary64 number."""
    return mp.mpf(float(v))


# ------------------------------------------------------------------------------------------------------------ bases


def beta_prime_quantiles(n, p, q, scale):
    """Quantiles (i - 1/2) / n of `scale` times a beta prime law with shapes p and q, rounded to 1/1024."""
    out = []
    with mp.workdps(30):
        for i in range(n):
            target = (mp.mpf(i) + mp.mpf(1) / 2) / n
            b = mp.findroot(lambda t: mp.betainc(p, q, 0, t, regularized=True) - target, (mp.mpf("1e-6"), 1 - mp.mpf("1e-6")),
                            solver="bisect", tol=mp.mpf("1e-25"), maxsteps=200)
            out.append(round(float(scale * b / (1 - b)) * 1024) / 1024)
    return out


def bases():
    rnd = random.Random(20261205)
    out = []

    def add(name, rows):
        out.append({"name": name, "rows": [[int(x), float(m), float(w)] for x, m, w in rows]})

    add("ordinary", [(rnd.randrange(1, 13), rnd.randrange(500, 20001) / 100, float(rnd.randrange(1, 6))) for _ in range(24)])
    add("nearly-equal", [(rnd.randrange(1, 10), 1 + rnd.randrange(0, 64) * 2.0 ** -40, 1.0) for _ in range(12)])
    add("one-wall", [(rnd.randrange(3, 31), 1 + rnd.randrange(0, 13) * 2.0 ** -11, 1.0) for _ in range(20)])
    add("one-customer", [(5, 37.25, 1.0)])
    add("large-x", [(4294967295, 1 + 2.0 ** -20, 1.0), (1000000, 1.0009765625, 1.0), (65536, 0.998046875, 2.0),
                    (3, 1.5, 1.0), (1, 0.75, 1.0)])
    add("lower-wall", [(rnd.randrange(1000000, 4000000), rnd.randrange(50, 151) / 100, 1.0) for _ in range(8)])
    add("weights-powers-of-ten", [(rnd.randrange(1, 13), rnd.randrange(500, 20001) / 100, float(f"1e{e}")) for e in range(-8, 9, 2)])
    add("amounts-1e-6-and-1e6", [(2, 1e-6, 1.0), (5, 2.5e-6, 2.0), (1, 1e6, 1.0), (7, 3e6, 1.0), (3, 1.0, 1.0), (4, 40.0, 3.0)])
    add("huge-amounts", [(4294967295, 1e300, 1.0), (9, 3e300, 1.0), (2, 1.7e308, 0.5), (4000000000, 6e299, 2.0)])
    add("subnormal-amounts", [(3, 1e-310, 1.0), (1, 2.5e-315, 1.0), (8, 4e-320, 2.0), (2, 7e-309, 1.0)])
    add("every-x-one", [(1, m, 1.0) for m in beta_prime_quantiles(40, 3, 4, 10)])
    add("small-weight-outlier", [(rnd.randrange(1, 10), 1 + rnd.randrange(0, 8) * 2.0 ** -10, 1e8) for _ in range(10)] +
        [(2, 1e-4, 1.0)])
    add("two-values", [(2, 3.0, 1.0), (7, 5.0, 1.0)])
    add("zero-weights", [(1, 10.0, 1.0), (3, 14.0, 2.0), (2, 9e9, 0.0), (6, 12.0, 1.0), (4, 1e-9, 0.0), (2, 11.0, 1.5)])
    add("all-equal", [(3, 4.5, 1.0), (1, 4.5, 2.0), (9, 4.5, 0.25)])
    return out


def counted(base):
    """The rows of positive weight as exact (x, m, f), f = weight / W rounded as binary64."""
    total = sum(r[2] for r in base["rows"])
    return [(mp.mpf(x), exact(m), exact(w / total)) for x, m, w in base["rows"] if w > 0]


# ---------------------------------------------------------------------------------------------- route one: closed form


def center(rows, kind):
    if kind == "common":
        return mp.fsum(f * x * m for x, m, f in rows) / mp.fsum(f * x for x, m, f in rows)
    return mp.fsum(f for _, _, f in rows) / mp.fsum(f / m for _, m, f in rows)


def phi(r):
    return r - 1 - mp.log(r)


def shape_of(kind, s, x):
    return s * x if kind == "common" else s


def log_density(kind, s, c, x, m):
    """Route one: the gamma (rate x s / c) or inverse gamma (scale s c) log density of m."""
    if kind == "common":
        k, nu = s * x, s / c
        return k * mp.log(x * nu * m) - x * nu * m - mp.loggamma(k) - mp.log(m)
    q, kappa = s, s * c
    return q * mp.log(kappa) - mp.loggamma(q) - (q + 1) * mp.log(m) - kappa / m


def omega(z):
    return mp.loggamma(z) - (z - mp.mpf(1) / 2) * mp.log(z) + z - mp.log(2 * mp.pi) / 2


def magnitude(kind, s, c, rows):
    total = 0
    for x, m, f in rows:
        k = shape_of(kind, s, x)
        r = m / c if kind == "common" else c / m
        total += f * (abs(mp.log(k) / 2) + mp.log(2 * mp.pi) / 2 + abs(omega(k)) + k * phi(r) + abs(mp.log(m)))
    return total


def mean_one(kind, s, c, rows):
    return mp.fsum(f * log_density(kind, s, c, x, m) for x, m, f in rows)


def deviance(kind, c, rows):
    if kind == "common":
        return mp.fsum(f * x * phi(m / c) for x, m, f in rows)
    return mp.fsum(f * phi(c / m) for x, m, f in rows)


def score(kind, u, rows, d):
    """sum W_x x (ln(s x) - digamma(s x)) - D, falling in u."""
    s = mp.exp(u)
    return mp.fsum(f * (x if kind == "common" else 1) * (mp.log(shape_of(kind, s, x)) - mp.digamma(shape_of(kind, s, x)))
                   for x, m, f in rows) - d


def fit_one(kind, rows, box=BOX):
    c = center(rows, kind)
    d = deviance(kind, c, rows)
    lo_v, hi_v = score(kind, mp.mpf(-box), rows, d), score(kind, mp.mpf(box), rows, d)
    near = mp.mpf("1e-9")
    if lo_v <= 0:
        wall, u = "lower", mp.mpf(-box)
        clear = score(kind, -box - near, rows, d) < 0
    elif hi_v >= 0:
        wall, u = "upper", mp.mpf(box)
        clear = score(kind, box + near, rows, d) > 0
    else:
        wall = None
        lo, hi = mp.mpf(-box), mp.mpf(box)
        for _ in range(200):
            mid = (lo + hi) / 2
            if score(kind, mid, rows, d) > 0:
                lo = mid
            else:
                hi = mid
        u = (lo + hi) / 2
        clear = box - abs(u) > near
    s = mp.exp(u)
    return {"wall": wall, "clear": bool(clear), "u": u, "c": c, "mean": mean_one(kind, s, c, rows),
            "magnitude": magnitude(kind, s, c, rows), "deviance": d}


# ------------------------------------------------------------------------------------------- route two: equation 1b


def eq1b(p, q, v, x, m):
    a = p * x
    return (mp.loggamma(a + q) - mp.loggamma(a) - mp.loggamma(q) + q * mp.log(v) + (a - 1) * mp.log(m)
            + a * mp.log(x) - (a + q) * mp.log(v + x * m))


def path_mean(kind, u, w, rows):
    """The mean of equation 1b far along the limit's path at shape e^u and center e^w."""
    s, c = mp.exp(u), mp.exp(w)
    if kind == "common":
        p, q = s, CONCENTRATION
    else:
        p, q = CONCENTRATION, s
    v = q * c / p
    return mp.fsum(f * eq1b(p, q, v, x, m) for x, m, f in rows)


def newton(objective, point, free):
    """Newton's method to a maximum, on the free coordinates of `point`, with numerical derivatives; a step that
    does not raise the objective is halved, up to 60 times. It stops when a step is below 10^-(digits / 4)."""
    point = list(point)
    tolerance = mp.mpf(10) ** -(mp.mp.dps // 4)
    for _ in range(80):
        g = [mp.diff(objective, point, tuple(1 if j == i else 0 for j in range(len(point)))) for i in free]
        h = mp.matrix(len(free), len(free))
        for a, i in enumerate(free):
            for b, j in enumerate(free):
                order = [0] * len(point)
                order[i] += 1
                order[j] += 1
                h[a, b] = mp.diff(objective, point, tuple(order))
        step = mp.lu_solve(h, mp.matrix(g))
        before = objective(*point)
        for _ in range(60):
            trial = list(point)
            for a, i in enumerate(free):
                trial[i] -= step[a]
            if objective(*trial) >= before or max(abs(step[a]) for a in range(len(free))) < tolerance:
                break
            step = step / 2
        point = trial
        if max(abs(step[a]) for a in range(len(free))) < tolerance:
            return point, h
    raise SystemExit("route two: Newton did not converge")


def fit_two(kind, rows, one, offset="1e-6"):
    with mp.workdps(PATH_DIGITS):
        start = [one["u"] + mp.mpf("1e-6"), mp.log(one["c"]) - mp.mpf(offset)]
        if one["wall"] is not None:
            start[0] = one["u"]
        free = [0, 1] if one["wall"] is None else [1]
        point, h = newton(lambda u, w: path_mean(kind, u, w, rows), start, free)
        return point[0], mp.exp(point[1]), path_mean(kind, point[0], point[1], rows)


def fit_case(args):
    index, kind, base = args
    rows = counted(base)
    with mp.workdps(DIGITS):
        one = fit_one(kind, rows)
    u2, c2, mean2 = fit_two(kind, rows, one)
    with mp.workdps(DIGITS):
        gap_u = abs(u2 - one["u"])
        gap_c = abs(c2 / one["c"] - 1)
        gap_mean = abs(mean2 - one["mean"]) / (1 + one["magnitude"])
        bound = mp.mpf("1e-25")
        if not (gap_u <= bound and gap_c <= bound and gap_mean <= bound):
            raise SystemExit(f"fit {base['name']} {kind}: routes differ {gap_u} {gap_c} {gap_mean}")
        s = mp.exp(one["u"])
        public = [s, s / one["c"]] if kind == "common" else [s, s * one["c"]]
        return {
            "base": index, "kind": kind, "wall": one["wall"], "clear": one["clear"], "log_shape": text(one["u"]),
            "center": text(one["c"]), "center_binary": binary(one["c"]), "mean": text(one["mean"]), "magnitude": text(one["magnitude"], 6),
            "deviance": text(one["deviance"], 6), "public": [text(v) for v in public],
            "route_two_gap": text(max(gap_u, gap_c, gap_mean), 3),
        }


def point_case(args):
    index, kind, base, u, c = args
    rows = counted(base)
    u, c = exact(u), exact(c)
    with mp.workdps(DIGITS):
        one = mean_one(kind, mp.exp(u), c, rows)
        size = magnitude(kind, mp.exp(u), c, rows)
    with mp.workdps(PATH_DIGITS):
        two = path_mean(kind, u, mp.log(c), rows)
    with mp.workdps(DIGITS):
        gap = abs(two - one) / (1 + size)
        if not gap <= mp.mpf("1e-30"):
            raise SystemExit(f"point {base['name']} {kind}: routes differ {gap}")
        return {"mean": text(one), "magnitude": text(size, 6), "route_two_gap": text(gap, 3)}


# ------------------------------------------------------------------------------------------------------- chi prime


def chi_prime_cases():
    zs = [float(f"1e{e}") for e in range(-6, 16)] + [float(f"1.5e{e}") for e in range(-6, 16)] + [9.999999999999998, 10.0,
                                                                                            0.5]
    out = []
    with mp.workdps(120):
        for z in zs:
            zz = exact(z)
            one = mp.polygamma(1, zz) - 1 / zz
            two = mp.diff(mp.digamma, zz) - 1 / zz
            if not abs(two / one - 1) <= mp.mpf("1e-40"):
                raise SystemExit(f"chi' at {z}: routes differ")
            out.append({"z": repr(z), "value": text(one)})
    return out


# ------------------------------------------------------------------------------------------------- identification


def along_point_mass(rows, mu):
    """The mean of equation 1b at p = q = 10^j and v = mu, j = 1..8."""
    out = []
    for j in range(1, 9):
        t = mp.mpf(10) ** j
        out.append(mp.fsum(f * eq1b(t, t, mu, x, m) for x, m, f in rows))
    return out


def interior_maximum(rows):
    """A float grid start, then Newton's method at 60 digits on (ln p, ln q, ln v) of the full model."""
    plain = [(float(x), float(m), float(f)) for x, m, f in rows]

    def mean_float(lp, lq, lv):
        p, q, v = math.exp(lp), math.exp(lq), math.exp(lv)
        return sum(f * (math.lgamma(p * x + q) - math.lgamma(p * x) - math.lgamma(q) + q * math.log(v)
                        + (p * x - 1) * math.log(m) + p * x * math.log(x) - (p * x + q) * math.log(v + x * m))
                   for x, m, f in plain)

    grid = [i / 4 for i in range(-8, 17)]
    best = max(((mean_float(a, b, c), (a, b, c)) for a in grid for b in grid for c in grid))[1]
    objective = lambda lp, lq, lv: mp.fsum(f * eq1b(mp.exp(lp), mp.exp(lq), mp.exp(lv), x, m) for x, m, f in rows)
    point, h = newton(objective, [mp.mpf(v) for v in best], [0, 1, 2])
    eigen = sorted(mp.eigsy(-h)[0])
    return point, objective(*point), eigen


def identification(all_bases):
    by_name = {b["name"]: counted(b) for b in all_bases}
    out = {}
    with mp.workdps(DIGITS):
        for name in ("all-equal", "one-customer"):
            rows = by_name[name]
            values = along_point_mass(rows, rows[0][1])
            if not all(b > a for a, b in zip(values, values[1:])) or values[-1] - values[0] < 3:
                raise SystemExit(f"identification: {name} does not rise")
            out[name] = [text(v, 20) for v in values]
        rows = by_name["two-values"]
        values = along_point_mass(rows, center(rows, "common"))
        if not all(b < a for a, b in zip(values[2:], values[3:])) or values[-1] > -1e6:
            raise SystemExit("identification: two-values does not fall")
        out["two-values"] = [text(v, 20) for v in values]
        rows = by_name["every-x-one"]
        point, value, eigen = interior_maximum(rows)
        limits = [fit_one(kind, rows)["mean"] for kind in KINDS]
        if not (eigen[0] > 0 and all(abs(v) < BOX - 1 for v in point) and all(value > l + mp.mpf("1e-3") for l in limits)):
            raise SystemExit(f"identification: every-x-one has no interior maximum {point} {eigen} {value} {limits}")
        out["every-x-one"] = {"log_parameters": [text(v) for v in point], "mean": text(value),
                              "hessian_eigenvalues_of_minus": [text(v, 6) for v in eigen],
                              "limit_maxima": [text(v) for v in limits]}
    return out


# ------------------------------------------------------------------------------- the wider range and the local test


WIDE = 40
FLINT_BITS = 400

SUBSCRIPTION_A_COUNTS = [6, 1, 2, 32, 2, 11, 6, 2, 1, 10, 10, 1, 13, 1, 5, 3, 3, 2, 2, 1, 20, 1, 2, 1, 9, 1, 5, 1, 1, 5, 3, 1, 2, 1, 1, 2, 6, 2, 7, 2, 29, 1, 21, 1, 5, 13, 1, 17, 7, 2, 7, 1, 2, 1, 1, 14, 1, 8, 1, 20, 1, 1, 7, 2, 1, 1, 1, 5, 2, 4, 3, 2, 1, 2, 4, 13, 4, 1, 17, 1, 1, 1, 9, 1, 1, 1, 1, 3, 5, 2, 14, 2, 2, 3, 23, 5, 1, 5, 1, 3]
SUBSCRIPTION_A_OTHER = {1: 10.0, 45: 10.07, 46: 10.0, 66: 10.49, 78: 10.05, 94: 10.01, 95: 10.19, 99: 10.16}
SUBSCRIPTION_B_COUNTS = [1, 1, 1, 1, 1, 8, 4, 1, 1, 6, 3, 1, 1, 1, 1, 1, 1, 1, 2, 1, 4, 6, 2, 5, 4, 11, 1, 1, 7, 3]
SUBSCRIPTION_B_OTHER = {10: 9.66, 16: 10.49, 24: 10.24}


def wide_bases():
    """The bases of the first part, then seven more (the module docstring, part 5)."""
    out = bases()

    def add(name, rows):
        out.append({"name": name, "rows": [[int(x), float(m), float(w)] for x, m, w in rows]})

    add("subscription-a", [(x, SUBSCRIPTION_A_OTHER.get(i, 9.99), 1.0) for i, x in enumerate(SUBSCRIPTION_A_COUNTS)])
    add("subscription-b", [(x, SUBSCRIPTION_B_OTHER.get(i, 9.99), 1.0) for i, x in enumerate(SUBSCRIPTION_B_COUNTS)])
    rnd = random.Random(20261206)

    def count():
        x = 1
        while rnd.randrange(6) < 5 and x < 200:
            x += 1
        return x

    add("subscription-one-cent", [(count(), 9.99, 1.0) for _ in range(200)] + [(1, 10.0, 1.0)])
    add("two-cents", [(4, 10.0, 1.0), (2, 10.01, 1.0)])
    rows = [(count(), 9.99, 1.0) for _ in range(199)]
    x = count()
    add("subscription-one-purchase-above", rows + [(x, round((9.99 * x + 0.5) / x, 2), 1.0)])
    add("pooled-one-cent", [(1, 9.99, 1e9), (2, 10.0, 1.0), (3, 9.99, 5e8)])
    add("pooled-three-prices", [(4, 19.99, 3e8), (1, 20.0, 1.0), (2, 19.99, 1e8), (7, 19.98, 0.5)])
    return out


def inward_parts(kind, s, c, rows):
    """T, M_T and N_T of the local-maximum test at shape s and center c (route one)."""
    if kind == "common":
        a = mp.fsum(f * x ** 2 * (m / c - 1) ** 2 for x, m, f in rows)
        b = mp.fsum(f * x for x, m, f in rows)
        cc = mp.fsum(f * x ** 2 * (m / c) ** 2 for x, m, f in rows)
    else:
        a = mp.fsum(f * (c / m - 1) ** 2 / x for x, m, f in rows)
        b = mp.fsum(f / x for x, m, f in rows)
        cc = mp.fsum(f * (c / m) ** 2 / x for x, m, f in rows)
    return s / 2 * (s * a - b), s / 2 * (s * a + b), s ** 2 * mp.sqrt(a * cc)


def wide_fit_case(args):
    """A fit over the wider range; a failed check is raised as an error, which the pool passes on (a worker that
    exits would leave the pool waiting)."""
    try:
        return wide_fit(*args)
    except SystemExit as failure:
        raise RuntimeError(str(failure)) from None


def wide_fit(index, kind, base):
    rows = counted(base)
    with mp.workdps(DIGITS):
        one = fit_one(kind, rows, WIDE)
    # The start of route two moves ln c by 1e-6 / sqrt(1 + s max x), so that the step stays inside the region where
    # Newton's method converges also where the curvature in ln c, about s sum f x, is large.
    with mp.workdps(DIGITS):
        offset = mp.mpf("1e-6") / mp.sqrt(1 + mp.exp(one["u"]) * max(x for x, _, _ in rows))
    u2, c2, mean2 = fit_two(kind, rows, one, offset)
    with mp.workdps(PATH_DIGITS):
        s = mp.exp(one["u"])
        # Route two of T: equation 1b far along the path less the limit's own mean, times the concentration.
        inward_two = (path_mean(kind, one["u"], mp.log(one["c"]), rows) - mean_one(kind, s, one["c"], rows)) \
            * CONCENTRATION
    with mp.workdps(DIGITS):
        gap_u = abs(u2 - one["u"])
        gap_c = abs(c2 / one["c"] - 1)
        gap_mean = abs(mean2 - one["mean"]) / (1 + one["magnitude"])
        bound = mp.mpf("1e-25")
        if not (gap_u <= bound and gap_c <= bound and gap_mean <= bound):
            raise SystemExit(f"wide fit {base['name']} {kind}: routes differ {gap_u} {gap_c} {gap_mean}")
        inward, size, center_size = inward_parts(kind, s, one["c"], rows)
        gap_t = abs(inward_two - inward) / size
        if not gap_t <= mp.mpf("1e-30"):
            raise SystemExit(f"wide fit {base['name']} {kind}: T routes differ {gap_t}")
        public = [s, s / one["c"]] if kind == "common" else [s, s * one["c"]]
        return {
            "base": index, "kind": kind, "wall": one["wall"], "clear": one["clear"], "log_shape": text(one["u"]),
            "center": text(one["c"]), "center_binary": binary(one["c"]), "mean": text(one["mean"]),
            "magnitude": text(one["magnitude"], 6), "deviance": text(one["deviance"], 6),
            "public": [text(v) for v in public], "route_two_gap": text(max(gap_u, gap_c, gap_mean), 3),
            "inward": text(inward), "inward_magnitude": text(size, 6), "inward_center": text(center_size, 6),
            "inward_route_two_gap": text(gap_t, 3),
        }


def flint_check(rows, point):
    """Route two of the full model's maximum: the weighted mean of equation 1b and its gradient in the log parameters
    from digamma, in python-flint's ball arithmetic."""
    import flint
    flint.ctx.prec = FLINT_BITS
    arb = lambda v: flint.arb(mp.nstr(v, 110, min_fixed=1, max_fixed=0))
    lp, lq, lv = (arb(v) for v in point)
    p, q, v = lp.exp(), lq.exp(), lv.exp()
    total, grad = flint.arb(0), [flint.arb(0)] * 3
    for x, m, f in rows:
        x, m, f = arb(x), arb(m), arb(f)
        a = p * x
        total += f * ((a + q).lgamma() - a.lgamma() - q.lgamma() + q * v.log() + (a - 1) * m.log() + a * x.log()
                      - (a + q) * (v + x * m).log())
        da = (a + q).digamma() - a.digamma() + m.log() + x.log() - (v + x * m).log()
        dq = (a + q).digamma() - q.digamma() + v.log() - (v + x * m).log()
        dv = q / v - (a + q) / (v + x * m)
        grad = [grad[0] + f * da * a, grad[1] + f * dq * q, grad[2] + f * dv * v]
    return total, grad


def beyond_box_case(name, rows, weight, leader):
    """The full model's maximum near the leading limit model, beyond the box (the module docstring, part 6)."""
    with mp.workdps(DIGITS):
        one = fit_one(leader, rows, WIDE)
        u, lc = one["u"], mp.log(one["c"])
        start = [u, mp.mpf(13), 13 - (u - lc)] if leader == "common" else [mp.mpf(13), u, u + lc - 13]
        objective = lambda lp, lq, lv: mp.fsum(f * eq1b(mp.exp(lp), mp.exp(lq), mp.exp(lv), x, m) for x, m, f in rows)
        point, h = newton(objective, start, [0, 1, 2])
        mean = objective(*point)
        eigen = sorted(mp.eigsy(-h)[0])
        total, grad = flint_check(rows, point)
        gap = abs(mp.mpf(total.mid().str(60, radius=False)) - mean) / (1 + abs(mean))
        largest = max(abs(mp.mpf(g.mid().str(30, radius=False))) for g in grad)
        if not (gap <= mp.mpf("1e-30") and largest <= mp.mpf("1e-20")):
            raise SystemExit(f"beyond box {name}: routes differ {gap} {largest}")
        if not (max(point[0], point[1]) > BOX and eigen[0] > 0 and mean > one["mean"]):
            raise SystemExit(f"beyond box {name}: not a maximum beyond the box above the limit {point} {eigen}")
        return {"leader": leader, "log_parameters": [text(v) for v in point], "mean": text(mean),
                "total": text(weight * mean), "limit_total": text(weight * one["mean"]),
                "hessian_eigenvalues_of_minus": [text(v, 6) for v in eigen], "route_two_gap": text(gap, 3),
                "gradient": text(largest, 3)}


def generate_wide(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("inputs_wide.json", "expected_wide.json"):
        refuse(folder / name)
    all_bases = wide_bases()
    with Pool(WORKERS) as pool:
        fits = pool.map(wide_fit_case, [(i, kind, b) for i, b in enumerate(all_bases) for kind in KINDS], chunksize=1)
    beyond = {}
    for name, leader in (("subscription-a", "common"), ("subscription-b", "none")):
        base = next(b for b in all_bases if b["name"] == name)
        weight = sum(r[2] for r in base["rows"])
        beyond[name] = beyond_box_case(name, counted(base), weight, leader)
    inputs = {"schema": 1, "range": [-WIDE, WIDE],
              "bases": [{"name": b["name"], "rows": [[x, repr(m), repr(w)] for x, m, w in b["rows"]]} for b in all_bases]}
    expected = {"schema": 1, "fits": fits, "beyond_box": beyond}
    (folder / "inputs_wide.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (folder / "expected_wide.json").write_text(json.dumps(expected, indent=1) + "\n")


# --------------------------------------------------------------------------------------------------------- driver


POINT_BASES = ("ordinary", "large-x", "weights-powers-of-ten", "amounts-1e-6-and-1e6", "every-x-one", "two-values")
POINT_SHAPES = (-3.5, 0.25, 7.0)


def refuse(path):
    if path.exists():
        raise SystemExit(f"{path} exists; not replaced")


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json"):
        refuse(folder / name)
    all_bases = bases()
    points = []
    with mp.workdps(DIGITS):
        for i, b in enumerate(all_bases):
            if b["name"] in POINT_BASES:
                for kind in KINDS:
                    c = float(center(counted(b), kind)) * 1.25
                    for u in POINT_SHAPES:
                        points.append({"base": i, "kind": kind, "log_shape": repr(u), "center": repr(c)})
    with Pool(WORKERS) as pool:
        fits = pool.map(fit_case, [(i, kind, b) for i, b in enumerate(all_bases) for kind in KINDS], chunksize=1)
        values = pool.map(point_case, [(p["base"], p["kind"], all_bases[p["base"]], float(p["log_shape"]),
                                        float(p["center"])) for p in points], chunksize=1)
    inputs = {"schema": 1, "bases": [{"name": b["name"], "rows": [[x, repr(m), repr(w)] for x, m, w in b["rows"]]}
                                     for b in all_bases], "points": points}
    expected = {"schema": 1, "chi_prime": chi_prime_cases(), "points": values, "fits": fits,
                "identification": identification(all_bases)}
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def packages():
    """The versions of the libraries the generator ran with; python-flint only where it is installed."""
    out = {"mpmath": mp.__version__}
    try:
        import flint
        out["python-flint"] = flint.__version__
    except ImportError:
        pass
    return out


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema": 1,
        "data_origin": "Invented bases and bases from Python's integer random draws, and quantiles of a beta prime "
                       "law rounded to multiples of 1/1024; no customer data and no published numerical observations.",
        "model": "Fader and Hardie (2013), The Gamma-Gamma Model of Monetary Value, technical note, equation 1b.",
        "generator": {"path": "tools/reference/gamma_gamma_limit_models/generate.py", "sha256": sha(__file__)},
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": packages(),
        "mpmath_backend": mp.libmp.BACKEND,
        "files": files,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("generate", "wide", "seal"):
        raise SystemExit(__doc__)
    {"generate": generate, "wide": generate_wide, "seal": seal}[sys.argv[1]](sys.argv[2])
