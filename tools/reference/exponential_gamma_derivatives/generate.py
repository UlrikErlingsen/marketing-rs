# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the score and Hessian of the exponential-gamma mean log likelihood, and for the outcome of the
Newton screen and the wall test at chosen points.

Model: each customer's time to cancellation is exponential with its own rate, and the rates are gamma with shape `r`
and rate parameter `alpha` (Donald G. Morrison and David C. Schmittlein (1980), "Jobs, Strikes, and Wars: Probability
Models for Duration", Organizational Behavior and Human Performance 25(2), 224-251, DOI
10.1016/0030-5073(80)90065-3, equations (10) and (11)). A history `(t, d, w)` contributes
`d (ln r - ln alpha) - (r + d) ln(1 + t / alpha)` to the log likelihood (`d = 1` for a cancellation at `t`, `0` for a
customer still active at `t`). Over the shares `s_i = w_i / sum w_j` of the weights the mean log likelihood is

    l(r, alpha) = sum s_i [d_i (ln r - ln alpha) - (r + d_i) ln(1 + t_i / alpha)],

summed over the counted histories. A history counts when its share, formed as the fit forms it in binary64 (each
weight divided by the largest, then by the total of those ratios, summed in order), is positive; everything else is
exact: each JSON float at its exact binary64 value, the shares as exact fractions, `m = sum s_i t_i` exact.

The coordinates are the fit's search coordinates `z = (ln r, ln(alpha / m))`; the point of a case is the binary64
pair `z` of `inputs.json`, taken exactly: `r = e^z0`, `alpha = m e^z1`.

Two routes, neither of which uses a closed form of the derivatives:

1. `mp.diff`, mpmath's numerical differentiation, of `l(z0, z1)` written as above;
2. forward-mode automatic differentiation of the same `l` with second-order (hyper-dual) numbers
   `a + b e1 + c e2 + e e1 e2` (`e1^2 = e2^2 = 0`) over mpmath, with the derivative rules of `+`, `-`, `*`, `/`,
   `exp` and `ln` only.

Both run at 100 significant digits, raised by the number of decimal digits lost in `1 + t / alpha` when a ratio
`t / alpha` is below `1e-30`. They must agree within `1e-45 A_e` on every entry, where `A_e` is the entry's scale:
the sum of the absolute values of the terms that make it up (`A_g0 = D + r SL`, `A_g1 = r SQ + SPc`,
`A_H00 = r SL`, `A_H01 = r SQ`, `A_H11 = r SQP + SQPc`, with `SL = sum s ln(1 + t / alpha)`, `SQ = sum s q`,
`SPc = sum over cancellations of s p`, `SQP = sum s q p`, `SQPc = sum over cancellations of s q p`,
`q = t / (alpha + t)`, `p = alpha / (alpha + t)`). The key stores route 2 to 50 significant digits and `A_e`.

Screen cases: the outcome of the Newton screen (minus the Hessian positive definite, the Newton point
`z + (-H)^-1 g` strictly inside the box `(-12, 12)`, the gain `g' (-H)^-1 g / 2` in `[0, tau]`,
`tau = 1e-10 (1 + |l|)`) and of the wall test (margin `1e-4`) is decided here on route 2 at the case's precision, with
the margins of each label, and the script stops when a label's margins do not hold. Points are found by Newton's
method on route 2's own derivatives, and rounded to binary64 by `float` (any binary64 point is a valid input: the
key is computed at the rounded point).

Inputs are synthetic: invented small bases, and draws from Python's `random.Random` with recorded seeds (dyadic
uniforms), mpmath logarithms at 50 digits and exact rounding up to a grid of 1/1024, so that no platform `ln` or
`exp` enters an input. The script never calls the crate.

Run: python3 -B generate.py generate DIR, then python3 -B generate.py seal DIR. Neither replaces an existing file.
"""
import hashlib
import json
import platform
import random
import sys
from fractions import Fraction as F
from pathlib import Path

import mpmath as mp

BASE_DPS = 100
DIGITS = 50
BOX = (-12.0, 12.0)
MARGIN = 1e-4
ROUTE_GAP = mp.mpf("1e-45")


def refuse(path):
    if Path(path).exists():
        raise SystemExit(f"{path} exists; this script does not replace files")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mpq(q):
    return mp.mpf(q.numerator) / q.denominator


def text(x, digits=DIGITS):
    return mp.nstr(x, digits, strip_zeros=False, min_fixed=1, max_fixed=0)


# ---------------------------------------------------------------- hyper-dual numbers (route 2)


class HD:
    """`a + b e1 + c e2 + e e1 e2` with `e1^2 = e2^2 = 0`."""

    __slots__ = ("a", "b", "c", "e")

    def __init__(self, a, b=0, c=0, e=0):
        self.a, self.b, self.c, self.e = mp.mpf(a), mp.mpf(b), mp.mpf(c), mp.mpf(e)

    @staticmethod
    def lift(x):
        return x if isinstance(x, HD) else HD(x)

    def __add__(self, o):
        o = HD.lift(o)
        return HD(self.a + o.a, self.b + o.b, self.c + o.c, self.e + o.e)

    __radd__ = __add__

    def __neg__(self):
        return HD(-self.a, -self.b, -self.c, -self.e)

    def __sub__(self, o):
        return self + (-HD.lift(o))

    def __rsub__(self, o):
        return HD.lift(o) - self

    def __mul__(self, o):
        o = HD.lift(o)
        return HD(self.a * o.a, self.a * o.b + self.b * o.a, self.a * o.c + self.c * o.a,
                  self.a * o.e + self.b * o.c + self.c * o.b + self.e * o.a)

    __rmul__ = __mul__

    def chain(self, f0, f1, f2):
        """`f(self)` for a function with value `f0`, first derivative `f1` and second `f2` at `self.a`."""
        return HD(f0, f1 * self.b, f1 * self.c, f1 * self.e + f2 * self.b * self.c)

    def inverse(self):
        a = self.a
        return self.chain(1 / a, -1 / a ** 2, 2 / a ** 3)

    def __truediv__(self, o):
        return self * HD.lift(o).inverse()

    def __rtruediv__(self, o):
        return HD.lift(o) * self.inverse()


def hd_exp(x):
    v = mp.exp(x.a)
    return x.chain(v, v, v)


def hd_log(x):
    return x.chain(mp.log(x.a), 1 / x.a, -1 / x.a ** 2)


# ---------------------------------------------------------------- bases


def binary64_shares(weights):
    """The shares as the fit forms them in binary64: each weight divided by the largest, then by the total of those
    ratios, summed in order (an explicit loop: Python's `sum` of floats compensates)."""
    largest = 0.0
    for w in weights:
        largest = max(largest, w)
    relative = [w / largest for w in weights]
    total = 0.0
    for v in relative:
        total += v
    return [v / total for v in relative]


class Base:
    def __init__(self, rows):
        self.rows = rows
        self.n = len(rows)
        self.counted = [s > 0 for s in binary64_shares([w for _, _, w in rows])]
        total = sum((F(w) for _, _, w in rows), F(0))
        self.terms = [(F(t), d, F(w) / total) for (t, d, w), c in zip(rows, self.counted) if c]
        self.m = sum((s * t for t, _, s in self.terms), F(0))
        self.D = sum((s for _, d, s in self.terms if d), F(0))
        if self.m <= 0:
            raise SystemExit("a base needs a positive weighted mean time served")

    def dps(self, z1):
        """The case's precision: 100 digits, plus the digits lost in `1 + t / alpha` for small ratios."""
        with mp.workdps(30):
            alpha = mpq(self.m) * mp.exp(mp.mpf(z1))
            small = [mpq(t) / alpha for t, _, _ in self.terms if t > 0]
            low = min(small) if small else mp.mpf(1)
            extra = 0 if low >= mp.mpf("1e-30") else int(mp.ceil(-mp.log10(low))) + 10
        return BASE_DPS + extra

    def mean(self, z0, z1, exp=mp.exp, log=mp.log):
        """`l` at `(z0, z1)`, written as the model's log likelihood per history, summed with the shares. With
        `exp = hd_exp` and `log = hd_log` it runs on hyper-dual numbers."""
        r = exp(z0)
        alpha = mpq(self.m) * exp(z1)
        acc = 0
        for t, d, s in self.terms:
            L = log(1 + mpq(t) / alpha)
            term = (log(r) - log(alpha) - (r + 1) * L) if d else (-r * L)
            acc = acc + mpq(s) * term
        return acc

    def route2(self, z):
        """Value, score and Hessian by hyper-dual numbers."""
        z0, z1 = mp.mpf(z[0]), mp.mpf(z[1])
        out = {}
        for i, j in ((0, 0), (0, 1), (1, 1)):
            a = HD(z0, i == 0, j == 0, 0)
            b = HD(z1, i == 1, j == 1, 0)
            v = self.mean(a, b, hd_exp, hd_log)
            out[(i, j)] = v
        l = out[(0, 0)].a
        g = [out[(0, 0)].b, out[(1, 1)].b]
        h = [[out[(0, 0)].e, out[(0, 1)].e], [out[(0, 1)].e, out[(1, 1)].e]]
        return l, g, h

    def route1(self, z):
        f = lambda a, b: self.mean(a, b)
        z0, z1 = mp.mpf(z[0]), mp.mpf(z[1])
        g = [mp.diff(f, (z0, z1), (1, 0)), mp.diff(f, (z0, z1), (0, 1))]
        h01 = mp.diff(f, (z0, z1), (1, 1))
        h = [[mp.diff(f, (z0, z1), (2, 0)), h01], [h01, mp.diff(f, (z0, z1), (0, 2))]]
        return g, h

    def scales(self, z):
        """`A_e` for (g0, g1, H00, H01, H11), from the definitions in the docstring."""
        r = mp.exp(mp.mpf(z[0]))
        alpha = mpq(self.m) * mp.exp(mp.mpf(z[1]))
        SL = SQ = SPc = SQP = SQPc = mp.mpf(0)
        for t, d, s in self.terms:
            t, s = mpq(t), mpq(s)
            L = mp.log(1 + t / alpha)
            q, p = t / (alpha + t), alpha / (alpha + t)
            SL += s * L
            SQ += s * q
            SQP += s * q * p
            if d:
                SPc += s * p
                SQPc += s * q * p
        return [mpq(self.D) + r * SL, r * SQ + SPc, r * SL, r * SQ, r * SQP + SQPc]


def grid_up(x, step=1024):
    """`x` (an mpf, positive) rounded up to a multiple of 1 / step, as an exact float."""
    k = int(mp.ceil(x * step))
    return float(F(max(k, 1), step))


def draw_gamma(seed, n, shape, rate, window):
    """Gamma rates of integer shape (a sum of `shape` exponentials, mean `rate`), exponential lifetimes, each
    customer observed for a uniform time up to `window`."""
    rng = random.Random(seed)
    rows = []
    with mp.workdps(50):
        for _ in range(n):
            lam = sum(-mp.log(mp.mpf(1) - mp.mpf(rng.random())) for _ in range(shape)) * rate / shape
            life = -mp.log(mp.mpf(1) - mp.mpf(rng.random())) / lam
            t = grid_up(life)
            seen = grid_up(mp.mpf(rng.random()) * window)
            rows.append((t, True, 1.0) if t <= seen else (seen, False, 1.0))
    return rows


def bases():
    a, c = False, True
    censored = [(1.0, c, 2.0), (4.0, c, 1.0), (5.0, a, 3.0)]
    out = [
        ("two_times_censored", "interior", censored,
         "cancellations at two times and active customers at a third; an interior maximum"),
        ("three_times_spread", "interior",
         [(0.5, c, 1.0), (1.0, c, 1.0), (2.0, c, 1.0), (40.0, c, 1.0), (60.0, a, 2.0)],
         "cancellations over two orders of magnitude; an interior maximum"),
        ("gamma_rates_60", "interior", draw_gamma(20261205, 60, 2, 0.1, 30.0),
         "60 draws: gamma rates of shape 2 and mean 0.1, uniform observation up to 30 (seed 20261205)"),
        ("gamma_rates_300", "interior", draw_gamma(20261206, 300, 1, 0.25, 12.0),
         "300 draws: exponential rates of mean 0.25, uniform observation up to 12 (seed 20261206)"),
        ("zero_weights", "weighted", censored + [(2.0, c, 0.0), (0.0, c, 0.0), (9.0, a, 0.0), (7.0, c, 5e-324)],
         "two_times_censored with zero weights (one a cancellation at t = 0) and a weight whose share rounds to "
         "zero in binary64; none of the four counts"),
        ("unequal_weights", "weighted", [(1.0, c, 1000.0), (3.0, c, 0.001), (6.0, a, 250.0), (0.25, c, 7.5)],
         "weights over six orders of magnitude"),
        ("two_times_cancelled", "limit", [(1.0, c, 1.0), (4.0, c, 1.0)],
         "cancellations at two times only: the likelihood rises toward common dropout"),
        ("censored_limit", "limit", [(2.0, c, 1.0), (3.0, c, 1.0), (6.0, a, 1.0)],
         "two cancellations and one active customer, rising toward common dropout"),
        ("limit_near_one_time", "limit", [(3.0, c, 1.0), (3.25, c, 1.0), (3.5, a, 2.0)],
         "times close together, half cancelled: the rise toward common dropout at the upper wall of ln(alpha / m) "
         "is above 1e-6 of its scale"),
        ("no_cancellation", "no_cancellation", [(1.0, a, 1.0), (2.0, a, 1.0), (3.5, a, 1.0), (7.0, a, 1.0),
                                                (12.0, a, 1.0)],
         "no cancellation: the likelihood rises toward no dropout"),
        ("t0_local_maximum", "cancellation_at_zero", [(0.0, c, 1.0), (1.0, c, 2.0), (5.0, c, 1.0)],
         "a cancellation at t = 0: a local maximum, a saddle, and a rise without bound as alpha falls"),
        ("t0_with_active", "cancellation_at_zero", [(0.0, c, 1.0), (1.0, a, 1.0)],
         "a cancellation at t = 0 and an active customer: no stationary point"),
        ("ratio_overflow", "extreme", [(1e-300, a, 1.0), (1e300, c, 1e-305), (2e-300, c, 1.0)],
         "t / alpha overflows for the time 1e300 at the lower wall of ln(alpha / m)"),
        ("subnormal_ratio", "extreme", [(5e-320, a, 1.0), (1.0, c, 1.0), (3.0, c, 1.0), (4.0, a, 1.0)],
         "t / alpha is subnormal for the time 5e-320"),
        ("large_times", "extreme", [(t * 2.0 ** 600, d, w) for t, d, w in censored],
         "two_times_censored with every time multiplied by 2^600"),
        ("small_times", "extreme", [(t * 2.0 ** -600, d, w) for t, d, w in censored],
         "two_times_censored with every time multiplied by 2^-600"),
    ]
    return out


# ---------------------------------------------------------------- points

GENERIC = [(0.0, 0.0), (0.5, -0.75), (-3.0, 2.5), (-11.5, 0.25), (11.5, -0.5), (-12.0, -12.0), (12.0, 12.0),
           (-12.0, 12.0), (12.0, -12.0), (11.99995, 3.0), (2.0, -11.99995), (-1.0, 11.99995), (-11.9, 1.0)]


def solve2(h, g):
    """`(-H)^-1 g` for a 2 by 2 `H`."""
    a, b, d = -h[0][0], -h[0][1], -h[1][1]
    det = a * d - b * b
    return [(d * g[0] - b * g[1]) / det, (a * g[1] - b * g[0]) / det]


def newton_root(base, z, fixed=None, steps=200):
    """A root of the score by Newton's method on route 2, from `z`; with `fixed = k` coordinate `k` stays put and
    only the other's score is solved."""
    z = [mp.mpf(z[0]), mp.mpf(z[1])]
    for _ in range(steps):
        _, g, h = base.route2(z)
        if fixed is None:
            step = solve2(h, g)
        else:
            k = 1 - fixed
            step = [0, 0]
            step[k] = -g[k] / h[k][k]
        z = [z[0] + step[0], z[1] + step[1]]
        if max(abs(step[0]), abs(step[1])) < mp.mpf(10) ** (-80):
            return z
    raise SystemExit(f"Newton did not converge from {z}")


def profile_points(base):
    """Grid points of the profile over `z1` (step 1/16 in the box), with `z0` at the root of `g0`: those higher
    than both neighbours (maxima) and lower than both (minima)."""
    D = mpq(base.D)
    vals = []
    for k in range(-192, 193):
        z1 = mp.mpf(k) / 16
        alpha = mpq(base.m) * mp.exp(z1)
        SL = sum(mpq(s) * mp.log(1 + mpq(t) / alpha) for t, _, s in base.terms)
        z0 = mp.log(D / SL)
        vals.append((z0, z1, base.mean(z0, z1)))
    maxima = [v for i, v in enumerate(vals[1:-1], 1) if v[2] > vals[i - 1][2] and v[2] > vals[i + 1][2]]
    minima = [v for i, v in enumerate(vals[1:-1], 1) if v[2] < vals[i - 1][2] and v[2] < vals[i + 1][2]]
    return maxima, minima, vals


def screen_exact(base, z, g, h, l):
    """The Newton screen and the wall test decided exactly on route 2's derivatives, with the quantities that the
    labels' margins need."""
    tau = mp.mpf("1e-10") * (1 + abs(l))
    out = {"tau": tau}
    a, b, d = -h[0][0], -h[0][1], -h[1][1]
    det = a * d - b * b
    out["det"] = det
    out["definite"] = a > 0 and det > 0
    if out["definite"]:
        cc = abs(b) / mp.sqrt(a * d)
        out["condition"] = (1 + cc) / (1 - cc)
        step = solve2(h, g)
        out["step"] = step
        out["gain"] = (g[0] * step[0] + g[1] * step[1]) / 2
        out["inside_by"] = min(min(mp.mpf(z[i]) + step[i] - BOX[0], BOX[1] - mp.mpf(z[i]) - step[i])
                               for i in range(2))
    return out


def wall_exact(base, z, g, h, l, scales):
    """The wall test decided exactly: per coordinate on a wall, the score's direction; on the free coordinate, its
    one-dimensional Newton screen."""
    tau = mp.mpf("1e-10") * (1 + abs(l))
    walls, free = [], []
    for i in range(2):
        v = z[i]
        if v <= BOX[0] + MARGIN:
            walls.append((i, -g[i]))  # positive when pointing out of the lower wall
        elif v >= BOX[1] - MARGIN:
            walls.append((i, g[i]))
        else:
            free.append(i)
    out = {"walls": [i for i, _ in walls], "out_by": [o / scales[i] for i, o in walls], "tau": tau}
    if len(free) == 1:
        k = free[0]
        a = -h[k][k]
        out["free_curvature"] = a
        if a > 0:
            step = g[k] / a
            out["free_gain"] = g[k] * step / 2
            out["free_inside_by"] = min(mp.mpf(z[k]) + step - BOX[0], BOX[1] - mp.mpf(z[k]) - step)
    return out


def check(cond, label):
    if not cond:
        raise SystemExit(f"label margins fail: {label}")


def screen_cases(base, bid, family):
    """The screen cases of a base, as (case id, z, label, expected, note)."""
    cases = []
    E = lambda v: [float(v[0]), float(v[1])]
    if family in ("interior", "weighted", "cancellation_at_zero") and base.D > 0:
        maxima, minima, _ = profile_points(base)
        for k, (z0, z1, _) in enumerate(maxima):
            root = newton_root(base, [z0, z1])
            z = E(root)
            cases.append((f"{bid}/max{k}", z, "interior_maximum", {"newton": "Pass", "wall": False},
                          "a local maximum, rounded to binary64"))
            cases.append((f"{bid}/max{k}/early", [z[0] + 1e-3, z[1] - 1e-3], "stopped_early",
                          {"newton": "Moves"}, "the maximum moved by (1e-3, -1e-3)"))
            # Near the maximum within the tolerance: a move in z0 by k with predicted gain about 0.2 tau.
            l, g, h = base.route2(z)
            tau = mp.mpf("1e-10") * (1 + abs(l))
            curv = -h[0][0] + 2 * h[0][1] - h[1][1]  # the curvature of -l along (1, -1)
            k_move = float(mp.sqrt(mp.mpf("0.4") * tau / curv))
            cases.append((f"{bid}/max{k}/near", [z[0] + k_move, z[1] - k_move], "near_maximum",
                          {"newton": "Pass"}, f"the maximum moved by ({k_move!r}, -{k_move!r})"))
        for k, (z0, z1, _) in enumerate(minima):
            root = newton_root(base, [z0, z1])
            cases.append((f"{bid}/saddle{k}", E(root), "saddle", {"newton": "Indefinite", "wall": False},
                          "a saddle point of the likelihood, rounded to binary64"))
    if family in ("limit",):
        for z1 in (3.0, 6.0, 9.0):
            root = newton_root(base, [mp.log(mpq(base.D)) + z1, z1], fixed=1)
            cases.append((f"{bid}/toward{int(z1)}", [float(root[0]), z1], "toward_limit", {"newton": "not Pass"},
                          f"on the way to common dropout: z1 = {z1}, z0 at the root of its score"))
    if bid == "limit_near_one_time":
        root = newton_root(base, [mp.log(mpq(base.D)) + 12, 12.0], fixed=1)
        z = [float(root[0]), 12.0]
        cases.append((f"{bid}/upper_wall", z, "on_a_wall", {"wall": True},
                      "on the upper wall of ln(alpha / m), z0 at the root of its score"))
        cases.append((f"{bid}/upper_wall/moved", [z[0] + 0.05, 12.0], "wall_not_stationary", {"wall": False},
                      "the upper-wall point with z0 moved by 0.05"))
    if family == "interior" and bid == "two_times_censored":
        root = newton_root(base, [mp.mpf(0), -12.0], fixed=1)
        cases.append((f"{bid}/lower_wall_in", [float(root[0]), -12.0], "wall_pointing_in", {"wall": False},
                      "on the lower wall, z0 at the root of its score, the score in ln(alpha / m) pointing in"))
    if family == "cancellation_at_zero":
        root = newton_root(base, [mp.mpf(0), -12.0], fixed=1)
        cases.append((f"{bid}/lower_wall", [float(root[0]), -12.0], "on_a_wall", {"wall": True},
                      "on the lower wall of ln(alpha / m), z0 at the root of its score: the likelihood rises out"))
    if family == "no_cancellation":
        cases.append((f"{bid}/corner", [-12.0, 12.0], "corner", {"wall": True},
                      "the corner of the lowest r and the highest alpha"))
        for z in ((0.0, 0.0), (-6.0, 6.0), (-11.0, 11.0)):
            cases.append((f"{bid}/toward_{z[0]}_{z[1]}", list(z), "toward_limit", {"newton": "not Pass"},
                          "on the way to no dropout"))
    return cases


def verify_label(base, case_id, z, label, l, g, h, scales):
    s = screen_exact(base, z, g, h, l)
    w = wall_exact(base, z, g, h, l, scales)
    tau = s["tau"]
    record = {"tau": text(tau, 20), "det_minus_h": text(s["det"], 20), "definite": s["definite"]}
    if s["definite"]:
        record.update({"condition": text(s["condition"], 10), "gain_over_tau": text(s["gain"] / tau, 10),
                       "newton_inside_by": text(s["inside_by"], 10)})
    record["walls"] = w["walls"]
    record["wall_out_by_relative"] = [text(x, 10) for x in w["out_by"]]
    if "free_gain" in w:
        record["free_gain_over_tau"] = text(w["free_gain"] / tau, 10)
        record["free_inside_by"] = text(w["free_inside_by"], 10)
    def interior_ok():
        return s["definite"] and s["condition"] <= 1e8 and s["inside_by"] >= 1e-3
    if label == "interior_maximum":
        check(interior_ok() and s["gain"] <= mp.mpf("1e-6") * tau and not w["walls"], case_id)
    elif label == "near_maximum":
        check(interior_ok() and mp.mpf("1e-2") * tau <= s["gain"] <= tau / 2, case_id)
    elif label == "stopped_early":
        check(s["definite"] and s["condition"] <= 1e8 and s["gain"] >= 100 * tau, case_id)
    elif label == "saddle":
        check(s["det"] <= -mp.mpf("1e-6") * (h[0][0] ** 2 + h[1][1] ** 2) and not w["walls"], case_id)
    elif label == "toward_limit":
        decided = None
        if s["det"] <= -mp.mpf("1e-6") * (h[0][0] ** 2 + h[1][1] ** 2):
            decided = "Indefinite"
        elif s["definite"] and s["condition"] <= 1e8 and (s["gain"] >= 100 * tau or s["inside_by"] <= -1e-3):
            decided = "Moves"
        check(decided is not None and not w["walls"], case_id)
        record["decided"] = decided
    elif label in ("on_a_wall", "wall_not_stationary", "wall_pointing_in", "corner"):
        check(len(w["walls"]) >= 1, case_id)
        if label == "corner":
            check(len(w["walls"]) == 2 and all(x >= mp.mpf("1e-6") for x in w["out_by"]), case_id)
        elif label == "wall_pointing_in":
            check(len(w["walls"]) == 1 and w["out_by"][0] <= -mp.mpf("1e-6"), case_id)
        else:
            check(len(w["walls"]) == 1 and w["out_by"][0] >= mp.mpf("1e-6") and w["free_curvature"] > 0, case_id)
            if label == "on_a_wall":
                check(w["free_gain"] <= mp.mpf("1e-6") * tau and w["free_inside_by"] >= 1e-3, case_id)
            else:
                check(w["free_gain"] >= 100 * tau, case_id)
    else:
        raise SystemExit(f"unknown label {label}")
    return record


# ---------------------------------------------------------------- the key


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json"):
        refuse(folder / name)
    worst = mp.mpf(0)
    in_bases, in_cases, expected = [], [], []
    labels = {}
    for bid, family, rows, note in bases():
        mp.mp.dps = BASE_DPS
        base = Base(rows)
        in_bases.append({"id": bid, "family": family, "note": note,
                         "histories": [{"t": t, "cancelled": d, "weight": w} for t, d, w in rows]})
        points = [(f"{bid}/p{k}", list(z), "point", None, "a fixed point of the grid")
                  for k, z in enumerate(GENERIC)]
        if base.D > 0:
            z1 = 11.5
            mp.mp.dps = BASE_DPS
            z0 = float(mp.log(mpq(base.D)) + z1)
            points.append((f"{bid}/common", [z0, z1], "point",
                           None, "near common dropout: r / alpha = D / m at ln(alpha / m) = 11.5"))
        mp.mp.dps = BASE_DPS
        points += screen_cases(base, bid, family)
        for cid, z, label, expect, cnote in points:
            mp.mp.dps = base.dps(z[1])
            l, g, h = base.route2(z)
            g1, h1 = base.route1(z)
            scales = base.scales(z)
            entries2 = [g[0], g[1], h[0][0], h[0][1], h[1][1]]
            entries1 = [g1[0], g1[1], h1[0][0], h1[0][1], h1[1][1]]
            for e1, e2, A in zip(entries1, entries2, scales):
                gap = abs(e1 - e2) / A
                if gap > ROUTE_GAP:
                    raise SystemExit(f"{cid}: routes differ by {gap} of the scale")
                worst = max(worst, gap)
            case = {"id": cid, "base": bid, "n": base.n, "label": label,
                    "mean": text(l), "score": [text(x) for x in g],
                    "hessian": [[text(x) for x in row] for row in h],
                    "scale": [text(x, 20) for x in scales]}
            if expect is not None:
                case["expected"] = expect
                case["exact"] = verify_label(base, cid, z, label, l, g, h, scales)
                labels[label] = labels.get(label, 0) + 1
            in_cases.append({"id": cid, "base": bid, "z": z, "label": label, "note": cnote})
            expected.append(case)
            print(cid, label, file=sys.stderr)
    mp.mp.dps = BASE_DPS
    tolerances = {
        "entries": "8 (n + 5) 2^-53 A_e + 1e-300 for each of g0, g1, H00, H01, H11, with A_e in `scale`; "
                   "H10 equal to H01 bit for bit",
        "routes": "1e-45 A_e between route 1 (mp.diff) and route 2 (hyper-dual numbers)",
        "screen": "the expected outcome of each screen case exactly",
    }
    summary = {"cases": len(expected), "bases": len(in_bases), "screen_labels": labels,
               "largest_route_gap_relative_to_scale": text(worst, 5)}
    (folder / "inputs.json").write_text(json.dumps({"schema": 1, "bases": in_bases, "cases": in_cases},
                                                   indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps({"schema": 1, "tolerances": tolerances, "summary": summary,
                                                      "cases": expected}, indent=1) + "\n")
    print(json.dumps(summary), file=sys.stderr)


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema": 1,
        "data_origin": "Invented small bases and synthetic draws from recorded seeds. No customer data and no "
                       "published numerical observations.",
        "model": "Morrison and Schmittlein (1980), Organizational Behavior and Human Performance 25(2), 224-251, "
                 "DOI 10.1016/0030-5073(80)90065-3, equations (10) and (11).",
        "generator": {"path": "tools/reference/exponential_gamma_derivatives/generate.py", "sha256": sha(__file__)},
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
