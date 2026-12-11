#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the means of a gamma-gamma fit at a model limit.

Model: Peter S. Fader and Bruce G. S. Hardie (2013), "The Gamma-Gamma Model of Monetary Value", the authors' technical
note: equation 1b, the density of the average `m` of `x` repeat purchases,
`Gamma(p x + q) / (Gamma(p x) Gamma(q)) v^q m^(p x - 1) x^(p x) / (v + x m)^(p x + q)`; the population mean
`p v / (q - 1)` (for `q > 1`) and the conditional mean `p (v + x m) / (p x + q - 1)` of the expected spend per
purchase, which the module documentation of `gamma_gamma` cites as the note's equations 3 and 5. The two limit models
and the means at each limit are derived in the module documentation of `gamma_gamma` and of
`src/gamma_gamma/limits.rs`:

- a common spend rate, `q -> inf` and `v -> inf` with `q / v = rate`: `m` is gamma with shape `p x` and rate
  `x rate`; the population mean and every conditional mean tend to `p / rate`.
- no spend variation, `p -> inf` and `v -> 0` with `p v = scale`: `m` is inverse gamma with shape `q` and scale
  `scale`; the conditional mean of a history tends to its own average `m`, and the population mean is
  `scale / (q - 1)` along the whole path, which exists only for `q > 1`.

The key has two parts.

1. `models`: the means of a limit model at given parameters, and at given histories `(x, m)`. Route one: the closed
   limit forms `p / rate`, `scale / (q - 1)` and `m`, at 60 digits. Route two: the population and conditional means of
   the full model far along the limit's path, at a concentration `C = 10^80 (1 + K)` with `K` the size of the other
   terms of the formula (`p x + x m rate` for a common rate, `scale / m + |q - 1|` for no spend variation), at 240
   digits: a common rate with `q = C` and `v = C / rate`, no spend variation with `p = C` and `v = scale / C`. Along
   the path of no spend variation `p v / (q - 1)` is `scale / (q - 1)` exactly, so its population mean has another
   route two: the mean of the inverse gamma law, `scale` times the integral of `y^(q - 2) e^-y / Gamma(q)` over
   `y > 0`, with the part below one integrated term by term (`sum over k of (-1)^k / (k! (q - 1 + k))`) and the part
   above one by mpmath's quadrature, at 60 digits; for `q <= 1` the part below one diverges and the key records that
   the mean does not exist. The routes must agree to `1e-50` relative (path) and `1e-40` relative (integral).
2. `fits`: both limit models fitted to each base over the shape's range `(-40, 40)` in `u = ln` shape, with the
   means of each at the fit. Route one: the closed-form center (the purchase-weighted mean `sum f x m / sum f x` of
   the averages, or their weighted harmonic mean `S / sum (f / m)`) and the root of the shape equation
   `sum W_x x (ln(s x) - digamma(s x)) = D` by bisection at 80 digits, the deviance `D` as in the module
   documentation of `src/gamma_gamma/limits.rs`; a root at or beyond an end of the range gives that end and the model
   there. The mean log likelihood is formed from the gamma or inverse gamma density with log-gamma functions; the term
   `T` of the local-maximum test from its closed form `s/2 (s A - B)`. Route two: a direct maximization of the mean of
   equation 1b at a concentration of `10^80` along the limit's path over `u` and `ln` center together (over `ln`
   center alone at an end of the range) by Newton's method with mpmath's numerical derivatives at 240 digits, from
   route one's point moved by `1e-6` in each coordinate; `T` as the mean of equation 1b at a concentration of `10^80`
   less the limit model's mean, times `10^80`; and the means of part 1's route two at route two's point. The routes
   must agree to `1e-25` relative in `u` and in the center, to `1e-25 (1 + M)` in the mean log likelihood (`M` the sum
   of the absolute values of its terms), to `1e-30 M_T` in `T` (`M_T = s/2 (s A + B)`), and to
   `1e-24 (1 + 1 / |s - 1|)` relative in a population mean of no spend variation and `1e-24` relative in the other
   means.

Each value is written to 40 significant digits, and a center also as a significand in `[1, 2)` and a power of two.
A value outside the binary64 range is recorded with `"range": "above"` or `"below"`; the script stops if a value lies
within `1e-10` relative of the largest binary64 number or of the smallest subnormal one, where the expected answer
would depend on the rounding.

The bases are synthetic: purchases drawn as sums of exponential draws formed with mpmath at 30 digits from Python's
integer random draws (seeds in `bases()`) and rounded to whole cents, subscription prices, prices at quantiles of an
inverse gamma law formed with mpmath and rounded to whole cents, and the same bases in cents and times powers of ten.
No customer data and no published observations. The script reads no Rust code and no output of the crate.

    python3 tools/reference/gamma_gamma_limit_forecasts/generate.py generate DIR
    python3 tools/reference/gamma_gamma_limit_forecasts/generate.py seal DIR

"generate" writes inputs.json and expected.json; "seal" writes manifest.json with the SHA-256 of every other file in
DIR and of this script. Neither replaces an existing file.
"""

import hashlib
import json
import platform
import random
import sys
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

WORKERS = 3
DIGITS = 60
FIT_DIGITS = 80
PATH_DIGITS = 240
RANGE = 40
KINDS = ("common", "none")
LARGEST = mp.mpf(float.fromhex("0x1.fffffffffffffp+1023"))
SMALLEST = mp.mpf(2) ** -1074
U32_MAX = 4294967295


def text(v, digits=40):
    return mp.nstr(v, digits, min_fixed=1, max_fixed=0) if v != 0 else "0"


def binary(v):
    y, n = mp.frexp(v)
    return [text(2 * y), int(n) - 1]


def exact(v):
    return mp.mpf(float(v))


def rounded(fraction):
    """The binary64 number nearest to an exact fraction (Python's correctly rounded conversion)."""
    return float(Fraction(fraction))


def value(v, edge=True):
    """A positive value with its range; stops at a value too near an end of the binary64 range."""
    with mp.workdps(DIGITS):
        for limit in (LARGEST, SMALLEST / 2):
            if edge and abs(v / limit - 1) < mp.mpf("1e-10"):
                raise RuntimeError(f"value {v} lies too near {limit}")
        out = {"value": text(v)}
        if v > LARGEST:
            out["range"] = "above"
        elif v < SMALLEST / 2:
            out["range"] = "below"
        return out


# --------------------------------------------------------------------------------------------------- part 1: models


def models():
    """The limit models at given parameters, with the histories at which their conditional means are keyed."""
    tiny, big = 5e-324, float.fromhex("0x1.fffffffffffffp+1023")
    ordinary = [[1, 25.0], [7, 12.5], [U32_MAX, 1e300], [3, tiny], [2, big]]
    cases = [
        ("common", 2.0, 0.08, ordinary),
        ("common", 3.5, 0.14, [[1, 9.99], [24, 19.99]]),
        ("common", 7e-18, 3e-19, ordinary),
        ("common", 2.3e17, 1e16, ordinary),
        ("common", 1e-300, 1e-300, [[1, 1.0]]),
        ("common", 2.0, 1e-310, [[1, 1.0]]),
        ("common", 1e300, 1e-10, [[1, 1.0]]),
        ("common", 1e-10, 1e300, [[1, 1.0]]),
        ("common", 1.25, tiny, [[1, 1.0]]),
        ("common", 1.0, 3.0, [[5, 2.0]]),
        ("none", 3.0, 50.0, ordinary),
        ("none", 1.5, 7.25, [[1, 9.99], [24, 19.99]]),
        ("none", 2.0, 1e308, ordinary),
        ("none", 1.0 + 2.0 ** -52, 1.0, [[1, 1.0]]),
        ("none", 1.0 + 2.0 ** -52, 1e300, [[1, 1.0]]),
        ("none", 2.0 + 2.0 ** -51, 3.0, [[1, 1.0]]),
        ("none", 2.3e17, 1e-300, ordinary),
        ("none", 1e300, 1e300, [[1, 1.0]]),
        ("none", 4.0, tiny, [[1, 1.0]]),
        ("none", 1.0, 10.0, ordinary),
        ("none", 1.0 - 2.0 ** -53, 10.0, [[1, 1.0]]),
        ("none", 0.5, 10.0, [[2, 3.0]]),
        ("none", 7e-18, 3e-19, ordinary),
    ]
    return [{"kind": k, "a": repr(a), "b": repr(b), "histories": [[x, repr(m)] for x, m in h]} for k, a, b, h in cases]


def path_conditional(kind, a, b, x, m):
    """Route two: the full model's conditional mean far along the limit's path."""
    with mp.workdps(PATH_DIGITS):
        a, b, x, m = exact(a), exact(b), mp.mpf(x), exact(m)
        if kind == "common":
            c = mp.mpf(10) ** 80 * (1 + a * x + x * m * b)
            p, q, v = a, c, c / b
        else:
            c = mp.mpf(10) ** 80 * (1 + b / m + abs(a - 1))
            p, q, v = c, a, b / c
        return p * (v + x * m) / (p * x + q - 1)


def path_population(kind, a, b):
    """Route two for a common rate: the full model's population mean far along the path."""
    with mp.workdps(PATH_DIGITS):
        a, b = exact(a), exact(b)
        c = mp.mpf(10) ** 80 * (1 + a)
        p, q, v = a, c, c / b
        return p * v / (q - 1)


def inverse_gamma_mean(q, scale):
    """Route two for no spend variation: `scale E[1 / y]` for `y` gamma with shape `q`, integrated; `None` for
    `q <= 1`, where the part below one diverges."""
    if q <= 1:
        return None
    if q > 100:
        inner_dps = max(DIGITS + 20, int(mp.log10(q)) + 120)
        with mp.workdps(inner_dps):
            m = q - 2
            s = mp.sqrt(m)
            log_norm = mp.loggamma(q)
            log_peak = m * mp.log(m) - m - log_norm
        with mp.workdps(DIGITS + 20):
            lo = max(mp.mpf(-40), (1 - m) / s)
            def integrand(t):
                with mp.workdps(inner_dps):
                    y = m + s * t
                    return mp.exp(m * mp.log(y) - y - log_norm - log_peak)
            upper = s * mp.exp(log_peak) * mp.quad(integrand, [lo, 0, 40])
            return scale * upper
    with mp.workdps(DIGITS + 20):
        series = mp.nsum(lambda k: (-1) ** k / (mp.factorial(k) * (q - 1 + k)), [0, mp.inf])
        log_norm = mp.loggamma(q)
        mode = max(q - 2, mp.mpf(1))
        width = 60 * mp.sqrt(q) + 60
        points = [mp.mpf(1)] + [t for t in (mode - width, mode, mode + width) if t > 1] + [mp.inf]
        upper = mp.quad(lambda y: mp.exp((q - 2) * mp.log(y) - y - log_norm), sorted(set(points)))
        return scale * (series * mp.exp(-log_norm) + upper)


def model_case(case):
    kind, a, b = case["kind"], float(case["a"]), float(case["b"])
    out = {}
    with mp.workdps(DIGITS):
        ea, eb = exact(a), exact(b)
        if kind == "common":
            one = ea / eb
            two = path_population(kind, a, b)
            if abs(two / one - 1) > mp.mpf("1e-50"):
                raise RuntimeError(f"population {case}: {one} {two}")
            out["population"] = value(one)
        elif a <= 1:
            if inverse_gamma_mean(ea, eb) is not None:
                raise RuntimeError(f"population {case}")
            out["population"] = {"exists": False}
        else:
            one = eb / (ea - 1)
            two = inverse_gamma_mean(ea, eb)
            if abs(two / one - 1) > mp.mpf("1e-40"):
                raise RuntimeError(f"population {case}: {one} {two}")
            out["population"] = value(one)
        conditional = []
        for x, m in case["histories"]:
            m = float(m)
            one = ea / eb if kind == "common" else exact(m)
            two = path_conditional(kind, a, b, x, m)
            if abs(two / one - 1) > mp.mpf("1e-50"):
                raise RuntimeError(f"conditional {case} {x} {m}: {one} {two}")
            conditional.append(value(one, edge=kind == "common"))
        out["conditional"] = conditional
    return out


# ----------------------------------------------------------------------------------------------------- part 2: bases


def exponential(rnd):
    """An exponential draw with mean one, from 53 random bits, at 30 digits."""
    with mp.workdps(30):
        return -mp.log((mp.mpf(rnd.getrandbits(53)) + mp.mpf(1) / 2) / 2 ** 53)


def purchase_cents(rnd, shape, mean_cents):
    """A purchase gamma with integer shape `shape` and mean `mean_cents`, in whole cents, at least one."""
    with mp.workdps(30):
        total = mp.fsum(exponential(rnd) for _ in range(shape))
        return max(1, int(mp.nint(total * mean_cents / shape)))


def common_rate_cents(seed, n, shape, mean_cents, counts):
    """`n` customers whose purchases all have one law; rows (x, total cents)."""
    rnd = random.Random(seed)
    rows = []
    for _ in range(n):
        x = rnd.randrange(*counts)
        rows.append((x, sum(purchase_cents(rnd, shape, mean_cents) for _ in range(x))))
    return rows


def plans_cents(seed, n):
    """`n` subscribers on four plans, every payment the plan's price; one in twenty changed plan once."""
    rnd = random.Random(seed)
    prices = [999, 999, 999, 999, 1499, 1499, 1499, 1999, 1999, 2999]
    rows = []
    for _ in range(n):
        x = rnd.randrange(1, 25)
        price = rnd.choice(prices)
        if x > 1 and rnd.randrange(20) == 0:
            k = rnd.randrange(1, x)
            rows.append((x, k * price + (x - k) * rnd.choice(prices)))
        else:
            rows.append((x, x * price))
    return rows


def inverse_gamma_prices(seed, n, q, scale_cents):
    """`n` customers whose every purchase has one price, at the quantiles (i + 1/2) / n of an inverse gamma law with
    shape `q` and scale `scale_cents` (bisection in `ln y` for the gamma quantile `y`), in whole cents, in an order and
    with counts from the seed; rows (x, total)."""
    rnd = random.Random(seed)
    order = list(range(n))
    rnd.shuffle(order)
    rows = []
    with mp.workdps(30):
        for i in order:
            target = (mp.mpf(i) + mp.mpf(1) / 2) / n
            # P(m <= t) = P(y >= scale / t) for y gamma with shape q: the upper regularized gamma function.
            lo, hi = mp.mpf(-80), mp.mpf(8)
            for _ in range(120):
                mid = (lo + hi) / 2
                if mp.gammainc(q, mp.exp(mid), mp.inf, regularized=True) > target:
                    lo = mid
                else:
                    hi = mid
            y = mp.exp((lo + hi) / 2)
            price = max(1, int(mp.nint(scale_cents / y)))
            x = rnd.randrange(1, 13)
            rows.append((x, x * price))
    return rows


def large_counts(seed, n, shape, mean):
    """`n` customers with counts from 10^6 to 4,294,967,295 and one purchase law of shape `shape` and mean `mean`: the
    average of `X` purchases, `mean (1 + z / sqrt(shape X))` with `z` the sum of twelve uniform draws less six (exact
    rationals from 32-bit integer draws), formed at 30 digits and rounded once; rows (x, m, 1)."""
    rnd = random.Random(seed)
    rows = []
    for _ in range(n):
        x = rnd.randrange(10 ** 6, U32_MAX + 1)
        z = sum(Fraction(rnd.getrandbits(32), 2 ** 32) for _ in range(12)) - 6
        with mp.workdps(30):
            m = mp.mpf(mean) * (1 + mp.mpf(z.numerator) / z.denominator / mp.sqrt(shape * x))
        rows.append([x, float(m), 1.0])
    return rows


def as_rows(cents_rows, unit, weights=None):
    """Rows (x, m, weight) with `m = total / (x unit)` rounded once from the exact fraction."""
    out = []
    for i, (x, total) in enumerate(cents_rows):
        w = 1.0 if weights is None else weights[i]
        out.append([x, rounded(Fraction(total) / (x * unit)), w])
    return out


def bases():
    out = []

    def add(name, rows, probes):
        out.append({"name": name, "rows": rows, "probes": probes})

    dollars = Fraction(100)
    common = common_rate_cents(20261211, 300, 3, 2500, (1, 9))
    add("common-rate-dollars", as_rows(common, dollars), [[1, 25.0], [8, 140.0], [U32_MAX, 0.01]])
    add("common-rate-cents", as_rows(common, Fraction(1)), [[1, 2500.0], [8, 14000.0], [U32_MAX, 1.0]])
    plans = plans_cents(20261212, 240)
    add("subscription-plans-dollars", as_rows(plans, dollars), [[1, 9.99], [12, 14.99], [24, 29.99]])
    add("subscription-plans-cents", as_rows(plans, Fraction(1)), [[1, 999.0], [12, 1499.0], [24, 2999.0]])
    heavy = inverse_gamma_prices(20261213, 160, mp.mpf("0.8"), 2000)
    add("heavy-tail-prices-dollars", as_rows(heavy, dollars), [[1, 9.99], [3, 250.0], [12, 1e6]])
    middle = inverse_gamma_prices(20261216, 160, mp.mpf("1.5"), 3000)
    add("prices-shape-1-5-dollars", as_rows(middle, dollars), [[1, 9.99], [3, 250.0]])
    add("common-rate-times-1e290", as_rows(common, Fraction(1, 10 ** 288)), [[1, 2.5e291], [U32_MAX, 1e300]])
    add("subscription-plans-times-1e-300", as_rows(plans, Fraction(10 ** 302)), [[1, 1e-299], [3, 5e-324]])
    pooled = plans_cents(20261213, 240)
    weights = [float(10 ** (i % 13 - 6)) for i in range(len(pooled))]
    add("subscription-plans-weights-1e-6-to-1e6", as_rows(pooled, dollars, weights), [[1, 9.99], [24, 29.99]])
    add("common-rate-large-counts", large_counts(20261216, 60, 2, 15), [[1, 15.0], [U32_MAX, 15.0]])
    return out


def counted(rows):
    """The rows of positive weight as exact (x, m, f), f = weight / W rounded as binary64, W summed in row order."""
    total = 0.0
    for r in rows:
        total += r[2]
    return [(mp.mpf(x), exact(m), exact(w / total)) for x, m, w in rows if w > 0]


def grouped(rows):
    """Rows with the same (x, m) merged, their f added exactly."""
    out = {}
    for x, m, f in rows:
        out[(x, m)] = out.get((x, m), 0) + f
    return [(x, m, f) for (x, m), f in out.items()]


# ---------------------------------------------------------------------------------------------- part 2: route one


def center(kind, rows):
    if kind == "common":
        return mp.fsum(f * x * m for x, m, f in rows) / mp.fsum(f * x for x, m, f in rows)
    return mp.fsum(f for _, _, f in rows) / mp.fsum(f / m for _, m, f in rows)


def ratio(kind, c, m):
    return m / c if kind == "common" else c / m


def shape(kind, s, x):
    return s * x if kind == "common" else s


def deviance(kind, c, rows):
    return mp.fsum(f * (x if kind == "common" else 1) * (ratio(kind, c, m) - 1 - mp.log(ratio(kind, c, m)))
                   for x, m, f in rows)


def shape_equation(kind, u, d, rows):
    s = mp.exp(u)
    return mp.fsum(f * (x if kind == "common" else 1) * (mp.log(shape(kind, s, x)) - mp.digamma(shape(kind, s, x)))
                   for x, m, f in rows) - d


def limit_log_density(kind, s, c, x, m):
    k = shape(kind, s, x)
    r = ratio(kind, c, m)
    return k * mp.log(k * r) - k * r - mp.loggamma(k) - mp.log(m)


def magnitude(kind, s, c, rows):
    return mp.fsum(f * (abs(shape(kind, s, x) * mp.log(shape(kind, s, x) * ratio(kind, c, m)))
                        + shape(kind, s, x) * ratio(kind, c, m) + abs(mp.loggamma(shape(kind, s, x)))
                        + abs(mp.log(m))) for x, m, f in rows)


def inward_parts(kind, s, c, rows):
    """A, B and C of the local-maximum term."""
    weight = (lambda x: x * x) if kind == "common" else (lambda x: 1 / x)
    a = mp.fsum(f * weight(x) * (ratio(kind, c, m) - 1) ** 2 for x, m, f in rows)
    b = mp.fsum(f * (x if kind == "common" else 1 / x) for x, m, f in rows)
    cc = mp.fsum(f * weight(x) * ratio(kind, c, m) ** 2 for x, m, f in rows)
    return a, b, cc


def route_one(kind, rows):
    c = center(kind, rows)
    d = deviance(kind, c, rows)
    if shape_equation(kind, mp.mpf(-RANGE), d, rows) <= 0:
        wall, u = "lower", mp.mpf(-RANGE)
    elif shape_equation(kind, mp.mpf(RANGE), d, rows) >= 0:
        wall, u = "upper", mp.mpf(RANGE)
    else:
        wall = None
        lo, hi = mp.mpf(-RANGE), mp.mpf(RANGE)
        for _ in range(300):
            mid = (lo + hi) / 2
            if shape_equation(kind, mid, d, rows) > 0:
                lo = mid
            else:
                hi = mid
        u = (lo + hi) / 2
    s = mp.exp(u)
    a, b, cc = inward_parts(kind, s, c, rows)
    return {"wall": wall, "u": u, "c": c, "d": d, "mean": mp.fsum(f * limit_log_density(kind, s, c, x, m)
                                                                  for x, m, f in rows),
            "magnitude": magnitude(kind, s, c, rows), "inward": s / 2 * (s * a - b), "inward_size": s / 2 * (s * a + b)}


# ---------------------------------------------------------------------------------------------- part 2: route two


def eq1b(p, q, v, x, m):
    a = p * x
    return (mp.loggamma(a + q) - mp.loggamma(a) - mp.loggamma(q) + q * mp.log(v) + (a - 1) * mp.log(m)
            + a * mp.log(x) - (a + q) * mp.log(v + x * m))


def full_parameters(kind, u, w, concentration):
    s, c = mp.exp(u), mp.exp(w)
    if kind == "common":
        p, q = s, concentration
    else:
        p, q = concentration, s
    return p, q, q * c / p


def path_mean(kind, u, w, rows, concentration=mp.mpf(10) ** 80):
    p, q, v = full_parameters(kind, u, w, concentration)
    lg_q = mp.loggamma(q)
    q_log_v = q * mp.log(v)
    by_x = {}
    total = []
    for x, m, f in rows:
        cached = by_x.get(x)
        if cached is None:
            a = p * x
            cached = (a, mp.loggamma(a + q) - mp.loggamma(a) - lg_q + q_log_v + a * mp.log(x))
            by_x[x] = cached
        a, base = cached
        total.append(f * (base + (a - 1) * mp.log(m) - (a + q) * mp.log(v + x * m)))
    return mp.fsum(total)


def newton(objective, point, free):
    point = list(point)
    tolerance = mp.mpf(10) ** -(mp.mp.dps // 4)
    for _ in range(80):
        g = [mp.diff(objective, point, tuple(1 if j == i else 0 for j in range(len(point)))) for i in free]
        h = mp.matrix(len(free), len(free))
        for a, i in enumerate(free):
            for b, j in enumerate(free):
                if b > a:
                    continue
                order = [0] * len(point)
                order[i] += 1
                order[j] += 1
                v = mp.diff(objective, point, tuple(order))
                h[a, b] = v
                h[b, a] = v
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
            return point
    raise RuntimeError("route two: Newton did not converge")


def route_two(kind, rows, one):
    with mp.workdps(PATH_DIGITS):
        s1 = mp.exp(one["u"])
        w1 = mp.log(one["c"])
        offset = mp.mpf("1e-6") / mp.sqrt(1 + s1 * max(x for x, _, _ in rows))
        start = [one["u"] + mp.mpf("1e-6"), w1 - offset]
        if one["wall"] is not None:
            start[0] = one["u"]
        free = [0, 1] if one["wall"] is None else [1]
        u, w = newton(lambda u, w: path_mean(kind, u, w, rows), start, free)
        mean = path_mean(kind, u, w, rows)
        # T: the full model at e = 10^-80 off the limit, less the limit model's mean, times 10^80; at route one's point.
        e = mp.mpf(10) ** -80
        limit = mp.fsum(f * limit_log_density(kind, s1, one["c"], x, m) for x, m, f in rows)
        inward = (path_mean(kind, one["u"], w1, rows, 1 / e) - limit) / e
        return u, mp.exp(w), mean, inward


# -------------------------------------------------------------------------------------------------- part 2: a case


def fit_case(args):
    index, kind, base = args
    with mp.workdps(PATH_DIGITS):
        rows = grouped(counted(base["rows"]))
    with mp.workdps(FIT_DIGITS):
        one = route_one(kind, rows)
    u2, c2, mean2, inward2 = route_two(kind, rows, one)
    with mp.workdps(FIT_DIGITS):
        s1, s2 = mp.exp(one["u"]), mp.exp(u2)
        gaps = {
            "log_shape": abs(u2 - one["u"]),
            "center": abs(c2 / one["c"] - 1),
            "mean": abs(mean2 - one["mean"]) / (1 + one["magnitude"]),
            "inward": abs(inward2 - one["inward"]) / one["inward_size"],
        }
        bars = {"log_shape": "1e-25", "center": "1e-25", "mean": "1e-25", "inward": "1e-30"}
        for name, gap in gaps.items():
            if not gap <= mp.mpf(bars[name]):
                raise RuntimeError(f"fit {base['name']} {kind}: routes differ in {name} by {gap}")
        public = [s1, s1 / one["c"]] if kind == "common" else [s1, s1 * one["c"]]
        means = {}
        if kind == "common":
            population = one["c"]
            with mp.workdps(PATH_DIGITS):
                cc = mp.mpf(10) ** 80 * (1 + s2)
                population2 = s2 * (cc * c2 / s2) / (cc - 1)
            bar = mp.mpf("1e-24")
        elif s1 > 1:
            population = s1 * one["c"] / (s1 - 1)
            population2 = inverse_gamma_mean(s2, s2 * c2)
            bar = mp.mpf("1e-24") * (1 + 1 / abs(s1 - 1))
        else:
            population = population2 = None
            bar = None
        if population is None:
            if s2 > 1:
                raise RuntimeError(f"fit {base['name']} {kind}: the routes disagree on q <= 1")
            means["population"] = {"exists": False}
        else:
            if not abs(population2 / population - 1) <= bar:
                raise RuntimeError(f"fit {base['name']} {kind}: population means differ {population} {population2}")
            means["population"] = value(population)
        conditional = []
        for x, m in base["probes"] + [[int(r[0]), r[1]] for r in base["rows"][:3]]:
            m = float(m)
            got = one["c"] if kind == "common" else exact(m)
            with mp.workdps(PATH_DIGITS):
                mx, mm = mp.mpf(x), exact(m)
                p, q, v = full_parameters(kind, u2, mp.log(c2), mp.mpf(10) ** 80 * (1 + s2 * mx + mx * mm / c2 * s2
                                                                                    + s2 * c2 / mm))
                two = p * (v + mx * mm) / (p * mx + q - 1)
            if not abs(two / got - 1) <= mp.mpf("1e-24"):
                raise RuntimeError(f"fit {base['name']} {kind}: conditional means differ at {x} {m}")
            conditional.append({"x": x, "m": repr(m), **value(got, edge=kind == "common")})
        means["conditional"] = conditional
        return {
            "base": index, "kind": kind, "wall": one["wall"], "log_shape": text(one["u"]), "center": text(one["c"]),
            "center_binary": binary(one["c"]), "mean": text(one["mean"]), "magnitude": text(one["magnitude"], 6),
            "inward": text(one["inward"]), "inward_size": text(one["inward_size"], 6),
            "public": [text(v) for v in public], **means,
            "route_two_gap": {k: text(v, 3) for k, v in gaps.items()},
        }


# ------------------------------------------------------------------------------------------------------------- files


def refuse(path):
    if path.exists():
        raise SystemExit(f"{path} exists; not replaced")


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json"):
        refuse(folder / name)
    cases = models()
    all_bases = bases()
    with Pool(WORKERS) as pool:
        model_values = pool.map(model_case, cases, chunksize=1)
        fits = pool.map(fit_case, [(i, kind, b) for i, b in enumerate(all_bases) for kind in KINDS], chunksize=1)
    inputs = {"schema": 1, "models": cases,
              "bases": [{"name": b["name"], "rows": [[x, repr(m), repr(w)] for x, m, w in b["rows"]],
                         "probes": [[x, repr(float(m))] for x, m in b["probes"]]} for b in all_bases]}
    expected = {"schema": 1, "models": model_values, "fits": fits}
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema": 1,
        "data_origin": "Synthetic bases: purchases drawn from Python's integer random draws, subscription prices, and "
                       "prices at quantiles of an inverse gamma law, in whole cents; no customer data and no published "
                       "numerical observations.",
        "model": "Fader and Hardie (2013), The Gamma-Gamma Model of Monetary Value, technical note, equation 1b and "
                 "the population and conditional means.",
        "generator": {"path": "tools/reference/gamma_gamma_limit_forecasts/generate.py", "sha256": sha(__file__)},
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
    {"generate": generate, "seal": seal}[sys.argv[1]](sys.argv[2])
