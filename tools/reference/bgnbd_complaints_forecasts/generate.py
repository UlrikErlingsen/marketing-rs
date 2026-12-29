#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the purchase forecasts of the BG/NBD model with complaints.

Model: Rutger van Oest and George Knox (2011), "Extending the BG/NBD: A simple model of purchases and complaints",
International Journal of Research in Marketing 28(1), 30-37, DOI 10.1016/j.ijresmar.2010.11.001. A customer who is
active at the age `T` buys at the rate `lambda_p ~ Gamma(r + x, alpha + T)` and complains later at the rate
`lambda_c ~ Gamma(s + x_c, beta + T)`. A purchase is followed by a complaint with probability `mu`, and the customer
leaves after a purchase without one with probability `q_p` and after a complaint with probability `q_c`; the three are
beta distributed given the history. With `m = r + x + 1`, `t = tau / (alpha + T)` and `g = (1 - mu) q_p + mu q_c` the
discounted number of purchases until the horizon `H` is

    P(active) (r + x) / (alpha + T) integral_0^H exp(-delta tau) E[(1 + g t)^(-m) (1 + q_c tau / (beta + T))^(-(s + x_c))] dtau.

Every binary64 input is used at its exact value, and every sum of two inputs is exact. Working precision: 170 bits, 51
decimal digits, in the ball arithmetic of python-flint, which carries a bound of every rounding. The script reads no
Rust code and no output of the crate, and no route uses a table or an interpolation.

The values are written with 34 digits, more than are proven. The rules leave out about 1e-20 of a forecast, so the 170
bits say nothing about the last digits. What is proven is what two routes agree on: 18 digits of the forecasts and 22 of
the other values. A test in binary64 needs 17.

1. `powers`: `E(z) = E[(1 + z X)^(-m)]` for `X ~ Beta(p, q)`, the expectation over `q_p` for one `mu`, `q_c` and `tau`.
   Route one: the trapezoidal rule in the log odds of `X`, with log-gamma functions for the normaliser. Route two:
   `2F1(m, p; p + q; -z)`, or while a shape or `m` is above 3,000, where that series is long, a rigorous adaptive
   integration of the density over the log odds. They must agree to 1e-22 relative.
2. `forecasts`: the formula above. Both routes integrate over `tau` by Gauss-Legendre panels that double in width, and
   over two of the three probabilities by the trapezoidal rule in the log odds with stretched tails. Route one takes
   the expectation over `q_p` in closed form, `c^(-m) 2F1(m, u_p; u_p + v_p'; -(1 - mu) t / c)` with `c = 1 + mu q_c
   t`; route two takes the one over `mu`, `c^(-m) 2F1(m, a'; a' + b'; -(q_c - q_p) t / c)` with `c = 1 + q_p t`. The
   panels, their points and the steps differ too. A route takes a third trapezoidal sum instead of its closed form
   where the first shape of that law is above 45, and where a shape or `m` is above 3,000. They must agree to 1e-18
   relative. The key also holds the probability of being active at `T` (eq. 1, from log-gamma functions), and for a
   finite horizon the one of being active at `T + H`: the integrand above at `tau = H` without the discount, with `m =
   r + x`. The inputs are invented.
3. `mbgnbd`: the undiscounted purchases of the special case without complaints until the horizon `H`,
   `P(active) (r + x) / (alpha + T) integral_0^H E[(1 + q_p t)^(-m)] dtau`. Route one: the panels over `tau` of part 2
   with the closed form of part 1. Route two: the integral over `tau` in closed form,
   `(alpha + T) (1 - (1 + q_p H / (alpha + T))^(1 - m)) / ((m - 1) q_p)`, and the trapezoidal rule over `q_p`. They must
   agree to 1e-22 relative.

    python3 tools/reference/bgnbd_complaints_forecasts/generate.py generate DIR [PROCESSES]
    python3 tools/reference/bgnbd_complaints_forecasts/generate.py mbgnbd DIR
    python3 tools/reference/bgnbd_complaints_forecasts/generate.py seal DIR

"generate" writes inputs.json and expected.json; "mbgnbd" writes inputs_mbgnbd.json and expected_mbgnbd.json; "seal"
writes manifest.json with the SHA-256 of every other file in DIR and of this script. None replaces an existing file.
"generate" keeps every finished forecast in DIR/parts, in a file whose name holds a hash of this script and the version of
python-flint, so that a run that stopped goes on from there. It takes no answer from another version of the script, and in
the end it removes only the files with its own hash.
"""

import hashlib
import json
import math
import platform
import sys
import time
from decimal import Decimal
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import flint
from flint import acb, arb, ctx

BITS = 170
ctx.prec = BITS
# Terms are left out when they are below e^-CUT of the sum.
CUT = 54.0
LONG = 3000.0
# Above this first shape the closed forms need many times the bits.
FIRST = 45.0

NAMES = (
    "r alpha u_p v_p a b s beta u_c v_c repeat_purchases same_day_complaints lagged_complaints "
    "last_event_had_complaint last_event_age observed_age horizon discount"
).split()

POWER_SHAPES = [
    # p, q, m
    (0.8, 5.2, 3.5),
    (0.5, 3.0, 1.005),
    (0.6, 8.0, 6.7),
    (2.0, 6.0, 4.5),
    (5.0, 1.5, 12.0),
    (1.0, 1.0, 1.5),
    (0.05, 1.05, 1.005),
    (0.005, 30.0, 40.0),
    (1e-6, 2.0, 3.5),
    (20.0, 1.5, 40.0),
    (20.0, 1.5, 1e5),
    (0.9, 215.0, 254.0),
    (1e3, 1e3, 3.5),
    (1e3, 30.0, 40.0),
    (2.0, 1e5, 3.5),
    (1e5, 1e5, 1.5),
    (1e5, 1e5, 40.0),
    (1e5, 4.2, 1e3),
    (1e4, 3e4, 1e5),
    (0.8, 1e5, 1e5),
    # A law with almost all its weight at one, and a long thin tail that holds much of the expectation.
    (2.0, 1e-25, 21.0),
    (0.3, 1e-9, 4.5),
]
POWER_PLACES = [1e-12, 1e-4, 0.03, 0.9, 7.0, 150.0, 1e4, 3e6, 1e9]

ORDINARY = (1.5, 40.0, 0.8, 3.2, 0.25, 12.0, 0.12, 25.0, 4.0, 6.0, 2, 1, 1, 1, 20.0, 35.0)
SECOND = (0.7, 10.0, 0.6, 3.0, 1.2, 9.0, 0.4, 20.0, 1.1, 4.0, 5, 1, 2, 0, 30.0, 52.0)


def _with(base, **changes):
    row = dict(zip(NAMES, base))
    row.update(changes)
    return tuple(row[name] for name in NAMES[:16])


PAIRS = [
    (5.0, 100.0),
    (50.0, 500.0),
    (100.0, 1000.0),
    (300.0, 1000.0),
    (1000.0, 1000.0),
    (0.05, 1000.0),
    (1000.0, 0.05),
]


def _shapes(share=None, complaint=None):
    """The ordinary customer with the given shapes of the complaint share or of the dropout after a complaint."""
    changes = {}
    if share:
        changes.update(a=share[0], b=share[1])
    if complaint:
        changes.update(u_c=complaint[0], v_c=complaint[1])
    return _with(ORDINARY, **changes)


# A horizon of None is an infinite one.
FORECASTS = [
    (*ORDINARY, 26.0, 0.0),
    (*ORDINARY, 26.0, 0.005),
    (*ORDINARY, 1000.0, 0.005),
    (*ORDINARY, None, 0.005),
    (*SECOND, 1e-6, 0.0),
    (*SECOND, 26.0, 0.0),
    (*SECOND, 1e6, 0.0),
    (*SECOND, None, 3.0),
    (*SECOND, None, 1e-4),
    # Few purchases: exponents close to one, and no event since the first purchase.
    (0.005, 40.0, 0.8, 3.2, 0.25, 12.0, 0.12, 25.0, 4.0, 6.0, 0, 0, 0, 0, 0.0, 35.0, 1000.0, 0.0),
    (0.005, 1.0, 0.5, 2.0, 0.05, 2.0, 0.05, 1.0, 0.5, 2.0, 2, 1, 1, 1, 20.0, 35.0, 1000.0, 0.0),
    (0.3, 0.001, 0.6, 3.0, 1.2, 9.0, 0.4, 0.001, 1.1, 4.0, 0, 0, 0, 0, 0.0, 0.01, 1000.0, 0.0),
    # Small shapes.
    (2.0, 1.0, 0.05, 0.5, 1.2, 9.0, 0.4, 20.0, 1.1, 4.0, 1, 0, 0, 0, 3.0, 4.0, 100.0, 0.0),
    (2.0, 1.0, 0.5, 0.05, 0.3, 0.5, 0.4, 20.0, 0.3, 0.4, 1, 0, 0, 0, 3.0, 4.0, 100.0, 0.0),
    # Many purchases.
    (3.0, 20.0, 0.9, 4.0, 2.0, 8.0, 1.0, 30.0, 1.5, 5.0, 250, 40, 3, 0, 500.0, 510.0, 100.0, 0.0),
    (3.0, 20.0, 0.9, 4.0, 2.0, 8.0, 1.0, 30.0, 1.5, 5.0, 250, 40, 3, 0, 500.0, 510.0, 5000.0, 0.001),
    # Large shapes of the dropout after a purchase.
    (*_with(ORDINARY, u_p=20.0, v_p=1.5), 5000.0, 0.0),
    (*_with(ORDINARY, u_p=1e3, v_p=1e3), 1000.0, 0.0),
    (*_with(ORDINARY, u_p=2.0, v_p=1e5), 1000.0, 0.0),
    (*_with(ORDINARY, u_p=1e4, v_p=3e4), 1000.0, 0.01),
    (*_with(ORDINARY, u_p=1e5, v_p=1e5), 100.0, 0.0),
    (*_with(ORDINARY, u_p=1e5, v_p=1e5), 1000.0, 0.0),
    # Rates that turn at very different ages.
    (0.3, 1000.0, 0.8, 3.2, 0.25, 12.0, 2.0, 6.0, 0.8, 2.0, 1, 1, 0, 1, 0.5, 1.0, 52.0, 0.0),
    (0.3, 1000.0, 0.8, 3.2, 0.25, 12.0, 2.0, 6.0, 0.8, 2.0, 1, 1, 0, 1, 0.5, 1.0, None, 0.002),
    (0.05, 40.0, 0.8, 3.2, 2.0, 6.0, 4.0, 1.0, 2.0, 4.0, 0, 0, 0, 0, 0.0, 2.0, 100.0, 0.0),
    (0.5, 500.0, 0.8, 3.2, 1.2, 9.0, 5.0, 1.0, 1.1, 4.0, 1, 0, 1, 1, 0.5, 1.0, 100.0, 0.0),
    # The customer of the older key of this module whose endless forecast is the least exact there.
    (8.0, 1.0, 1.0, 80.0, 1.2, 12.0, 1.0, 20.0, 1.0, 80.0, 2, 0, 0, 0, 0.4, 0.5, None, 0.0001),
    # The complaint share and the dropout after a complaint, from shapes in the tens to large and unequal ones. A row
    # with a short horizon follows one with a long horizon.
    *((*_shapes(share=pair), horizon, 0.0) for pair in PAIRS for horizon in (1000.0, 26.0)),
    *((*_shapes(complaint=pair), horizon, 0.0) for pair in PAIRS for horizon in (1000.0, 26.0)),
    (*_shapes((300.0, 1000.0), (100.0, 1000.0)), None, 0.005),
    (*_shapes((1000.0, 1000.0), (1000.0, 1000.0)), 200.0, 0.01),
    # Purchases that turn at `alpha + T` although `r` is near zero, with no other rate that turns earlier.
    (0.005, 40.0, 0.8, 3.2, 0.25, 12.0, 0.12, 1e5, 4.0, 6.0, 0, 0, 0, 0, 0.0, 35.0, 1e4, 0.0),
    # Many purchases per unit of time, over 10,000 times the observed age: those who stay seldom leave.
    (19.0, 1.0, 0.8, 3.2, 0.25, 3.0, 0.12, 25.0, 0.05, 6.0, 0, 0, 0, 0, 0.0, 1.0, 2e4, 0.0),
    # The time without a complaint, far beyond `beta + T`, decides who stays.
    (0.3, 1e4, 0.8, 3.2, 0.25, 12.0, 20.0, 0.5, 6.0, 3.0, 0, 0, 0, 0, 0.0, 0.5, 1e5, 0.0),
    # Those who stay are the ones whose every purchase is followed by a complaint and who never leave after one.
    (20.0, 40.0, 30.0, 5.0, 0.25, 6.0, 0.12, 25.0, 0.05, 6.0, 0, 1, 0, 1, 0.0, 35.0, 1e6, 0.0),
    # A silence of over 1e308 times `alpha`.
    (1e-3, 1e-285, 1.0, 1.0, 1.0, 1.0, 1.0, 1e25, 1.0, 1.0, 0, 0, 0, 0, 0.0, 1e25, 1e25, 0.0),
    # Complaints that come 1e10 times faster than purchases.
    (1.0, 1e5, 0.5, 3.0, 0.5, 3.0, 3.0, 1e-5, 2.0, 1.0, 0, 0, 0, 0, 0.0, 1e-5, 1000.0, 0.0),
    # Almost every customer leaves at the first complaint, or at the next purchase, and the rest make up the survivors.
    (30.0, 10.0, 2.0, 3.0, 0.7, 2.0, 20.0, 5.0, 2.0, 1e-25, 0, 0, 0, 0, 0.0, 1.0, 1000.0, 0.0),
    (20.0, 100.0, 2.0, 1e-25, 0.5, 20.0, 1.0, 1000.0, 1.0, 1.0, 0, 1, 0, 1, 0.0, 1.0, 1515.0, 0.0),
    # An ordinary customer in a unit of time that makes every age far smaller than 1e-12.
    (1.5, 4e-17, 0.8, 3.2, 0.25, 12.0, 0.12, 2.5e-17, 4.0, 6.0, 2, 1, 1, 1, 2e-17, 3.5e-17, 1e-15, 0.0),
    (1.5, 4e-17, 0.8, 3.2, 0.25, 12.0, 0.12, 2.5e-17, 4.0, 6.0, 2, 1, 1, 1, 2e-17, 3.5e-17, None, 5e15),
]


def digits(value, count=34):
    return value.mid().str(count, radius=False)


def apart(one, two):
    return abs(float((one / two - 1).mid()))


def ln_beta(p, q):
    return p.lgamma() + q.lgamma() - (p + q).lgamma()


def log1pexp(y):
    """ln(1 + e^y)."""
    return y.exp().log1p() if y < 0 else y + (-y).exp().log1p()


def ends(p, q):
    """The log odds on either side of the mode where the density of Beta(p, q) in the log odds is e^-(CUT + 8) of it."""
    top = math.log(p / q)

    def height(y):
        soft = math.log1p(math.exp(-abs(y)))
        return p * (min(y, 0.0) - soft) - q * (max(y, 0.0) + soft)

    out = []
    for side in (-1.0, 1.0):
        d = 1e-4
        while height(top + side * d) > height(top) - CUT - 8.0:
            d *= 1.1
        out.append(top + side * d)
    return out


def grid(p, q, left, right, reach, goal):
    """The points `(x, ln weight)` of the trapezoidal rule for `X ~ Beta(p, q)`.

    `left` and `right` are the exponents by which the rest of the integrand can move the law towards 0 and towards 1.
    The step `h` makes the characteristic function of the narrowest such law `e^-goal` at `2 pi / h`, by the leading terms
    of Stirling's series for `|Gamma(p + i w) / Gamma(p)|`; the error of the rule is about twice that. Whether the step is
    small enough is not assumed: the two routes have different steps and must agree.
    The variable `s` gives the log odds `y = s - e^(-(s - low)) + e^(s - high)`: equal steps in the middle, and double
    exponential decay in the tails, which start where the integrand has become an exponential of `y`.
    """
    fp, fq = float(p), float(q)
    narrow = max(min(fp, fq + left), min(fq, fp + right))
    w = math.sqrt(2.0 * goal * narrow) + goal
    for _ in range(20):
        turn = math.atan(w / narrow)
        w -= (w * turn - 0.5 * narrow * math.log1p((w / narrow) ** 2) - goal) / turn
    h = 2.0 * math.pi / w
    start, stop = ends(fp, fq + left)[0], ends(fp + right, fq)[1]
    # A steep rest moves the law by up to the log odds at which `1 + z x` turns.
    start -= math.log1p(reach) if left else 0.0
    stop += math.log1p(reach) if right else 0.0
    low = -4.0 - math.log1p(max(fp + fq, (1.0 + left) * (1.0 + reach)))
    high = 4.0 + math.log1p(max(fp + fq, (1.0 + right) * (1.0 + reach) if right else 0.0))
    norm = ln_beta(p, q)
    out = []
    for side in (-1, 1):
        k = 0 if side < 0 else 1
        while True:
            s = (arb(side * k) + arb(3) / 8) * arb(h)
            before, after = (-(s - low)).exp(), (s - high).exp()
            y = s - before + after
            if (side < 0 and y < start) or (side > 0 and y > stop):
                break
            ln_x, ln_u = -log1pexp(-y), -log1pexp(y)
            out.append((ln_x.exp(), p * ln_x + q * ln_u - norm + ((1 + before + after) * h).log()))
            k += 1
    return out, [(float(x), float(w)) for x, w in out]


def closed(m, p, q, z):
    """E[(1 + z X)^(-m)] for X ~ Beta(p, q) and z > -1."""
    # The midpoint is exact, so that more bits help where a form cancels. Its error is that of `z`, a few units in the
    # 50th digit.
    z = z.mid()
    # Three equal forms of the series: the first two are short, and the third has positive terms only.
    share = z / (1 + z)
    forms = (
        lambda: (1 + z) ** (-p) * share.hypgeom_2f1(p, p + q - m, p + q),
        lambda: (-z).hypgeom_2f1(m, p, p + q),
        lambda: (1 + z) ** (-m) * share.hypgeom_2f1(m, q, p + q),
    )
    for bits in (BITS, 4 * BITS, 16 * BITS):
        for form in forms if z > 0 else forms[1:2]:
            ctx.prec = bits
            value = form()
            ctx.prec = BITS
            if value.is_finite() and value.rel_accuracy_bits() > 100:
                return value
    raise ArithmeticError(f"2F1 at {m} {p} {q} {z}")


def summed(m, points, z):
    exact, rough = points
    fz, fm = float(z), float(m)
    height = [w - fm * math.log1p(fz * x) for x, w in rough]
    least = max(height) - CUT
    total = arb(0)
    for (x, w), h in zip(exact, height):
        if h > least:
            total += (w - m * (z * x).log1p()).exp()
    return total


# ---------------------------------------------------------------- powers


def rough_power(p, q, m, z):
    """ln of an upper bound of `E(z)` for large shapes, roughly: the largest value of the integrand's logarithm, less that
    of the density."""
    def height(y, tilt):
        x = 1.0 / (1.0 + math.exp(-y))
        soft = math.log1p(math.exp(-abs(y)))
        return p * (min(y, 0.0) - soft) - q * (max(y, 0.0) + soft) - tilt * math.log1p(z * x)

    places = [-60.0 + 0.01 * k for k in range(12001)]
    return max(height(y, m) for y in places) - max(height(y, 0.0) for y in places)


def power(row):
    p, q, m, z = (arb(v) for v in row)
    fm, fz = float(m), float(z)
    one = summed(m, grid(p, q, fm, 0.0, fz, 57.0), z)
    if max(row[:3]) <= LONG:
        two = closed(m, p, q, z)
    else:
        # The density over the log odds, relative to a height near its largest value.
        start, stop = ends(row[0], row[1] + fm)[0] - math.log1p(fz), ends(row[0], row[1])[1]
        norm = ln_beta(p, q)
        rough = lambda y: float(
            (-p * log1pexp(-arb(y)) - q * log1pexp(arb(y)) - m * (z / (1 + (-arb(y)).exp())).log1p() - norm).mid()
        )
        lo, hi = start, stop
        for _ in range(200):
            a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            lo, hi = (a, hi) if rough(a) < rough(b) else (lo, b)
        top = rough(lo)

        def edge(side):
            d = 1e-4
            while rough(lo + side * d) > top - CUT - 12.0 and d < 1e5:
                d *= 1.1
            return lo + side * d

        def density(y, analytic):
            grown = 1 + y.exp()
            if not (grown.real > 0 and (1 + (1 + z) * y.exp()).real > 0):
                return acb("nan")
            ln_u = -grown.log()
            return (p * (y + ln_u) + q * ln_u - m * ((1 + (1 + z) * y.exp()).log() + ln_u) - norm - top).exp()

        width = min(1.0, 3.0 / math.sqrt(min(max(row[0], row[1]), min(row[0], row[1]) + fm)))
        left, right = edge(-1.0), edge(1.0)
        count = int((right - left) / width) + 1
        two = arb(0)
        for k in range(count):
            a, b = left + (right - left) * k / count, left + (right - left) * (k + 1) / count
            two += acb.integral(density, a, b, abs_tol=arb(2) ** -100, rel_tol=arb(2) ** -100).real
        two *= arb(top).exp()
    return digits(one), apart(one, two)


# ------------------------------------------------------------- forecasts


def legendre(count):
    out = []
    for i in range(count):
        x, w = arb.legendre_p_root(count, i, weight=True)
        out.append(((1 + x) / 2, w / 2))
    return out


@lru_cache(maxsize=2)
def setting(row, route, more=1):
    c = dict(zip(NAMES, row))
    x, same, lagged = c["repeat_purchases"], c["same_day_complaints"], c["lagged_complaints"]
    e = {k: arb(c[k]) for k in NAMES[:10]}
    purchase = (e["u_p"], e["v_p"] + (x - same + 1))
    share = (e["a"] + same, e["b"] + (x - same + 1))
    complaint = (e["u_c"], e["v_c"] + same + lagged)
    age = arb(c["observed_age"])
    m, s = e["r"] + x + more, e["s"] + lagged
    scale, later = e["alpha"] + age, e["beta"] + age
    discount, horizon = arb(c["discount"]), c["horizon"]
    # Beyond this age the discount is below e^-60.
    end = arb(horizon) if horizon is not None else arb(60) / discount
    if c["discount"] > 0 and end * discount > 60:
        end = arb(60) / discount
    reach = float(end / scale)
    goal = 46.0 if route == 1 else 49.0
    fm = float(m)
    qc = grid(*complaint, fm + float(s), 0.0, max(reach, float(end / later)), goal)
    share_grid = lambda: grid(*share, fm, fm, reach, goal)
    purchase_grid = lambda: grid(*purchase, fm, 0.0, reach, goal)
    inner, outer = (purchase, share_grid()) if route == 1 else (share, purchase_grid())
    points = None
    if float(inner[0]) > FIRST or max(float(inner[0]), float(inner[1]), fm) > LONG:
        points = purchase_grid() if route == 1 else share_grid()
    return m, s, scale, later, discount, end, qc, outer, inner, points


def survival(task):
    """The integrand at one age, times its weight; with `more = 0`, the probability of staying active until that age."""
    row, route, tau, weight, more = task
    tau, weight = arb(tau), arb(weight)
    m, s, scale, later, discount, _, qc, outer, inner, points = setting(row, route, more)
    t = tau / scale
    ft, fm, fs, fl = float(t), float(m), float(s), float(tau / later)
    # Upper bounds of the terms, from an expectation of at most one, in falling order.
    bounds = []
    for i, (c, wc) in enumerate(qc[1]):
        first = wc - fs * math.log1p(fl * c)
        for j, (o, wo) in enumerate(outer[1]):
            bounds.append((first + wo - fm * math.log1p(ft * (o * c if route == 1 else min(o, c))), i, j))
    bounds.sort(reverse=True)
    factor = [w - s * (tau / later * c).log1p() for c, w in qc[0]]
    total, least = arb(0), -math.inf
    for k, (bound, i, j) in enumerate(bounds):
        if bound < least:
            break
        c, (o, w) = qc[0][i][0], outer[0][j]
        if route == 1:
            base = 1 + o * c * t
            z = (1 - o) * t / base
        else:
            base = 1 + o * t
            z = (c - o) * t / base
        inside = closed(m, *inner, z) if points is None else summed(m, points, z)
        total += (factor[i] + w - m * base.log()).exp() * inside
        if k % 64 == 0:
            least = math.log(float(total)) - CUT if float(total) > 0 else -math.inf
    return (weight * total * (-discount * tau).exp()).mid().str(50, radius=False)


def ages(row, route):
    m, s, scale, later, discount, end, *_ = setting(row, route)
    # The first panel ends where the first of the three factors of the integrand turns.
    width = scale / m
    if later / (s + 1) < width:
        width = later / (s + 1)
    if discount > 0 and 1 / discount < width:
        width = 1 / discount
    if route == 2:
        width *= arb(5) / 6
    rule = legendre(28 if route == 1 else 30)
    out, low = [], arb(0)
    while low < end:
        last = not low + arb(7) / 5 * width < end
        high = end if last else low + width
        out += [(row, route, (low + (high - low) * u).str(50, radius=False), ((high - low) * w).str(50, radius=False), 1) for u, w in rule]
        if last:
            break
        low, width = high, 2 * width
    return out


def active(row):
    """The probability of being active at the observed age (van Oest and Knox 2011, eq. 1)."""
    c = dict(zip(NAMES, row))
    e = {k: arb(c[k]) for k in NAMES[:10]}
    x, same, lagged, last = (c[k] for k in NAMES[10:14])
    now, then = arb(c["observed_age"]), arb(c["last_event_age"])
    gap = (
        ln_beta(e["u_p"] + (1 - last), e["v_p"] + (x - same + last))
        + ln_beta(e["u_c"] + last, e["v_c"] + (same + lagged - last))
        - ln_beta(e["u_p"], e["v_p"] + (x - same + 1))
        - ln_beta(e["u_c"], e["v_c"] + (same + lagged))
        + (e["r"] + x) * ((e["alpha"] + now) / (e["alpha"] + then)).log()
        + (e["s"] + lagged) * ((e["beta"] + now) / (e["beta"] + then)).log()
    )
    return 1 / (1 + gap.exp())


def forecast(pool, row):
    """The forecast, and the probability of being active at the horizon where it is finite, each with the gap between
    the routes."""
    values, stays = [], []
    now = active(row)
    for route in (1, 2):
        if row[16] is not None:
            plain = (*row[:17], 0.0)
            stays.append(pool.apply_async(survival, ((plain, route, str(Decimal(row[16])), "1", 0),)))
        m, _, scale, *_ = setting(row, route)
        total = arb(0)
        for value in pool.imap_unordered(survival, ages(row, route), chunksize=4):
            total += arb(value)
        values.append(now * (m - 1) / scale * total)
    found = {"discounted_expected_purchases": digits(values[0]), "active_at_age": digits(now)}
    gaps = [apart(*values)]
    if stays:
        stays = [now * arb(stay.get()) for stay in stays]
        found["active_at_horizon"] = digits(stays[0])
        gaps.append(apart(*stays))
    return found, gaps


# ---------------------------------------------------------------- mbgnbd

PLAIN_NAMES = "r alpha u_p v_p repeat_purchases last_repeat_age observed_age horizon".split()
PLAIN = [
    (0.7, 10.0, 0.6, 3.0, 5, 30.0, 52.0, 26.0),
    (0.7, 10.0, 0.6, 3.0, 5, 30.0, 52.0, 1000.0),
    (0.005, 10.0, 0.6, 3.0, 0, 0.0, 52.0, 1000.0),
    (0.005, 10.0, 0.6, 3.0, 0, 0.0, 52.0, 60000.0),
    (0.001, 5.0, 0.9, 2.0, 0, 0.0, 5.0, 10000.0),
    (1.0, 1e-18, 1.0, 1.0, 0, 0.0, 1e-18, 1e-12),
]


def plain(row):
    c = dict(zip(PLAIN_NAMES, row))
    e = {k: arb(c[k]) for k in PLAIN_NAMES}
    x = c["repeat_purchases"]
    p, q = e["u_p"], e["v_p"] + (x + 1)
    scale, shape = e["alpha"] + e["observed_age"], e["r"] + x
    now = 1 / (1 + p / (e["v_p"] + x) * (scale / (e["alpha"] + e["last_repeat_age"])) ** shape)
    end = e["horizon"]
    one, low, width = arb(0), arb(0), scale / (shape + 1)
    rule = legendre(40)
    while low < end:
        high = low + width if low + arb(7) / 5 * width < end else end
        for u, w in rule:
            one += (high - low) * w * closed(shape + 1, p, q, (low + (high - low) * u) / scale)
        if not high < end:
            break
        low, width = high, 2 * width
    reach = end / scale
    two = arb(0)
    for x_p, w in grid(p, q, float(shape) + 1.0, 0.0, float(reach), 57.0)[0]:
        # 1 - (1 + x reach)^(-shape), over x
        two += w.exp() * -(-shape * (x_p * reach).log1p()).expm1() / x_p
    two *= scale / shape
    values = [now * shape / scale * v for v in (one, two)]
    assert apart(*values) < 1e-22, (row, values)
    return digits(values[0])


# ------------------------------------------------------------------ files


def write(path, value):
    with open(path, "x", encoding="utf-8") as file:
        json.dump(value, file, indent=1, ensure_ascii=False)
        file.write("\n")


def generate(folder, processes):
    began = time.time()
    parts = folder / "parts"
    # Answers of another version of this script or of the library are never read.
    version = hashlib.sha256(Path(__file__).read_bytes() + flint.__version__.encode()).hexdigest()[:16]
    names = [parts / f"{number:03}-{version}.json" for number in range(len(FORECASTS))]
    parts.mkdir(exist_ok=True)
    # `E(z)` below about 1e-300 is outside the binary64 range, and `E` falls with the tilt of the law.
    rows = [(*shape, z) for shape in POWER_SHAPES for z in POWER_PLACES if rough_power(*shape, z) > -690.0]
    forecasts = []
    with Pool(processes) as pool:
        found = pool.map(power, rows, chunksize=1)
        for row, (value, gap) in zip(rows, found):
            assert gap < 1e-22, (row, value, gap)
        print(f"powers: {len(rows)}, largest gap {max(g for _, g in found):.1e}, {time.time() - began:.0f} s", flush=True)
        for number, (part, row) in enumerate(zip(names, FORECASTS)):
            if part.exists():
                kept = json.loads(part.read_text())
                assert kept["row"] == list(row), part
            else:
                value, gaps = forecast(pool, row)
                assert max(gaps) < 1e-18, (row, value, gaps)
                kept = {"row": row, "value": value, "gaps": gaps}
                write(part, kept)
                print(f"{number} {row}: {value} gaps {gaps}, {time.time() - began:.0f} s", flush=True)
            forecasts.append(kept)
    print(f"forecasts: {len(forecasts)}, largest gap {max(max(f['gaps']) for f in forecasts):.1e}")
    write(
        folder / "inputs.json",
        {
            "powers": [dict(zip(("p", "q", "m", "z"), row)) for row in rows],
            "forecasts": [dict(zip(NAMES, row)) for row in FORECASTS],
        },
    )
    write(folder / "expected.json", {"powers": [v for v, _ in found], "forecasts": [f["value"] for f in forecasts]})
    for part in names:
        part.unlink()
    if not any(parts.iterdir()):
        parts.rmdir()


def mbgnbd(folder):
    write(folder / "inputs_mbgnbd.json", [dict(zip(PLAIN_NAMES, row)) for row in PLAIN])
    write(folder / "expected_mbgnbd.json", [plain(row) for row in PLAIN])


def seal(folder):
    def entry(path):
        data = path.read_bytes()
        return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    write(
        folder / "manifest.json",
        {
            "schema": 1,
            "data_origin": "Invented parameters and histories; no customer data and no published numerical observations.",
            "model": "van Oest and Knox (2011), doi:10.1016/j.ijresmar.2010.11.001.",
            "generator": {
                "path": "tools/reference/bgnbd_complaints_forecasts/generate.py",
                "sha256": entry(Path(__file__))["sha256"],
            },
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "packages": {"python-flint": flint.__version__},
            "files": {p.name: entry(p) for p in sorted(folder.iterdir()) if p.name != "manifest.json"},
        },
    )


if __name__ == "__main__":
    command, target = sys.argv[1], Path(sys.argv[2])
    if command == "generate":
        generate(target, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif command == "mbgnbd":
        mbgnbd(target)
    elif command == "seal":
        seal(target)
    else:
        raise SystemExit(__doc__)
