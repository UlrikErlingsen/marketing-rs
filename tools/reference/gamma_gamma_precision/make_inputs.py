#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write the inputs of the gamma-gamma precision key.

Usage: python3 -B make_inputs.py OUTPUT.json

Every input is a binary64 number built from exact operations only: decimal
literals, integer significands scaled by powers of two, and correctly rounded
products and quotients. No platform maths function (exp, log, pow) is called,
so the inputs are the same on every machine. Each case is (p, q, v, x, m) for
the log density of a customer average m over x repeat purchases.
"""

import itertools
import json
import math
import random
import sys

MAX = 1.7976931348623157e308
TINY = 5e-324
SEED = 20261120

# Parameter sets: ordinary shops, shapes near one, a large spend shape with
# small and moderate q, two large shapes together, and tiny shapes.
GRID_PARAMETERS = (
    (2., 3., 4.), (.7, 1.4, 3.), (3., 4., 40.), (2., 1., 4.), (2.4, 4.2, 18.),
    (1e4, 1. + 1e-9, 1e-8), (1e4, 1. + 1e-9, 3.), (1e4, 10., 3.),
    (5e4, 8e4, 7.), (1e5, .5, 1e3), (1e-3, 1e-3, 1.),
)
GRID_COUNTS = (1, 5, 100, 1_000, 10_000, 35_000, 70_000, 100_000, 10_000_000,
               4_000_000_000, 4_294_967_295)
GRID_AMOUNTS = (1e-200, 1e-8, .02, 2., 20., 200., 2000., 1e200)

# Large shapes with the average at or near the mode p v / q, where the terms of
# the textbook form cancel most.
MODE_SHAPES = (
    (2.5, 3.5), (1e4, 1. + 1e-9), (1e4, 10.), (3e4, 2e4), (162754.79141900392, 162754.79141900392),
    (1e6, 1e6), (1e8, 3.), (1e12, 1e12), (7.5, 1e9), (1e-6, 1e6),
)
MODE_COUNTS = (1, 7, 1_000, 100_000, 10_000_000, 1_000_000_000, 4_294_967_295)
MODE_RATES = (1e-3, 3., 1e5)
MODE_STEPS = (-64, -8, -1, 0, 1, 8, 64)

# The scalar grid of the comparison with the reference version, restricted to
# valid inputs (positive finite parameters, a positive count, a positive finite
# average).
EDGE_P = (1e-200, .125, 1., 2., 1000., MAX)
EDGE_Q = (1e-200, .5, 1. - 1e-12, 1., 1. + 1e-12, 3., 1000., MAX)
EDGE_V = (TINY, 1e-200, 4., 1e200, MAX)
EDGE_X = (1, 2, 7, 4_294_967_295)
EDGE_M = (TINY, 1e-200, 3., 1e200, MAX)


def dyadic(rng, low, high):
    """A random binary64 number with a uniform significand and exponent in [low, high]."""
    significand = rng.randrange(2**52, 2**53)
    return math.ldexp(significand, rng.randint(low, high) - 52)


def admitted(p, q, v, x, m):
    a = p * x
    return all(map(math.isfinite, (p, q, v, m, a, a + q))) and min(p, q, v, m) > 0 and x >= 1


def cases():
    out = []
    for (p, q, v), x, m in itertools.product(GRID_PARAMETERS, GRID_COUNTS, GRID_AMOUNTS):
        out.append(("grid", p, q, v, x, m))
    for (p, q), x, v, k in itertools.product(MODE_SHAPES, MODE_COUNTS, MODE_RATES, MODE_STEPS):
        m = p * v / q * (1. + k / 1024.)
        out.append(("mode", p, q, v, x, m))
    rng = random.Random(SEED)
    while sum(c[0] == "random" for c in out) < 1500:
        p = dyadic(rng, -27, 40)
        q = dyadic(rng, -27, 40)
        v = dyadic(rng, -330, 330)
        x = rng.choice((1, 2, 3, 12, 365, 10**4, 10**6, 10**8, 4_000_000_000, rng.randint(1, 2**32 - 1)))
        if rng.random() < .5:
            # Near the mode: p v / q times a dyadic factor close to one.
            m = p * v / q * (1. + rng.randint(-2**20, 2**20) / 2.**30)
        else:
            m = v * dyadic(rng, -500, 500)
        if admitted(p, q, v, x, m):
            out.append(("random", p, q, v, x, m))
    for p, q, v, x, m in itertools.product(EDGE_P, EDGE_Q, EDGE_V, EDGE_X, EDGE_M):
        if admitted(p, q, v, x, m):
            out.append(("edge", p, q, v, x, m))
    return [c for c in out if admitted(*c[1:])]


def main():
    rows = [{"set": s, "p": repr(p), "q": repr(q), "v": repr(v), "x": x, "m": repr(m)}
            for s, p, q, v, x, m in cases()]
    document = {
        "format": "gamma-gamma-precision-inputs-v1",
        "seed": SEED,
        "fields": "p, q, v and m are shortest round-trip decimal strings of binary64 numbers; x is an integer",
        "counts": {name: sum(r["set"] == name for r in rows) for name in ("grid", "mode", "random", "edge")},
        "cases": rows,
    }
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
