#!/usr/bin/env python3
"""Compute the large-shape section of the exponential-gamma key: z close to a large r.

Usage: python3 -B generate_large_shape.py DIGITS > large_shape.json

The section covers F(r, z) = exp(z) E_r(z) for r near 1e3, 1e4, 1e5 and 1e6, at and next to integers, with
z / r from 0.5 to 4. There mpmath 1.3.0's hyperu fails: at r = 1e6 + 0.5 it does not converge for z = 1e6 or
z = 2e6, and it returns wrong values without an error for z = 3e5 and z = 5e5. Its expint also fails there or returns
a wrong value without an error: at r = 1000.5 with z = 500.25, exp(z) expint(r, z) is 4.59e352 times the true value at
every working precision from 15 to 65 digits, and correct from 70 digits. The four hyperu inputs are included. Neither is used here. Two numerical integrations of different
forms of the definition are used instead:

- route A, the gamma mixture over the rate: F = E[1 / (z + S)] for S gamma with shape r and scale one, through
  mixture_integral of generate.py;
- route B, the discounted retention over time: F = integral over v > 0 of exp(-z v) (1 + v)^(-r) dv, by tanh-sinh
  quadrature in y = (z + r) v with break points at every power of two up to a point where a bound on the
  remaining tail is below 10^-(DIGITS + 10).

The script stops unless the routes agree to 10^-(DIGITS - 15). It writes route B rounded to the nearest binary64.
The key holds the output of DIGITS = 60 and 90, which must be identical. The crate is never called.
"""

import json
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402  (route functions only)

DIGITS = int(sys.argv[1])
mp.mp.dps = DIGITS
SHAPES = [1000.0, 1000.5, 1000 + 2.0**-30, 1e4, 1e4 + 0.25, 1e5, 1e5 + 0.5, 1e5 - 2.0**-20, 1e6, 1e6 + 0.5]
RATIOS = [0.5, 0.75, 0.9, 0.99, 1.0, 1.01, 1.1, 1.5, 2.0, 3.0, 4.0]
# The inputs at which hyperu failed in the main key: no convergence at the first two, wrong values at the last two.
HYPERU_FAILURES = [(1e6 + 0.5, 1e6), (1e6 + 0.5, 2e6), (1e6 + 0.5, 3e5), (1e6 + 0.5, 5e5)]


def time_integral(R, Z):
    """Route B: integral over v > 0 of exp(-z v - r ln(1 + v)).

    With v = s y and s = 1 / (z + r) the integrand starts at one and the integral is of order one, which mpmath's
    quadrature needs because it stops on an absolute error estimate.
    """
    with mp.workdps(mp.mp.dps + 20 + int(mp.log10(1 + R))):
        s = 1 / (Z + R)
        zs = Z * s
        # Bound on the omitted tail beyond y, in y units; the whole integral in y units is at least one.
        def tail(y):
            bound = mp.exp(-zs * y - R * mp.log1p(s * y)) / zs
            if R > 1:
                bound = min(bound, mp.exp((1 - R) * mp.log1p(s * y)) / (s * (R - 1)))
            return bound
        points, y = [mp.mpf(0)], mp.mpf(1) / 2
        while True:
            points.append(y)
            if tail(y) < mp.mpf(10) ** (-(mp.mp.dps + 10)):
                break
            y *= 2
        return s * mp.quad(lambda y: mp.exp(-zs * y - R * mp.log1p(s * y)), points)


def mixture(R, Z):
    """Route A: E[1 / (z + S)] for S gamma with shape r and scale one."""
    return generate.mixture_integral(R, 1, Z) / mp.gamma(R)


def main():
    pairs = [(r, r * q) for r in SHAPES for q in RATIOS] + HYPERU_FAILURES
    limit = mp.mpf(10) ** (-(DIGITS - 15))
    cases, worst = [], (mp.mpf(0), None)
    for k, (r, z) in enumerate(pairs):
        R, Z = generate.exact(r), generate.exact(z)
        a, b = mixture(R, Z), time_integral(R, Z)
        d = abs(a - b) / abs(b)
        if d > limit:
            raise SystemExit(f"r={r} z={z}: routes disagree by {mp.nstr(d, 5)}")
        if d > worst[0]:
            worst = (d, k)
        cases.append({"id": f"L{k:03d}", "r": r, "z": z, "exp_z_times_E_r_z": float(b)})
    print(json.dumps({"digits": DIGITS, "largest_route_disagreement": mp.nstr(worst[0], 3), "case": worst[1]}), file=sys.stderr)
    out = {
        "schema": "exponential-gamma-large-shape-v1",
        "input_semantics": "Each JSON number denotes its binary64 value, read exactly.",
        "routes": "A: gamma mixture over the rate; B: time integral of exp(-z v) (1 + v)^(-r). Answers from B.",
        "tolerance": {"relative": 1e-12},
        "hyperu_failures": [
            {"r": r, "z": z, "failure": "no convergence" if k < 2 else "wrong value without an error"}
            for k, (r, z) in enumerate(HYPERU_FAILURES)
        ],
        "cases": cases,
    }
    print(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
