#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compute the gamma-gamma log densities of the precision key by two routes.

Usage: python3 -B generate.py INPUTS.json OUTPUT.json

The log density of a customer's average m over x repeat purchases is equation
(1b) of Fader and Hardie's 2013 note, the same density as equation (3) of
Fader, Hardie and Lee (2005), p. 419:

    ln f(m | p, q, v, x) = -ln m - ln B(p x, q) + p x ln t + q ln(1 - t),
    t = x m / (v + x m).

Route A evaluates that form with mpmath's loggamma. Route B evaluates the
equivalent form (1a),

    ln Gamma(p x + q) - ln Gamma(p x) - ln Gamma(q) + (p x - 1) ln m
      + p x ln x + q ln v - (p x + q) ln(v + x m),

with every ln Gamma taken from Euler's integral by tanh-sinh quadrature,
shifted up to z >= 10 by ln Gamma(z) = ln Gamma(z + 1) - ln z, and never from
loggamma. Each route runs at a working precision that grows with the size of
the shapes, so that the cancellation of terms of size p x ln(p x) costs no
digit of the answer. The generator stops unless the two routes agree within
1e-40 * max(1, |value|). The written answer is route A rounded once to the
nearest binary64 number (ties to even), through exact rational arithmetic.
The crate is never called.
"""

import json
import sys
from fractions import Fraction

import mpmath as mp

AGREEMENT = mp.mpf("1e-40")


def exact(text):
    n, d = float(text).as_integer_ratio()
    return mp.mpf(n) / d


def digits(p, q, x, m, v):
    """Working precision: 60 digits plus the size of the largest term."""
    size = max(1, p * x, q) * (50 + abs(mp.log(m)) + abs(mp.log(v)))
    return 60 + int(mp.log10(size)) + 1


def route_a(p, q, v, x, m):
    a = p * x
    total = v + x * m
    log_beta = mp.loggamma(a) + mp.loggamma(q) - mp.loggamma(a + q)
    return -mp.log(m) - log_beta + a * mp.log(x * m / total) + q * mp.log(v / total)


_euler = {}


def log_gamma_euler(z):
    """ln Gamma(z) from Euler's integral, by quadrature, for z > 0.

    With t = exp(tau) and tau = ln z + sigma / sqrt(z),
    Gamma(z) = z^(z - 1/2) e^(-z) * integral of exp(sigma sqrt(z) - z expm1(sigma / sqrt(z))) d sigma.
    """
    # Work at a precision rounded up to a multiple of 40 digits, so that cases
    # with the same shape share one quadrature.
    dps = -(-mp.mp.dps // 40) * 40
    key = (z, dps)
    if key not in _euler:
        with mp.workdps(dps):
            _euler[key] = +_log_gamma_euler(z)
    return _euler[key]


def _log_gamma_euler(z):
    shift = mp.mpf(0)
    w = z
    while w < 10:
        shift += mp.log(w)
        w += 1
    root = mp.sqrt(w)
    with mp.workdps(mp.mp.dps + int(mp.log10(root)) + 10):
        def exponent(sigma):
            return sigma * root - w * mp.expm1(sigma / root)

        # The integrand falls below exp(-cut) of its peak outside [-lower, upper].
        # For sigma > 0 the exponent is below -sigma^2 / 2; for sigma < 0 it
        # falls more slowly, so the lower end is found by doubling.
        cut = (mp.mp.dps + 20) * mp.log(10)
        upper = mp.sqrt(2 * cut) + 1
        lower = upper
        while exponent(-lower) > -cut:
            lower *= 2
        points = sorted({-lower, -lower / 4, -upper, -8, -3, 0, 3, 8, upper})
        integral = mp.quad(lambda sigma: mp.exp(exponent(sigma)), points)
        value = (w - mp.mpf(1) / 2) * mp.log(w) - w + mp.log(integral) - shift
    return value


def route_b(p, q, v, x, m):
    a = p * x
    return (log_gamma_euler(a + q) - log_gamma_euler(a) - log_gamma_euler(q)
            + (a - 1) * mp.log(m) + a * mp.log(x) + q * mp.log(v) - (a + q) * mp.log(v + x * m))


def nearest(value):
    """Round an mpf to the nearest binary64 number, ties to even, through a fraction."""
    # mpmath's man_exp holds the magnitude; the sign is separate.
    sign, man, exp, _ = value._mpf_
    fraction = (-1) ** sign * Fraction(int(man)) * (Fraction(2) ** int(exp))
    try:
        return float(fraction)
    except OverflowError:
        return None


def main():
    inputs = json.load(open(sys.argv[1], encoding="utf-8"))
    out = []
    largest = mp.mpf(0)
    for i, case in enumerate(inputs["cases"]):
        p, q, v, m = (exact(case[k]) for k in ("p", "q", "v", "m"))
        x = mp.mpf(case["x"])
        dps = digits(p, q, x, m, v)
        with mp.workdps(dps):
            a_value = route_a(p, q, v, x, m)
        with mp.workdps(dps + 15):
            b_value = route_b(p, q, v, x, m)
        with mp.workdps(dps):
            gap = abs(a_value - b_value) / max(1, abs(a_value))
        if not gap <= AGREEMENT:
            raise SystemExit(f"case {i}: routes differ by {mp.nstr(gap, 5)}")
        largest = max(largest, gap)
        binary = nearest(a_value)
        row = {"index": i, "set": case["set"], "digits": dps,
               "log_density": mp.nstr(a_value, 30)}
        if binary is None:
            row["status"] = "outside_binary64"
        else:
            row["status"] = "finite"
            row["binary64"] = repr(binary)
        out.append(row)
        if i % 250 == 0:
            print(f"{i} cases, largest disagreement {mp.nstr(largest, 3)}", file=sys.stderr, flush=True)
    document = {
        "format": "gamma-gamma-precision-expected-v1",
        "routes": {
            "A": "equation (1b) with mpmath loggamma",
            "B": "equation (1a) with ln Gamma from Euler's integral by tanh-sinh quadrature",
        },
        "agreement_required": "1e-40 * max(1, |value|)",
        "largest_disagreement": mp.nstr(largest, 5),
        "cases": out,
    }
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
