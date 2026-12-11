#!/usr/bin/env python3
"""Independent answers for the BG/NBD positive-mixture tail-bound regression in tests/bgnbd_near_positive_tail.rs.

A zero-repeat history (x = 0, t_x = 0) over a horizon t, from the exact binary inputs, by two routes at 300 digits
with mpmath 1.3.0:
1. Equation 10 of Fader, Hardie and Lee (2005), with x = 0:
   (a + b - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t))^r * 2F1(r, b; a + b - 1; z)), z = t / (alpha + T + t).
2. The mixture sum itself: the potential purchase count is negative binomial with shape r and success weight z, and
   given n potential purchases the expected purchases are sum_{j < n} (b)_j / (a + b)_j.
Prints JSON to stdout only.
"""
import json
import mpmath

if mpmath.__version__ != "1.3.0":
    raise AssertionError(mpmath.__version__)
mpmath.mp.dps = 300

CASES = [
    # id, r, alpha, a, b, T, horizon
    ("r1_b1e6_tiny_z", 1.0, 2.0, 1.0078125, 1e6, 3.0, 4.5e-11),
]


def equation_10(r, alpha, a, b, T, t):
    base = alpha + T
    z = t / (base + t)
    return (a + b - 1) / (a - 1) * (1 - (base / (base + t)) ** r * mpmath.hyp2f1(r, b, a + b - 1, z))


def mixture(r, alpha, a, b, T, t):
    base = alpha + T
    z = t / (base + t)
    mass = (base / (base + t)) ** r  # P(N = 0)
    moment, subtotal, total = mpmath.mpf(1), mpmath.mpf(0), mpmath.mpf(0)
    for n in range(1, 100000):
        mass *= (r + n - 1) / n * z  # P(N = n)
        subtotal += moment  # S_n = sum_{j < n} (b)_j / (a + b)_j
        moment *= (b + n - 1) / (a + b + n - 1)
        term = mass * subtotal
        total += term
        if term < total * mpmath.mpf(10) ** -290:
            return total
    raise RuntimeError("mixture sum did not converge")


out = []
for case_id, *values in CASES:
    exact = [mpmath.mpf(v) for v in values]  # each float converts exactly
    one, two = equation_10(*exact), mixture(*exact)
    out.append({"id": case_id, "inputs": dict(zip(["r", "alpha", "a", "b", "T", "horizon"], values)),
                "equation_10": mpmath.nstr(one, 40), "mixture_sum": mpmath.nstr(two, 40),
                "relative_difference": mpmath.nstr(abs(one / two - 1), 5)})
print(json.dumps(out, indent=2))
