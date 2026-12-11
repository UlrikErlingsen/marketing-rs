#!/usr/bin/env python3
"""Write the synthetic inputs of the exponential-gamma answer key.

Usage: python3 -B make_inputs.py OUTPUT.json

Fixed cases form a grid of shapes r and values of z = delta * (alpha + t).
Each case is kept only if every answer is a normal binary64 number and the
inputs lie in the range that the crate admits; the check uses the closed forms
at 50 digits and decides only which inputs enter the key, never an answer.
The section scaled_integral holds (r, z) pairs for the shared function
exp(z) E_r(z) alone. Fit data sets are drawn with Python's random module from the recorded seeds.
No answer is computed here.
"""

import json
import math
import random
import sys

import mpmath as mp

mp.mp.dps = 50
TINY = 2.0**-1022
SHAPES = [
    1e-12, 1e-6, 0.01, 0.3, 0.5, 0.75, 1 - 2.0**-30, 1 - 1e-12, 1.0, 1 + 2.0**-40,
    1.000001, 1.5, 2 - 1e-9, 2.0, 2 + 1e-9, 2.5, 3.0, 3 + 1e-7, 5 - 1e-6, 7.0,
    10.5, 29.5, 100.25, 1999.5, 2000.5, 12345.75, 1e6 + 0.5, 1e15 + 0.5,
]
ZS = [2.0**-1000, 1e-200, 1e-12, 1e-4, 0.05, 0.5, 0.999, 1.0, 1.001, 3.0, 50.0, 1e6, 1e100, 2.0**1000]
ALPHAS = [3.0, 0.5, 40.0, 1e-6, 1e5, 1e-200, 1e200]
T_FACTORS = [0.0, 1e-12, 0.3, 7.0, 1e6]
H_FACTORS = [0.5, 1e-15, 0.0, 3.0, 1e8]


# mpmath 1.3.0's hyperu, the closed-form route, fails where z is close to a large r: at r = 1e6 + 0.5 it does not
# converge for z = 1e6 or z = 2e6, and it returns wrong values without an error for z = 3e5 and z = 5e5 (the mixture
# route exposes them). That one grid point uses z = 4e6 instead, where both routes agree. The region z / r from 0.5
# to 4 at large r is covered by large_shape.json, from generate_large_shape.py, with two other routes.
REPLACED_Z = {(1e6 + 0.5, 1e6): 4e6}


def target_z(r, z):
    return REPLACED_Z.get((r, z), z)


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


def normal(v):
    return v is not None and mp.isfinite(v) and abs(v) >= TINY and abs(v) < mp.mpf(2) ** 1024


def admissible(r, alpha, t, h, delta):
    w = alpha + t
    if not (math.isfinite(w) and math.isfinite(w + h) and math.isfinite(delta) and delta >= TINY):
        return False
    z = delta * w  # the binary64 product the crate forms
    if not (2.0**-1000 <= z <= 2.0**1000):
        return False
    R, A, T, H, D = map(exact, (r, alpha, t, h, delta))
    W = A + T
    Z = D * W
    survival = mp.exp(-R * mp.log1p(T / A))
    retention = mp.exp(-R * mp.log1p(H / W))
    expected = W / (R - 1) if R > 1 else None
    # A coarse size check of the discounted value: it lies between W / (Z + R) and W / Z.
    low, high = W / (Z + R), W / Z
    checks = [survival, retention, low, high]
    if expected is not None:
        checks.append(expected)
    return all(normal(v) for v in checks)


def fixed_cases():
    cases = []
    for i, r in enumerate(SHAPES):
        for j, z in enumerate(ZS):
            z = target_z(r, z)
            options = []
            if z in (2.0**-1000, 2.0**1000):
                # Exact powers of two, so the product the crate forms is exactly the edge of the range.
                half = 2.0**-500 if z < 1 else 2.0**500
                options.append((half, 0.0, 0.5 * half, half))
            k = i + 3 * j
            for a in range(len(ALPHAS)):
                alpha = ALPHAS[(k + a) % len(ALPHAS)]
                for b in range(len(T_FACTORS)):
                    t = alpha * T_FACTORS[(k + b) % len(T_FACTORS)]
                    w = alpha + t
                    for c in range(len(H_FACTORS)):
                        h = w * H_FACTORS[(k + 2 * b + c) % len(H_FACTORS)]
                        options.append((alpha, t, h, z / w))
            for alpha, t, h, delta in options:
                if admissible(r, alpha, t, h, delta):
                    cases.append({"id": f"r{i:02d}_z{j:02d}", "r": r, "alpha": alpha, "t": t, "h": h, "delta": delta})
                    break
            else:
                raise SystemExit(f"no admissible inputs for r={r} z={z}")
    return cases


def scaled_cases():
    """(r, z) pairs for the shared function F(r, z) = exp(z) E_r(z) alone, as binary64 inputs."""
    pairs = [(r, target_z(r, z)) for r in SHAPES for z in ZS]
    # Both sides of the boundaries between its two methods, z = 1 and r = 2000, and shapes at and next to integers.
    for r in [1999.5, 1999.999999, 2000.0, 2000.000001]:
        for z in [2.0**-1000, 1e-9, 0.5, 1 - 2.0**-53, 1.0, 1 + 2.0**-52]:
            pairs.append((r, z))
    for r in [1 - 2.0**-52, 1.0, 1 + 2.0**-52, 2.0, 3.0, 17.0, 17 + 2.0**-48]:
        for z in [1e-300, 1e-8, 0.3, 0.9999999, 1 - 2.0**-53]:
            pairs.append((r, z))
    return [{"id": f"s{k:03d}", "r": r, "z": z} for k, (r, z) in enumerate(pairs)]


def draw(seed, n, r, alpha, window, entry_spread, weights=None, pool=None):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        rate = rng.gammavariate(r, 1.0 / alpha)
        life = rng.expovariate(rate)
        observed = window - entry_spread * rng.random()
        if life < observed:
            t, cancelled = life, True
        else:
            t, cancelled = observed, False
        weight = 1.0 if weights is None else rng.uniform(*weights)
        rows.append([t, cancelled, weight])
    if pool is not None:
        counts = {}
        for t, cancelled, _ in rows:
            key = (round(t / pool) * pool, cancelled)
            counts[key] = counts.get(key, 0) + 1
        rows = [[t, c, float(k)] for (t, c), k in sorted(counts.items())]
    return [{"t": t, "cancelled": c, "weight": w} for t, c, w in rows]


FITS = [
    # name, seed, customers, r, alpha, observation window, spread of entry times, weight range, pooling step
    ("shape_below_one", 2026111201, 400, 0.6, 4.0, 24.0, 24.0, None, None),
    ("shape_above_one", 2026111202, 600, 2.5, 30.0, 36.0, 36.0, None, None),
    ("pooled_weights", 2026111203, 3000, 1.4, 10.0, 30.0, 30.0, None, 0.5),
    ("fractional_weights", 2026111204, 300, 3.0, 12.0, 20.0, 20.0, (0.5, 2.0), None),
    ("heavy_censoring", 2026111205, 800, 0.9, 50.0, 12.0, 12.0, None, None),
    ("shape_near_one", 2026111206, 800, 1.05, 5.0, 40.0, 40.0, None, None),
    ("small_sample", 2026111207, 60, 2.0, 8.0, 15.0, 15.0, None, None),
]


def fit_sets():
    out = []
    for name, seed, n, r, alpha, window, spread, weights, pool in FITS:
        out.append({
            "id": name, "seed": seed, "customers": n,
            "drawn_from": {"r": r, "alpha": alpha, "observation_window": window, "entry_spread": spread,
                           "weight_range": weights, "pooling_step": pool},
            "histories": draw(seed, n, r, alpha, window, spread, weights, pool),
        })
    rng = random.Random(2026111208)
    out.append({
        "id": "no_cancellation", "seed": 2026111208, "customers": 50,
        "drawn_from": {"description": "50 active customers with times served uniform on (0, 10); nobody cancelled"},
        "histories": [{"t": 10.0 * rng.random(), "cancelled": False, "weight": 1.0} for _ in range(50)],
    })
    return out


NAN, INF = "nan", "inf"
REFUSALS = [
    # function, parameters (r, alpha), arguments; strings "nan", "inf" and "-inf" denote nonfinite values
    ("survival", [0.0, 1.0], {"t": 1.0}, "zero shape"),
    ("survival", [-1.0, 1.0], {"t": 1.0}, "negative shape"),
    ("survival", [NAN, 1.0], {"t": 1.0}, "shape not a number"),
    ("survival", [INF, 1.0], {"t": 1.0}, "infinite shape"),
    ("survival", [1.0, 0.0], {"t": 1.0}, "zero alpha"),
    ("survival", [1.0, -2.0], {"t": 1.0}, "negative alpha"),
    ("survival", [1.0, NAN], {"t": 1.0}, "alpha not a number"),
    ("survival", [1.0, INF], {"t": 1.0}, "infinite alpha"),
    ("survival", [1.0, 1.0], {"t": -1.0}, "negative time"),
    ("survival", [1.0, 1.0], {"t": NAN}, "time not a number"),
    ("survival", [1.0, 1.0], {"t": INF}, "infinite time"),
    ("survival", [1000.0, 1.0], {"t": 1e300}, "survival below the smallest normal number"),
    ("survival", [1.0, 1e-300], {"t": 1e300}, "survival below the smallest normal number, through an overflowing ratio"),
    ("retention", [1.0, 1.0], {"t": 1.0, "h": -1.0}, "negative horizon"),
    ("retention", [1.0, 1.0], {"t": 1.0, "h": NAN}, "horizon not a number"),
    ("retention", [1.0, 1.0], {"t": 1.0, "h": INF}, "infinite horizon"),
    ("retention", [1.0, 1e308], {"t": 1e308, "h": 1.0}, "alpha + t overflows"),
    ("retention", [1.0, 1e308], {"t": 0.0, "h": 1e308}, "alpha + t + h overflows"),
    ("retention", [500.0, 1.0], {"t": 0.0, "h": 1e300}, "retention below the smallest normal number"),
    ("log_likelihood", [1.0, 1.0], {"t": 1.0, "cancelled": True, "weight": -1.0}, "negative weight"),
    ("log_likelihood", [1.0, 1.0], {"t": 1.0, "cancelled": True, "weight": NAN}, "weight not a number"),
    ("log_likelihood", [1.0, 1.0], {"t": 1.0, "cancelled": False, "weight": INF}, "infinite weight"),
    ("log_likelihood", [1.0, 1.0], {"t": -1.0, "cancelled": False, "weight": 1.0}, "negative time"),
    ("log_likelihood", [1e308, 1.0], {"t": 1e300, "cancelled": True, "weight": 1.0}, "log likelihood overflows"),
    ("log_likelihood", [0.0, 1.0], {"t": 1.0, "cancelled": True, "weight": 1.0}, "zero shape"),
    ("expected_lifetime", [1.0 + 2.0**-52, 1e300], {"t": 0.0}, "remaining lifetime overflows"),
    ("expected_lifetime", [1e300, 1e-300], {"t": 0.0}, "remaining lifetime below the smallest normal number"),
    ("expected_lifetime", [2.0, 1.0], {"t": NAN}, "time not a number"),
    ("median_lifetime", [1e-4, 1.0], {"t": 0.0}, "median above the largest finite number"),
    ("median_lifetime", [1e308, 1e-300], {"t": 0.0}, "median below the smallest normal number"),
    ("median_lifetime", [2.0, 1.0], {"t": -1.0}, "negative time"),
    ("discounted_lifetime", [2.0, 1.0], {"t": 1.0, "delta": 0.0}, "zero discount rate"),
    ("discounted_lifetime", [2.0, 1.0], {"t": 1.0, "delta": -0.1}, "negative discount rate"),
    ("discounted_lifetime", [2.0, 1.0], {"t": 1.0, "delta": NAN}, "discount rate not a number"),
    ("discounted_lifetime", [2.0, 1.0], {"t": 1.0, "delta": INF}, "infinite discount rate"),
    ("discounted_lifetime", [2.0, 2.0**-501], {"t": 0.0, "delta": 2.0**-500}, "z just below 2^-1000"),
    ("discounted_lifetime", [2.0, 2.0**501], {"t": 0.0, "delta": 2.0**500}, "z just above 2^1000"),
    ("discounted_lifetime", [2.0, 1e-200], {"t": 0.0, "delta": 1e-200}, "z underflows to zero"),
    ("discounted_lifetime", [2.0, 1e200], {"t": 0.0, "delta": 1e200}, "z overflows"),
    ("discounted_lifetime", [2.0**1001, 1.0], {"t": 0.0, "delta": 1.0}, "shape above 2^1000"),
    ("discounted_lifetime", [0.001, 1e10], {"t": 0.0, "delta": 1e-310}, "discounted lifetime overflows"),
    ("discounted_lifetime", [2.0, 1e-310], {"t": 0.0, "delta": 1e300}, "discounted lifetime below the smallest normal number"),
    ("discounted_lifetime", [2.0, 1e308], {"t": 1e308, "delta": 1.0}, "alpha + t overflows"),
]
FIT_REFUSALS = [
    ("empty", []),
    ("zero total weight", [{"t": 1.0, "cancelled": True, "weight": 0.0}, {"t": 2.0, "cancelled": False, "weight": 0.0}]),
    ("negative weight", [{"t": 1.0, "cancelled": True, "weight": -1.0}, {"t": 2.0, "cancelled": False, "weight": 2.0}]),
    ("time not a number", [{"t": NAN, "cancelled": True, "weight": 1.0}]),
    ("infinite time", [{"t": INF, "cancelled": False, "weight": 1.0}]),
    ("every time zero", [{"t": 0.0, "cancelled": True, "weight": 1.0}, {"t": 0.0, "cancelled": False, "weight": 1.0}]),
    ("infinite weight", [{"t": 1.0, "cancelled": True, "weight": INF}, {"t": 2.0, "cancelled": False, "weight": 1.0}]),
]


def main():
    data = {
        "schema": "exponential-gamma-inputs-v1",
        "input_semantics": "Each JSON number denotes its binary64 value, which the generator reads exactly. The strings nan, inf and -inf denote nonfinite values in refusal cases.",
        "fixed": fixed_cases(),
        "scaled_integral": scaled_cases(),
        "fits": fit_sets(),
        "refusals": [{"function": f, "r": p[0], "alpha": p[1], "arguments": a, "reason": why} for f, p, a, why in REFUSALS],
        "fit_refusals": [{"reason": why, "histories": h} for why, h in FIT_REFUSALS],
    }
    text = json.dumps(data, indent=1, allow_nan=False) + "\n"
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        out.write(text)


if __name__ == "__main__":
    main()
