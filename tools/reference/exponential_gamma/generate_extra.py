#!/usr/bin/env python3
"""Compute extra.json of the exponential-gamma key: the median at small and large shapes, and overflowing ratios.

Usage: python3 -B generate_extra.py DIGITS > extra.json

Section median_shape: the median remaining lifetime (alpha + t) (2^(1/r) - 1) for r from 1e-6 to 0.01, where it is
astronomically large, and for r from 1e151 to 1e300, where 2^(1/r) - 1 is close to ln 2 / r. alpha and t are powers of
two chosen so that the median lies within a factor of two to four below the largest finite number, far inside the
range, or a factor of two to four above it, so that no case sits within the crate's tolerance of the edge. Route 1 is the
closed form; route 2 is bisection on the conditional survival ((alpha + t) / (alpha + t + h))^r = 1/2 in ln h. A median
outside the normal binary64 range is written as null: the crate must refuse it.

Section ratio_overflow: survival, the two log likelihood contributions and retention at inputs where t / alpha or
h / (alpha + t) exceeds the largest finite number while the answers are normal numbers. Route 1 is the numerical
integral of the gamma mixture of mixture_integral in generate.py; route 2 is the closed form.

The script stops unless the routes agree to 10^-(DIGITS - 15), relative for the answers and absolute over
max(1, |value|) for the logarithms. It writes route 1 of median_shape and route 2 of ratio_overflow, rounded to the
nearest binary64. The key holds the output of DIGITS = 60 and 90, which must be identical. The crate is never called.
"""

import json
import math
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402  (route functions only)

DIGITS = int(sys.argv[1])
mp.mp.dps = DIGITS
TINY, HUGE = mp.mpf(2) ** -1022, mp.mpf(2) ** 1024
SMALL_SHAPES = [1e-6, 1e-5, 1e-4, 4e-4, 5e-4, 9.77e-4, 9.9e-4, 9.91e-4, 1e-3, 1.5e-3, 2e-3, 5e-3, 0.01]
LARGE_SHAPES = [1e151, 1e200, 1e300]
RATIO_CASES = [
    # r, alpha, t, h
    (1e-3, 1e-300, 1e10, 1e300),
    (0.5, 1e-200, 1e200, 0.0),
    (0.9, 5e-324, 1.0, 1.0),
    (1e-6, 5e-324, 1e308, 1.0),
    (0.01, 1e-250, 1e100, 1e-100),
    (1e-3, 1e-300, 0.0, 1e10),
]


def median_inputs():
    rows = []
    for r in SMALL_SHAPES:
        q = 1 / r
        # With alpha = 2^e, log2 of the median is close to e + q. "inside" puts it in [1022, 1023), at least a factor
        # of two below the largest finite number; "outside" in [1025, 1026), at least a factor of two above it.
        inside = math.ceil(1023 - q) - 1
        if inside < -1074:
            rows.append(("outside", r, 2.0**-1074, 0.0))  # no alpha gives a representable median
            continue
        rows.append(("inside", r, 2.0**inside, 0.0))
        if inside - 300 >= -1074:
            rows.append(("well_inside", r, 2.0 ** (inside - 300), 0.0))
        rows.append(("outside", r, 2.0 ** (inside + 3), 0.0))
        if inside - 1 >= -1074:
            rows.append(("inside_split", r, 2.0 ** (inside - 1), 2.0 ** (inside - 1)))
    rows.append(("example", 5e-4, 1e-300, 0.0))
    for r in LARGE_SHAPES:
        rows.append(("inside", r, 1e300, 0.0))
        rows.append(("below_normal", r, 2.0**-1074, 0.0))
    return rows


def ratio_mixture(r, alpha, t, h):
    """Route 1: survival, density and retention as integrals of the gamma mixture (see generate.mixture_integral)."""
    R, A, T, H = map(generate.exact, (r, alpha, t, h))
    gamma = mp.gamma(R)
    s_t = generate.mixture_integral(R, 1 + T / A) / gamma
    s_th = generate.mixture_integral(R, 1 + (T + H) / A) / gamma
    density = generate.mixture_integral(R + 1, 1 + T / A) / gamma / A
    return {"survival": s_t, "log_likelihood_cancelled": mp.log(density), "log_likelihood_active": mp.log(s_t),
            "retention": s_th / s_t}


def ratio_closed(r, alpha, t, h):
    """Route 2: the closed forms."""
    R, A, T, H = map(generate.exact, (r, alpha, t, h))
    with mp.workdps(mp.mp.dps + 10):
        log_s = -R * mp.log1p(T / A)
        out = {"survival": mp.exp(log_s), "log_likelihood_cancelled": mp.log(R) - mp.log(A) - (R + 1) * mp.log1p(T / A),
               "log_likelihood_active": log_s, "retention": mp.exp(-R * mp.log1p(H / (A + T)))}
    return {k: +v for k, v in out.items()}


def normal(v):
    return TINY <= abs(v) < HUGE


def main():
    limit = mp.mpf(10) ** (-(DIGITS - 15))
    worst = {}
    median = []
    for k, (label, r, alpha, t) in enumerate(median_inputs()):
        R, W = generate.exact(r), generate.exact(alpha) + generate.exact(t)
        one = W * generate.median_factor(R)
        two = generate.median_by_root(R, W)
        d = abs(one - two) / abs(two)
        if d > limit:
            raise SystemExit(f"median {k}: routes disagree by {mp.nstr(d, 5)}")
        worst["median_shape"] = max(worst.get("median_shape", mp.mpf(0)), d)
        median.append({"id": f"M{k:03d}", "kind": label, "r": r, "alpha": alpha, "t": t,
                       "median_lifetime": float(one) if normal(one) else None})
    ratio = []
    for k, (r, alpha, t, h) in enumerate(RATIO_CASES):
        one, two = ratio_mixture(r, alpha, t, h), ratio_closed(r, alpha, t, h)
        answers = {}
        for key in ("survival", "log_likelihood_cancelled", "log_likelihood_active", "retention"):
            d = generate.disagreement(key, one[key], two[key])
            if d > limit:
                raise SystemExit(f"ratio {k} {key}: routes disagree by {mp.nstr(d, 5)}")
            worst["ratio_overflow"] = max(worst.get("ratio_overflow", mp.mpf(0)), d)
            v = two[key]
            if not key.startswith("log_") and not normal(v):
                raise SystemExit(f"ratio {k} {key}: {mp.nstr(v, 5)} is not a normal number")
            answers[key] = float(v)
        ratio.append({"id": f"O{k:03d}", "r": r, "alpha": alpha, "t": t, "h": h, "answers": answers})
    print(json.dumps({"digits": DIGITS, "largest_route_disagreement": {k: mp.nstr(v, 3) for k, v in sorted(worst.items())}}), file=sys.stderr)
    out = {
        "schema": "exponential-gamma-extra-v1",
        "input_semantics": "Each JSON number denotes its binary64 value, read exactly.",
        "routes": {
            "median_shape": "closed form (written) and bisection on the conditional survival",
            "ratio_overflow": "gamma-mixture integral and closed form (written)",
        },
        "tolerances": {
            "median_lifetime": {"relative_per_shape": 1e-15, "rule": "|error| <= 1e-15 * (1 + ln(2) / r) * |v|"},
            "survival": {"relative_per_log": 1e-15, "rule": "|error| <= 1e-15 * (1 + |ln v|) * |v|"},
            "retention": {"relative_per_log": 1e-15, "rule": "|error| <= 1e-15 * (1 + |ln v|) * |v|"},
            "log_likelihood": {
                "absolute_per_scale": 4e-15,
                "rule": "|error| <= 4e-15 * (1 + |ln r| + |ln alpha| + (r + 1) * ln(1 + t / alpha))",
            },
        },
        "median_shape": median,
        "ratio_overflow": ratio,
    }
    print(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
