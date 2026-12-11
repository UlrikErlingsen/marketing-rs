#!/usr/bin/env python3
"""Compute the exponential-gamma answer key from its inputs by two independent routes.

Usage: python3 -B generate.py INPUTS.json DIGITS > expected.json

Route 1 integrates the model's definition numerically: the gamma mixture, over
the cancellation rate lambda, of the exponential lifetime. Route 2 evaluates
the closed forms, with the confluent hypergeometric function U (mpmath's
hyperu) for the discounted lifetime. Both run at DIGITS significant digits
(the key uses 60 and 90). The generator stops unless the two routes agree to
10^-(DIGITS - 15), relative for the answers and absolute over max(1, |value|) for the
logarithms, and records the largest disagreement. The
written answers are route 2 rounded to the nearest binary64 number. The fit
section finds the maximum-likelihood parameters with mpmath's root finder on
the two score equations, from several starting points. The crate is never
called.
"""

import json
import math
import sys

import mpmath as mp

# Run as a script, the precision comes from the command line; imported (by generate_large_shape.py), the importer
# sets mp.mp.dps itself and uses only the route functions.
DIGITS = int(sys.argv[2]) if __name__ == "__main__" else None
if DIGITS is not None:
    mp.mp.dps = DIGITS
TOLERANCES = {
    "survival": {"relative_per_log": 1e-15, "rule": "|error| <= 1e-15 * (1 + |ln v|) * |v|"},
    "retention": {"relative_per_log": 1e-15, "rule": "|error| <= 1e-15 * (1 + |ln v|) * |v|"},
    "log_likelihood": {
        "absolute_per_scale": 4e-15,
        "rule": "|error| <= 4e-15 * (1 + |ln r| + |ln alpha| + (r + 1) * ln(1 + t / alpha))",
    },
    "expected_lifetime": {"relative": 1e-15},
    "median_lifetime": {"relative_per_shape": 1e-15, "rule": "|error| <= 1e-15 * (1 + ln(2) / r) * |v|"},
    "discounted_lifetime": {"relative": 1e-12},
    "scaled_integral": {"relative": 1e-12},
}


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


# Route 1: numerical integration of the mixture --------------------------------------------------------------------


def mixture_integral(a, b, c=None):
    """Integral over x > 0 of x^(a-1) exp(-b x) w(x), with w = 1 or w = 1/(x + c), by tanh-sinh quadrature.

    x = alpha * lambda is the rate in units of 1/alpha, so x^(r-1) exp(-x) / Gamma(r) is the gamma mixing density.
    Below x_L, a thousandth of the scale on which exp(-b x) w(x) varies, the integrand is split into
    w(0) x^(a-1), integrated as a power, and x^(a-1) (exp(-b x) w(x) - w(0)), which has no singularity at zero.
    Above x_L the quadrature runs in u = ln x, with break points around the maximum of the integrand, up to a point
    where the integrand has fallen below 10^-DIGITS * e^-60 of its maximum.
    """
    extra = 20 + int(mp.log10(1 + a)) + int(mp.log10(1 + abs(mp.log(b)) + (abs(mp.log(c)) if c else 0)))
    with mp.workdps(mp.mp.dps + extra):
        a, b = mp.mpf(a), mp.mpf(b)
        if c is None:
            w0 = mp.mpf(1)
            scale = 1 / b
            log_w = lambda x: 0
            rel = lambda x: mp.expm1(-b * x)
        else:
            c = mp.mpf(c)
            w0 = 1 / c
            scale = min(1 / b, c)
            log_w = lambda x: -mp.log(x + c)
            rel = lambda x: mp.expm1(-b * x - mp.log1p(x / c))
        x_low = scale / 1000
        head = w0 * x_low**a / a
        # mpmath's quadrature stops on an absolute error estimate, so every integrand is scaled to a maximum
        # near one: here x = x_low * s, and the factor x_low^a moves outside.
        correction = head * a * mp.quad(lambda s: s ** (a - 1) * rel(x_low * s), [0, mp.mpf(1) / 2, 1])
        # The maximum of a u - b e^u + ln w(e^u).
        if c is None:
            peak = a / b
            curvature = b * peak
        else:
            q = a - b * c - 1
            root = mp.sqrt(q * q + 4 * a * b * c)
            # The positive root of b x^2 - q x - a c, in the form without cancellation for either sign of q.
            peak = (q + root) / (2 * b) if q >= 0 else 2 * a * c / (root - q)
            curvature = b * peak + c * peak / (peak + c) ** 2
        u_low = mp.log(x_low)
        log_f = lambda u: a * u - b * mp.exp(u) + log_w(mp.exp(u))
        points = {u_low}
        if peak > x_low:
            u_peak = mp.log(peak)
            # Width of the maximum in ln x. A flat maximum (shape near one, tiny c) would put break points at
            # enormous ln x, where exp(-b e^u) cannot be formed; the anchors below cover such a range instead.
            sigma = min(1 / mp.sqrt(curvature), mp.mpf(2))
            for k in [0, 0.5, 1, 2, 3, 5, 8, 12, 18, 27, 40, 60]:
                for side in (-1, 1):
                    points.add(u_peak + side * k * sigma)
        for anchor in [mp.log(scale), mp.log(1 / b)] + ([mp.log(c)] if c else []):
            for j in [-2, -1, 0, 1, 2, 3, 4, 6, 8]:
                points.add(anchor + j)
        span = max(points) - u_low
        for k in range(1, int(span / 8) + 1):
            points.add(u_low + 8 * k)
        points = sorted(p for p in points if p >= u_low)
        top = max(log_f(p) for p in points)
        # Past its maximum the integrand falls faster than exp(-b e^u). Stop where it is below exp(-drop) of the
        # largest value found; the omitted tail is smaller than that times the length of one unit step.
        drop = mp.mp.dps * mp.log(10) + 60
        end, step = points[-1], mp.mpf(1)
        while log_f(end) > top - drop or end <= points[-1]:
            end += step
            step *= 2
        body = mp.quad(lambda u: mp.exp(log_f(u) - top), points + [end])
        return head + correction + mp.exp(top) * body


def route_mixture(r, alpha, t, h, delta):
    R, A, T, H, D = map(exact, (r, alpha, t, h, delta))
    tau, eta = T / A, H / A
    gamma = mp.gamma(R)
    s_t = mixture_integral(R, 1 + tau) / gamma
    s_th = mixture_integral(R, 1 + tau + eta) / gamma
    density = mixture_integral(R + 1, 1 + tau) / gamma / A
    out = {
        "survival": s_t,
        "log_likelihood_cancelled": mp.log(density),
        "log_likelihood_active": mp.log(s_t),
        "retention": s_th / s_t,
        "expected_lifetime": A * mixture_integral(R - 1, 1 + tau) / gamma / s_t if R > 1 else None,
        "discounted_lifetime": A * mixture_integral(R, 1 + tau, A * D) / gamma / s_t,
        "median_lifetime": median_by_root(R, A + T),
    }
    return out


def median_by_root(R, W):
    """The h at which the conditional survival (W / (W + h))^R equals one half, by bisection on ln(h).

    Works on the logarithm R * ln(1 + h / W) - ln 2, which increases with h, so the root is bracketed.
    """
    g = lambda log_h: R * mp.log1p(mp.exp(log_h) / W) - mp.log(2)
    lo, hi = mp.log(W) - 10, mp.log(W) + 10
    while g(lo) > 0:
        lo -= 2 * (hi - lo)
    while g(hi) < 0:
        hi += 2 * (hi - lo)
    while hi - lo > (abs(lo) + abs(hi) + 1) * mp.mpf(10) ** (-(mp.mp.dps + 5)):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        lo, hi = (mid, hi) if g(mid) < 0 else (lo, mid)
    return mp.exp((lo + hi) / 2)


# Route 2: closed forms ------------------------------------------------------------------------------------------


def route_closed(r, alpha, t, h, delta):
    # hyperu loses about log10(r) digits at large r; carry that many more.
    with mp.workdps(mp.mp.dps + 10 + int(mp.log10(1 + r))):
        return _closed(r, alpha, t, h, delta)


def median_factor(R):
    """2^(1/r) - 1. When 1/r is an integer n it is the integer 2^n - 1, computed exactly, so that a median that is
    exactly halfway between two binary64 numbers rounds the same way at every precision."""
    n = 1 / R
    if n == int(n):
        return mp.mpf(2 ** int(n) - 1)
    return mp.expm1(mp.log(2) / R)


def _closed(r, alpha, t, h, delta):
    R, A, T, H, D = map(exact, (r, alpha, t, h, delta))
    W = A + T
    Z = D * W
    log_s = -R * mp.log1p(T / A)
    return {
        "survival": mp.exp(log_s),
        "log_likelihood_cancelled": mp.log(R) - mp.log(A) - (R + 1) * mp.log1p(T / A),
        "log_likelihood_active": log_s,
        "retention": mp.exp(-R * mp.log1p(H / W)),
        "expected_lifetime": W / (R - 1) if R > 1 else None,
        "discounted_lifetime": W * mp.exp((R - 1) * mp.log(Z)) * mp.hyperu(R, R, Z),
        "median_lifetime": W * median_factor(R),
    }


# Fits ------------------------------------------------------------------------------------------------------------


def total_log_likelihood(histories, r, alpha):
    total = mp.mpf(0)
    for row in histories:
        w, t = exact(row["weight"]), exact(row["t"])
        log = mp.log1p(t / alpha)
        total += w * ((mp.log(r) - mp.log(alpha) - (r + 1) * log) if row["cancelled"] else -r * log)
    return total


def fit(dataset):
    rows = [(exact(h["weight"]), exact(h["t"]), 1 if h["cancelled"] else 0) for h in dataset["histories"]]
    weight = sum(w for w, _, _ in rows)
    cancelled = sum(w * c for w, _, c in rows)
    mean_t = sum(w * t for w, t, _ in rows) / weight
    if cancelled == 0:
        return {
            "maximum": None,
            "note": "No cancellation: the score in r is -sum(w ln(1 + t/alpha)) < 0 everywhere, so the likelihood has no finite maximum; it rises toward 0 as r falls.",
            "total_weight": float(weight),
        }

    def scores(log_r, log_alpha):
        r, alpha = mp.exp(log_r), mp.exp(log_alpha)
        f1 = sum(w * (c - r * mp.log1p(t / alpha)) for w, t, c in rows)  # r times d/dr
        f2 = sum(w * (-c + (r + c) * t / (alpha + t)) for w, t, c in rows)  # alpha times d/dalpha
        return [f1 / weight, f2 / weight]

    solutions = []
    for r0, a0 in [(0.5, 0.5), (1.0, 1.0), (2.0, 2.0), (5.0, 5.0), (0.2, 0.3), (10.0, 20.0)]:
        try:
            x = mp.findroot(scores, (mp.log(r0), mp.log(a0 * mean_t)), tol=mp.mpf(10) ** (-(DIGITS - 10)), maxsteps=200)
        except (ZeroDivisionError, ValueError):
            continue
        res = scores(x[0], x[1])
        if max(abs(v) for v in res) < mp.mpf(10) ** (-(DIGITS - 15)):
            solutions.append((x[0], x[1]))
    if len(solutions) < 3:
        raise SystemExit(f"{dataset['id']}: only {len(solutions)} starts converged")
    log_r, log_alpha = solutions[0]
    spread = max(max(abs(s[0] - log_r), abs(s[1] - log_alpha)) for s in solutions)
    if spread > mp.mpf(10) ** (-(DIGITS - 20)):
        raise SystemExit(f"{dataset['id']}: starts disagree by {spread}")
    r, alpha = mp.exp(log_r), mp.exp(log_alpha)
    ll = total_log_likelihood(dataset["histories"], r, alpha)
    # Hessian of the cost -ll / weight in (ln r, ln alpha); the search coordinates of the crate differ from these by
    # a constant shift of ln alpha, which leaves the Hessian unchanged.
    cost = lambda p, q: -total_log_likelihood(dataset["histories"], mp.exp(p), mp.exp(q)) / weight
    hess = mp.matrix(2, 2)
    hess[0, 0] = mp.diff(cost, (log_r, log_alpha), (2, 0))
    hess[1, 1] = mp.diff(cost, (log_r, log_alpha), (0, 2))
    hess[0, 1] = hess[1, 0] = mp.diff(cost, (log_r, log_alpha), (1, 1))
    eigen = sorted(mp.eig(hess)[0], key=lambda v: mp.re(v))
    smallest = mp.re(eigen[0])
    if smallest <= 0:
        raise SystemExit(f"{dataset['id']}: the stationary point is not a maximum")
    c_star = -ll / weight
    window = mp.mpf("1e-9") * (1 + abs(c_star))
    print(json.dumps({"fit": dataset["id"], "largest_start_spread_log": mp.nstr(spread, 3)}), file=sys.stderr)
    return {
        "maximum": {"r": float(r), "alpha": float(alpha), "log_likelihood": float(ll)},
        "starts_converged": len(solutions),
        "cost_hessian_eigenvalues_log": [float(mp.re(v)) for v in eigen],
        "total_weight": float(weight),
        "cancelled_weight": float(cancelled),
        "tolerance": {
            "cost_window": float(window),
            "log_parameters_absolute": float(mp.sqrt(2 * window / smallest)),
            "log_likelihood_absolute": float(window * weight),
        },
    }


# Main ------------------------------------------------------------------------------------------------------------


def disagreement(key, a, b):
    """Relative difference, or for a logarithm the absolute difference over max(1, |b|)."""
    if a is None or b is None:
        return mp.mpf(0) if a is None and b is None else mp.inf
    if key.startswith("log_"):
        return abs(a - b) / max(1, abs(b))
    return abs(a - b) / abs(b)


def main():
    inputs = json.loads(open(sys.argv[1], encoding="utf-8").read())
    cases, worst = [], {}
    limit = mp.mpf(10) ** (-(DIGITS - 15))
    for case in inputs["fixed"]:
        args = (case["r"], case["alpha"], case["t"], case["h"], case["delta"])
        one, two = route_mixture(*args), route_closed(*args)
        answers = {}
        for key in two:
            d = disagreement(key, one[key], two[key])
            if d > limit:
                raise SystemExit(f"{case['id']} {key}: routes disagree by {mp.nstr(d, 5)}")
            if key not in worst or d > worst[key][0]:
                worst[key] = (d, case["id"])
            answers[key] = None if two[key] is None else float(two[key])
            v = answers[key]
            if key.startswith("log_"):
                if not math.isfinite(v):
                    raise SystemExit(f"{case['id']} {key}: {v} is not finite")
                continue
            if v is not None and not (math.isfinite(v) and abs(v) >= 2.0**-1022):
                if key == "median_lifetime":
                    # The median exists but lies outside the binary64 range; the crate must refuse it.
                    answers[key] = None
                    continue
                raise SystemExit(f"{case['id']} {key}: {v} is not a normal number")
        cases.append({"id": case["id"], "inputs": {k: case[k] for k in ("r", "alpha", "t", "h", "delta")}, "answers": answers})
    scaled = []
    for case in inputs["scaled_integral"]:
        R, Z = exact(case["r"]), exact(case["z"])
        with mp.workdps(mp.mp.dps + 10 + int(mp.log10(1 + R))):
            two = mp.exp((R - 1) * mp.log(Z)) * mp.hyperu(R, R, Z)
        one = mixture_integral(R, 1, Z) / mp.gamma(R)  # E[1 / (z + S)] for S gamma with shape r and scale one
        d = disagreement("scaled_integral", one, two)
        if d > limit:
            raise SystemExit(f"{case['id']} scaled integral: routes disagree by {mp.nstr(d, 5)}")
        if "scaled_integral" not in worst or d > worst["scaled_integral"][0]:
            worst["scaled_integral"] = (d, case["id"])
        v = float(two)
        if not (math.isfinite(v) and v >= 2.0**-1022):
            raise SystemExit(f"{case['id']}: {v} is not a normal number")
        scaled.append({"id": case["id"], "r": case["r"], "z": case["z"], "exp_z_times_E_r_z": v})
    fits = [{"id": d["id"], **fit(d)} for d in inputs["fits"]]
    out = {
        "schema": "exponential-gamma-expected-v1",
        "answers_from": "route 2 (closed forms; discounted lifetime through mpmath.hyperu), rounded to the nearest binary64",
        "tolerances": TOLERANCES,
        "fixed": cases,
        "scaled_integral": scaled,
        "fits": fits,
    }
    print(json.dumps({"digits": DIGITS, "largest_route_disagreement": {k: {"relative": mp.nstr(v[0], 3), "case": v[1]} for k, v in sorted(worst.items())}}), file=sys.stderr)
    print(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
