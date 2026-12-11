"""Check expected.json by a third route at 80 digits, and check the manifest. Reads only; writes nothing.

Usage: python3 -B validate.py               (every answer, then the manifest if present)
       python3 -B validate.py --manifest    (the manifest only)

Survival is the regularized incomplete beta function I_x(r, 1) with x = alpha / (alpha + t). The density is a
numerical derivative of that survival. Retention is a ratio of two such survivals. The expected remaining lifetime is
(alpha + t) * B(1, r - 1) with the beta function. The median solves the logarithm of the incomplete-beta retention for ln(1/2) with a
secant root finder in ln h. The discounted lifetime and the section scaled_integral use exp(z) * E_r(z) as the integral
over v > 0 of exp(-z v) (1 + v)^(-r), a form that neither generator route uses for them. mpmath's expint is not used:
it fails or silently returns wrong values for some large shapes. The section in large_shape.json, whose generator
uses that integral as one of its routes, is checked by the continued fraction of exp(z) * E_r(z) at 80 digits,
whose value lies between consecutive truncations. A fit is checked
through the profile likelihood: for fixed alpha the best r is C / sum(w ln(1 + t / alpha)), and alpha solves the
remaining score equation. Every recomputed answer must round to the same binary64 number as the key.
"""

import hashlib
import json
import sys
from pathlib import Path

import mpmath as mp

mp.mp.dps = 80
root = Path(__file__).resolve().parent
expected = json.loads((root / "expected.json").read_text(encoding="utf-8"))
inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
checks = 0
largest = {}


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


def time_integral(R, Z):
    """exp(z) E_r(z) as the integral over v > 0 of exp(-z v) (1 + v)^(-r), in y = (z + r) v."""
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


def continued_fraction(R, Z):
    """exp(z) E_r(z) from 1/(z + r/(1 + 1/(z + (r+1)/(1 + ...)))); the value lies between consecutive truncations."""
    def truncation(levels):
        tail = mp.mpf(0)
        for k in range(levels, 1, -1):
            j = k // 2
            tail = (R + (j - 1)) / (1 + tail) if k % 2 == 0 else j / (Z + tail)
        return 1 / (Z + tail)
    levels = 16
    while True:
        a, b = truncation(levels), truncation(levels - 1)
        if abs(a - b) <= abs(a) * mp.mpf(10) ** -75:
            return a
        levels *= 2
        if levels > 2**16:
            raise AssertionError((R, Z))


def survival(R, A, T):
    # betainc loses about log10(r) digits at large r; carry that many more.
    with mp.workdps(mp.mp.dps + 5 + int(mp.log10(1 + R))):
        value = mp.betainc(R, 1, 0, A / (A + T), regularized=True)
    return +value


def median_root(case, R, W, u0):
    """The h with incomplete-beta retention one half, by a secant root of its logarithm in u = ln h from u0."""
    g = lambda u: mp.log(survival(R, W, mp.exp(u))) + mp.log(2)
    u = mp.findroot(g, (u0, u0 + mp.mpf(10) ** -10), solver="secant", verify=False)
    if not abs(g(u)) < mp.mpf(10) ** -70:
        raise AssertionError((case, mp.nstr(g(u), 5)))
    return mp.exp(u)


def agree(case, key, value, want):
    global checks
    if want is None:
        if value is not None:
            raise AssertionError((case, key, value))
    else:
        got = float(value)
        scale = max(1, abs(want)) if key.startswith("log_") else abs(want)
        largest[key] = max(largest.get(key, 0.0), float(abs(value - exact(want)) / scale))
        if not got == want:
            raise AssertionError((case, key, mp.nstr(value, 25), want))
    checks += 1


MANIFEST_ONLY = sys.argv[1:] == ["--manifest"]


def check_manifest():
    count = 0
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, record in manifest["files"].items():
        raw = (root / name).read_bytes()
        if not (hashlib.sha256(raw).hexdigest() == record["sha256"] and len(raw) == record["bytes"]):
            raise AssertionError(name)
        count += 1
    return count


if MANIFEST_ONLY:
    print(json.dumps({"status": "passed", "manifest_checks": check_manifest()}))
    sys.exit(0)

by_id = {c["id"]: c for c in inputs["fixed"]}
if [c["id"] for c in expected["fixed"]] != [c["id"] for c in inputs["fixed"]]:
    raise AssertionError("fixed input/expected id mismatch")
for row in expected["fixed"]:
    case = by_id[row["id"]]
    if row["inputs"] != {k: case[k] for k in ("r", "alpha", "t", "h", "delta")}:
        raise AssertionError(row["id"])
    R, A, T, H, D = map(exact, (case["r"], case["alpha"], case["t"], case["h"], case["delta"]))
    W = A + T
    ans = row["answers"]
    s = survival(R, A, T)
    agree(row["id"], "survival", s, ans["survival"])
    agree(row["id"], "log_likelihood_active", mp.log(s), ans["log_likelihood_active"])
    # The derivative in t, taken in the relative step e of t + (alpha + t) e so that the step suits any scale.
    density = -mp.diff(lambda e: survival(R, A, T + W * e), 0, direction=1) / W
    agree(row["id"], "log_likelihood_cancelled", mp.log(density), ans["log_likelihood_cancelled"])
    agree(row["id"], "retention", survival(R, A, T + H) / s, ans["retention"])
    agree(row["id"], "expected_lifetime", W * mp.beta(1, R - 1) if R > 1 else None, ans["expected_lifetime"])
    if ans["median_lifetime"] is not None:
        start = exact(ans["median_lifetime"])
        agree(row["id"], "median_lifetime", median_root(row["id"], R, W, mp.log(start)), ans["median_lifetime"])
    else:
        checks += 1
    Z = D * W
    agree(row["id"], "discounted_lifetime", W * time_integral(R, Z), ans["discounted_lifetime"])

if [(c["id"], c["r"], c["z"]) for c in expected["scaled_integral"]] != [(c["id"], c["r"], c["z"]) for c in inputs["scaled_integral"]]:
    raise AssertionError("scaled_integral input/expected mismatch")
for row in expected["scaled_integral"]:
    R, Z = exact(row["r"]), exact(row["z"])
    agree(row["id"], "scaled_integral", time_integral(R, Z), row["exp_z_times_E_r_z"])

large = json.loads((root / "large_shape.json").read_text(encoding="utf-8"))
for row in large["cases"]:
    agree(row["id"], "large_shape", continued_fraction(exact(row["r"]), exact(row["z"])), row["exp_z_times_E_r_z"])

extra = json.loads((root / "extra.json").read_text(encoding="utf-8"))
for row in extra["median_shape"]:
    R, W = exact(row["r"]), exact(row["alpha"]) + exact(row["t"])
    # The secant search starts from a rough estimate; the root itself comes from the incomplete-beta retention.
    u0 = mp.log(W) + (mp.log(2) / R if mp.log(2) / R > 50 else mp.log(mp.expm1(mp.log(2) / R)))
    m = median_root(row["id"], R, W, u0)
    representable = mp.mpf(2) ** -1022 <= m < mp.mpf(2) ** 1024
    if row["median_lifetime"] is None:
        if representable:
            raise AssertionError((row["id"], mp.nstr(m, 10)))
        checks += 1
    else:
        agree(row["id"], "median_lifetime", m, row["median_lifetime"])
for row in extra["ratio_overflow"]:
    R, A, T, H = map(exact, (row["r"], row["alpha"], row["t"], row["h"]))
    W, ans = A + T, row["answers"]
    s = survival(R, A, T)
    agree(row["id"], "survival", s, ans["survival"])
    agree(row["id"], "log_likelihood_active", mp.log(s), ans["log_likelihood_active"])
    density = -mp.diff(lambda e: survival(R, A, T + W * e), 0, direction=1) / W
    agree(row["id"], "log_likelihood_cancelled", mp.log(density), ans["log_likelihood_cancelled"])
    agree(row["id"], "retention", survival(R, A, T + H) / s, ans["retention"])

datasets = {d["id"]: d for d in inputs["fits"]}
for row in expected["fits"]:
    rows = [(exact(h["weight"]), exact(h["t"]), 1 if h["cancelled"] else 0) for h in datasets[row["id"]]["histories"]]
    cancelled = sum(w * c for w, _, c in rows)
    if row["maximum"] is None:
        if cancelled != 0:
            raise AssertionError(row["id"])
        checks += 1
        continue
    best_r = lambda alpha: cancelled / sum(w * mp.log1p(t / alpha) for w, t, _ in rows)
    score = lambda alpha: sum(w * (best_r(alpha) + c) * t / (alpha + t) for w, t, c in rows) - cancelled
    a0 = exact(row["maximum"]["alpha"])
    alpha = mp.findroot(score, (a0, a0 * (1 + mp.mpf(10) ** -8)), solver="secant")
    r = best_r(alpha)
    ll = sum(w * ((mp.log(r) - mp.log(alpha) - (r + 1) * mp.log1p(t / alpha)) if c else -r * mp.log1p(t / alpha)) for w, t, c in rows)
    for key, value in (("r", r), ("alpha", alpha), ("log_likelihood", ll)):
        if not float(value) == row["maximum"][key]:
            raise AssertionError((row["id"], key, mp.nstr(value, 25), row["maximum"][key]))
        checks += 1

manifest_checks = check_manifest() if (root / "manifest.json").exists() else 0
print(json.dumps({
    "status": "passed",
    "answer_checks": checks,
    "manifest_checks": manifest_checks,
    "fixed_cases": len(expected["fixed"]),
    "scaled_integral_cases": len(expected["scaled_integral"]),
    "large_shape_cases": len(large["cases"]),
    "extra_median_cases": len(extra["median_shape"]),
    "extra_ratio_cases": len(extra["ratio_overflow"]),
    "fits": len(expected["fits"]),
    "precision_digits": 80,
    "largest_difference_to_third_route": {k: mp.nstr(v, 3) for k, v in sorted(largest.items())},
    "method": "incomplete beta survival, its numerical derivative, beta function, secant root, time integral, continued fraction, profile likelihood",
}, indent=1))
