# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the forecasts of the sBG limit models.

Model: Peter S. Fader and Bruce G. S. Hardie (2007), "How to Project Customer Retention", Journal of Interactive
Marketing 21(1), 76-90, DOI 10.1002/dir.20074: each customer leaves at every renewal with a constant probability
theta, and theta has a beta law with shapes alpha and beta. The four limit models of the beta law are common churn
(theta = p for everyone), no churn (theta = 0), polarized churn (theta = 1 with probability m, else 0) and churn at
once (theta = 1). README.md beside this file states, before any measurement, the forecast of each limit model, the
refusals, the accuracy bars, and the routes below.

For every case of inputs.json (a limit model with its binary64 parameter, a checked forecast of sbg::Fit and its
arguments) the key holds the value at 60 significant digits, or "unbounded" (an expected lifetime that the crate
answers as None), or the refusal that the crate must return, with the relative bar of the value. Two routes:

1. The closed forms of the limit model in README.md, in mpmath at 60 digits from the exact binary64 inputs.
2. The full model's own formulas at a beta law on the path into the limit model, alpha = p c, beta = (1 - p) c
   (common churn), alpha = m / c, beta = (1 - m) / c (polarized churn), alpha = 1 / c, beta = 1 (no churn) and
   alpha = 1, beta = 1 / c (churn at once), c = 10^80: S(t) = B(alpha, beta + t) / B(alpha, beta) from log-gamma
   functions at 220 digits, r(t) = (beta + t - 1) / (alpha + beta + t - 1), P(T = t) = S(t - 1) alpha /
   (alpha + beta + t - 1), E[T] = (alpha + beta - 1) / (alpha - 1) for alpha > 1 and unbounded otherwise, and the
   discounted cases as the sums sum_(t >= 0) S(t) z^t and sum_(t >= n) S(t) / S(n - 1) z^(t - n) with z = 1 / (1 + d),
   term by term at 70 digits until the geometric bound z / (1 - z) times the last term is below 1e-45 of the sum
   (the ratio of two terms is below z); at d = 0, (alpha + beta - 1) / (alpha - 1) and (beta + n - 1) / (alpha - 1)
   for alpha > 1, unbounded otherwise. For a discount below 10^-3 the sums would need too many terms; route two is
   then the mean over the limit model's atoms of the value for a known theta, (1 + d) / (d + theta) for case (i)
   (equation (B1) of the technical appendix to Fader and Hardie (2010), "Customer-Base Valuation in a Contractual
   Setting: The Perils of Ignoring Heterogeneity", Marketing Science 29(1), 85-93) and
   E[(1 - theta)^n (1 + d) / (d + theta)] / E[(1 - theta)^(n - 1)] for case (iii).

The routes must agree within 1e-40 relative, or 1e-40 absolutely where the value is 0; an unbounded value must be
unbounded by both. For every refusal under churn at once because no limit exists, the full model at alpha = 1/2 and
alpha = 10^6 with beta = 10^-80 must give values that differ by more than 1e-6 relative, or one bounded and one not:
the expected lifetime and the undiscounted cases themselves, and the retention r(t) for a later renewal (for case
(iii) at a renewal n >= 2, r(n), the probability that its payment is made, and, for a discount of at least 10^-3, the
whole sum as well).

Every input is invented here; no customer data and no published observations. Inputs are binary64 numbers written
with Python's repr, which round-trips; every real number in the key is a decimal string.

    python3 tools/reference/sbg_limit_forecasts/generate.py generate DIR
    python3 tools/reference/sbg_limit_forecasts/generate.py seal DIR

"generate" writes inputs.json and expected.json; "seal" writes manifest.json with the SHA-256 of every other file in
DIR and of this script. Neither replaces an existing file.
"""

import hashlib
import json
import math
import platform
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

DIGITS = 60
PATH_DIGITS = 220
SERIES_DIGITS = 70
WORKERS = 3
U32 = 2 ** 32 - 1
U = mp.mpf(2) ** -53
F64_MAX = mp.mpf(2) ** 1024 - mp.mpf(2) ** 971
AGREE = mp.mpf(10) ** -40
SERIES_FLOOR = 1e-3
TOLERANCE_FLOOR = 2.0 ** -50

# Refusals, by the key the test maps to the crate's message.
INVALID, AFTER, UNDETERMINED, UNBOUNDED, TOLERANCE, RANGE = (
    "invalid", "after_immediate", "undetermined", "unbounded_undiscounted", "tolerance", "range")
RETENTION_PERIOD, DURATION_PERIOD, RENEWAL_PERIOD, DISCOUNT, SERIES_ARGS = (
    "retention_period", "duration_period", "renewal_period", "discount", "series_arguments")


def refuse_existing(path):
    if Path(path).exists():
        raise SystemExit(f"{path} exists; this script does not replace it")


def text(x):
    """A decimal string of an mpf at DIGITS significant digits, always with an exponent; "0" for zero."""
    if x == 0:
        return "0"
    with mp.workdps(DIGITS + 10):
        return mp.nstr(mp.mpf(x), DIGITS, min_fixed=1, max_fixed=0)


# ---------------------------------------------------------------------------------------------------------------------
# Cases.

PERIODS = [0, 1, 2, 3, 5, 10, 12, 20, 24, 30, 36, 60, 120, 1000, 10000, 10 ** 6, 10 ** 9, U32]
RENEWALS = [None, 1, 2, 3, 12, 120, U32]


def discounts():
    with mp.workdps(50):
        monthly = float(mp.mpf("1.1") ** (mp.mpf(1) / 12) - 1)
    return [0.0, 1e-300, 1e-12, 1e-3, monthly, 0.01, 0.1, 1.0, 5e-324]


def models():
    out = [("never", None), ("immediate", None)]
    for p in [5e-24, 1e-15, 1e-9, 1e-3, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1 - 2.0 ** -40]:
        out.append(("common", p))
    for m in [1e-9, 1e-3, 0.1, 0.4, 0.5, 0.6, 0.9, 0.999, 1 - 2.0 ** -50]:
        out.append(("polarized", m))
    return out


def invalid_models():
    return [(kind, v) for kind in ("common", "polarized")
            for v in [0.0, 1.0, -0.5, 1.5, float("nan"), float("inf")]]


def cases():
    out = []

    def add(kind, param, function, **args):
        cid = f"c{len(out):05d}"
        out.append({"id": cid, "model": kind, "parameter": None if param is None else repr(param),
                    "function": function, **args})

    for kind, param in models():
        for t in PERIODS:
            add(kind, param, "survival", period=t)
            add(kind, param, "retention", period=t)
            add(kind, param, "duration_probability", period=t)
        add(kind, param, "expected_lifetime")
        for d in discounts():
            add(kind, param, "discounted_lifetime", discount=repr(d))
            for n in RENEWALS[1:]:
                add(kind, param, "discounted_remaining", discount=repr(d), renewal=n)
        # The argument checks of discounted_series, in their order, and its tolerances.
        for d, n, tol, cap in [
            (0.1, None, 2e-14, 1000000), (0.1, 2, 1e-12, 4096), (0.1, None, 1e-3, 1), (0.1, 1, TOLERANCE_FLOOR, 1),
            (0.1, None, math.nextafter(TOLERANCE_FLOOR, 0), 1000000), (0.1, 2, 1e-17, 1000000),
            (0.1, None, 0.0, 1000000), (0.1, None, 0.0011, 1000000), (0.1, None, float("nan"), 1000000),
            (0.1, None, 1e-12, 0), (0.1, None, 1e-12, 1000001), (-0.1, None, 1e-12, 1000), (float("nan"), 1, 1e-12, 1),
            (float("inf"), None, 1e-12, 1), (0.1, 0, 1e-12, 1000), (-1.0, 0, 0.0, 0), (0.1, 0, 0.0, 0),
            (0.1, 0, 1e-17, 1000), (0.0, 2, 1e-17, 1000), (0.0, 2, 1e-12, 1000), (0.0, None, 1e-12, 1000),
            (0.0, 1, 1e-12, 1000), (1e-300, 3, 1e-6, 10),
        ]:
            add(kind, param, "discounted_series", discount=repr(d), renewal=n, tolerance=repr(tol), cap=cap)
    for kind, param in invalid_models():
        add(kind, param, "survival", period=0)
        add(kind, param, "survival", period=3)
        add(kind, param, "retention", period=0)
        add(kind, param, "duration_probability", period=0)
        add(kind, param, "expected_lifetime")
        add(kind, param, "discounted_lifetime", discount=repr(-1.0))
        add(kind, param, "discounted_remaining", discount=repr(0.1), renewal=0)
        add(kind, param, "discounted_series", discount=repr(0.1), renewal=None, tolerance=repr(0.0), cap=0)
    return out


def arguments(case):
    """The case's arguments as Python values, with the defaults of discounted_lifetime and discounted_remaining."""
    f = case["function"]
    if f in ("survival", "retention", "duration_probability"):
        return {"period": case["period"]}
    if f == "expected_lifetime":
        return {}
    d = float(case["discount"])
    if f == "discounted_lifetime":
        return {"d": d, "n": None, "tol": 2e-14, "cap": 1000000}
    if f == "discounted_remaining":
        return {"d": d, "n": case["renewal"], "tol": 2e-14, "cap": 1000000}
    return {"d": d, "n": case["renewal"], "tol": float(case["tolerance"]), "cap": case["cap"]}


# ---------------------------------------------------------------------------------------------------------------------
# Route one: the closed forms, with the refusals and the bars of README.md.

def refusal_of_arguments(kind, param, f, a):
    """The refusal of an invalid parameter or argument, in the order of the crate's checks; None when all pass."""
    if kind in ("common", "polarized") and not (0 < param < 1):
        return INVALID
    if f == "retention" and a["period"] == 0:
        return RETENTION_PERIOD
    if f == "duration_probability" and a["period"] == 0:
        return DURATION_PERIOD
    if f.startswith("discounted"):
        d, tol, cap = a["d"], a["tol"], a["cap"]
        if not math.isfinite(d) or d < 0:
            return DISCOUNT
        if not math.isfinite(tol) or tol <= 0 or tol > 0.001 or cap == 0 or cap > 1000000:
            return SERIES_ARGS
        if a["n"] == 0:
            return RENEWAL_PERIOD
        if tol < TOLERANCE_FLOOR:
            return TOLERANCE
    return None


def route_one(kind, param, f, a):
    """(result, value, bar): result "value", "unbounded" or a refusal; value an mpf; bar the relative bar."""
    mp.mp.dps = DIGITS + 20
    refused = refusal_of_arguments(kind, param, f, a)
    if refused:
        return refused, None, None
    x = mp.mpf(param) if param is not None else None
    one, zero = mp.mpf(1), mp.mpf(0)
    if f in ("survival", "retention", "duration_probability"):
        t = a["period"]
    if f == "survival":
        if t == 0:
            return "value", one, zero
        if kind == "common":
            y = t * mp.log1p(-x)
            return "value", mp.exp(y), 16 * U * (1 + abs(y))
        return "value", {"never": one, "polarized": 1 - x if x is not None else None, "immediate": zero}[kind], \
            (2 * U if kind == "polarized" else zero)
    if f == "retention":
        if kind == "common":
            return "value", 1 - x, 2 * U
        if kind == "never":
            return "value", one, zero
        if kind == "polarized":
            return ("value", 1 - x, 2 * U) if t == 1 else ("value", one, zero)
        return ("value", zero, zero) if t == 1 else (AFTER, None, None)
    if f == "duration_probability":
        if kind == "common":
            y = (t - 1) * mp.log1p(-x)
            return "value", x * mp.exp(y), 17 * U * (1 + abs(y))
        if kind == "never":
            return "value", zero, zero
        if kind == "polarized":
            return "value", (x if t == 1 else zero), zero
        return "value", (one if t == 1 else zero), zero
    if f == "expected_lifetime":
        if kind == "common":
            return "value", 1 / x, 2 * U
        if kind in ("never", "polarized"):
            return "unbounded", None, None
        return UNDETERMINED, None, None
    # The discounted cases.
    d, n = mp.mpf(a["d"]), a["n"]
    if kind == "common":
        value, bar = ((1 + d) / (d + x), 4 * U) if n is None else ((1 - x) * (1 + d) / (d + x), 6 * U)
    elif kind == "immediate":
        if n is not None and n >= 2:
            return AFTER, None, None
        if d == 0:
            return UNDETERMINED, None, None
        value, bar = (one if n is None else zero), zero
    elif d == 0:
        return UNBOUNDED, None, None
    elif kind == "polarized":
        if n is None:
            value, bar = 1 + (1 - x) / d, 4 * U
        elif n == 1:
            value, bar = (1 - x) * (1 + d) / d, 5 * U
        else:
            value, bar = (1 + d) / d, 3 * U
    else:
        value, bar = (1 + d) / d, 3 * U
    if value > F64_MAX:
        return RANGE, None, None
    return "value", value, bar


# ---------------------------------------------------------------------------------------------------------------------
# Route two: the full model at a point of the path into the limit model, or the mean over the limit model's atoms.

def path_point(kind, param, c):
    x = mp.mpf(param) if param is not None else None
    if kind == "common":
        return x * c, (1 - x) * c
    if kind == "polarized":
        return x / c, (1 - x) / c
    if kind == "never":
        return 1 / c, mp.mpf(1)
    return mp.mpf(1), 1 / c


def full_survival(alpha, beta, t):
    if t == 0:
        return mp.mpf(1)
    return mp.exp(mp.loggamma(beta + t) - mp.loggamma(beta) + mp.loggamma(alpha + beta) - mp.loggamma(alpha + beta + t))


def full_series(alpha, beta, d, n):
    """Case (i) (n None) or case (iii) before renewal n of the full model, summed term by term; None at d = 0 when
    alpha <= 1 (unbounded)."""
    if d == 0:
        if alpha <= 1:
            return None
        return (alpha + beta - 1) / (alpha - 1) if n is None else (beta + (n - 1)) / (alpha - 1)
    z = 1 / (1 + d)
    if n is None:
        term, k0 = mp.mpf(1), 0
    else:
        term, k0 = (beta + (n - 1)) / (alpha + beta + (n - 1)), n
    total, k = term, k0
    bound = z / (1 - z)
    while term * bound > mp.mpf(10) ** -45 * total:
        term = term * (beta + k) / (alpha + beta + k) * z
        total += term
        k += 1
    return total


def atoms(kind, param):
    """The limit model's law of theta as (theta, weight) pairs."""
    x = mp.mpf(param) if param is not None else None
    return {"common": [(x, mp.mpf(1))] if x is not None else None, "never": [(mp.mpf(0), mp.mpf(1))],
            "immediate": [(mp.mpf(1), mp.mpf(1))],
            "polarized": [(mp.mpf(1), x), (mp.mpf(0), 1 - x)] if x is not None else None}[kind]


def atom_series(kind, param, d, n):
    law = atoms(kind, param)
    if n is None:
        return sum(w * (1 + d) / (d + th) for th, w in law)
    num = sum(w * (1 - th) ** n * (1 + d) / (d + th) for th, w in law)
    den = sum(w * (1 - th) ** (n - 1) for th, w in law)
    return num / den


def route_two(kind, param, f, a):
    """("value", v) or ("unbounded", None) from the full model on the path, or the atoms for a small discount."""
    mp.mp.dps = PATH_DIGITS
    c = mp.mpf(10) ** 80
    alpha, beta = path_point(kind, param, c)
    if f == "survival":
        return "value", full_survival(alpha, beta, a["period"])
    if f == "retention":
        t = a["period"]
        return "value", (beta + (t - 1)) / (alpha + beta + (t - 1))
    if f == "duration_probability":
        t = a["period"]
        return "value", full_survival(alpha, beta, t - 1) * alpha / (alpha + beta + (t - 1))
    if f == "expected_lifetime":
        return ("value", (alpha + beta - 1) / (alpha - 1)) if alpha > 1 else ("unbounded", None)
    d, n = mp.mpf(a["d"]), a["n"]
    if 0 < d < SERIES_FLOOR:
        mp.mp.dps = SERIES_DIGITS
        return "value", atom_series(kind, param, d, n)
    mp.mp.dps = SERIES_DIGITS
    v = full_series(alpha, beta, d, n)
    return ("unbounded", None) if v is None else ("value", v)


def no_limit_evidence(f, a):
    """For a refusal under churn at once that no limit allows: the forecast at alpha = 1/2 and alpha = 10^6 with
    beta = 10^-80 differs by more than 1e-6 relative, or is bounded at one and not at the other."""
    mp.mp.dps = SERIES_DIGITS
    beta = mp.mpf(10) ** -80
    values = []
    for alpha in (mp.mpf(1) / 2, mp.mpf(10) ** 6):
        if f == "retention":
            t = a["period"]
            values.append([(beta + (t - 1)) / (alpha + beta + (t - 1))])
        elif f == "expected_lifetime":
            values.append([(alpha + beta - 1) / (alpha - 1) if alpha > 1 else None])
        else:
            d, n = mp.mpf(a["d"]), a["n"]
            if d == 0:
                values.append([full_series(alpha, beta, d, n)])
            else:
                parts = [(beta + (n - 1)) / (alpha + beta + (n - 1))]
                if d >= SERIES_FLOOR:
                    parts.append(full_series(alpha, beta, d, n))
                values.append(parts)
    for x, y in zip(*values):
        if (x is None) != (y is None):
            continue
        assert x is not None and abs(x - y) > mp.mpf(10) ** -6 * max(abs(x), abs(y)), (f, a, x, y)
    return "two paths differ"


def key_one(case):
    kind = case["model"]
    param = float(case["parameter"]) if case["parameter"] is not None else None
    f = case["function"]
    a = arguments(case)
    result, value, bar = route_one(kind, param, f, a)
    entry = {"id": case["id"], "result": result}
    if result == "value":
        entry["value"] = text(value)
        entry["bar"] = text(bar) if bar else "0"
        r2, v2 = route_two(kind, param, f, a)
        assert r2 == "value", (case, r2)
        gap = abs(v2 - value) if value == 0 else abs(v2 / value - 1)
        assert gap <= AGREE, (case, value, v2)
        entry["route_two_gap"] = mp.nstr(gap, 3)
    elif result == "unbounded":
        r2, _ = route_two(kind, param, f, a)
        assert r2 == "unbounded", case
    elif result == UNBOUNDED:
        r2, _ = route_two(kind, param, f, a)
        assert r2 == "unbounded", case
    elif result in (AFTER, UNDETERMINED):
        entry["evidence"] = no_limit_evidence(f, a)
    return entry


def generate(folder):
    folder = Path(folder)
    for name in ("inputs.json", "expected.json"):
        refuse_existing(folder / name)
    all_cases = cases()
    with Pool(WORKERS) as pool:
        keys = pool.map(key_one, all_cases, chunksize=4)
    inputs = {"schema": 1, "cases": all_cases}
    expected = {
        "schema": 1,
        "cases": keys,
        "tolerances": {
            "value": "relative error at most the case's bar against the exact value, plus 4 * 2^-1074 absolutely "
                     "where the exact value is below 2^-1022; a bar of 0 means equal bits",
            "resolution": "a value below 2^-1022 may be refused with the precision message of the function; a "
                          "value at or above 2^-1022 must answer",
            "refusals": "exact, with the crate's message for the key's refusal",
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")
    summary = {}
    worst = mp.mpf(0)
    for k in keys:
        summary[k["result"]] = summary.get(k["result"], 0) + 1
        if "route_two_gap" in k:
            worst = max(worst, mp.mpf(k["route_two_gap"]))
    print(len(keys), "cases", json.dumps(summary, sort_keys=True), "largest route gap", mp.nstr(worst, 3))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(folder):
    folder = Path(folder)
    refuse_existing(folder / "manifest.json")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema": 1,
        "data_origin": "Invented limit models and arguments; no customer data and no published numerical "
                       "observations.",
        "model": "Fader and Hardie (2007), Journal of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074.",
        "generator": {"path": "tools/reference/sbg_limit_forecasts/generate.py", "sha256": sha(__file__)},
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
    (generate if sys.argv[1] == "generate" else seal)(sys.argv[2])
