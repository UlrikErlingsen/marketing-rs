# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the exact score and Hessian of the sBG mean log likelihood.

Model: Peter S. Fader and Bruce G. S. Hardie (2007), "How to Project Customer Retention", Journal of Interactive
Marketing 21(1), 76-90, DOI 10.1002/dir.20074. A customer's churn probability per renewal has a beta law with shapes
`alpha` and `beta`; the probability that a customer churns at renewal `t` is
`B(alpha + 1, beta + t - 1) / B(alpha, beta)` and that the customer is still in the cohort after renewal `t` is
`B(alpha, beta + t) / B(alpha, beta)`. A cohort has survivor counts `s_0 >= s_1 >= ... >= s_n`; its log likelihood
`LL` adds `ln P(churn at t)` for each of the `s_(t-1) - s_t` customers who churn at `t` and `ln P(still in after n)`
for each of the `s_n` customers still in. The key is for the mean `l = LL / s_0`, as a function of
`z = (ln alpha, ln beta)`.

For each case (a cohort and binary64 values of `alpha` and `beta`) the key has the score `(dl/du, dl/dv)` and the
Hessian `(d2l/du2, d2l/dudv, d2l/dv2)`, with `u = ln alpha` and `v = ln beta`, by two routes:

1. Route one: the closed form of README.md in this folder (per period `t`, with `j = t - 1`, `b = beta + j`,
   `D = alpha + b`, the pieces listed there), at 60 digits. It also gives the magnitude `M` of each entry: the sum
   of the absolute values of its pieces divided by `s_0`, with the last piece of the Hessian in `ln beta` counted
   with `j (alpha + j) + beta^2` in place of `j (alpha + j) - beta^2`.
2. Route two: mpmath's numerical differentiation (`mpmath.diff`, which raises its working precision for the
   differences) of `l` written with log-gamma functions as above, at 60 digits. It shares no formula with route
   one.

The two must agree to 1e-30 M on every entry, or the script stops. The key records route one, rounded to 30
significant digits, and `M`. For the screen it also records, from route one at 60 digits: `l` (by route two's
log-gamma form), and, where minus the Hessian is positive definite, its scaled 1-norm condition number
`||S A S||_1 ||(S A S)^-1||_1` with `A = -H` and `S = diag(A)^(-1/2)`, the Newton step `d = A^-1 g` and the
predicted gain `g'd / 2`.

The cohorts are synthetic: survivor counts `floor(N S(t))` of the model's survival `S(t)` at rational shapes, in
exact rational arithmetic; cohorts that the model fits exactly, built from rational churn probabilities
`a / (a + b + j)` with integer `a` and `b` and a common multiple; cohorts drawn with Python's integer random draws
(each customer gets a churn probability from a fixed list of fractions and churns at a renewal when a draw below the
denominator falls below the numerator); and small invented cohorts. No customer data and no published
observations. Some points are where the crate's fit stopped on a cohort (listed in `FIT_POINTS` below, as the crate
returned them); the others are chosen here. Each JSON float is used at its exact binary64 value.

    python3 tools/reference/sbg_derivatives/generate.py generate DIR
    python3 tools/reference/sbg_derivatives/generate.py seal DIR

"generate" writes inputs.json and expected.json; "seal" writes manifest.json with the SHA-256 of every other file in
DIR and of this script. Neither replaces an existing file.
"""

import hashlib
import json
import math
import platform
import random
import sys
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

DIGITS = 60
AGREE = mp.mpf("1e-30")
U64_MAX = 2**64 - 1


def survival_counts(n0, alpha, beta, periods):
    """`floor(n0 S(t))` for t = 0..periods, with S the model's survival at rational shapes, exactly."""
    alpha, beta = Fraction(alpha), Fraction(beta)
    out, survival = [n0], Fraction(1)
    for j in range(periods):
        survival *= (beta + j) / (alpha + beta + j)
        out.append(math.floor(n0 * survival))
    return out


def exact_counts(a, b, periods, multiple):
    """Counts that the model with shapes (a, b) fits exactly: churn probability a / (a + b + j) at renewal j + 1."""
    survival = [Fraction(1)]
    for j in range(periods):
        survival.append(survival[-1] * (1 - Fraction(a, a + b + j)))
    n0 = math.lcm(*(s.denominator for s in survival)) * multiple
    return [int(n0 * s) for s in survival]


def drawn_counts(seed, n0, periods, probabilities):
    """Each customer gets a churn probability from the list (fractions) by an integer draw and churns at a renewal
    when an integer draw below the denominator falls below the numerator."""
    rng = random.Random(seed)
    counts = [n0] + [0] * periods
    for _ in range(n0):
        p = probabilities[rng.randrange(len(probabilities))]
        for t in range(1, periods + 1):
            if rng.randrange(p.denominator) < p.numerator:
                break
            counts[t] += 1
    return counts


F = Fraction
COHORTS = {
    # Monthly renewals: churn of a few percent to about ten percent a period.
    "monthly-1000-24": survival_counts(1000, F(7, 10), F(63, 10), 24),
    "monthly-1e6-120": survival_counts(10**6, F(6, 5), 20, 120),
    "monthly-1e5-1000": survival_counts(10**5, F(1, 2), 12, 1000),
    # Yearly renewals: churn of twenty to fifty percent a period.
    "yearly-10-3": survival_counts(10, 1, F(3, 2), 3),
    "yearly-250-7": survival_counts(250, F(7, 10), F(6, 5), 7),
    "yearly-1e6-12": survival_counts(10**6, F(19, 5), F(11, 5), 12),
    # The longest cohorts that the likelihood accepts: 10,000 periods.
    "daily-1e6-10000": survival_counts(10**6, F(3, 10), 40, 10000),
    "long-1000-10000": survival_counts(1000, F(1, 20), F(1, 2), 10000),
    # Huge counts.
    "huge-1.8e19-12": survival_counts(18 * 10**18, F(2, 3), F(5, 4), 12),
    "u64-max-3": [U64_MAX, 2**63, 2**62],
    # Cohorts that the model fits exactly.
    "exact-3-7-8": exact_counts(3, 7, 8, 1),
    "exact-1-11-5": exact_counts(1, 11, 5, 3),
    # Drawn cohorts.
    "drawn-300-8": drawn_counts(20261205, 300, 8, [F(1, 20), F(1, 5), F(1, 2), F(4, 5)]),
    "drawn-12-3": drawn_counts(20261206, 12, 3, [F(1, 10), F(1, 2)]),
    "drawn-5000-36": drawn_counts(20261207, 5000, 36, [F(1, 100), F(1, 25), F(1, 10), F(1, 3)]),
    # Two renewals with the limits of the model: nobody leaves, a common churn probability, churn at the first
    # renewal only, everybody leaves at once; and regular renewal until a second-renewal termination.
    "no-dropout": [100, 100, 100],
    "common-churn": [1000, 800, 640],
    "polarized": [100, 60, 60],
    "immediate": [50, 0, 0],
    "second-renewal": [300, 298, 150],
    # Two renewals that the model fits exactly with large shapes, close to a common churn probability: churn
    # probabilities a / (a + b) and a / (a + b + 1) with the integer shapes noted, times a common multiple.
    "weak-55839-101387": [8240057434, 5313591283, 3426475052],
    "weak-114720-125948": [24133886205, 12629908005, 6609593605],
    "weak-133981-73835": [215938488360, 76720840975, 27258405300],
    "weak-156889-103467": [203356521276, 80815073157, 32116570668],
    "weak-130515-128126": [78044663109, 38661892374, 19152466669],
    "weak-96247-77046": [90091911426, 40054828572, 17808489486],
}

# Where the crate's fit stopped on some cohorts, as `(alpha, beta)` in binary64, written with Rust's `{:?}`.
FIT_POINTS = {
    "common-churn": [("40688.62389022588", "162754.0537642161")],
    "daily-1e6-10000": [("0.3000001265104469", "39.99982343633744")],
    "drawn-12-3": [("28061.334315288714", "162754.79141900392")],
    "drawn-300-8": [("0.7710319300352523", "1.3547616173796513")],
    "drawn-5000-36": [("0.6792875392397767", "5.221582620438176")],
    "exact-1-11-5": [("0.9999999133667715", "10.999998423253937")],
    "exact-3-7-8": [("3.0000004078239213", "7.000000692756053")],
    "huge-1.8e19-12": [("0.6666665840764984", "1.249999616623813")],
    "immediate": [("162754.79141900392", "6.14421235332821e-6")],
    "long-1000-10000": [("0.05003764815335467", "0.4989842454779914")],
    "monthly-1000-24": [("0.7023426087426609", "6.31460616291255")],
    "monthly-1e5-1000": [("0.5000105671517638", "11.999991674694483")],
    "monthly-1e6-120": [("1.1999987321573864", "19.99992536253745")],
    "no-dropout": [("6.14421235332821e-6", "162754.79141900392")],
    "polarized": [("6.14421235332821e-6", "9.216317589414724e-6")],
    "second-renewal": [("54493.95181836742", "162754.79141900392")],
    "u64-max-3": [("152773.555625151", "152773.27677090725")],
    "weak-114720-125948": [("114777.00992738282", "126010.58914303296")],
    "weak-130515-128126": [("130646.44303278136", "128255.03998508232")],
    "weak-133981-73835": [("133712.84638444963", "73687.2230689478")],
    "weak-156889-103467": [("156500.21980716227", "103210.60124207618")],
    "weak-55839-101387": [("55889.87223977626", "101479.37047769659")],
    "weak-96247-77046": [("96108.05175546382", "76934.77234334448")],
    "yearly-10-3": [("1.5312499099520787", "2.2685682355230763")],
    "yearly-1e6-12": [("3.8001294664866547", "2.200077970175802")],
    "yearly-250-7": [("0.7036200090908373", "1.1917536355067029")],
}

# The shapes each cohort was built from (rational), used as a point where they lie in the search's range.
BUILT_FROM = {
    "monthly-1000-24": (F(7, 10), F(63, 10)),
    "monthly-1e6-120": (F(6, 5), F(20)),
    "monthly-1e5-1000": (F(1, 2), F(12)),
    "yearly-10-3": (F(1), F(3, 2)),
    "yearly-250-7": (F(7, 10), F(6, 5)),
    "yearly-1e6-12": (F(19, 5), F(11, 5)),
    "daily-1e6-10000": (F(3, 10), F(40)),
    "long-1000-10000": (F(1, 20), F(1, 2)),
    "huge-1.8e19-12": (F(2, 3), F(5, 4)),
    "exact-3-7-8": (F(3), F(7)),
    "exact-1-11-5": (F(1), F(11)),
    "weak-55839-101387": (F(55839), F(101387)),
    "weak-114720-125948": (F(114720), F(125948)),
    "weak-133981-73835": (F(133981), F(73835)),
    "weak-156889-103467": (F(156889), F(103467)),
    "weak-130515-128126": (F(130515), F(128126)),
    "weak-96247-77046": (F(96247), F(77046)),
}

# Points in z = (ln alpha, ln beta) used on every cohort, and the corners and ridges used on the cohorts named in
# CORNER_COHORTS.
EVERYWHERE = [(0, 0), (-3, 2), (4, 6), (2, -5)]
CORNERS = [
    (-11.99995, 0.5), (11.99995, 0.5), (0.5, -11.99995), (0.5, 11.99995),
    (-11.99995, -11.99995), (-11.99995, 11.99995), (11.99995, -11.99995), (11.99995, 11.99995),
    (-12, -12), (1, -12), (-12, 1), (12, 12),
]
CORNER_COHORTS = [
    "monthly-1000-24", "yearly-250-7", "daily-1e6-10000", "huge-1.8e19-12", "u64-max-3", "drawn-12-3",
    "no-dropout", "weak-55839-101387",
]


def to_float(x):
    """The binary64 number nearest to the mpf or Fraction `x`, by Python's correctly rounded conversion."""
    if isinstance(x, Fraction):
        return float(x)
    man, exp = mp.mpf(x).man_exp
    return float(Fraction(man) * Fraction(2) ** exp)


def ridge_points(counts):
    """Points `alpha = K h0`, `beta = K (1 - h0)` with `h0` the cohort's first churn rate (when it is strictly between
    0 and 1), for large `K`: along them the likelihood depends almost only on `alpha / (alpha + beta)`."""
    h0 = Fraction(counts[0] - counts[1], counts[0])
    if not 0 < h0 < 1:
        return []
    out = []
    for k in (F(2) ** 14, F(10) ** 5):
        out.append((float(k * h0), float(k * (1 - h0))))
    return out


def check_cohorts():
    """Every cohort is a valid input (not increasing, counts below 2^64), and each `weak-a-b` cohort has the churn
    probabilities `a / (a + b)` and `a / (a + b + 1)` exactly."""
    for cid, counts in COHORTS.items():
        assert len(counts) >= 3 and 0 < counts[0] <= U64_MAX, cid
        assert all(x >= y >= 0 for x, y in zip(counts, counts[1:])), cid
        if cid.startswith("weak-"):
            a, b = map(int, cid.split("-")[1:])
            for j in range(2):
                assert Fraction(counts[j] - counts[j + 1], counts[j]) == Fraction(a, a + b + j), cid


def cases():
    out = []
    for cid, counts in COHORTS.items():
        points = []
        if cid in BUILT_FROM:
            a, b = BUILT_FROM[cid]
            points.append(("built", float(a), float(b)))
        for a, b in FIT_POINTS.get(cid, []):
            points.append(("fit", float(a), float(b)))
        for zu, zv in EVERYWHERE:
            points.append(("grid", to_float(mp.exp(zu)), to_float(mp.exp(zv))))
        if cid in CORNER_COHORTS:
            for zu, zv in CORNERS:
                points.append(("corner", to_float(mp.exp(mp.mpf(str(zu)))), to_float(mp.exp(mp.mpf(str(zv))))))
            for a, b in ridge_points(counts):
                points.append(("ridge", a, b))
        for k, (kind, a, b) in enumerate(points):
            out.append({"id": f"{cid}/{k}", "cohort": cid, "kind": kind, "alpha": repr(a), "beta": repr(b)})
    return out


def route_one(counts, alpha, beta):
    """The closed form, the magnitudes and the mean log likelihood's pieces, at the working precision."""
    a, bt = mp.mpf(alpha), mp.mpf(beta)
    gu = gv = huu = huv = hvv = mp.mpf(0)
    mgu = mgv = mhuu = mhuv = mhvv = mp.mpf(0)
    for t in range(1, len(counts)):
        before, stayed = counts[t - 1], counts[t]
        if before == 0:
            break
        churned = before - stayed
        j = t - 1
        b = bt + j
        d = a + b
        p, q, w, r = a / d, b / d, bt / d, bt / b
        x1, x2 = stayed * p, churned * q
        gu += x1 - x2
        mgu += x1 + x2
        y1, y2 = churned * w, stayed * p * r
        gv += y1 - y2
        mgv += y1 + y2
        huu += before * p * q
        mhuu += before * p * q
        huv -= before * p * w
        mhuv += before * p * w
        h1 = churned * w * (a + j) / d
        h2 = stayed * p * r * (j * (a + j) - bt * bt) / (b * d)
        h2m = stayed * p * r * (j * (a + j) + bt * bt) / (b * d)
        hvv += h1 - h2
        mhvv += h1 + h2m
    n = mp.mpf(counts[0])
    values = [-gu / n, -gv / n, -huu / n, -huv / n, -hvv / n]
    magnitudes = [mgu / n, mgv / n, mhuu / n, mhuv / n, mhvv / n]
    return values, magnitudes


def mean_log_likelihood(counts, u, v):
    """`l` at `alpha = e^u`, `beta = e^v`, with log-gamma functions."""
    a, b = mp.exp(u), mp.exp(v)
    log_beta = lambda x, y: mp.loggamma(x) + mp.loggamma(y) - mp.loggamma(x + y)
    base = log_beta(a, b)
    total = mp.mpf(0)
    for t in range(1, len(counts)):
        churned = counts[t - 1] - counts[t]
        if churned:
            total += churned * (log_beta(a + 1, b + t - 1) - base)
    n = len(counts) - 1
    if counts[n]:
        total += counts[n] * (log_beta(a, b + n) - base)
    return total / counts[0]


def route_two(counts, alpha, beta):
    u, v = mp.log(mp.mpf(alpha)), mp.log(mp.mpf(beta))
    f = lambda x, y: mean_log_likelihood(counts, x, y)
    orders = [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    return [mp.diff(f, (u, v), o) for o in orders], f(u, v)


def screen_quantities(values):
    g = values[:2]
    a = [[-values[2], -values[3]], [-values[3], -values[4]]]
    det = a[0][0] * a[1][1] - a[0][1] ** 2
    out = {"determinant": mp.nstr(det, 30)}
    if a[0][0] > 0 and det > 0:
        sa = [[a[i][j] / mp.sqrt(a[i][i] * a[j][j]) for j in range(2)] for i in range(2)]
        sdet = sa[0][0] * sa[1][1] - sa[0][1] ** 2
        inv = [[sa[1][1] / sdet, -sa[0][1] / sdet], [-sa[1][0] / sdet, sa[0][0] / sdet]]
        norm = lambda m: max(abs(m[0][j]) + abs(m[1][j]) for j in range(2))
        step = [(a[1][1] * g[0] - a[0][1] * g[1]) / det, (a[0][0] * g[1] - a[1][0] * g[0]) / det]
        out["condition"] = mp.nstr(norm(sa) * norm(inv), 20)
        out["step"] = [mp.nstr(x, 30) for x in step]
        out["gain"] = mp.nstr((g[0] * step[0] + g[1] * step[1]) / 2, 30)
    return out


def one(case):
    mp.mp.dps = DIGITS
    counts = COHORTS[case["cohort"]]
    alpha, beta = float(case["alpha"]), float(case["beta"])
    values, magnitudes = route_one(counts, alpha, beta)
    second, mean = route_two(counts, alpha, beta)
    for k in range(5):
        gap = abs(values[k] - second[k])
        if gap > AGREE * magnitudes[k]:
            raise SystemExit(f"{case['id']} entry {k}: routes differ by {mp.nstr(gap, 5)}, M {magnitudes[k]}")
    agreement = max(abs(values[k] - second[k]) / magnitudes[k] for k in range(5) if magnitudes[k] > 0)
    out = {
        "id": case["id"],
        "score": [mp.nstr(x, 30) for x in values[:2]],
        "hessian": [mp.nstr(x, 30) for x in values[2:]],
        "magnitude_score": [mp.nstr(x, 20) for x in magnitudes[:2]],
        "magnitude_hessian": [mp.nstr(x, 20) for x in magnitudes[2:]],
        "mean_log_likelihood": mp.nstr(mean, 30),
        "routes_agree_to": mp.nstr(agreement, 3),
    }
    out.update(screen_quantities(values))
    return out


def refuse(path):
    if path.exists():
        raise SystemExit(f"{path} exists; not replaced")


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json"):
        refuse(folder / name)
    check_cohorts()
    all_cases = cases()
    # The longest cohorts first, so that the pool finishes together.
    order = sorted(range(len(all_cases)), key=lambda i: -len(COHORTS[all_cases[i]["cohort"]]))
    with Pool(2) as pool:
        results = pool.map(one, [all_cases[i] for i in order], chunksize=1)
    by_id = {r["id"]: r for r in results}
    expected = [by_id[c["id"]] for c in all_cases]
    worst = max(float(r["routes_agree_to"]) for r in expected)
    inputs = {
        "schema": 1,
        "cohorts": [{"id": k, "counts": [str(x) for x in v]} for k, v in COHORTS.items()],
        "cases": all_cases,
    }
    expected_doc = {
        "schema": 1,
        "bar": "|E^ - E| <= 1e-14 M for every entry E with magnitude M",
        "bar_factor": 1e-14,
        "routes_agree_to": f"{worst:.3g}",
        "cases": expected,
    }
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps(expected_doc, indent=1) + "\n")
    print(f"{len(all_cases)} cases; the routes agree to {worst:.3g} M")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema": 1,
        "data_origin": "Synthetic cohorts from exact rational arithmetic and Python's integer random draws, and "
                       "invented cohorts; no customer data and no published numerical observations.",
        "model": "Fader and Hardie (2007), Journal of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074.",
        "generator": {"path": "tools/reference/sbg_derivatives/generate.py", "sha256": sha(__file__)},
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
