#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the score and the Hessian of the gamma-gamma weighted mean log likelihood in (ln p, ln q, ln v).

Model: Peter S. Fader and Bruce G. S. Hardie (2013), "The Gamma-Gamma Model of Monetary Value", the authors' technical
note, equation 1b: the density of the average `m` of `x` repeat purchases,
`Gamma(p x + q) / (Gamma(p x) Gamma(q)) v^q m^(p x - 1) x^(p x) / (v + x m)^(p x + q)`, so that with `a = p x`,
`s = a + q` and `t = x m / (v + x m)` the log density is

    l = ln Gamma(s) - ln Gamma(a) - ln Gamma(q) + a ln t + q ln(1 - t) - ln m.

A base is a list of rows `(x, m, weight)`; the rows of positive weight count, with `f = weight / W`, `W` the sum of the
weights in row order, both rounded to binary64 as the crate rounds them. A case is a base and a point `(p, q, v)` of
binary64 numbers. Every binary64 number is used at its exact value. The key holds `g = sum f dl/dz` and
`H = sum f d2l/(dz dz')` with `z = (ln p, ln q, ln v)`, at the exact point.

Route one, at 80 digits: the derivatives in digamma and trigamma form, by the chain rule on `l` as written above,
    l_p = a (psi(s) - psi(a) + ln t),   l_q = q (psi(s) - psi(q) + ln(1 - t)),   l_v = q - s (1 - t),
    l_pp = l_p + a^2 (psi'(s) - psi'(a)),   l_pq = a q psi'(s),   l_pv = -a (1 - t),
    l_qq = l_q + q^2 (psi'(s) - psi'(q)),   l_qv = q t,   l_vv = -s t (1 - t).
Route two, at 150 digits: mpmath's numerical differentiation (`mpmath.diff`, its default finite-difference method with
its own increase of the working precision) of the weighted mean of `l`, written with log-gamma functions, in
`(ln p, ln q, ln v)`. Route two uses no derivative formula. The routes must agree to 1e-40 (1 + M) on every entry, with
`M` the entry's magnitude (the key's README); the largest gap relative to `1 + M` is recorded with each case.

The magnitudes are formed at 80 digits from the exact values (the key's README defines them).

The points: on every base the point (1, 1, 1), a middle point, and points at and near the corners of the search box
`(-12, 12)` in the log parameters (the binary64 numbers nearest to `e^12`, `e^-12`, `e^11.9` and `e^-11.9`); on the
bases of ordinary amounts the maximum of the likelihood, found by Newton's method at 50 digits with route one's
derivatives and rounded to binary64; and points where `q m = p v` holds for some rows exactly or nearly.

The bases are invented, drawn with Python's integer random draws (seed 20261206), or drawn from the model with
Python's `random.gammavariate` (seed 20261207), with amounts rounded to cents or to whole cents (or, for the base in
which every row has `x = 1`, to multiples of 1/1024); amounts are divided by powers of two. No customer
data and no published observations. The script reads no Rust code and no output of the crate.

    python3 tools/reference/gamma_gamma_derivatives/generate.py generate DIR
    python3 tools/reference/gamma_gamma_derivatives/generate.py seal DIR

"generate" writes inputs.json and expected.json; "seal" writes manifest.json with the SHA-256 of every other file in
DIR and of this script. Neither replaces an existing file.
"""

import hashlib
import json
import platform
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

WORKERS = 3
DIGITS = 80
ROUTE_TWO_DIGITS = 150
AGREEMENT = mp.mpf("1e-40")
PAIRS = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]


def text(v, digits=40):
    return mp.nstr(v, digits, min_fixed=1, max_fixed=0) if v != 0 else "0"


def exact(v):
    """The exact value of a binary64 number."""
    return mp.mpf(float(v))


def nearest(v):
    """The binary64 number nearest to `v`, which the key then uses at its exact value."""
    with mp.workdps(60):
        return float(mp.mpf(v))


E = {k: nearest(mp.exp(mp.mpf(k))) for k in ("12", "-12", "11.9", "-11.9", "0.7", "1.4", "0.3", "11", "-11")}

# ------------------------------------------------------------------------------------------------------------ bases


def bases():
    rnd = random.Random(20261206)
    draw = random.Random(20261207)
    out = {}

    def add(name, rows):
        out[name] = [[int(x), float(m), float(w)] for x, m, w in rows]

    def model(n, p, q, v, unit, divisor, weights=None):
        """`n` rows drawn from the model, amounts rounded to multiples of `unit` and divided by `divisor`."""
        rows = []
        for i in range(n):
            x = draw.randrange(1, 13)
            nu = draw.gammavariate(q, 1.0) / v
            total = sum(draw.gammavariate(p, 1.0) / nu for _ in range(x))
            amount = max(1, round(total / x / unit)) * unit
            rows.append((x, amount / divisor, 1.0 if weights is None else weights(i)))
        return rows

    add("dollars", model(40, 6.0, 4.0, 15.0, 0.01, 64))
    add("cents", model(120, 2.0, 3.0, 1000.0, 1.0, 4096))
    add("drawn", model(120, 4.0, 2.5, 50.0, 0.01, 32))
    add("weights", model(60, 1.0, 1.5, 3.0, 0.01, 4, lambda k: float(f"1e{k % 17 - 8}")) + [(3, 1.5, 1e-20)])
    add("large-x", [(4294967295, 1 + 2.0 ** -20, 1.0), (1000000, 1.0009765625, 1.0), (65536, 0.998046875, 2.0),
                    (3, 1.5, 1.0), (1, 0.75, 1.0)])
    add("one-large-row", [(4294967295, 1.0, 1.0)])
    add("amounts-spread", [(2, 1e-6, 1.0), (5, 2.5e-6, 2.0), (1, 1e6, 1.0), (7, 3e6, 1.0), (3, 1.0, 1.0),
                           (4, 40.0, 3.0)])
    add("every-x-one", [(1, max(1, round(10 * draw.gammavariate(3.0, 1.0) / draw.gammavariate(4.0, 1.0) * 1024))
                         / 1024, 1.0) for _ in range(120)])
    # At (p, q, v) = (2, 3, 3/2), q m = p v at m = 1.
    add("near-balance", [(1, 1.0, 1.0), (7, 1 + 2.0 ** -40, 1.0), (100, 1 - 2.0 ** -40, 2.0), (4294967295, 1.0, 1.0),
                         (2, 1 + 2.0 ** -20, 1.0), (3, 1 - 2.0 ** -20, 1.0), (12, 1.125, 0.5), (5, 0.875, 0.0)])
    add("subnormal-amounts", [(3, 1e-310, 1.0), (1, 2.5e-315, 1.0), (8, 4e-320, 2.0), (2, 7e-309, 1.0)])
    return out


def counted(rows):
    """The rows of positive weight as exact (x, m, f), f = weight / W rounded as binary64."""
    total = 0.0
    for r in rows:
        total += r[2]
    return [(mp.mpf(x), exact(m), exact(w / total)) for x, m, w in rows if w > 0]


# ----------------------------------------------------------------------------------------------------- route one


def route_one(rows, point):
    """Score and Hessian by the closed forms in digamma and trigamma, and the magnitudes, at the working precision."""
    p, q, v = point
    g = [mp.mpf(0)] * 3
    h = [[mp.mpf(0)] * 3 for _ in range(3)]
    mg = [mp.mpf(0)] * 3
    mh = [[mp.mpf(0)] * 3 for _ in range(3)]
    ms = [mp.mpf(0)] * 3
    psi_q, tri_q = mp.digamma(q), mp.psi(1, q)
    chi_q, chip_q = psi_q - mp.log(q), tri_q - 1 / q
    for x, m, f in rows:
        a = p * x
        s = a + q
        t = x * m / (v + x * m)
        r = v / (v + x * m)
        psi_s, psi_a = mp.digamma(s), mp.digamma(a)
        tri_s, tri_a = mp.psi(1, s), mp.psi(1, a)
        lp = a * (psi_s - psi_a + mp.log(t))
        lq = q * (psi_s - psi_q + mp.log(r))
        lv = q - s * r
        row_h = [[lp + a * a * (tri_s - tri_a), a * q * tri_s, -a * r],
                 [None, lq + q * q * (tri_s - tri_q), q * t],
                 [None, None, -s * t * r]]
        for i in range(3):
            for j in range(i):
                row_h[i][j] = row_h[j][i]
        for i, gi in enumerate((lp, lq, lv)):
            g[i] += f * gi
        for i in range(3):
            for j in range(3):
                h[i][j] += f * row_h[i][j]
        # The magnitudes of the key's README, from the exact values.
        A = x * (q * m - p * v) / (v + x * m)
        ya, yq = A / a, -A / q
        chi_s, chi_a = psi_s - mp.log(s), psi_a - mp.log(a)
        chip_s, chip_a = tri_s - 1 / s, tri_a - 1 / a
        gp = a * (abs(chi_s) + abs(chi_a) + abs(mp.log1p(ya)) + min(abs(ya), 1))
        gq = q * (abs(chi_s) + abs(chi_q) + abs(mp.log1p(yq)) + min(abs(yq), 1))
        harmonic = a * q / s
        row_m = [[gp + a * a * (chip_s + chip_a) + harmonic, a * q * chip_s + harmonic, a * r],
                 [None, gq + q * q * (chip_s + chip_q) + harmonic, q * t],
                 [None, None, s * t * r]]
        for i in range(3):
            for j in range(i):
                row_m[i][j] = row_m[j][i]
        for i, mi in enumerate((gp, gq, abs(A))):
            mg[i] += f * mi
        for i in range(3):
            for j in range(3):
                mh[i][j] += f * row_m[i][j]
        phi_a, phi_q = ya - mp.log1p(ya), yq - mp.log1p(yq)
        search = (a * abs(chi_s) + a * abs(chi_a) + abs(A) + a * phi_a,
                  q * abs(chi_s) + q * abs(chi_q) + abs(A) + q * phi_q,
                  abs(A))
        for i in range(3):
            ms[i] += f * search[i]
    return g, h, mg, mh, ms


# ----------------------------------------------------------------------------------------------------- route two


def route_two(rows, point):
    """Score and Hessian by numerical differentiation of the weighted mean of the log density."""
    def mean(al, be, ga):
        p, q, v = mp.exp(al), mp.exp(be), mp.exp(ga)
        total = mp.mpf(0)
        for x, m, f in rows:
            a = p * x
            s = a + q
            total += f * (mp.loggamma(s) - mp.loggamma(a) - mp.loggamma(q) + a * mp.log(x * m) + q * mp.log(v)
                          - s * mp.log(v + x * m) - mp.log(m))
        return total
    z = [mp.log(c) for c in point]
    g = [mp.diff(mean, z, tuple(1 if k == i else 0 for k in range(3))) for i in range(3)]
    h = [[None] * 3 for _ in range(3)]
    for i, j in PAIRS:
        order = [0, 0, 0]
        order[i] += 1
        order[j] += 1
        h[i][j] = h[j][i] = mp.diff(mean, z, tuple(order))
    return g, h


# ------------------------------------------------------------------------------------------------- the maximum


def maximum(rows, start):
    """The maximum of the weighted mean log likelihood by Newton's method with halving at 50 digits, from `start`; where
    minus the Hessian is not positive definite, it is shifted by `1 - lowest eigenvalue` times the identity."""
    with mp.workdps(50):
        z = [mp.mpf(c) for c in start]

        def value(z):
            p, q, v = (mp.exp(c) for c in z)
            return sum(f * (mp.loggamma(p * x + q) - mp.loggamma(p * x) - mp.loggamma(q) + p * x * mp.log(x * m)
                            + q * mp.log(v) - (p * x + q) * mp.log(v + x * m) - mp.log(m)) for x, m, f in rows)
        current = value(z)
        for _ in range(200):
            g, h, *_ = route_one(rows, [mp.exp(c) for c in z])
            if max(abs(c) for c in g) < mp.mpf("1e-35"):
                return z
            # Minus the Hessian, shifted to be positive definite where it is not.
            information = -mp.matrix(h)
            lowest = min(mp.eigsy(information)[0])
            if lowest <= 0:
                information += (1 - lowest) * mp.eye(3)
            step = mp.lu_solve(information, mp.matrix(g))
            if sum(g[i] * step[i] for i in range(3)) < mp.mpf("1e-44"):
                return z
            factor = mp.mpf(1)
            for _ in range(60):
                trial = [z[i] + factor * step[i] for i in range(3)]
                if all(abs(c) < 12 for c in trial) and value(trial) > current:
                    break
                factor /= 2
            else:
                raise RuntimeError(f"no ascent at {z}, score {g}")
            z, current = trial, value(trial)
        raise RuntimeError("no convergence")


# ---------------------------------------------------------------------------------------------------------- cases


def cases(all_bases):
    out = []
    corners = [
        ("one", (1.0, 1.0, 1.0)),
        ("middle", (E["0.7"], E["1.4"], E["0.3"])),
        ("upper-corner", (E["12"], E["12"], E["12"])),
        ("lower-corner", (E["-12"], E["-12"], E["-12"])),
        ("p-v-up-q-down", (E["11.9"], E["-11.9"], E["11.9"])),
        ("p-v-down-q-up", (E["-11.9"], E["11.9"], E["-11.9"])),
        ("p-q-up-v-one", (E["12"], E["12"], 1.0)),
        ("p-up-q-v-down", (E["11"], E["-11"], E["-11"])),
    ]
    for name in all_bases:
        for label, point in corners:
            out.append({"base": name, "label": label, "point": list(point)})
    starts = {"dollars": (1.0, 1.0, 0.0), "cents": (1.0, 1.0, 0.0), "drawn": (1.5, 1.4, 0.0),
              "weights": (1.0, 1.0, 0.0), "every-x-one": (1.0, 1.0, 0.0)}
    for name, start in starts.items():
        z = maximum(counted(all_bases[name]), start)
        with mp.workdps(60):
            point = [float(mp.exp(c)) for c in z]
        out.append({"base": name, "label": "maximum", "point": point})
    out.append({"base": "near-balance", "label": "balance", "point": [2.0, 3.0, 1.5]})
    out.append({"base": "near-balance", "label": "near-balance", "point": [2.0, 3.0, 1.5 * (1 + 2.0 ** -30)]})
    out.append({"base": "large-x", "label": "balance-large", "point": [E["12"], E["12"], 1.0]})
    return out


def compute(args):
    rows, case = args
    counted_rows = counted(rows)
    point = [exact(c) for c in case["point"]]
    with mp.workdps(DIGITS):
        g1, h1, mg, mh, ms = route_one(counted_rows, point)
    with mp.workdps(ROUTE_TWO_DIGITS):
        g2, h2 = route_two(counted_rows, point)
    with mp.workdps(DIGITS):
        gap = mp.mpf(0)
        for i in range(3):
            gap = max(gap, abs(g1[i] - g2[i]) / (1 + mg[i]))
            for j in range(3):
                gap = max(gap, abs(h1[i][j] - h2[i][j]) / (1 + mh[i][j]))
        if not gap <= AGREEMENT:
            raise RuntimeError(f"routes disagree on {case}: {gap}")
        return {
            "base": case["base"],
            "label": case["label"],
            "point": [repr(c) for c in case["point"]],
            "rows": len(counted_rows),
            "score": [text(c) for c in g1],
            "hessian": [[text(c) for c in r] for r in h1],
            "magnitude_score": [text(c, 20) for c in mg],
            "magnitude_hessian": [[text(c, 20) for c in r] for r in mh],
            "magnitude_search_score": [text(c, 20) for c in ms],
            "route_gap": text(gap, 5),
        }


def generate(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json"):
        if (directory / name).exists():
            sys.exit(f"{name} exists; not replaced")
    all_bases = bases()
    with mp.workdps(DIGITS):
        all_cases = cases(all_bases)
    with Pool(WORKERS) as pool:
        results = pool.map(compute, [(all_bases[c["base"]], c) for c in all_cases])
    inputs = {"bases": {k: [[x, repr(m), repr(w)] for x, m, w in rows] for k, rows in all_bases.items()}}
    (directory / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (directory / "expected.json").write_text(json.dumps({"cases": results}, indent=1) + "\n")
    worst = max(mp.mpf(r["route_gap"]) for r in results)
    print(f"{len(results)} cases, largest route gap {mp.nstr(worst, 3)} of 1 + M")


def seal(directory):
    directory = Path(directory)
    if (directory / "manifest.json").exists():
        sys.exit("manifest.json exists; not replaced")
    script = Path(__file__).resolve()
    files = {}
    for path in sorted(directory.iterdir()):
        if path.name != "manifest.json" and path.is_file():
            data = path.read_bytes()
            files[path.name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {
        "schema": 1,
        "data_origin": "Invented bases, bases from Python's integer random draws, and bases drawn from the model with "
                       "Python's gammavariate and rounded to cents or to multiples of 1/1024; no customer data and no "
                       "published numerical observations.",
        "model": "Fader and Hardie (2013), The Gamma-Gamma Model of Monetary Value, technical note, equation 1b.",
        "generator": {
            "path": "tools/reference/gamma_gamma_derivatives/generate.py",
            "sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        },
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__},
        "mpmath_backend": mp.libmp.BACKEND,
        "files": files,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("generate", "seal"):
        sys.exit(__doc__)
    {"generate": generate, "seal": seal}[sys.argv[1]](sys.argv[2])
