#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the covariance of an sBG fit, on cohorts from ordinary to almost without differences in churn.

Usage: python3 -B tools/reference/sbg_exact_covariance/generate.py   (writes tests/fixtures/sbg_exact_covariance/)

Model: Peter S. Fader and Bruce G. S. Hardie (2007), "How to Project Customer Retention", Journal of Interactive
Marketing 21(1), 76-90, DOI 10.1002/dir.20074 (read in the authors' May 2006 working paper). A customer in the cohort
after renewal t - 1 churns at renewal t with probability alpha / (alpha + beta + t - 1). The covariance is the
inverse of the Hessian of the negative total log likelihood in (ln alpha, ln beta).

For each cohort the script finds the maximum and gives the covariance there, and again at the maximum rounded to
binary64. Two routes give each covariance at 80 digits and must agree to 1e-25 of each entry:

1. The second derivatives written out by renewal, and the inverse of the 2 by 2 matrix by its determinant.
2. mpmath.diff on the likelihood written with log-gamma functions, and the same inverse.

A cohort of three counts has its maximum at churn probabilities equal to the observed shares, which gives alpha and
beta as fractions. There a third calculation gives the covariance in exact fractions, and route one must agree with
it. Longer cohorts use Newton steps from three starts until a step is below 1e-60, where the matrix must be positive
definite, and keep the highest maximum found.
"""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import mpmath as mp

mp.mp.dps = 80
AGREE = mp.mpf("1e-25")
ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "tests" / "fixtures" / "sbg_exact_covariance"
MODEL = "Fader and Hardie (2007), Journal of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074."
DATA_ORIGIN = "The cohorts are invented; no customer data and no published observations."
LICENCE = "The data in this folder were generated for this crate and are under MIT OR Apache-2.0."
README = """# The covariance of an sBG fit

`key.json` holds invented survivor counts and, for each cohort, the maximum of the shifted beta-geometric likelihood
of Fader and Hardie (2007), "How to Project Customer Retention", Journal of Interactive Marketing 21(1), 76-90,
DOI 10.1002/dir.20074 (read in the authors' May 2006 working paper), and the inverse of the Hessian of the negative
total log likelihood in (ln alpha, ln beta). `maximum` and `covariance` are at the exact maximum. `point` is that
maximum rounded to binary64, and `point_covariance` is the covariance there. A covariance is
`[var(ln alpha), cov, var(ln beta)]`. Numbers are decimal strings with 25 digits; the point reads back exactly.

The cohorts run from ordinary ones to cohorts whose customers hardly differ in their churn, where the variances
reach hundreds of thousands. They include small cohorts, a last count of zero and 60 renewals. Every
cohort is invented: no customer data and no published observations.

`tools/reference/sbg_exact_covariance/generate.py` writes every file here. Its docstring gives the two routes, which
agree to 1e-25. `tests/sbg_covariance.rs` and `tests/support/sbg_derivative_checks.rs` compare the crate with this key.

The data, generator and prose are MIT OR Apache-2.0.
"""


def model_counts(initial, alpha, beta, renewals):
    """The model's expected survivors, rounded down, in exact arithmetic."""
    out, survival = [initial], Fraction(1)
    for j in range(renewals):
        survival *= Fraction(beta + j) / Fraction(alpha + beta + j)
        out.append(int(initial * survival))
    return out


COHORTS = [
    # Three counts, from hardly any difference between customers to ordinary cohorts.
    [1200000, 600000, 300001],
    [100000, 50000, 25001],
    [10000, 5000, 2501],
    [10000, 9000, 8101],
    [10000, 5000, 2510],
    [10000, 5000, 2600],
    [1000, 500, 260],
    [1000, 800, 650],
    [1000000, 1000, 2],
    [1000000, 999000, 998002],
    # Small cohorts.
    [5, 2, 1],
    [10, 5, 3],
    [24, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 22],
    [5, 2, 2, 2, 2, 2, 0],
    [200, 150, 115, 90, 72],
    # More renewals, customers who hardly differ.
    [100000, 50000, 25001, 12502, 6252, 3127],
    [20000, 12000, 7210, 4337, 2613, 1576],
    [20000, 18000, 16204, 14590, 13140, 11836],
    # The same with larger differences.
    [20000, 12000, 7248, 4407, 2697, 1661],
    [20000, 18000, 16218, 14629, 13210, 11942],
    [100000, 90000, 81100, 73170, 66090],
    # Ordinary cohorts.
    [1000, 905, 834, 778, 736, 697, 668, 640],
    [1000, 540, 372, 290, 235, 201, 178, 157],
    # Check the covariance after four renewals with falling churn and rounded survivor counts.
    model_counts(8731, 5, 13, 4),
    model_counts(10**15, 2, 60, 60),
]


def pieces(a, b, s):
    """Score and Hessian of the negative total log likelihood in (ln a, ln b), written out by renewal."""
    gu = gv = uu = uv = vv = 0 * a
    for j, (at_risk, stayed) in enumerate(zip(s, s[1:])):
        left, bj, d = at_risk - stayed, b + j, a + b + j
        gu += (stayed * a - left * bj) / d
        gv += left * b / d - stayed * a * b / (d * bj)
        uu += at_risk * a * bj / d**2
        uv -= at_risk * a * b / d**2
        vv += left * b * (a + j) / d**2 - stayed * a * b * (j * (a + j) - b * b) / (d * bj) ** 2
    return (gu, gv), (uu, uv, vv)


def inverse(h):
    uu, uv, vv = h
    det = uu * vv - uv * uv
    assert uu > 0 and det > 0
    return vv / det, -uv / det, uu / det


def log_gamma_likelihood(u, v, s):
    a, b = mp.exp(u), mp.exp(v)
    ln_beta = lambda x, y: mp.loggamma(x) + mp.loggamma(y) - mp.loggamma(x + y)
    base = ln_beta(a, b)
    total = s[-1] * (ln_beta(a, b + len(s) - 1) - base)
    for t in range(1, len(s)):
        if s[t - 1] > s[t]:
            total += (s[t - 1] - s[t]) * (ln_beta(a + 1, b + t - 1) - base)
    return -total


def close(x, y):
    return all(abs(p - q) <= AGREE * abs(q) for p, q in zip(x, y))


def covariance(a, b, s):
    one = inverse(pieces(a, b, s)[1])
    with mp.workdps(120):
        z = mp.log(a), mp.log(b)
        f = lambda u, v: log_gamma_likelihood(u, v, s)
        two = inverse([mp.diff(f, z, n) for n in ((2, 0), (1, 1), (0, 2))])
    assert close(one, two), s
    return one


def maximum(s):
    if len(s) == 3:
        d1, d2 = s[0] - s[1], s[1] - s[2]
        delta = d1 * s[1] - d2 * s[0]
        a, b = Fraction(d1 * d2, delta), Fraction(s[1] * d2, delta)
        score, hessian = pieces(a, b, s)
        assert score == (0, 0)
        exact = [mp.mpf(x.numerator) / x.denominator for x in inverse(hessian)]
        a, b = (mp.mpf(x.numerator) / x.denominator for x in (a, b))
        assert close(covariance(a, b, s), exact)
        return a, b
    found = [z for z in (climb(s, start) for start in ((2, 5), (0.5, 2), (0.05, 1))) if z]
    return tuple(map(mp.exp, min(found, key=lambda z: log_gamma_likelihood(*z, s))))


def climb(s, start):
    """Newton steps in the logarithms, halved until the likelihood rises; None on the way to a limit model."""
    z = [mp.log(x) for x in start]
    value = lambda z: log_gamma_likelihood(*z, s)
    while max(map(abs, z)) < 15:
        score, (uu, uv, vv) = pieces(mp.exp(z[0]), mp.exp(z[1]), s)
        shift = mp.mpf(0) if uu * vv > uv * uv else abs(vv) + uv * uv / uu
        c = inverse((uu, uv, vv + shift))
        step = [-(c[0] * score[0] + c[1] * score[1]), -(c[1] * score[0] + c[2] * score[1])]
        size = max(map(abs, step))
        if size < mp.mpf("1e-60"):
            assert shift == 0
            return z
        scale = min(mp.mpf(1), 1 / size)
        while size > mp.mpf("1e-20") and value([x + scale * d for x, d in zip(z, step)]) >= value(z):
            scale /= 2
        z = [x + scale * d for x, d in zip(z, step)]
    return None


def text(values):
    return [mp.nstr(x, 25) for x in values]


def main():
    cases = []
    for s in COHORTS:
        top = maximum(s)
        point = [float(x) for x in top]
        at_point = covariance(*map(mp.mpf, point), s)
        cases.append({"survivors": s, "maximum": text(top), "covariance": text(covariance(*top, s)),
                      "point": [repr(x) for x in point], "point_covariance": text(at_point)})
        print(s[:6], *(mp.nstr(x, 8) for x in top), mp.nstr(covariance(*top, s)[0], 8))
    key = {"model": MODEL, "data_origin": DATA_ORIGIN, "coordinates": "ln alpha, ln beta",
           "routes_agree_to": "1e-25", "cases": cases}
    files = {"README.md": README.encode(), "key.json": (json.dumps(key, indent=1) + "\n").encode()}
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        files[name] = (ROOT / "tests/fixtures/sbg_likelihood" / name).read_bytes()
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (DEST / name).write_bytes(data)
    manifest = {"licence": LICENCE, "generator": str(Path(__file__).resolve().relative_to(ROOT)),
                "generator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "mpmath": mp.__version__,
                "files": {n: {"bytes": len(b), "sha256": sha256(b).hexdigest()} for n, b in sorted(files.items())}}
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
