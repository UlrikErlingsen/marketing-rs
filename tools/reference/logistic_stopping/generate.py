#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer keys for two logistic designs where a fit that stops on a halved line-search step lands short of the
optimum. The script never calls the crate.

The designs come from `tools/reference/logistic_designs/designs.py` (fixed seeds):

- `unix_year_100_of_5000`: an intercept and a Unix timestamp in seconds over one year, 96 distinct values on
  5,000 rows, 100 positive outcomes;
- `flag_32_reversed_n20000`: an intercept and a 0/1 flag on 20,000 rows that equals the outcome except in 32 rows
  on each side.

The crate sees the rows in the generator's order, which matters for its line search, so the fixture keeps that
order. The maximum-likelihood fit of the exact binary64 data is computed by two routes that share no code:

1. Newton steps on the ungrouped rows in the coordinates as given, at 60 significant digits, from zero, until a
   step is below 1e-50 relative to the coefficients; LU solves; standard errors from the inverse information.
2. Newton steps on the distinct rows with their counts, at 90 significant digits, in centred and scaled
   coordinates (the column less its mean, divided by its root mean square deviation), from zero, until the
   score is below 1e-70 in every entry; Cholesky solves; coefficients and the covariance mapped back to the
   coordinates as given.

The routes must agree within 1e-40 of a standard error in every coefficient and within 1e-40 relative in every
standard error. The key records route 2 to 39 significant digits.

Usage: python3 -B generate.py   (writes tests/fixtures/logistic_stopping/; needs mpmath)
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "tests/fixtures/logistic_stopping"
NAMES = ("unix_year_100_of_5000", "flag_32_reversed_n20000")


def designs():
    text = subprocess.run([sys.executable, "-B", str(ROOT / "tools/reference/logistic_designs/designs.py")],
                          check=True, capture_output=True, text=True).stdout
    found = {}
    for block in text.split("D ")[1:]:
        name, *lines = block.strip().split("\n")
        if name not in NAMES:
            continue
        assert lines[-1] == "E" and len(lines) == 3
        column, outcomes = lines[0].split(" "), lines[1].split(" ")
        assert column[0] == "N" and outcomes[0] == "Y"
        found[name] = {"column": column[1], "x": [float(v) for v in column[2:]],
                       "y": [int(v) for v in outcomes[1:]]}
    assert set(found) == set(NAMES)
    return found


def route_one(x, y):
    mp.mp.dps = 60
    rows = [(mp.mpf(1), mp.mpf(v)) for v in x]
    outcomes = list(y)
    b = [mp.mpf(0), mp.mpf(0)]
    for _ in range(200):
        info = mp.matrix(2, 2)
        score = mp.matrix(2, 1)
        for row, t in zip(rows, outcomes):
            p = 1 / (1 + mp.exp(-(row[0] * b[0] + row[1] * b[1])))
            for i in range(2):
                score[i] += row[i] * (t - p)
                for j in range(2):
                    info[i, j] += p * (1 - p) * row[i] * row[j]
        step = mp.lu_solve(info, score)
        b = [b[0] + step[0], b[1] + step[1]]
        if max(abs(step[i]) / max(abs(b[i]), 1) for i in range(2)) < mp.mpf(10) ** -50:
            break
    else:
        raise RuntimeError("route one did not converge")
    info = mp.matrix(2, 2)
    for row in rows:
        p = 1 / (1 + mp.exp(-(row[0] * b[0] + row[1] * b[1])))
        for i in range(2):
            for j in range(2):
                info[i, j] += p * (1 - p) * row[i] * row[j]
    inverse = mp.inverse(info)
    return b, [mp.sqrt(inverse[0, 0]), mp.sqrt(inverse[1, 1])]


def route_two(x, y):
    mp.mp.dps = 90
    groups = {}
    for v, t in zip(x, y):
        yes, count = groups.get(v, (0, 0))
        groups[v] = (yes + t, count + 1)
    n = mp.mpf(len(x))
    mean = mp.fsum(mp.mpf(v) * c for v, (_, c) in groups.items()) / n
    scale = mp.sqrt(mp.fsum((mp.mpf(v) - mean) ** 2 * c for v, (_, c) in groups.items()) / n)
    rows = [((mp.mpf(v) - mean) / scale, yes, count) for v, (yes, count) in groups.items()]
    c = mp.matrix(2, 1)
    for _ in range(200):
        info = mp.matrix(2, 2)
        score = mp.matrix(2, 1)
        for t, yes, count in rows:
            p = 1 / (1 + mp.exp(-(c[0] + c[1] * t)))
            r = yes - count * p
            w = count * p * (1 - p)
            score[0] += r
            score[1] += r * t
            info[0, 0] += w
            info[0, 1] += w * t
            info[1, 1] += w * t * t
        if max(abs(score[0]), abs(score[1])) < mp.mpf(10) ** -70:
            break
        info[1, 0] = info[0, 1]
        c += mp.cholesky_solve(info, score)
    else:
        raise RuntimeError("route two did not converge")
    info[1, 0] = info[0, 1]
    cov = mp.inverse(info)
    # b_1 = c_1 / scale and b_0 = c_0 - mean c_1 / scale, so with T = [[1, -mean / scale], [0, 1 / scale]] the
    # covariance of b is T cov T'.
    t = mp.matrix([[1, -mean / scale], [0, 1 / scale]])
    covb = t * cov * t.T
    return [c[0] - mean * c[1] / scale, c[1] / scale], [mp.sqrt(covb[0, 0]), mp.sqrt(covb[1, 1])]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = designs()
    keys = {}
    for name in NAMES:
        x, y = data[name]["x"], data[name]["y"]
        b1, se1 = route_one(x, y)
        b2, se2 = route_two(x, y)
        mp.mp.dps = 90
        agree = max(max(abs(b1[i] - b2[i]) / se2[i], abs(se1[i] - se2[i]) / se2[i]) for i in range(2))
        assert agree < mp.mpf(10) ** -40, (name, agree)
        # 39 significant digits: a run of exactly 40 digits can be mistaken for a commit id by tools that look for one.
        keys[name] = {"coefficient": [mp.nstr(v, 39) for v in b2], "std_error": [mp.nstr(v, 39) for v in se2],
                      "routes_agree_within": mp.nstr(agree, 3)}
    (OUT / "designs.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    (OUT / "keys.json").write_text(json.dumps(
        {"terms": ["const", "the column"], "digits": 39, "cases": keys}, indent=1) + "\n")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {"generator": "tools/reference/logistic_stopping/generate.py",
                "files": {"designs.json": sha(OUT / "designs.json"), "keys.json": sha(OUT / "keys.json"),
                          "../../../tools/reference/logistic_stopping/generate.py": sha(Path(__file__)),
                          "../../../tools/reference/logistic_designs/designs.py":
                              sha(ROOT / "tools/reference/logistic_designs/designs.py")}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps(keys, indent=1))


if __name__ == "__main__":
    main()
