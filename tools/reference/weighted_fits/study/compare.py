# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compare two outputs of study.rs line by line and summarise the differences.

    python3 tools/reference/weighted_fits/study/compare.py BEFORE AFTER [FACTOR]

With FACTOR, AFTER is an output of several factors; only its lines at FACTOR are compared with BEFORE, base by base,
after dividing their total log likelihood by FACTOR and multiplying their covariance by it. This measures how far a
common factor that rounds the weight ratios moves a fit. Without FACTOR, both outputs must list the same bases and
factors, and each factor is summarised on its own; a factor written `=c` (every weight set to c) compares two
libraries at equal weights.

Parameters are compared by the absolute difference of their logarithms, the total log likelihood by relative
difference, and each covariance entry c_ij by its change divided by sqrt(c_ii c_jj) of BEFORE. Lines must list the same bases and factors in the same order.

A second line per group counts, among the fits with parameters in both: the totals higher and lower in AFTER by more
than 1e-10 relative, and the largest rise of the total; the fits whose largest |d ln parameter| exceeds 1e-3; the
changes of `converged` to true and to false; and the covariances gained and lost.
"""
import math
import sys
from collections import defaultdict


def parse(path):
    rows = []
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        rows.append({
            "model": f[0], "id": f[1], "rows": int(f[2]), "factor": f[3], "largest": float(f[4]),
            "converged": f[5], "at_bound": f[6], "params": [float(v) for v in f[7:11]] if f[7] else None,
            "ll": float(f[11]) if f[11] else None,
            "cov": [float(v) for v in f[12].split(",")] if f[12] else None, "nanos": int(f[13]), "error": f[14],
        })
    return rows


def rel(a, b):
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def power_of_two(v):
    return v > 0 and math.frexp(v)[0] == 0.5


def main():
    before, after = parse(sys.argv[1]), parse(sys.argv[2])
    if len(sys.argv) > 3:
        factor = float(sys.argv[3])
        after = [r for r in after if float(r["factor"]) == factor]
        if [r["id"] for r in before] != [r["id"] for r in after]:
            raise AssertionError("the two runs cover different bases")
        for r in after:  # back to the scale of BEFORE: the total divides by the factor, the covariance multiplies
            r["ll"] = r["ll"] / factor if r["ll"] is not None else None
            r["cov"] = [v * factor for v in r["cov"]] if r["cov"] else None
    else:
        if [(r["id"], r["factor"]) for r in before] != [(r["id"], r["factor"]) for r in after]:
            raise AssertionError("the two runs cover different bases or factors")
    groups = defaultdict(list)
    for b, a in zip(before, after):
        family = "random" if "random" in b["id"] else "pooled"
        groups[(b["model"], family, a["factor"])].append((b, a))
    for key in sorted(groups):
        pairs = groups[key]
        same = sum(b["params"] == a["params"] and b["ll"] == a["ll"] and b["cov"] == a["cov"]
                   and b["converged"] == a["converged"] and b["error"] == a["error"] for b, a in pairs)
        pow2 = [(b, a) for b, a in pairs if power_of_two(b["largest"])]
        pow2_same = sum(b["params"] == a["params"] and b["ll"] == a["ll"] and b["cov"] == a["cov"] for b, a in pow2)
        status = sum(b["converged"] != a["converged"] or b["error"] != a["error"] or b["at_bound"] != a["at_bound"]
                     for b, a in pairs)
        both = [(b, a) for b, a in pairs if b["params"] and a["params"]]
        conv = [(b, a) for b, a in both if b["converged"] == a["converged"] == "true" and b["at_bound"] != "true"]
        dp = max((max(abs(math.log(x) - math.log(y)) for x, y in zip(b["params"], a["params"])) for b, a in both),
                 default=0.0)
        dpc = max((max(abs(math.log(x) - math.log(y)) for x, y in zip(b["params"], a["params"])) for b, a in conv),
                  default=0.0)
        dll = max((rel(b["ll"], a["ll"]) for b, a in both), default=0.0)
        covs = [(b, a) for b, a in both if b["cov"] and a["cov"]]
        def cov_change(b, a):
            d = b["cov"][::5]
            return max(abs(b["cov"][4 * i + j] - a["cov"][4 * i + j]) / math.sqrt(d[i] * d[j])
                       for i in range(4) for j in range(4))
        dcov = max((cov_change(b, a) for b, a in covs), default=0.0)
        params_same = sum(b["params"] == a["params"] for b, a in both)
        cov_same = sum(b["cov"] == a["cov"] for b, a in covs)
        cov_presence = sum(bool(b["cov"]) != bool(a["cov"]) for b, a in both)
        top = max(b["largest"] for b, _ in pairs)
        worst = max(both, key=lambda p: max(abs(math.log(x) - math.log(y)) for x, y in zip(p[0]["params"], p[1]["params"])))
        nconv = sum(a["converged"] == "true" for _, a in pairs)
        print(f"{key[0]} {key[1]} factor {key[2]}: {len(pairs)} fits ({nconv} converged after), largest weight up to {top:.3g}; {same} identical in every field; "
              f"{params_same} with identical parameters; {cov_same} of {len(covs)} covariances identical; "
              f"{len(pow2)} with a power-of-two largest weight, {pow2_same} of them identical; {status} change status; "
              f"largest |d ln parameter| {dp:.3g} (converged away from bounds in both: {dpc:.3g}, worst {worst[0]['id']}); "
              f"largest relative d log likelihood {dll:.3g}; covariance largest change relative to sqrt(c_ii c_jj) {dcov:.3g} "
              f"on {len(covs)} pairs, {cov_presence} gain or lose a covariance")
        higher = sum(a["ll"] > b["ll"] and rel(b["ll"], a["ll"]) > 1e-10 for b, a in both)
        lower = sum(a["ll"] < b["ll"] and rel(b["ll"], a["ll"]) > 1e-10 for b, a in both)
        rise = max((a["ll"] - b["ll"] for b, a in both), default=0.0)
        moved = sum(max(abs(math.log(x) - math.log(y)) for x, y in zip(b["params"], a["params"])) > 1e-3
                    for b, a in both)
        to_true = sum(b["converged"] != "true" and a["converged"] == "true" for b, a in pairs)
        to_false = sum(b["converged"] == "true" and a["converged"] != "true" for b, a in pairs)
        gained = sum(not b["cov"] and bool(a["cov"]) for b, a in both)
        lost = sum(bool(b["cov"]) and not a["cov"] for b, a in both)
        print(f"  {len(both)} with parameters in both: total higher by more than 1e-10 relative on {higher}, lower on "
              f"{lower}, largest rise {rise:.4g}; {moved} with |d ln parameter| above 1e-3; converged to true on "
              f"{to_true}, to false on {to_false}; covariance gained on {gained}, lost on {lost}")
    tb = sum(r["nanos"] for r in before) / 1e9
    ta = sum(r["nanos"] for r in after) / 1e9
    print(f"time: before {tb:.2f} s, after {ta:.2f} s")


if __name__ == "__main__":
    main()
