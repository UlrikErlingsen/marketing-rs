# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Recompute the answer key of tests/fixtures/sbg_limit_models by a route that shares no code with generate.py.

    python3 tools/reference/sbg_limit_models/recheck.py tests/fixtures/sbg_limit_models

For every cohort: the periods with anyone at risk; the head-rate condition and the derivative (8) of DERIVATION.md as
exact fractions, the derivative's value against the key's 40 digits; the fitted parameters of common and polarized
churn as exact fractions against the key; their totals as sums over periods of d_t ln pi_t + s_t ln(1 - pi_t) at
80 digits; the decision of the rules, from these; and for each interior maximum the shapes (7) as exact fractions, with the check, in fractions, that they
give the conditional churn probabilities alpha / (alpha + beta) = d_1 / s_0 and alpha / (alpha + beta + 1) =
d_2 / s_1, whether both lie strictly between e^-12 and e^12 (inside the search box), and the total through the same
period sum. Prints the largest relative difference from the key of each
kind and exits 1 when one exceeds 1e-35 or a decision differs.
"""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import mpmath as mp

mp.mp.dps = 80


def at_risk(s):
    return next((k for k in range(1, len(s)) if s[k] == 0), len(s) - 1)


def period_sum(s, pis):
    """sum_t d_t ln pi_t + s_t ln(1 - pi_t) over the periods with anyone at risk, pis exact fractions."""
    total = mp.mpf(0)
    for t in range(1, at_risk(s) + 1):
        pi = pis(t)
        d = s[t - 1] - s[t]
        if d:
            if pi == 0:
                return None
            total += d * mp.log(mp.mpf(pi.numerator) / pi.denominator)
        if s[t]:
            if pi == 1:
                return None
            total += s[t] * mp.log(mp.mpf(pi.denominator - pi.numerator) / pi.denominator)
    return total


def rel(a, b):
    a, b = mp.mpf(a), mp.mpf(b)
    return abs(a - b) / abs(b) if b != 0 else abs(a)


def main(folder):
    folder = Path(folder)
    inputs = json.loads((folder / "inputs.json").read_text())["cohorts"]
    keys = json.loads((folder / "expected.json").read_text())["cohorts"]
    worst = {"parameter": mp.mpf(0), "total": mp.mpf(0), "slope": mp.mpf(0)}
    bad = 0
    for c, k in zip(inputs, keys):
        s = c["counts"]
        n = len(s) - 1
        D, X = s[0] - s[n], sum(s[:n])
        E = X - D
        if at_risk(s) != k["periods_at_risk"]:
            bad += 1
            print("periods at risk", c["id"])
        head = all(Q(s[0] - s[j], sum(s[:j])) <= Q(D, X) for j in range(1, n))
        if head != k["head_condition"]:
            bad += 1
            print("head condition", c["id"])
        if D and E:
            slope = Q(D * sum((t - 1) * s[t] for t in range(1, n + 1))
                      - E * sum((t - 1) * (s[t - 1] - s[t]) for t in range(1, n + 1)), E)
            sign = (slope > 0) - (slope < 0)
            if k["common_slope"]["sign"] != sign:
                bad += 1
                print("slope sign", c["id"])
            if slope != 0:
                worst["slope"] = max(worst["slope"], rel(k["common_slope"]["value"],
                                                        mp.mpf(slope.numerator) / slope.denominator))
        elif k["common_slope"] is not None:
            bad += 1
            print("slope present", c["id"])
        p = Q(D, X)
        common = period_sum(s, lambda t: p)
        worst["parameter"] = max(worst["parameter"], rel(k["limits"]["common"]["p"], mp.mpf(D) / X) if D else 0)
        worst["total"] = max(worst["total"], rel(k["limits"]["common"]["total"], common) if common else 0)
        m = Q(s[0] - s[1], s[0])
        polar = period_sum(s, lambda t: m if t == 1 else Q(0))
        if (polar is None) != (k["limits"]["polarized"] == "zero"):
            bad += 1
            print("polarized possible", c["id"])
        if polar is not None:
            worst["total"] = max(worst["total"], rel(k["limits"]["polarized"]["total"], polar) if polar else 0)
            if m:
                worst["parameter"] = max(worst["parameter"], rel(k["limits"]["polarized"]["share"],
                                                                 mp.mpf(m.numerator) / m.denominator))
        rule = k["rule"]
        if D == 0 or s[1] == 0:
            label = "limit"
        elif n == 1:
            label = "not_identified"
        elif s[1] == s[n] or head:
            label = "limit"
        elif at_risk(s) == 2:
            label = "interior"
        else:
            label = "interior_exists" if slope > 0 else "open"
        if label != rule["rule"]:
            bad += 1
            print("decision", c["id"], label, rule["rule"])
        if rule["rule"] == "interior":
            s0, s1, s2 = s[0], s[1], s[2]
            d1, d2 = s0 - s1, s1 - s2
            delta = d1 * s1 - d2 * s0
            a, b = Q(d1 * d2, delta), Q(s1 * d2, delta)
            if a / (a + b) != Q(d1, s0) or a / (a + b + 1) != Q(d2, s1) or not 0 < Q(d2, s1) < Q(d1, s0) < 1:
                bad += 1
                print("interior shapes", c["id"])
            for got, want in ((rule["alpha"], a), (rule["beta"], b)):
                worst["parameter"] = max(worst["parameter"], rel(got, mp.mpf(want.numerator) / want.denominator))
            # Strictly inside the box (-12, 12) in ln alpha and ln beta: e^-12 < shape < e^12, compared at 80 digits.
            inside = all(mp.exp(-12) < mp.mpf(v.numerator) / v.denominator < mp.exp(12) for v in (a, b))
            if inside != rule["inside_box"]:
                bad += 1
                print("inside the box", c["id"])
            total = period_sum(s, lambda t: a / (a + b + t - 1))
            worst["total"] = max(worst["total"], rel(rule["total"], total))
    print({key: mp.nstr(v, 3) for key, v in worst.items()}, "decisions differing:", bad)
    return 1 if bad or max(worst.values()) > mp.mpf("1e-35") else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
