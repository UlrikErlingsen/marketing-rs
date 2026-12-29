# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""How often the 95% interval of targeting::evaluate_policy_ope holds the true value when sales are rare.

Half of n records follow the policy by chance (propensity 1/2), and a record that follows it has a sale of 1 with
chance q, which is the value of the policy. A term is then 2 or 0, so value and interval depend only on the number k
of records that follow the policy and have a sale, and k is binomial with chance q / 2. The shares are sums of
binomial chances, not simulations. Intervals: value 2k/n with the sample standard error of the terms.

Run without arguments to write the fixture. Standard library only.
"""

import json
import math
from pathlib import Path
from statistics import NormalDist

OUT = Path(__file__).resolve().parents[3] / "tests/fixtures/ope_interval_coverage_keys.json"
Z = NormalDist().inv_cdf(0.975)


def case(n, q):
    chance = q / 2
    absent = below = above = 0.0
    for k in range(n + 1):
        p = math.exp(
            math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(chance) + (n - k) * math.log1p(-chance)
        )  # fmt: skip
        # k terms of 2: the sum of squared deviations is 4 k (n - k) / n.
        half = Z * math.sqrt(4 * k * (n - k) / n / (n * (n - 1)))
        if k == 0:
            absent = p
        elif 2 * k / n + half < q:
            below += p
        elif 2 * k / n - half > q:
            above += p
    return {"records": n, "rate": q, "absent": round(absent, 6), "too_low": round(below, 6), "too_high": round(above, 6)}


def main():
    cases = [case(n, q) for q in (0.02, 0.05, 0.2) for n in (30, 100, 500, 1000, 5000)]
    for c in cases:
        answered = 1 - c["absent"]
        miss = (c["too_low"] + c["too_high"]) / answered
        print(c, "expected sales", c["records"] * c["rate"] / 2, f"misses {miss:.3f} of the intervals given")
    OUT.write_text("[\n" + ",\n".join("  " + json.dumps(c) for c in cases) + "\n]\n", encoding="utf-8")


if __name__ == "__main__":
    main()
