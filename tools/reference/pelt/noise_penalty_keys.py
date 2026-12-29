# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Changepoints that pure noise gets under the penalty p * ln(n), for the count p with and without the position.

Killick, Fearnhead and Eckley (2012), Sec. 2: p is the number of additional parameters introduced by adding a
changepoint. A change in mean adds a mean and a position, and a change in mean and variance one parameter more.

The keys come from the full recursion over all segmentations, without pruning. Sums of squares are exact integers,
because the noise is typed with two decimals. Run without arguments to write the fixture. Standard library only.
"""

import json
import math
from pathlib import Path
import random

SERIES, LENGTH = 100, 50
OUT = Path(__file__).resolve().parents[3] / "tests/fixtures/pelt_noise_keys.json"


def segmentation(cents, cost, penalty, shortest):
    """The best segmentation, and by how much each of its changes beats the best alternative."""
    n = len(cents)
    s1, s2 = [0], [0]
    for v in cents:
        s1.append(s1[-1] + v)
        s2.append(s2[-1] + v * v)
    best, last, lead = [-penalty] + [math.inf] * n, [0] * (n + 1), [math.inf] * (n + 1)
    for end in range(shortest, n + 1):
        options = []
        for start in range(0, end - shortest + 1):
            if best[start] == math.inf:
                continue
            size = end - start
            # size times the sum of squared deviations, in square cents.
            whole = size * (s2[end] - s2[start]) - (s1[end] - s1[start]) ** 2
            sse = whole / size / 10_000
            value = sse if cost == "mean" else size * (math.log(2 * math.pi) + math.log(sse / size) + 1)
            options.append((best[start] + value + penalty, start))
        options.sort()
        best[end], last[end] = options[0]
        if len(options) > 1:
            lead[end] = options[1][0] - options[0][0]
    changes, end, margin = [], n, lead[n]
    while last[end] > 0:
        end = last[end]
        margin = min(margin, lead[end])
        changes.append(end)
    return changes[::-1], margin


def main():
    rng = random.Random(20261225)
    series = [[round(100 * rng.gauss(0, 1)) for _ in range(LENGTH)] for _ in range(SERIES)]
    cases = []
    rules = (("mean", 1, (1, 2)), ("mean_and_variance", 5, (2, 3)), ("mean_and_variance", 3, (3,)))
    for cost, shortest, counts in rules:
        for p in counts:
            found = [segmentation(s, cost, p * math.log(LENGTH), shortest) for s in series]
            assert min(m for _, m in found) > 1e-9, "a tie would make the key depend on rounding"
            cases.append(
                {
                    "cost": cost,
                    "min_segment_len": shortest,
                    "params": p,
                    "with_a_change": sum(bool(c) for c, _ in found),
                    "changepoints": [c for c, _ in found],
                }
            )
    lines = ",\n".join("  " + json.dumps([v / 100 for v in s]) for s in series)
    keys = ",\n".join("  " + json.dumps(c) for c in cases)
    OUT.write_text(f'{{"series": [\n{lines}\n], "cases": [\n{keys}\n]}}\n', encoding="utf-8")
    for c in cases:
        print(c["cost"], c["params"], c["with_a_change"], "of", SERIES)


if __name__ == "__main__":
    main()
