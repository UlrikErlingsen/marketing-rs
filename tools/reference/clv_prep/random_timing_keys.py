# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Which timing the guidance of clv_prep::assess_cbs_regularity may name for 300 samples of purchases.

A pattern is named when two things hold: the estimate 1 / sqrt(k) is below 0.85 or above 1.25, and random timing gives a
statistic as far out in at most 2.5% of samples. The statistic is the sum of ln W_j over a customer's waits in whole
aggregation windows (Moran 1951).

  - The estimate: exact fractions decide on which side of a cutoff it lies, without solving for k.
  - The share: given the sum of a customer's m waits, every way to write it as m whole numbers is equally likely. Each of
    100,000 draws places the purchases between the first and the last one on m - 1 days, and is thrown away when two fall
    on one day. The share counts the draws at least as far out as the sample on the side of the estimate. Its
    standard error is 0.05 points at 2.5%. The crate draws 9,999 samples with another generator and in another way, and
    names a pattern when at most 174 are as far out. So it must name one well below 1.75%, and none above 2.5%.

Run without arguments to write the fixture. Needs numpy.
"""

from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np

REGULAR, CLUMPED = Fraction(85, 100), Fraction(125, 100)
DRAWS = 100_000
OUT = Path(__file__).resolve().parents[3] / "tests/fixtures/clv_prep_random_timing_keys.json"


def drawn_logs(rng, total, m):
    """Sum of the logarithms of m whole waits with this total, for DRAWS equally likely ways."""
    if total == m:
        return np.zeros(DRAWS)
    found = []
    while sum(map(len, found)) < DRAWS:
        days = np.sort(rng.integers(1, total, (DRAWS, m - 1)), axis=1)
        waits = np.diff(days, axis=1, prepend=0, append=total)
        found.append(np.log(waits[(waits > 0).all(axis=1)]).sum(axis=1))
    return np.concatenate(found)[:DRAWS]


def share(rng, waits, where):
    """Share of random divisions that are at least as regular, or as clumped, as these waits."""
    seen = math.fsum(math.log(w) for own in waits for w in own)
    drawn = sum(drawn_logs(rng, sum(own), len(own)) for own in waits)
    # Equal products can differ in the last digits.
    as_far = drawn >= seen - 1e-9 if where == "regular" else drawn <= seen + 1e-9
    return round(float(as_far.mean()), 5)


def observe(days, window):
    """Gaps in days between the purchases that count, and the waits in windows."""
    first = {}
    for d in days:
        first.setdefault(d // window, d)
    gaps = [b - a for a, b in zip(first.values(), list(first.values())[1:])]
    return gaps, [b - a for a, b in zip(first, list(first)[1:])]


def side(gaps):
    """The side of the cutoffs, from the moment equation mean(1 / (k + 1 / m)) = mean(CV^2)."""
    spread = sum(
        Fraction(len(g) * (len(g) * sum(v * v for v in g) - sum(g) ** 2), (len(g) - 1) * sum(g) ** 2) for g in gaps
    )
    at = lambda cv: sum(1 / (1 / cv**2 + Fraction(1, len(g))) for g in gaps)
    return "regular" if spread < at(REGULAR) else "clumped" if spread > at(CLUMPED) else "random"


def history(rng, purchases, mean, shape):
    """Days of a first purchase and of repeat purchases with gamma gaps. Shape 1 is random timing."""
    start = rng.uniform(0, 28)
    return [int(d) for d in np.floor(start + np.concatenate([[0], np.cumsum(rng.gamma(shape, mean / shape, purchases))]))]


def main():
    # The shares have a generator of their own, so the samples do not depend on how they are found.
    rng, draws = np.random.default_rng(20261225), np.random.default_rng(20261226)
    samples = []
    while len(samples) < 300:
        window = int(rng.choice([1, 1, 7]))
        mean, shape = float(rng.choice([2, 7, 30, 100])), float(rng.choice([0.4, 1, 1, 1, 2, 4]))
        size, most = int(rng.integers(10, 21)), int(rng.integers(3, 8))
        histories = [history(rng, int(rng.integers(2, most + 1)), mean, shape) for _ in range(size)]
        seen = [observe(d, window) for d in histories]
        repeats = [len(gaps) for gaps, _ in seen]
        if sum(repeats) < 20 or sum(n > 0 for n in repeats) < 10 or sum(n > 1 for n in repeats) < 5:
            continue
        where = side([gaps for gaps, _ in seen if len(gaps) > 1])
        as_far = None if where == "random" else share(draws, [waits for _, waits in seen if len(waits) > 1], where)
        samples.append({"window": window, "days": histories, "estimate": where, "share": as_far})
    beyond = [s["share"] for s in samples if s["share"] is not None]
    low, high = sum(v < 0.012 for v in beyond), sum(v > 0.025 for v in beyond)
    print("estimate within the cutoffs", 300 - len(beyond), "named", low, "between", len(beyond) - low - high, "not", high)
    lines = ",\n".join("  " + json.dumps(s) for s in samples)
    OUT.write_text(f'{{"samples": [\n{lines}\n]}}\n', encoding="utf-8")


if __name__ == "__main__":
    main()
