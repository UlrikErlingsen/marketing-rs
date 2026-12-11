# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""The sample of simulated subscription cohorts (README.md beside this file, section "The sample").

    python3 generate.py SEED COUNT OUT [walls]

Writes COUNT cohorts drawn with numpy's Generator(PCG64(SeedSequence(SEED))), one per line, tab separated, with a
header line and the columns id, family, unit, size, periods, parameters and counts (comma separated, s_0 first).
Every cohort takes its own child of the seed sequence, so the cohort with a given id does not depend on COUNT. With
`walls`, every cohort is of the family beta_walls and has 1,000 to 1,000,000 customers (the second sample).
"""
import math
import sys

import numpy as np

# family, weight in percent
FAMILIES = [
    ("beta_wide", 20),
    ("beta_large_shapes", 12),
    ("geometric", 10),
    ("two_segments", 14),
    ("rising_hazard", 10),
    ("renewal_spikes", 10),
    ("emptying", 8),
    ("few_leave", 6),
    ("nobody_leaves", 4),
    ("all_at_once", 3),
    ("one_drop", 3),
]


def log_uniform(rng, lo, hi):
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def by_customer(rng, rates, periods, factor):
    """Survivor counts of the customers with churn rates `rates`, whose probability of leaving in period t, given
    that they are still there, is min(1, rate * factor(t))."""
    alive = rates
    counts = [len(rates)]
    for t in range(1, periods + 1):
        if len(alive):
            h = np.minimum(1.0, alive * factor(t))
            alive = alive[rng.random(len(alive)) >= h]
        counts.append(len(alive))
    return counts


def by_segments(rng, sizes, rates, periods, factor):
    """Survivor counts of segments of the given sizes, each with one churn rate, as binomial draws per period."""
    alive = np.array(sizes, dtype=np.int64)
    rates = np.array(rates, dtype=np.float64)
    counts = [int(alive.sum())]
    for t in range(1, periods + 1):
        h = np.minimum(1.0, rates * factor(t))
        alive = alive - rng.binomial(alive, h)
        counts.append(int(alive.sum()))
    return counts


def beta_rates(rng, size, a, b):
    rates = rng.beta(a, b, size)
    return np.clip(rates, 0.0, 1.0)


def mean_churn(rng, monthly):
    # the average churn per period: monthly 0.3 % to 25 %, yearly 2 % to 70 %
    return log_uniform(rng, 0.003, 0.25) if monthly else log_uniform(rng, 0.02, 0.7)


def one(rng, family, monthly, size, periods):
    flat = lambda t: 1.0  # noqa: E731
    if family == "beta_wide":
        a = log_uniform(rng, 0.05, 20.0)
        m = mean_churn(rng, monthly)
        b = a * (1 - m) / m
        return {"alpha": a, "beta": b}, by_customer(rng, beta_rates(rng, size, a, b), periods, flat)
    if family == "beta_large_shapes":
        k = log_uniform(rng, 30.0, 3e6)
        m = mean_churn(rng, monthly)
        a, b = k * m, k * (1 - m)
        return {"alpha": a, "beta": b}, by_customer(rng, beta_rates(rng, size, a, b), periods, flat)
    if family == "geometric":
        p = mean_churn(rng, monthly)
        return {"p": p}, by_segments(rng, [size], [p], periods, flat)
    if family == "two_segments":
        w = rng.uniform(0.05, 0.95)
        fast = log_uniform(rng, 0.03, 0.5) if monthly else log_uniform(rng, 0.1, 0.8)
        slow = log_uniform(rng, 0.001, 0.05) if monthly else log_uniform(rng, 0.01, 0.15)
        n1 = int(rng.binomial(size, w))
        return {"share_fast": w, "fast": fast, "slow": slow}, by_segments(
            rng, [n1, size - n1], [fast, slow], periods, flat
        )
    if family == "rising_hazard":
        a = log_uniform(rng, 0.3, 5.0)
        m = mean_churn(rng, monthly) / 2
        b = a * (1 - m) / m
        rho = log_uniform(rng, 1.005, 1.1) if monthly else log_uniform(rng, 1.02, 1.3)
        return {"alpha": a, "beta": b, "rise": rho}, by_customer(
            rng, beta_rates(rng, size, a, b), periods, lambda t: rho ** (t - 1)
        )
    if family == "renewal_spikes":
        a = log_uniform(rng, 0.3, 5.0)
        m = mean_churn(rng, monthly) / 2
        b = a * (1 - m) / m
        spike = rng.uniform(3.0, 10.0)
        # monthly: the first renewal and every twelfth; yearly: the first and every third
        every = 12 if monthly else 3
        factor = lambda t: spike if (t == 1 or t % every == 0) else 1.0  # noqa: E731
        return {"alpha": a, "beta": b, "spike": spike, "every": every}, by_customer(
            rng, beta_rates(rng, size, a, b), periods, factor
        )
    if family == "beta_walls":
        k = log_uniform(rng, 1e4, 1e7)
        m = mean_churn(rng, monthly)
        a, b = k * m, k * (1 - m)
        return {"alpha": a, "beta": b}, by_customer(rng, beta_rates(rng, size, a, b), periods, flat)
    if family == "emptying":
        a = log_uniform(rng, 0.5, 20.0)
        m = rng.uniform(0.3, 0.9)
        b = a * (1 - m) / m
        return {"alpha": a, "beta": b}, by_customer(rng, beta_rates(rng, size, a, b), periods, flat)
    if family == "few_leave":
        p = log_uniform(rng, 1e-5, 1e-2)
        return {"p": p}, by_segments(rng, [size], [p], periods, flat)
    if family == "nobody_leaves":
        return {}, [size] * (periods + 1)
    if family == "all_at_once":
        return {}, [size] + [0] * periods
    if family == "one_drop":
        q = rng.uniform(0.02, 0.98)
        left = min(max(int(rng.binomial(size, q)), 1), size - 1)
        return {"share": q}, [size] + [size - left] * periods
    raise ValueError(family)


def main():
    seed, count, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    walls = len(sys.argv) > 4 and sys.argv[4] == "walls"
    names = [f for f, _ in FAMILIES]
    weights = np.array([w for _, w in FAMILIES], dtype=np.float64)
    assert weights.sum() == 100
    children = np.random.SeedSequence(seed).spawn(count)
    with open(out, "w") as fh:
        fh.write("id\tfamily\tunit\tsize\tperiods\tparameters\tcounts\n")
        for k, child in enumerate(children):
            rng = np.random.Generator(np.random.PCG64(child))
            family = "beta_walls" if walls else names[rng.choice(len(names), p=weights / 100)]
            monthly = rng.random() < 0.6
            periods = int(rng.integers(3, 121)) if monthly else int(rng.integers(3, 31))
            size = int(round(log_uniform(rng, 1e3 if walls else 10, 1e6)))
            parameters, counts = one(rng, family, monthly, size, periods)
            text = ",".join(f"{k}={v:.6g}" for k, v in parameters.items()) or "-"
            unit = "month" if monthly else "year"
            fh.write(f"o{k:05d}\t{family}\t{unit}\t{size}\t{periods}\t{text}\t{','.join(map(str, counts))}\n")


if __name__ == "__main__":
    main()
