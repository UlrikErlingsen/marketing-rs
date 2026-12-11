# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Simulated sBG cohorts for the study of the fit status (README.md beside this file).

    python3 generate.py cohorts SEED COUNT OUT
    python3 generate.py weak SEED COUNT OUT
    python3 generate.py timing OUT

`cohorts` draws COUNT cohorts with numpy's default_rng(SEED), the families beta, flat and mixture in turn, as the
README's section "The sample" describes; `weak` draws the second sample described there. `timing` writes, for 100, 1,000, 10,000 and 100,000 observed periods, one
cohort of each family with 1,000,000 customers (seed 20261206; monthly ranges of the parameters).

The output is tab separated with a header: id, family, unit, parameters, and the survivor counts s_0, ..., s_n
separated by commas. Every count is an integer from the draws; nothing in a cohort depends on the platform's maths
library except through numpy's own samplers.
"""
import sys

import numpy as np

RANGES = {
    "monthly": {"mean": (0.01, 0.15), "periods": (3, 120), "segment": (0.005, 0.3)},
    "yearly": {"mean": (0.05, 0.5), "periods": (3, 20), "segment": (0.02, 0.8)},
}
FAMILIES = ("beta", "flat", "mixture")


def log_uniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def survivors(lifetimes, periods):
    """s_t = number of lifetimes above t, for t = 0, ..., periods."""
    lifetimes = np.minimum(lifetimes, periods + 1)
    counts = np.bincount(lifetimes, minlength=periods + 2)
    # counts[k] customers leave at renewal k (k >= 1); those with k = periods + 1 are still there at the end.
    above = np.cumsum(counts[::-1])[::-1]
    return [int(above[t + 1]) for t in range(periods + 1)]


def draw(rng, family, unit, size, periods, concentration=(0.3, 3000.0)):
    r = RANGES[unit]
    if family == "beta":
        mean = log_uniform(rng, *r["mean"])
        k = log_uniform(rng, *concentration)
        theta = rng.beta(mean * k, (1.0 - mean) * k, size)
        described = f"mean={mean!r};concentration={k!r}"
    elif family == "flat":
        mean = log_uniform(rng, *r["mean"])
        theta = np.full(size, mean)
        described = f"p={mean!r}"
    else:
        share = rng.uniform(0.1, 0.9)
        p1, p2 = log_uniform(rng, *r["segment"]), log_uniform(rng, *r["segment"])
        first = rng.random(size) < share
        theta = np.where(first, p1, p2)
        described = f"share={share!r};p1={p1!r};p2={p2!r}"
    # A churn probability that rounds to zero would give an endless lifetime; the largest count needed is periods + 1.
    theta = np.clip(theta, 1e-300, 1.0)
    lifetimes = rng.geometric(theta)
    return described, survivors(lifetimes, periods)


def cohorts(seed, count, out):
    rng = np.random.default_rng(seed)
    with open(out, "w") as f:
        f.write("id\tfamily\tunit\tparameters\tcounts\n")
        for i in range(count):
            family = FAMILIES[i % 3]
            unit = "monthly" if rng.random() < 2 / 3 else "yearly"
            lo, hi = RANGES[unit]["periods"]
            periods = int(rng.integers(lo, hi + 1))
            size = int(10 ** rng.uniform(1.0, 6.0))
            described, s = draw(rng, family, unit, size, periods)
            f.write(f"c{i:05d}\t{family}\t{unit}\t{described}\t{','.join(map(str, s))}\n")


def weak(seed, count, out):
    rng = np.random.default_rng(seed)
    with open(out, "w") as f:
        f.write("id\tfamily\tunit\tparameters\tcounts\n")
        for i in range(count):
            unit = "monthly" if rng.random() < 2 / 3 else "yearly"
            lo, hi = RANGES[unit]["periods"]
            periods = int(rng.integers(lo, hi + 1))
            size = int(10 ** rng.uniform(4.0, 6.0))
            described, s = draw(rng, "beta", unit, size, periods, (100.0, 100000.0))
            f.write(f"w{i:05d}\tbeta\t{unit}\t{described}\t{','.join(map(str, s))}\n")


def timing(out):
    rng = np.random.default_rng(20261206)
    with open(out, "w") as f:
        f.write("id\tfamily\tunit\tparameters\tcounts\n")
        for periods in (100, 1000, 10000, 100000):
            for family in FAMILIES:
                described, s = draw(rng, family, "monthly", 1_000_000, periods)
                f.write(f"t{periods}-{family}\t{family}\tmonthly\t{described}\t{','.join(map(str, s))}\n")


def main():
    if sys.argv[1] == "cohorts":
        cohorts(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == "weak":
        weak(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == "timing":
        timing(sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
