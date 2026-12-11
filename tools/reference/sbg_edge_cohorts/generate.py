#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Seeded survivor counts for the sBG tests that need a cohort of a given shape.

Usage: python3 tools/reference/sbg_edge_cohorts/generate.py

Prints one JSON object: for each name, the seed, the recipe and the survivor counts at periods 0, 1, 2, ...
In a "mixture" recipe each customer gets a churn probability from a fixed list (one draw of
random.Random(seed).random() picks the entry) and survives each period while a fresh draw is at least that
probability. In a "by period" recipe every customer has the same churn probability in period t, taken from the
list, so retention can fall over time, which the sBG model cannot fit. Only random() and float comparisons are used, so the counts do not depend on the platform's maths library. The cohorts are made for
these tests and are MIT OR Apache-2.0; they are not customer data and not published data.
"""
import json
import random

# name: (kind, seed, customers, periods, churn probabilities)
RECIPES = {
    # Heterogeneous cohorts for the covariance test.
    "covariance_eleven": ("mixture", 20261120, 2000, 10, [0.05, 0.1, 0.2, 0.35, 0.6]),
    "covariance_six": ("mixture", 20261121, 500, 5, [0.03, 0.08, 0.15, 0.3, 0.5, 0.8]),
    # Churn rises in period 4: the fit ends with beta at its bound.
    "rising_seven": ("by period", 20261122, 72000, 6, [0.1, 0.1, 0.1, 0.3, 0.3, 0.3]),
    # Small cohorts for likelihood edge cases.
    "small_three": ("mixture", 20261123, 41, 2, [0.2, 0.5, 0.7]),
    "tiny_three": ("mixture", 20261124, 8, 2, [0.4, 0.6]),
    # A large cohort with four observed counts.
    "large_four": ("mixture", 20261125, 2300000, 3, [0.05, 0.15, 0.25, 0.4]),
    # Ordinary small cohorts for likelihood, baseline and fit checks.
    "four_counts": ("mixture", 20261126, 40, 3, [0.05, 0.15, 0.3]),
    "five_counts": ("mixture", 20261127, 55, 4, [0.05, 0.15, 0.3, 0.5]),
    "three_counts": ("mixture", 20261128, 20, 2, [0.2, 0.4, 0.6]),
    "censored_six": ("mixture", 20261129, 100, 5, [0.05, 0.1, 0.2, 0.4]),
    "weighted_four": ("mixture", 20261130, 40, 3, [0.1, 0.2, 0.3]),
    "fit_four": ("mixture", 20261131, 1000, 3, [0.05, 0.1, 0.2, 0.4]),
}


def cohort(kind, seed, customers, periods, churn):
    draw = random.Random(seed).random
    alive = [0] * (periods + 1)
    for _ in range(customers):
        p = churn[int(draw() * len(churn))] if kind == "mixture" else None
        alive[0] += 1
        for t in range(1, periods + 1):
            if draw() < (p if kind == "mixture" else churn[t - 1]):
                break
            alive[t] += 1
    return alive


def main():
    out = {}
    for name, (kind, seed, customers, periods, churn) in RECIPES.items():
        out[name] = {"kind": kind, "seed": seed, "customers": customers, "periods": periods, "churn": churn,
                     "survivors": cohort(kind, seed, customers, periods, churn)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
