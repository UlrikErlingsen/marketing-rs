#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Seeded wide-range sample of sBG cohorts with a subnormal ratio term.

Usage: python3 tools/reference/sbg_likelihood_subnormal/sample.py   (prints the selected cases as JSON)

generate.py imports `selected()` from this file. The sample draws DRAWS candidates from random.Random(SEED):

- each shape is k * 2^(e - 52), or k * 2^-1074 below the normal range, for a random exponent e and integer k chosen
  so that the value lies in [2^e, 2^(e+1)): an exact binary64 value from 2^-1074 to about 2^972;
- a cohort starts at 2^m customers or fewer, m from 1 to 61, and has 2 to 60 observed periods; in each period a random
  fraction of the survivors churns, drawn with integer arithmetic, and a third of the periods have no churn.

A candidate qualifies when, with binary64 arithmetic in the order of the likelihood, some term with a positive count
has a ratio other / own that is a positive subnormal number q with 2^-1074 / q > 2e-14, the case in which the
likelihood keeps q and adds one subnormal unit per count to an omitted bound; and when that bound is at most 1e-14
times the total, half of the 2e-14 the likelihood allows, so that the case answers on any platform. Every STEP-th
qualifying candidate is kept, COUNT in all. Only integer arithmetic, ldexp of integers, division and log1p enter the
selection; log1p only decides the total, against a bound with a factor of two to spare.
"""
import json
import math
import random

SEED = 20261132
DRAWS = 24000
COUNT = 30
TINY = 2.0 ** -1074
RESOLUTION = 2e-14


def shape(draw):
    e = draw.randint(-1074, 971)
    if e < -1022:
        k = draw.randint(2 ** (e + 1073), 2 ** (e + 1074) - 1) if e > -1074 else 1
        return math.ldexp(k, -1074)  # an exact subnormal number of magnitude near 2^e
    return math.ldexp(draw.randint(2 ** 52, 2 ** 53 - 1), e - 52)


def cohort(draw):
    alive = [draw.randint(1, 2 ** draw.randint(1, 61))]
    for _ in range(draw.randint(2, 60)):
        s = alive[-1]
        if s == 0 or draw.random() < 1 / 3:
            alive.append(s)
            continue
        scale = 10 ** draw.randint(0, 6)
        alive.append(s - s * draw.randint(0, scale) // scale)
    return alive


def qualifies(alpha, beta, s):
    total, bound, kept = 0.0, 0.0, False
    for t in range(1, len(s)):
        other = beta + (t - 1)
        for count, own, opposite in ((s[t - 1] - s[t], alpha, other), (s[t], other, alpha)):
            if count == 0:
                continue
            ratio = opposite / own
            if math.isinf(ratio):
                value = math.log(opposite) - math.log(own)
            elif ratio == 0.0:
                bound += count * TINY
                continue
            elif TINY / ratio > RESOLUTION:
                value, bound, kept = ratio, bound + count * TINY, True
            else:
                value = math.log1p(ratio)
            if not (math.isfinite(value) and value > 0):
                return False
            total += count * value
    return kept and math.isfinite(total) and total > 0 and bound <= 1e-14 * total


def candidates():
    draw = random.Random(SEED)
    for i in range(DRAWS):
        alpha, beta = shape(draw), shape(draw)
        s = cohort(draw)
        if qualifies(alpha, beta, s):
            yield i, alpha, beta, s


def selected():
    found = list(candidates())
    if len(found) < COUNT:
        raise SystemExit(f"only {len(found)} qualifying candidates")
    step = len(found) // COUNT
    return [(f"wide-sample-{j:02d}", repr(a), repr(b), s, f"seeded wide-range sample, draw {i} of {DRAWS}")
            for j, (i, a, b, s) in enumerate(found[::step][:COUNT])], len(found), step


if __name__ == "__main__":
    cases, found, step = selected()
    print(json.dumps({"seed": SEED, "draws": DRAWS, "qualifying": found, "step": step, "cases": cases}, indent=1))
