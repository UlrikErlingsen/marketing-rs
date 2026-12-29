#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for experiment::lee_bounds, in exact fractions. Only the trimmed means have more than one route.

Route 1: walks through the sorted values in blocks of equal values and takes from each block until
  the kept mass is used up.
Route 2: gives every observation a weight from its rank, min(max(keep_mass - i0, 0), c) / c in a
  block of c equal values that starts at rank i0, and takes the weighted mean.

Route 3: starts from the definition of the bound. It is the smallest (or largest) mean over all
  weights between 0 and 1 that add up to the kept mass. A best choice always exists with at most one
  weight strictly between 0 and 1, so the route tries every set of whole respondents with every
  choice of the one partial respondent. It uses no sorting and no tie rule.

The three must be equal as fractions. Routes 1 and 2 apply the same trimming rule to the same sorted
values, so they check the bookkeeping. Route 3 checks the rule. All three get the same kept mass.
At least one recorded case trims a fractional number of respondents in each arm.

The response rates, `p_0`, `retained_share`, `untrimmed_arm_mean` and the final subtraction that
gives the bounds have no second route. Neither has the case with equal response rates, where nothing
is trimmed. The lower bound must not exceed the upper bound, in fractions and in 70-digit decimals.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def trimmed_tail_exact(sorted_vals: list[Fraction], keep_mass: Fraction, lower: bool) -> Fraction:
    # Route 1: take whole blocks of equal values, and part of the last block, until keep_mass is used.
    seq = sorted_vals if lower else list(reversed(sorted_vals))
    blocks: list[tuple[Fraction, int]] = []
    for v in seq:
        if blocks and blocks[-1][0] == v:
            blocks[-1] = (v, blocks[-1][1] + 1)
        else:
            blocks.append((v, 1))
    rem = keep_mass
    total = Fraction(0)
    for v, cnt in blocks:
        if rem <= 0:
            break
        take = min(rem, Fraction(cnt))
        total += v * take
        rem -= take
    if rem != 0:
        fail(f"leftover mass {rem} during trimmed_tail_exact")
    return total / keep_mass


def trimmed_tail_linear_piecewise_check(sorted_vals: list[Fraction], keep_mass: Fraction, lower: bool) -> Fraction:
    # Route 2: a weight for each observation from its rank.
    # For each value group [i0, i1), let group size = c = i1 - i0.
    # Lower tail takes weight w_i = min(max(keep_mass - i0, 0), c) / c for every item in the block.
    seq = sorted_vals if lower else list(reversed(sorted_vals))
    n = len(seq)
    idx = 0
    num = Fraction(0)
    den = Fraction(0)
    while idx < n:
        end = idx + 1
        while end < n and seq[end] == seq[idx]:
            end += 1
        c = end - idx
        avail = keep_mass - Fraction(idx)
        take_block = max(Fraction(0), min(Fraction(c), avail))
        per_item = take_block / c
        for j in range(idx, end):
            num += seq[j] * per_item
            den += per_item
        idx = end
    if den != keep_mass:
        fail(f"route 2 mass mismatch: {den} != {keep_mass}")
    return num / den


def trimmed_tail_by_definition(vals: list[Fraction], keep_mass: Fraction, lower: bool) -> Fraction:
    # Route 3: every set of whole respondents, and every respondent who can fill the partial weight.
    whole = keep_mass.numerator // keep_mass.denominator
    part = keep_mass - whole
    means: list[Fraction] = []
    for full in itertools.combinations(range(len(vals)), whole):
        total = sum((vals[i] for i in full), Fraction(0))
        if part == 0:
            means.append(total / keep_mass)
            continue
        for i in range(len(vals)):
            if i not in full:
                means.append((total + part * vals[i]) / keep_mass)
    return min(means) if lower else max(means)


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    nt = int(case["treatment_invited"])
    nc = int(case["control_invited"])
    yt = [Fraction(float(x)) for x in case["treatment_outcomes"]]
    yc = [Fraction(float(x)) for x in case["control_outcomes"]]
    mt = len(yt)
    mc = len(yc)

    if mt == 0 or mc == 0:
        if case["expected_status"] != "not_identified":
            fail("unexpected empty arm")
        return {"status": "not_identified"}

    pt = Fraction(mt, nt)
    pc = Fraction(mc, nc)

    if pt > pc:
        trimmed_arm = "Treatment"
        p_0 = (pt - pc) / pt
        retained = Fraction(1) - p_0
        keep_mass = Fraction(mt) * retained
        s_t = sorted(yt)
        lo_trim = trimmed_tail_exact(s_t, keep_mass, True)
        hi_trim = trimmed_tail_exact(s_t, keep_mass, False)
        if lo_trim != trimmed_tail_linear_piecewise_check(s_t, keep_mass, True):
            fail(f"tie route mismatch lower on {case['name']}")
        if hi_trim != trimmed_tail_linear_piecewise_check(s_t, keep_mass, False):
            fail(f"tie route mismatch upper on {case['name']}")
        if (lo_trim, hi_trim) != tuple(trimmed_tail_by_definition(yt, keep_mass, side) for side in (True, False)):
            fail(f"definition mismatch on {case['name']}")
        untrimmed_mean = sum(yc) / mc
        lb = lo_trim - untrimmed_mean
        ub = hi_trim - untrimmed_mean
    elif pc > pt:
        trimmed_arm = "Control"
        p_0 = (pc - pt) / pc
        retained = Fraction(1) - p_0
        keep_mass = Fraction(mc) * retained
        s_c = sorted(yc)
        lo_trim = trimmed_tail_exact(s_c, keep_mass, True)
        hi_trim = trimmed_tail_exact(s_c, keep_mass, False)
        if lo_trim != trimmed_tail_linear_piecewise_check(s_c, keep_mass, True):
            fail(f"tie route mismatch lower on {case['name']}")
        if hi_trim != trimmed_tail_linear_piecewise_check(s_c, keep_mass, False):
            fail(f"tie route mismatch upper on {case['name']}")
        if (lo_trim, hi_trim) != tuple(trimmed_tail_by_definition(yc, keep_mass, side) for side in (True, False)):
            fail(f"definition mismatch on {case['name']}")
        untrimmed_mean = sum(yt) / mt
        lb = untrimmed_mean - hi_trim
        ub = untrimmed_mean - lo_trim
    else:
        trimmed_arm = "None"
        p_0 = Fraction(0)
        retained = Fraction(1)
        mean_t = sum(yt) / mt
        mean_c = sum(yc) / mc
        lo_trim = mean_t
        hi_trim = mean_t
        untrimmed_mean = mean_c
        lb = mean_t - mean_c
        ub = lb

    if lb > ub:
        fail(f"sharpness violated: {lb} > {ub}")

    # The same order check in 70-digit decimals. It does not recompute the bounds.
    with localcontext() as ctx:
        ctx.prec = 70
        d_lb = Decimal(lb.numerator) / Decimal(lb.denominator)
        d_ub = Decimal(ub.numerator) / Decimal(ub.denominator)
        if d_lb > d_ub:
            fail("Decimal lb > ub")

    return {
        "status": "ok",
        "treatment_invited": nt,
        "treatment_responded": mt,
        "control_invited": nc,
        "control_responded": mc,
        "treatment_response_rate": float(pt),
        "control_response_rate": float(pc),
        "trimmed_arm": trimmed_arm,
        "p_0": float(p_0),
        "retained_share": float(retained),
        "trimmed_arm_lower_mean": float(lo_trim),
        "trimmed_arm_upper_mean": float(hi_trim),
        "untrimmed_arm_mean": float(untrimmed_mean),
        "lower_bound": float(lb),
        "upper_bound": float(ub),
    }


def main() -> int:
    cases = [
        {
            "name": "worked_selective_response_distinct_4_vs_3",
            "treatment_invited": 5,
            "treatment_outcomes": [2.0, 4.0, 6.0, 8.0],
            "control_invited": 5,
            "control_outcomes": [2.0, 4.0, 6.0],
            "expected_status": "ok",
        },
        {
            "name": "heavy_tie_at_cutoff_upper_lower_sharpness",
            "treatment_invited": 5,
            "treatment_outcomes": [8.0, 2.0, 2.0, 2.0],
            "control_invited": 5,
            "control_outcomes": [2.0, 4.0, 6.0],
            "expected_status": "ok",
        },
        {
            # The arm keeps 7 * (1/4) / (7/10) = 2.5 respondents, and both cuts fall inside the ties.
            "name": "all_tied_cutoff_and_fractional_keep_mass",
            "treatment_invited": 10,
            "treatment_outcomes": [1.0, 5.0, 5.0, 5.0, 5.0, 5.0, 9.0],
            "control_invited": 8,
            "control_outcomes": [3.0, 5.0],
            "expected_status": "ok",
        },
        {
            "name": "reverse_selection_control_trimmed",
            "treatment_invited": 10,
            "treatment_outcomes": [10.0, 12.0, 14.0, 16.0],
            "control_invited": 10,
            "control_outcomes": [4.0, 6.0, 6.0, 8.0, 12.0, 16.0],
            "expected_status": "ok",
        },
        {
            # The arm keeps 5 * (3/7) / (5/6) = 18/7 respondents, all with different outcomes.
            "name": "control_trimmed_by_a_fraction_of_a_respondent",
            "treatment_invited": 7,
            "treatment_outcomes": [3.0, 11.0, 4.0],
            "control_invited": 6,
            "control_outcomes": [9.0, -2.0, 5.0, 14.0, 1.0],
            "expected_status": "ok",
        },
        {
            "name": "equal_response_rates_zero_trimming",
            "treatment_invited": 4,
            "treatment_outcomes": [10.0, 14.0, 18.0],
            "control_invited": 4,
            "control_outcomes": [8.0, 10.0, 12.0],
            "expected_status": "ok",
        },
        {
            "name": "empty_control_respondents_not_identified",
            "treatment_invited": 5,
            "treatment_outcomes": [2.0, 4.0],
            "control_invited": 5,
            "control_outcomes": [],
            "expected_status": "not_identified",
        },
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "lee_bounds",
        "source": "Lee (2008 WP), Sec. 3.1 Prop. 1a & Sec. 4.1 eq. (6); Semenova (2025), Sec. 2.1",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/lee_bounds")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "expected.json"
    raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw_bytes)
    seal = {
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "payload_sha256": payload["payload_sha256"],
    }
    (out_dir / "expected.seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(evaluated)} cases) raw_sha256={seal['raw_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
