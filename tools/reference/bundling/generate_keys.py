#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# MIT License
#
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Independent exact-rational answer-key generator for src/bundling.rs.

Uses Python's exact `fractions.Fraction` and a brute-force enumeration of candidate
price tuples formed from the reservation values and indifference conditions (written
independently of the Rust searches) to give reference answers for small markets:
Adams & Yellen (1976) Pure Components, Pure Bundling, and Mixed Bundling profits,
welfare, the weights of two groups of buyers served wastefully, and this crate's reference-price utility
and bundle perceived savings decomposition (background references, none opened:
Thaler 1985, 2008; Tversky & Kahneman 1991; Yadav & Monroe 1993).

Route B cross-checks:
- The Mixed Bundling profit is >= max(Pure Components, Pure Bundling) exactly.
- The Pure Components and Mixed Bundling optima are compared with perturbed menus around
  them and with midpoints between neighbouring values; a better menu there stops the
  generator.
- Deadweight loss (first-best welfare minus total welfare, in Fraction) is never negative;
  a negative value stops the generator.

The synthetic market inputs use binary64-representable amounts. Utility and savings
weights include decimals such as 0.8. The reference uses their decimal spellings as
rationals, while Rust uses rounded binary64 values. Output carries a SHA-256 payload digest.

Usage:
    python3 tools/reference/bundling/generate_keys.py
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "bundling_keys.json"

F0 = Fraction(0)


def fr(x: float | int | str) -> Fraction:
    return Fraction(str(x))


def fl(x: Fraction) -> float:
    v = float(x)
    return 0.0 if v == 0.0 else v


def eval_menu_exact(
    profiles: list[dict],
    c1: Fraction,
    c2: Fraction,
    cb_opt: Fraction | None,
    p1: Fraction | None,
    p2: Fraction | None,
    pb: Fraction | None,
) -> dict:
    """Exact rational consumer-choice & welfare evaluation."""
    cb = cb_opt if cb_opt is not None else (c1 + c2)
    profit = F0
    revenue = F0
    total_cost = F0
    cs = F0
    fb_welfare = F0
    w1 = F0
    w2 = F0
    wb = F0
    wn = F0
    excl_w = F0
    incl_w = F0
    choices = []

    for prof in profiles:
        v1 = fr(prof["v1"])
        v2 = fr(prof["v2"])
        vb = fr(prof["vb"]) if prof.get("vb") is not None else (v1 + v2)
        w = fr(prof.get("weight", 1.0))

        # First-best surplus: both goods can be supplied as the bundle or as two separate goods
        fb = max(F0, v1 - c1, v2 - c2, vb - min(cb, c1 + c2))
        fb_welfare += w * fb

        # Candidate choices: (choice_name, surplus, profit_unit, rev_unit, cost_unit, rank)
        # Tie-breaking: max surplus -> max seller profit -> rank (Bundle=3 > Good1=2 > Good2=1 > None=0)
        cands = [("None", F0, F0, F0, F0, 0)]
        if p1 is not None:
            cands.append(("Good1", v1 - p1, p1 - c1, p1, c1, 2))
        if p2 is not None:
            cands.append(("Good2", v2 - p2, p2 - c2, p2, c2, 1))
        # Buying both goods: either via the bundle at pb, or by purchasing both standalone goods at p1 + p2
        if pb is not None:
            cands.append(("Bundle", vb - pb, pb - cb, pb, cb, 3))
        if p1 is not None and p2 is not None:
            p_both = p1 + p2
            # If consumer buys both standalone goods, seller pays c1 + c2 and collects p1 + p2
            cands.append(("Bundle", vb - p_both, p_both - (c1 + c2), p_both, c1 + c2, 3))

        best = max(cands, key=lambda t: (t[1], t[2], t[5]))
        ch, surp, prof_u, rev_u, cost_u, _ = best
        choices.append(ch)
        profit += w * prof_u
        revenue += w * rev_u
        total_cost += w * cost_u
        cs += w * surp
        if ch == "Good1":
            w1 += w
        elif ch == "Good2":
            w2 += w
        elif ch == "Bundle":
            wb += w
            # Inclusion inefficiency (Adams & Yellen 1976): bundle value and cost equal their
            # component sums, and v1 < c1 or v2 < c2
            if vb == v1 + v2 and cb == c1 + c2 and (v1 < c1 or v2 < c2):
                incl_w += w
        else:
            wn += w
            if fb > F0:
                excl_w += w

    welfare = profit + cs
    dwl = fb_welfare - welfare
    assert dwl >= F0, f"Negative deadweight loss: {dwl}"
    return {
        "p1": fl(p1) if p1 is not None else None,
        "p2": fl(p2) if p2 is not None else None,
        "p_bundle": fl(pb) if pb is not None else None,
        "profit": fl(profit),
        "revenue": fl(revenue),
        "total_cost": fl(total_cost),
        "consumer_surplus": fl(cs),
        "total_welfare": fl(welfare),
        "first_best_welfare": fl(fb_welfare),
        "deadweight_loss": fl(dwl),
        "weight_good1": fl(w1),
        "weight_good2": fl(w2),
        "weight_bundle": fl(wb),
        "weight_none": fl(wn),
        "excluded_positive_surplus_weight": fl(excl_w),
        "inefficient_inclusion_weight": fl(incl_w),
        "choices": choices,
        "_exact_profit": profit,
        "_prices": (p1, p2, pb),
    }


def _verify_no_local_improvement(
    profiles: list[dict],
    c1: Fraction,
    c2: Fraction,
    cb_opt: Fraction | None,
    best: dict,
    allow_bundle: bool,
) -> None:
    """Route B off-grid perturbation & midpoint check around the claimed optimum."""
    p1_opt, p2_opt, pb_opt = best["_prices"]
    best_prof = best["_exact_profit"]

    # Check fine rational perturbations (+/- eps) around the optimal menu in all active directions,
    # plus pairwise midpoints between active optimal prices and neighboring valuation boundaries.
    deltas = (Fraction(-1, 4), Fraction(-1, 16), Fraction(0), Fraction(1, 16), Fraction(1, 4))
    p1_grid = [None] if p1_opt is None else [p1_opt + d for d in deltas if p1_opt + d >= F0]
    p2_grid = [None] if p2_opt is None else [p2_opt + d for d in deltas if p2_opt + d >= F0]
    pb_grid = [None] if pb_opt is None else [pb_opt + d for d in deltas if pb_opt + d >= F0]

    for p1 in p1_grid:
        for p2 in p2_grid:
            for pb in pb_grid:
                ev = eval_menu_exact(profiles, c1, c2, cb_opt, p1, p2, pb)
                assert ev["_exact_profit"] <= best_prof, (
                    f"Route B perturbation beat optimum: {(p1, p2, pb)} -> "
                    f"{ev['_exact_profit']} > {best_prof}"
                )

    # Also test midpoints between distinct consecutive critical valuations along each active axis.
    v1_vals = sorted({fr(p["v1"]) for p in profiles})
    v2_vals = sorted({fr(p["v2"]) for p in profiles})
    vb_vals = sorted({
        fr(p["vb"]) if p.get("vb") is not None else (fr(p["v1"]) + fr(p["v2"]))
        for p in profiles
    })
    mids1 = [(a + b) / 2 for a, b in zip(v1_vals, v1_vals[1:])]
    mids2 = [(a + b) / 2 for a, b in zip(v2_vals, v2_vals[1:])]
    midsb = [(a + b) / 2 for a, b in zip(vb_vals, vb_vals[1:])]
    for m1 in mids1:
        ev = eval_menu_exact(profiles, c1, c2, cb_opt, m1, p2_opt, pb_opt)
        assert ev["_exact_profit"] <= best_prof
    for m2 in mids2:
        ev = eval_menu_exact(profiles, c1, c2, cb_opt, p1_opt, m2, pb_opt)
        assert ev["_exact_profit"] <= best_prof
    if allow_bundle:
        for mb in midsb:
            ev = eval_menu_exact(profiles, c1, c2, cb_opt, p1_opt, p2_opt, mb)
            assert ev["_exact_profit"] <= best_prof


def optimize_pure_components_exact(profiles: list[dict], c1: Fraction, c2: Fraction, cb_opt: Fraction | None) -> dict:
    """Brute-force exact rational optimization over the complete 2D indifference line arrangement."""
    v1s = [fr(p["v1"]) for p in profiles]
    v2s = [fr(p["v2"]) for p in profiles]
    vbs = [fr(p["vb"]) if p.get("vb") is not None else (fr(p["v1"]) + fr(p["v2"])) for p in profiles]

    verticals = sorted({F0} | set(v1s) | {vb - v2 for vb, v2 in zip(vbs, v2s) if vb >= v2})
    horizontals = sorted({F0} | set(v2s) | {vb - v1 for vb, v1 in zip(vbs, v1s) if vb >= v1})
    sums = sorted(set(vbs))
    diffs = sorted({v1 - v2 for v1, v2 in zip(v1s, v2s)})

    candidates: set[tuple[Fraction | None, Fraction | None]] = {(None, None)}
    for a in verticals:
        candidates.add((a, None))
    for b in horizontals:
        candidates.add((None, b))
    for a in verticals:
        for b in horizontals:
            candidates.add((a, b))
        for s in sums:
            if s >= a:
                candidates.add((a, s - a))
        for d in diffs:
            if a >= d:
                candidates.add((a, a - d))
    for b in horizontals:
        for s in sums:
            if s >= b:
                candidates.add((s - b, b))
        for d in diffs:
            if b + d >= F0:
                candidates.add((b + d, b))
    for s in sums:
        for d in diffs:
            p1 = (s + d) / 2
            p2 = (s - d) / 2
            if p1 >= F0 and p2 >= F0:
                candidates.add((p1, p2))

    best = None
    for p1, p2 in sorted(candidates, key=lambda t: (t[0] is None, t[0] or F0, t[1] is None, t[1] or F0)):
        ev = eval_menu_exact(profiles, c1, c2, cb_opt, p1, p2, None)
        if best is None or ev["_exact_profit"] > best["_exact_profit"]:
            best = ev
    assert best is not None
    _verify_no_local_improvement(profiles, c1, c2, cb_opt, best, allow_bundle=False)
    return best


def optimize_pure_bundling_exact(profiles: list[dict], c1: Fraction, c2: Fraction, cb_opt: Fraction | None) -> dict:
    """Brute-force exact rational optimization over all candidate p_bundle values."""
    cb = cb_opt if cb_opt is not None else (c1 + c2)
    big = max((fr(p["vb"]) if p.get("vb") is not None else fr(p["v1"]) + fr(p["v2"])) for p in profiles) + Fraction(100)
    cands = sorted(
        {(fr(p["vb"]) if p.get("vb") is not None else fr(p["v1"]) + fr(p["v2"])) for p in profiles}
        | {cb, big}
    )
    best = None
    for pb in cands:
        ev = eval_menu_exact(profiles, c1, c2, cb_opt, None, None, pb)
        if best is None or ev["_exact_profit"] > best["_exact_profit"]:
            best = ev
    assert best is not None
    return best


def mixed_vertices(profiles: list[dict]):
    """Intersect triples of independent planes in (p1, p2, pb) space.

    Above the largest valuation a price excludes that option, so the box covers
    omitted offers too. Within each cell the chosen routes give affine profit.
    At a boundary each buyer picks the most profitable of the tied routes, so
    moving to a maximizing vertex of a cell closure cannot lower its supremum.
    """
    planes = set()
    upper = F0
    for row in profiles:
        x, y = fr(row["v1"]), fr(row["v2"])
        z = fr(row["vb"]) if row.get("vb") is not None else x + y
        upper = max(upper, x, y, z)
        # Each surplus is value minus the dot product of quantities and prices.
        routes = [(F0, (0, 0, 0)), (x, (1, 0, 0)), (y, (0, 1, 0)),
                  (z, (1, 1, 0)), (z, (0, 0, 1))]
        for (va, a), (vb, b) in combinations(routes, 2):
            planes.add((tuple(j - i for i, j in zip(a, b)), vb - va))

    upper += 1
    for axis in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        planes.update([(axis, F0), (axis, upper)])

    def cross(a, b):
        x, y, z = a
        u, v, w = b
        return y*w - z*v, z*u - x*w, x*v - y*u

    vertices = set()
    for (a, u), (b, v), (c, w) in combinations(sorted(planes), 3):
        bc = cross(b, c)
        det = sum(i*j for i, j in zip(a, bc))
        if det:
            point = tuple((u*i + v*j + w*k) / det
                          for i, j, k in zip(bc, cross(c, a), cross(a, b)))
            if all(F0 <= price <= upper for price in point):
                vertices.add(point)
    return sorted(vertices)


def optimize_mixed_bundling_exact(profiles: list[dict], c1: Fraction, c2: Fraction, cb_opt: Fraction | None) -> dict:
    """Evaluate the rational choice arrangement and both pure strategies."""
    pc = optimize_pure_components_exact(profiles, c1, c2, cb_opt)
    pb_only = optimize_pure_bundling_exact(profiles, c1, c2, cb_opt)
    best = max((pc, pb_only), key=lambda ev: ev["_exact_profit"])
    for p1, p2, pb in mixed_vertices(profiles):
        ev = eval_menu_exact(profiles, c1, c2, cb_opt, p1, p2, pb)
        if ev["_exact_profit"] > best["_exact_profit"]:
            best = ev

    # Route B verification: mixed bundling dominates both pure strategies and no local
    # off-grid perturbation or critical-valuation midpoint improves on the optimum.
    assert best["_exact_profit"] >= pc["_exact_profit"]
    assert best["_exact_profit"] >= pb_only["_exact_profit"]
    _verify_no_local_improvement(profiles, c1, c2, cb_opt, best, allow_bundle=True)
    return best


def strip_exact(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> None:
    bundling_scenarios = [
        {
            # With unequal group weights, the outside groups value just one
            # good above cost. The middle two can take the bundle.
            "name": "opposing_preferences_with_unequal_weights",
            "costs": {"c1": 3.125, "c2": 2.875, "cb": None},
            "profiles": [
                {"v1": 16.875, "v2": 1.625, "weight": 1.25},
                {"v1": 11.375, "v2": 9.125, "weight": 1.125},
                {"v1": 7.625, "v2": 11.125, "weight": 0.875},
                {"v1": 1.375, "v2": 16.125, "weight": 1.375},
            ],
            "eval_menu": {"p1": 16.875, "p2": 16.125, "p_bundle": 18.75},
        },
        {
            "name": "zero_cost_pure_bundling_dominates_components",
            "costs": {"c1": 0.0, "c2": 0.0, "cb": None},
            "profiles": [
                {"v1": 10.0, "v2": 3.0, "weight": 2.0},
                {"v1": 3.0, "v2": 10.0, "weight": 2.0},
            ],
            "eval_menu": {"p1": None, "p2": None, "p_bundle": 13.0},
        },
        {
            "name": "high_cost_inclusion_inefficiency_mixed_wins",
            "costs": {"c1": 4.0, "c2": 4.0, "cb": None},
            "profiles": [
                {"v1": 12.0, "v2": 1.0, "weight": 3.0},
                {"v1": 8.0, "v2": 8.0, "weight": 5.0},
                {"v1": 1.0, "v2": 12.0, "weight": 3.0},
                {"v1": 3.0, "v2": 3.0, "weight": 2.0},
            ],
            "eval_menu": {"p1": None, "p2": None, "p_bundle": 13.0},
        },
        {
            "name": "positive_correlation_components_optimal",
            "costs": {"c1": 3.0, "c2": 5.0, "cb": None},
            "profiles": [
                {"v1": 15.0, "v2": 20.0, "weight": 4.0},
                {"v1": 10.0, "v2": 12.0, "weight": 6.0},
                {"v1": 4.0, "v2": 6.0, "weight": 5.0},
            ],
            "eval_menu": {"p1": 10.0, "p2": 12.0, "p_bundle": None},
        },
        {
            "name": "superadditive_bundle_synergy_and_cost_saving",
            "costs": {"c1": 3.0, "c2": 4.0, "cb": 5.5},
            "profiles": [
                {"v1": 8.0, "v2": 2.0, "vb": 12.0, "weight": 2.0},
                {"v1": 5.0, "v2": 7.0, "vb": 15.0, "weight": 4.0},
                {"v1": 2.0, "v2": 9.0, "vb": 12.5, "weight": 3.0},
            ],
            "eval_menu": {"p1": 8.0, "p2": 9.0, "p_bundle": 12.0},
        },
        {
            "name": "separate_supply_cheaper_than_the_bundle_cost",
            "costs": {"c1": 1.0, "c2": 1.0, "cb": 10.0},
            "profiles": [
                {"v1": 0.0, "v2": 0.0, "vb": 10.0, "weight": 1.0},
                {"v1": 6.0, "v2": 1.0, "vb": 8.0, "weight": 2.0},
                {"v1": 1.0, "v2": 7.0, "vb": 9.0, "weight": 3.0},
                {"v1": 0.0, "v2": 0.0, "vb": 3.0, "weight": 2.0},
            ],
            "eval_menu": {"p1": 5.0, "p2": 5.0, "p_bundle": None},
        },
        {
            "name": "explicit_bundle_value_equal_to_the_sum",
            "costs": {"c1": 2.0, "c2": 1.0, "cb": 3.0},
            "profiles": [
                {"v1": 0.0, "v2": 8.0, "vb": 8.0, "weight": 2.0},
                {"v1": 6.0, "v2": 5.0, "vb": 11.0, "weight": 3.0},
                {"v1": 9.0, "v2": 1.0, "vb": 10.0, "weight": 1.0},
                {"v1": 1.0, "v2": 0.5, "vb": 1.5, "weight": 4.0},
            ],
            "eval_menu": {"p1": None, "p2": None, "p_bundle": 8.0},
        },
        {
            "name": "second_price_set_by_indifference",
            "costs": {"c1": 4, "c2": 2, "cb": None},
            "profiles": [{"v1": x, "v2": y, "weight": 1} for x, y in
                         [(7, 10), (8, 12), (6, 10), (1, 18), (5, 9), (2, 2)]],
            "eval_menu": {"p1": 5, "p2": 13, "p_bundle": 14},
        },
    ]

    bundling_cases = []
    for sc in bundling_scenarios:
        c1 = fr(sc["costs"]["c1"])
        c2 = fr(sc["costs"]["c2"])
        cb = fr(sc["costs"]["cb"]) if sc["costs"]["cb"] is not None else None
        em = sc["eval_menu"]
        ev_explicit = eval_menu_exact(
            sc["profiles"],
            c1,
            c2,
            cb,
            fr(em["p1"]) if em["p1"] is not None else None,
            fr(em["p2"]) if em["p2"] is not None else None,
            fr(em["p_bundle"]) if em["p_bundle"] is not None else None,
        )
        pc = optimize_pure_components_exact(sc["profiles"], c1, c2, cb)
        pb = optimize_pure_bundling_exact(sc["profiles"], c1, c2, cb)
        mb = optimize_mixed_bundling_exact(sc["profiles"], c1, c2, cb)

        # Optimal strategy preference on exact ties: PureComponents > PureBundling > MixedBundling
        max_p = max(pc["_exact_profit"], pb["_exact_profit"], mb["_exact_profit"])
        if pc["_exact_profit"] == max_p:
            strat = "PureComponents"
        elif pb["_exact_profit"] == max_p:
            strat = "PureBundling"
        else:
            strat = "MixedBundling"

        bundling_cases.append({
            "name": sc["name"],
            "costs": sc["costs"],
            "profiles": sc["profiles"],
            "eval_menu": em,
            "expected": {
                "explicit_eval": strip_exact(ev_explicit),
                "pure_components_profit": fl(pc["_exact_profit"]),
                "pure_bundling_profit": fl(pb["_exact_profit"]),
                "mixed_bundling_profit": fl(mb["_exact_profit"]),
                "optimal_strategy": strat,
                "mixed_over_components_gain": fl(mb["_exact_profit"] - pc["_exact_profit"]),
                "mixed_over_pure_bundle_gain": fl(mb["_exact_profit"] - pb["_exact_profit"]),
            },
        })

    # Reference-price utility, this crate's linear form
    ref_price_cases = []
    for name, res_p, ref_p, off_p, aw, gw, lw in [
        ("perceived_gain", 100.0, 90.0, 75.0, 1.0, 0.8, 1.8),
        ("perceived_loss_asymmetric", 100.0, 70.0, 85.0, 1.0, 0.8, 1.8),
        ("exact_neutral_reference", 60.0, 50.0, 50.0, 1.0, 0.5, 1.25),
        ("zero_gain_weight", 80.0, 60.0, 70.0, 1.0, 0.0, 2.0),
    ]:
        rv, rf, op, a, g, l = fr(res_p), fr(ref_p), fr(off_p), fr(aw), fr(gw), fr(lw)
        acq = rv - op
        gap = rf - op
        tx = g * gap if gap >= F0 else l * gap
        tot = a * acq + tx
        ratio = fl(l / g) if g > F0 else None
        ref_price_cases.append({
            "name": name,
            "reservation_price": res_p,
            "reference_price": ref_p,
            "offer_price": off_p,
            "params": {"acquisition_weight": aw, "gain_weight": gw, "loss_weight": lw},
            "expected": {
                "acquisition_utility": fl(acq),
                "reference_gap": fl(gap),
                "transaction_utility": fl(tx),
                "total_utility": fl(tot),
                "is_gain": gap >= F0,
                "loss_aversion_ratio": ratio,
            },
        })

    # Bundle perceived savings decomposition, this crate's formula
    savings_cases = []
    for name, comp_refs, comp_prices, b_price, b_res, aw, gw, lw in [
        # Separate two item discounts from the further discount for buying both.
        ("two_item_discount_plus_bundle", [73.875, 48.625], [63.125, 39.25], 89.375, 131.625, 0.875, 0.625, 1.375),
        # A loss, a gain and a neutral price test the asymmetric weights.
        ("three_item_mixed_gain_loss", [58.375, 32.625, 17.875], [65.125, 24.375, 17.875], 92.625, 129.375, 1.125, 0.375, 1.25),
        # The surcharge absorbs only part of the savings on the individual items.
        ("bundle_surcharge_loss", [43.125, 37.875], [38.625, 34.375], 78.125, 102.375, 0.875, 0.5625, 1.375),
    ]:
        refs = [fr(x) for x in comp_refs]
        prices = [fr(x) for x in comp_prices]
        bp, br = fr(b_price), fr(b_res)
        a, g, l = fr(aw), fr(gw), fr(lw)
        def psi(x: Fraction) -> Fraction:
            return g * x if x >= F0 else l * x
        ref_sum = sum(refs, F0)
        price_sum = sum(prices, F0)
        indiv_sav = ref_sum - price_sum
        add_sav = price_sum - bp
        tot_sav = ref_sum - bp
        assert indiv_sav + add_sav == tot_sav
        acq = br - bp
        indiv_tu = sum((psi(r - p) for r, p in zip(refs, prices)), F0)
        bund_tu = psi(add_sav)
        tot_pv = a * acq + indiv_tu + bund_tu
        savings_cases.append({
            "name": name,
            "component_reference_prices": comp_refs,
            "component_offer_prices": comp_prices,
            "bundle_price": b_price,
            "bundle_reservation_value": b_res,
            "params": {"acquisition_weight": aw, "gain_weight": gw, "loss_weight": lw},
            "expected": {
                "component_reference_sum": fl(ref_sum),
                "component_price_sum": fl(price_sum),
                "individual_item_savings": fl(indiv_sav),
                "additional_bundle_savings": fl(add_sav),
                "total_savings": fl(tot_sav),
                "acquisition_utility": fl(acq),
                "individual_transaction_utility": fl(indiv_tu),
                "bundle_transaction_utility": fl(bund_tu),
                "total_perceived_value": fl(tot_pv),
            },
        })

    body = {
        "schema_version": 1,
        "generator": "tools/reference/bundling/generate_keys.py",
        "method": "Fraction enumeration of choice vertices + welfare/savings identities",
        "bundling_cases": bundling_cases,
        "reference_price_cases": ref_price_cases,
        "bundle_savings_cases": savings_cases,
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {"payload_sha256": digest, **body}
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} (sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
