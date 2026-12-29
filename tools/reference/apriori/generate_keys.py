#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for recommend::mine_itemset_rules. The frequent itemsets are found in two ways.

Route 1: Apriori level-wise candidate join/prune (Agrawal & Srikant 1994, Fig. 1), with the support
  threshold tested in exact fractions.
Route 2: enumeration of every item subset of size 1 to max_itemset_len without pruning, with the
  support threshold tested in 70-digit decimals.

Both routes must give the same itemsets with the same counts. The rules are listed once, from those
counts. For them the 70-digit decimals only repeat the confidence threshold test and the lift
formula, which checks the arithmetic. The recorded supports and confidences and the order of the
rules have no second route.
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


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    baskets = [sorted(set(int(x) for x in b)) for b in case["baskets"]]
    n_baskets = len(baskets)
    min_support = Fraction(str(case["min_support"]))
    min_confidence = Fraction(str(case["min_confidence"]))
    min_count = int(case["min_count"])
    max_k = int(case["max_itemset_len"])
    max_cons = int(case["max_consequent_len"])

    # Route 1: Apriori, level by level, with exact fractions
    all_items = sorted({x for b in baskets for x in b})
    counts_r1: dict[tuple[int, ...], int] = {}
    prev_level: list[tuple[int, ...]] = []
    for item in all_items:
        cnt = sum(1 for b in baskets if item in b)
        if cnt >= min_count and Fraction(cnt, n_baskets) >= min_support:
            t = (item,)
            counts_r1[t] = cnt
            prev_level.append(t)

    for k in range(2, max_k + 1):
        if len(prev_level) < 2:
            break
        prev_set = set(prev_level)
        cands = []
        for i in range(len(prev_level)):
            for j in range(i + 1, len(prev_level)):
                a, b = prev_level[i], prev_level[j]
                if a[:-1] != b[:-1]:
                    break
                cand = a + (b[-1],)
                if all(cand[:d] + cand[d + 1 :] in prev_set for d in range(k)):
                    cands.append(cand)
        next_level = []
        for cand in cands:
            cset = set(cand)
            cnt = sum(1 for row in baskets if cset.issubset(row))
            if cnt >= min_count and Fraction(cnt, n_baskets) >= min_support:
                counts_r1[cand] = cnt
                next_level.append(cand)
        prev_level = next_level

    # Route 2: every subset up to max_k items, without pruning, in 70-digit decimals
    with localcontext() as ctx:
        ctx.prec = 70
        min_sup_d = Decimal(min_support.numerator) / Decimal(min_support.denominator)
        min_conf_d = Decimal(min_confidence.numerator) / Decimal(min_confidence.denominator)
        counts_r2: dict[tuple[int, ...], int] = {}
        for k in range(1, max_k + 1):
            for comb in itertools.combinations(all_items, k):
                cset = set(comb)
                cnt = sum(1 for row in baskets if cset.issubset(row))
                if cnt >= min_count and (Decimal(cnt) / Decimal(n_baskets)) >= min_sup_d:
                    counts_r2[comb] = cnt
        if counts_r1 != counts_r2:
            fail(f"Apriori vs brute-force itemset mismatch: {counts_r1} vs {counts_r2}")

        # Rules, listed once from the agreed counts. The decimals repeat the same formulas.
        freq_sorted = sorted(counts_r1.keys(), key=lambda t: (len(t), t))
        rules_out = []
        for itemset in freq_sorted:
            k = len(itemset)
            if k < 2:
                continue
            j_cnt = counts_r1[itemset]
            sup_f = Fraction(j_cnt, n_baskets)
            for c_len in range(1, min(max_cons, k - 1) + 1):
                for cons in itertools.combinations(itemset, c_len):
                    cons_set = set(cons)
                    ant = tuple(x for x in itemset if x not in cons_set)
                    a_cnt = counts_r1[ant]
                    c_cnt = counts_r1[cons]
                    conf_f = Fraction(j_cnt, a_cnt)
                    conf_d = Decimal(j_cnt) / Decimal(a_cnt)
                    if (conf_f >= min_confidence) != (conf_d >= min_conf_d):
                        fail("confidence boundary route mismatch")
                    if conf_f >= min_confidence:
                        lift_f = Fraction(n_baskets * j_cnt, a_cnt * c_cnt)
                        lift_d = (Decimal(n_baskets) * Decimal(j_cnt)) / (Decimal(a_cnt) * Decimal(c_cnt))
                        if abs(float(lift_f) - float(lift_d)) > 1e-14 * max(1.0, abs(float(lift_f))):
                            fail("lift route mismatch")
                        rules_out.append(
                            {
                                "antecedent": list(ant),
                                "consequent": list(cons),
                                "antecedent_count": a_cnt,
                                "consequent_count": c_cnt,
                                "joint_count": j_cnt,
                                "support": float(sup_f),
                                "confidence": float(conf_f),
                                "lift": float(lift_f),
                            }
                        )

        rules_out.sort(
            key=lambda r: (
                -r["lift"],
                -r["confidence"],
                -r["support"],
                r["antecedent"],
                r["consequent"],
            )
        )

    return {
        "n_baskets": n_baskets,
        "frequent_itemsets": [
            {
                "items": list(it),
                "count": counts_r1[it],
                "support": float(Fraction(counts_r1[it], n_baskets)),
            }
            for it in freq_sorted
        ],
        "rules": rules_out,
    }


def main() -> int:
    cases = [
        {
            "name": "worked_five_baskets_triple_rule",
            "baskets": [[0, 1, 2], [0, 1, 2], [0, 1], [0], [2]],
            "min_support": 0.4,
            "min_confidence": 0.6,
            "min_count": 2,
            "max_itemset_len": 3,
            "max_consequent_len": 1,
        },
        {
            "name": "duplicate_items_in_basket_and_empty_basket",
            "baskets": [[1, 1, 2, 3, 2], [1, 2, 3], [], [2, 3], [1, 3]],
            "min_support": 0.4,
            "min_confidence": 0.5,
            "min_count": 2,
            "max_itemset_len": 3,
            "max_consequent_len": 2,
        },
        {
            "name": "quadruple_itemset_and_apriori_pruning",
            # Three baskets contain the first four items. The frequent triples
            # (107, 239, 347) and (107, 239, 563) also share a prefix, but
            # (107, 347, 563) occurs only twice, so prune their four-item join.
            "baskets": [
                [107, 239, 347, 431],
                [107, 239, 563],
                [347, 431],
                [107, 347, 563],
                [107, 239, 347, 431, 563],
                [239, 347, 431],
                [107, 347],
                [239, 347, 563],
                [107, 239, 347, 431],
                [239, 431],
                [107, 239, 563],
            ],
            "min_support": 0.263,
            "min_confidence": 0.713,
            "min_count": 3,
            "max_itemset_len": 4,
            "max_consequent_len": 2,
        },
        {
            "name": "high_threshold_yields_empty_rules",
            "baskets": [[0, 1], [2, 3], [0, 2]],
            "min_support": 0.8,
            "min_confidence": 0.5,
            "min_count": 1,
            "max_itemset_len": 3,
            "max_consequent_len": 1,
        },
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "mine_itemset_rules",
        "source": "Agrawal & Srikant (1994, VLDB '94, pp. 487-499), Sec. 1, Sec. 1.1, Sec. 2.1 Fig. 1",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/apriori")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "expected.json"
    raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw_bytes)
    seal = {
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "payload_sha256": payload["payload_sha256"],
    }
    (out_dir / "expected.seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {out_path} ({len(evaluated)} cases) "
        f"raw_sha256={seal['raw_sha256']} payload_sha256={seal['payload_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
