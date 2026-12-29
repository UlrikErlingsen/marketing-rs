#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for price_index, with a second formula for the Laspeyres and Paasche indexes.

Route 1: ratios of the value aggregates (SNA 2008 eqs. (1)-(4) & (8)) in exact fractions, with
80-digit decimal square roots for the Fisher indexes.
Route 2: the Laspeyres indexes as share-weighted arithmetic means of the price and quantity
relatives, and the Paasche indexes as share-weighted harmonic means. The two must be equal as
fractions. Route 2 takes `v00` and `v11` from route 1 for the shares.

The Fisher indexes have no second route. They are checked with the factor-reversal identity, to
1e-70. The value aggregates, the entrant, exit and total values, the value ratios and the counts
come from route 1 only.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def to_dec(f: Fraction) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 80
        return Decimal(f.numerator) / Decimal(f.denominator)


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    rows = case["products"]
    matched = []
    entrants = []
    exits = []
    for row in rows:
        b = row.get("base")
        c = row.get("current")
        if b is not None and c is not None:
            matched.append((b, c))
        elif b is None and c is not None:
            entrants.append(c)
        elif b is not None and c is None:
            exits.append(b)
        else:
            fail(f"invalid null-null row in {case['name']}")

    v00 = sum((Fraction(b["price"]) * Fraction(b["quantity"]) for b, _ in matched), Fraction(0))
    v10 = sum((Fraction(c["price"]) * Fraction(b["quantity"]) for b, c in matched), Fraction(0))
    v01 = sum((Fraction(b["price"]) * Fraction(c["quantity"]) for b, c in matched), Fraction(0))
    v11 = sum((Fraction(c["price"]) * Fraction(c["quantity"]) for b, c in matched), Fraction(0))
    ent_val = sum((Fraction(c["price"]) * Fraction(c["quantity"]) for c in entrants), Fraction(0))
    exit_val = sum((Fraction(b["price"]) * Fraction(b["quantity"]) for b in exits), Fraction(0))

    if case["expected_status"] == "not_identified":
        if len(matched) > 0 and v00 > 0 and v10 > 0 and v01 > 0 and v11 > 0:
            fail(f"{case['name']}: expected NotIdentified but matched values positive")
        return {"status": "not_identified"}

    if len(matched) == 0 or v00 <= 0 or v10 <= 0 or v01 <= 0 or v11 <= 0:
        fail(f"{case['name']}: non-positive matched values")

    # Route 1: Direct SNA 2008 eqs. (1)-(4) & (8) using Fraction + 80-digit Decimal sqrt
    lp = v10 / v00
    pp = v11 / v01
    lq = v01 / v00
    pq = v11 / v10
    iv = v11 / v00
    tot_base = v00 + exit_val
    tot_curr = v11 + ent_val
    gross_ratio = tot_curr / tot_base

    with localcontext() as ctx:
        ctx.prec = 80
        fp = (to_dec(lp) * to_dec(pp)).sqrt()
        fq = (to_dec(lq) * to_dec(pq)).sqrt()

        # Route 2: Value-share weighted arithmetic & harmonic relative forms (SNA 2008 eqs. (1)-(4) left-hand expressions)
        lp_share = Fraction(0)
        pp_inv_share = Fraction(0)
        lq_share = Fraction(0)
        pq_inv_share = Fraction(0)
        for b, c in matched:
            p0, q0 = Fraction(b["price"]), Fraction(b["quantity"])
            p1, q1 = Fraction(c["price"]), Fraction(c["quantity"])
            s0 = (p0 * q0) / v00
            s1 = (p1 * q1) / v11
            lp_share += (p1 / p0) * s0
            lq_share += (q1 / q0) * s0 if q0 > 0 else Fraction(0)
            pp_inv_share += (p0 / p1) * s1
            pq_inv_share += (q0 / q1) * s1 if q1 > 0 else Fraction(0)

        if lp_share != lp or Fraction(1) / pp_inv_share != pp:
            fail(f"share-weighted price index mismatch in {case['name']}")
        if all(Fraction(b["quantity"]) > 0 and Fraction(c["quantity"]) > 0 for b, c in matched):
            if lq_share != lq or Fraction(1) / pq_inv_share != pq:
                fail(f"share-weighted volume index mismatch in {case['name']}")

        # Checks of the result: the cross-decomposition identities hold exactly in fractions, and
        # Fisher factor reversal holds to 1e-70 because of the decimal square roots.
        if lp * pq != iv or pp * lq != iv:
            fail(f"Laspeyres-Paasche factor decomposition mismatch in {case['name']}")
        if abs(fp * fq - to_dec(iv)) > Decimal("1e-70") * max(Decimal(1), to_dec(iv)):
            fail(f"Fisher factor-reversal mismatch in {case['name']}")

    return {
        "status": "ok",
        "matched_count": len(matched),
        "entrant_count": len(entrants),
        "exit_count": len(exits),
        "v00": float(v00),
        "v10": float(v10),
        "v01": float(v01),
        "v11": float(v11),
        "entrant_value": float(ent_val),
        "exit_value": float(exit_val),
        "total_base_value": float(tot_base),
        "total_current_value": float(tot_curr),
        "matched_value_ratio": float(iv),
        "gross_value_ratio": float(gross_ratio),
        "laspeyres_price": float(lp),
        "paasche_price": float(pp),
        "fisher_price": float(fp),
        "laspeyres_volume": float(lq),
        "paasche_volume": float(pq),
        "fisher_volume": float(fq),
    }


def main() -> int:
    cases = [
        {
            "name": "worked_two_matched_items",
            "products": [
                {"base": {"price": 2.0, "quantity": 2.0}, "current": {"price": 3.0, "quantity": 1.0}},
                {"base": {"price": 1.0, "quantity": 2.0}, "current": {"price": 1.0, "quantity": 3.0}},
            ],
            "expected_status": "ok",
        },
        {
            "name": "matched_with_entrants_and_exits",
            "products": [
                {"base": {"price": 2.0, "quantity": 2.0}, "current": {"price": 3.0, "quantity": 1.0}},
                {"base": {"price": 1.0, "quantity": 2.0}, "current": {"price": 1.0, "quantity": 3.0}},
                {"base": {"price": 4.0, "quantity": 1.0}, "current": None},
                {"base": None, "current": {"price": 5.0, "quantity": 2.0}},
            ],
            "expected_status": "ok",
        },
        {
            "name": "identity_unchanged_prices_and_quantities",
            "products": [
                {"base": {"price": 12.5, "quantity": 4.0}, "current": {"price": 12.5, "quantity": 4.0}},
                {"base": {"price": 7.5, "quantity": 8.0}, "current": {"price": 7.5, "quantity": 8.0}},
            ],
            "expected_status": "ok",
        },
        {
            "name": "producer_positive_price_quantity_correlation",
            "products": [
                {"base": {"price": 10.0, "quantity": 10.0}, "current": {"price": 15.0, "quantity": 16.0}},
                {"base": {"price": 20.0, "quantity": 5.0}, "current": {"price": 18.0, "quantity": 4.0}},
            ],
            "expected_status": "ok",
        },
        {
            "name": "discontinued_and_new_only_refusal",
            "products": [
                {"base": {"price": 2.0, "quantity": 2.0}, "current": None},
                {"base": None, "current": {"price": 5.0, "quantity": 2.0}},
            ],
            "expected_status": "not_identified",
        },
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "bilateral_indexes",
        "source": "UN/EC/IMF/OECD/World Bank (2009), SNA 2008 Ch. 15, eqs. (1)-(4) & (8)",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/price_index")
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
