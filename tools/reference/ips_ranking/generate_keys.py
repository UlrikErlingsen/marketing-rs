#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for recommend::ips_ranking_evaluation, computed with one formula in exact fractions.

The same formula in 70-digit decimals checks the arithmetic of `weighted_contributions`,
`total_weighted_loss` and `ips_loss` to 1e-15 * max(1, |value|). This is not a second way to compute
them. The counts, `max_weight` and the `not_identified` status are not repeated.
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


def frac_to_decimal(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    obs = case["observations"]
    clip_tau_raw = case["clip_tau"]

    for row in obs:
        p = Fraction(float(row["propensity"]))
        if p == 0:
            if case["expected_status"] != "not_identified":
                fail("unexpected zero propensity")
            return {"status": "not_identified"}

    # The recorded values, in exact fractions
    tau_frac = None if clip_tau_raw is None else Fraction(float(clip_tau_raw))
    contributions_frac: list[Fraction] = []
    clicked_count = 0
    query_ids: set[int] = set()
    for row in obs:
        qid = int(row["query_id"])
        query_ids.add(qid)
        clicked = bool(row["clicked"])
        loss_frac = Fraction(float(row["loss"]))
        p_frac = Fraction(float(row["propensity"]))
        if not clicked:
            contributions_frac.append(Fraction(0))
        else:
            clicked_count += 1
            eff_p = p_frac if tau_frac is None else max(tau_frac, p_frac)
            contributions_frac.append(loss_frac / eff_p)

    query_count = len(query_ids)
    total_frac = sum(contributions_frac, Fraction(0))
    ips_loss_frac = total_frac / Fraction(query_count)
    max_weight_frac = None if tau_frac is None else Fraction(1) / tau_frac

    # Arithmetic check: the same formula in 70-digit decimals, with the query count from above
    with localcontext() as ctx:
        ctx.prec = 70
        tau_dec = None if tau_frac is None else frac_to_decimal(tau_frac)
        contributions_dec: list[Decimal] = []
        for row in obs:
            if not bool(row["clicked"]):
                contributions_dec.append(Decimal(0))
            else:
                loss_dec = frac_to_decimal(Fraction(float(row["loss"])))
                p_dec = frac_to_decimal(Fraction(float(row["propensity"])))
                eff_p_dec = p_dec if tau_dec is None else (tau_dec if tau_dec > p_dec else p_dec)
                contributions_dec.append(loss_dec / eff_p_dec)
        total_dec = sum(contributions_dec, Decimal(0))
        ips_loss_dec = total_dec / Decimal(query_count)

    for cf, cd in zip(contributions_frac, contributions_dec):
        if abs(float(cf) - float(cd)) > 1e-15 * max(1.0, abs(float(cf))):
            fail(f"contribution route mismatch: {cf} vs {cd}")
    if abs(float(total_frac) - float(total_dec)) > 1e-15 * max(1.0, abs(float(total_frac))):
        fail(f"total route mismatch: {total_frac} vs {total_dec}")
    if abs(float(ips_loss_frac) - float(ips_loss_dec)) > 1e-15 * max(1.0, abs(float(ips_loss_frac))):
        fail(f"ips_loss route mismatch: {ips_loss_frac} vs {ips_loss_dec}")

    if case["expected_status"] != "ok":
        fail("expected failure status but succeeded")

    return {
        "status": "ok",
        "query_count": query_count,
        "observation_count": len(obs),
        "clicked_count": clicked_count,
        "clip_threshold": None if tau_frac is None else float(tau_frac),
        "max_weight": None if max_weight_frac is None else float(max_weight_frac),
        "weighted_contributions": [float(c) for c in contributions_frac],
        "total_weighted_loss": float(total_frac),
        "ips_loss": float(ips_loss_frac),
    }


def main() -> int:
    cases = [
        {
            "name": "worked_two_queries_unclipped",
            "clip_tau": None,
            "observations": [
                {"query_id": 1, "clicked": True, "loss": 1.0, "propensity": 0.5},
                {"query_id": 2, "clicked": True, "loss": 2.0, "propensity": 1.0},
            ],
            "expected_status": "ok",
        },
        {
            "name": "zero_clicks_returns_zero_loss",
            "clip_tau": None,
            "observations": [
                {"query_id": 1, "clicked": False, "loss": 1.0, "propensity": 0.5},
                {"query_id": 2, "clicked": False, "loss": 2.0, "propensity": 1.0},
            ],
            "expected_status": "ok",
        },
        {
            "name": "multi_doc_per_query_mixed_clicks_and_signed_loss",
            "clip_tau": None,
            "observations": [
                {"query_id": 10, "clicked": True, "loss": 1.5, "propensity": 0.25},
                {"query_id": 20, "clicked": False, "loss": 3.0, "propensity": 0.8},
                {"query_id": 10, "clicked": True, "loss": -0.5, "propensity": 0.5},
                {"query_id": 30, "clicked": True, "loss": 0.75, "propensity": 0.125},
                {"query_id": 20, "clicked": True, "loss": 1.2, "propensity": 0.4},
            ],
            "expected_status": "ok",
        },
        {
            "name": "clipped_ips_caps_small_propensities",
            "clip_tau": 0.1,
            "observations": [
                {"query_id": 101, "clicked": True, "loss": 1.0, "propensity": 0.02},
                {"query_id": 101, "clicked": False, "loss": 2.0, "propensity": 0.01},
                {"query_id": 102, "clicked": True, "loss": 1.5, "propensity": 0.25},
                {"query_id": 103, "clicked": True, "loss": 0.5, "propensity": 0.05},
            ],
            "expected_status": "ok",
        },
        {
            "name": "clipped_tau_one_matches_unweighted_clicked_sum_per_query",
            "clip_tau": 1.0,
            "observations": [
                {"query_id": 1, "clicked": True, "loss": 2.0, "propensity": 0.2},
                {"query_id": 1, "clicked": True, "loss": 1.0, "propensity": 0.5},
                {"query_id": 2, "clicked": False, "loss": 5.0, "propensity": 0.4},
            ],
            "expected_status": "ok",
        },
        {
            "name": "zero_propensity_unclicked_not_identified",
            "clip_tau": None,
            "observations": [
                {"query_id": 1, "clicked": False, "loss": 1.0, "propensity": 0.0},
            ],
            "expected_status": "not_identified",
        },
        {
            "name": "zero_propensity_with_clip_tau_still_not_identified",
            "clip_tau": 0.1,
            "observations": [
                {"query_id": 1, "clicked": True, "loss": 1.0, "propensity": 0.0},
                {"query_id": 2, "clicked": True, "loss": 2.0, "propensity": 0.5},
            ],
            "expected_status": "not_identified",
        },
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "ips_ranking_evaluation",
        "source": "Joachims, Swaminathan & Schnabel (2017 WSDM), Sec. 5.1 eq. (5) & Sec. 7.2; Strehl et al. (2010 NeurIPS), Sec. 2 eq. (2)",
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/ips_ranking")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "expected.json"
    raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(raw_bytes)
    seal = {
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "payload_sha256": payload["payload_sha256"],
    }
    (out_dir / "expected.seal.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(evaluated)} cases) raw_sha256={seal['raw_sha256']} payload_sha256={seal['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
