#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for funnel::competing_risks_cif. Survival and cumulative incidence come from two routes.

Route 1 (exact Fraction): Recursive cause-specific product-limit CIF formulas.
Route 2 (70-digit Decimal): Explicit (K+1) x (K+1) Aalen-Johansen empirical transition matrix
  P(0, t) = prod_{t_j <= t} (I + dB(t_j))
from Aalen & Johansen (1977, Copenhagen IMS Preprint No. 6, Section 3, eqs. 3.1-3.2).

`overall_survival` and `cumulative_incidence` must agree to 1e-14 at every step. Both routes use the
same event counts and risk sets, and the first row of the matrix product follows the same recursion
when it is written out. Route 2 therefore checks how the recursion is coded, not the counts.
Survival and incidences must also sum to exactly 1 in fractions. The counts, `cause_hazards`,
`cif_increments`, `cumulative_hazards` and `max_time` have no second route.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def frac_to_dec(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


def mat_mul_dec(a: list[list[Decimal]], b: list[list[Decimal]]) -> list[list[Decimal]]:
    m = len(a)
    out = [[Decimal(0) for _ in range(m)] for _ in range(m)]
    for i in range(m):
        for k in range(m):
            aik = a[i][k]
            if aik == 0:
                continue
            for j in range(m):
                out[i][j] += aik * b[k][j]
    return out


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    obs = case["observations"]
    num_causes = int(case["num_causes"])

    grouped: dict[float, list[int | None]] = defaultdict(list)
    for row in obs:
        t = float(row["time"])
        c = None if row["cause"] is None else int(row["cause"])
        grouped[t].append(c)

    sorted_times = sorted(grouped.keys())
    n_at_risk = len(obs)
    total_events = [0] * num_causes
    total_censored = 0

    # Route 1: exact rational recursive CIF
    prev_s = Fraction(1)
    cum_cif = [Fraction(0)] * num_causes
    cum_haz = [Fraction(0)] * num_causes

    # Route 2: product of explicit (K+1)x(K+1) transition matrices in 70-digit decimals
    dim = num_causes + 1
    steps_out = []

    with localcontext() as ctx:
        ctx.prec = 70
        p_mat = [[Decimal(1) if i == j else Decimal(0) for j in range(dim)] for i in range(dim)]

        for t in sorted_times:
            ev_list = grouped[t]
            d_k = [0] * num_causes
            c_j = 0
            for c in ev_list:
                if c is None:
                    c_j += 1
                else:
                    d_k[c] += 1
            d_j = sum(d_k)
            for k in range(num_causes):
                total_events[k] += d_k[k]
            total_censored += c_j

            if d_j > 0:
                n_j = n_at_risk
                h_k = [Fraction(d_k[k], n_j) for k in range(num_causes)]
                inc_k = [prev_s * h_k[k] for k in range(num_causes)]
                for k in range(num_causes):
                    cum_haz[k] += h_k[k]
                    cum_cif[k] += inc_k[k]
                surv = prev_s * Fraction(n_j - d_j, n_j)
                prev_s = surv

                # Check of route 1: survival and incidences sum to exactly 1
                if surv + sum(cum_cif, Fraction(0)) != Fraction(1):
                    fail("exact probability conservation violated")

                # Route 2 transition factor I + dB(t_j)
                step_mat = [
                    [Decimal(1) if i == j else Decimal(0) for j in range(dim)]
                    for i in range(dim)
                ]
                step_mat[0][0] = Decimal(n_j - d_j) / Decimal(n_j)
                for k in range(num_causes):
                    step_mat[0][k + 1] = Decimal(d_k[k]) / Decimal(n_j)
                p_mat = mat_mul_dec(p_mat, step_mat)

                if abs(float(surv) - float(p_mat[0][0])) > 1e-14:
                    fail(f"survival route mismatch at t={t}: {float(surv)} vs {float(p_mat[0][0])}")
                for k in range(num_causes):
                    if abs(float(cum_cif[k]) - float(p_mat[0][k + 1])) > 1e-14:
                        fail(
                            f"CIF route mismatch cause {k} at t={t}: "
                            f"{float(cum_cif[k])} vs {float(p_mat[0][k + 1])}"
                        )

                steps_out.append(
                    {
                        "time": t,
                        "at_risk": n_j,
                        "censored": c_j,
                        "cause_events": d_k,
                        "total_events": d_j,
                        "cause_hazards": [float(v) for v in h_k],
                        "cif_increments": [float(v) for v in inc_k],
                        "cumulative_incidence": [float(v) for v in cum_cif],
                        "cumulative_hazards": [float(v) for v in cum_haz],
                        "overall_survival": float(surv),
                    }
                )

            n_at_risk -= d_j + c_j

    return {
        "n_observations": len(obs),
        "num_causes": num_causes,
        "total_events": total_events,
        "total_censored": total_censored,
        "max_time": sorted_times[-1],
        "steps": steps_out,
    }


def main() -> int:
    cases = [
        {
            "name": "two_cause_deal_pipeline_worked",
            "num_causes": 2,
            "observations": [
                {"time": 1.0, "cause": 1},
                {"time": 2.0, "cause": 0},
                {"time": 3.0, "cause": None},
                {"time": 3.0, "cause": None},
            ],
        },
        {
            "name": "single_lost_observation_edge",
            "num_causes": 2,
            "observations": [
                {"time": 1.0, "cause": 1},
            ],
        },
        {
            "name": "all_censored_no_steps",
            "num_causes": 2,
            "observations": [
                {"time": 2.0, "cause": None},
                {"time": 5.0, "cause": None},
            ],
        },
        {
            "name": "tied_events_and_censoring_same_timestamp",
            "num_causes": 3,
            "observations": [
                {"time": 1.0, "cause": 0},
                {"time": 1.0, "cause": 1},
                {"time": 1.0, "cause": None},
                {"time": 2.0, "cause": 2},
                {"time": 2.0, "cause": 0},
                {"time": 2.0, "cause": None},
                {"time": 4.0, "cause": 1},
                {"time": 5.0, "cause": None},
            ],
        },
        {
            "name": "simultaneous_competing_exits_exhaust_risk_set",
            "num_causes": 2,
            "observations": [
                {"time": 0.5, "cause": 0},
                {"time": 0.5, "cause": 1},
                {"time": 1.5, "cause": 0},
                {"time": 1.5, "cause": 0},
                {"time": 1.5, "cause": 1},
            ],
        },
        {
            "name": "single_cause_matches_one_minus_kaplan_meier",
            "num_causes": 1,
            "observations": [
                {"time": 1.0, "cause": 0},
                {"time": 2.0, "cause": None},
                {"time": 3.0, "cause": 0},
                {"time": 4.0, "cause": 0},
                {"time": 5.0, "cause": None},
            ],
        },
    ]

    evaluated = [{**c, "expected": solve_case(c)} for c in cases]
    payload = {
        "schema_version": 1,
        "method": "competing_risks_cif",
        "source": (
            "Aalen & Johansen (1977, Copenhagen IMS Preprint No. 6), "
            "Sec. 1 eqs. (1.6)-(1.9) and Sec. 3 eqs. (3.1)-(3.2)"
        ),
        "cases": evaluated,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/competing_risks")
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
