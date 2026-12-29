#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for staggered DiD. The Sun-Abraham cohort effects are computed in two ways.

Covers:
1. experiment::callaway_santanna_att (Callaway & Sant'Anna 2021, Theorem 1, Table 1, eqs. 2.2-2.5, 3.1-3.11)
   - The keys: exact rational arithmetic (fractions.Fraction) from balanced panel means.
   - Checks in 70-digit Decimal: each ATT(g, t) written as an average with IPW indicator weights,
     and the two overall effects written with explicit w(g, t) weights. Without covariates these
     are the same differences and averages in another order, so they check the arithmetic and the
     bookkeeping. The overall effects are checked with the ATT(g, t) values of the keys.
   - Not checked: the standard errors, the separate treated and control changes, the group, event
     and calendar effects, the cumulative effects and the counts.
2. experiment::sun_abraham_event_study (Sun & Abraham 2021, Section 4.1-4.2, eqs. 25-28)
   - Route 1: exact rational closed-form DiD + cohort shares.
   - Route 2: explicit two-way fixed effects OLS normal equations for eq. (26) solved in 70-digit Decimal.
     Every `catt` must agree to 1e-13 after rounding to binary64.
   - Route 1 only: the cohort weights, the event-study estimates and the counts. Both routes use the
     same choice of control units and retained periods.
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


def solve_linear_dec(a: list[list[Decimal]], b: list[Decimal]) -> list[Decimal]:
    """Gaussian elimination with partial pivoting in high-precision Decimal."""
    n = len(b)
    mat = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < Decimal("1e-50"):
            fail(f"Singular normal matrix at column {col}")
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
        diag = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r != col and mat[r][col] != 0:
                factor = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def eval_cs_case(case: dict[str, Any]) -> dict[str, Any]:
    obs = case["observations"]
    control_mode = case["control_group"]  # "never_treated" or "not_yet_treated"

    periods = sorted({int(r["period"]) for r in obs})
    unit_cohort: dict[int, int | None] = {}
    cells: dict[tuple[int, int], Fraction] = {}
    for r in obs:
        uid = int(r["unit_id"])
        per = int(r["period"])
        coh = None if r["cohort"] is None else int(r["cohort"])
        unit_cohort[uid] = coh
        cells[(uid, per)] = Fraction(float(r["outcome"]))

    units = sorted(unit_cohort.keys())
    by_cohort: dict[int | None, list[int]] = defaultdict(list)
    for u in units:
        by_cohort[unit_cohort[u]].append(u)

    treated_cohorts = sorted(k for k in by_cohort.keys() if k is not None)
    never_units = by_cohort.get(None, [])

    # The keys: exact rational arithmetic
    gt_rows: list[dict[str, Any]] = []
    for g in treated_cohorts:
        g_units = by_cohort[g]
        base = g - 1
        for t in periods:
            if t < g:
                continue
            if control_mode == "never_treated":
                c_units = list(never_units)
            else:
                c_units = [
                    u for u in units if unit_cohort[u] is None or unit_cohort[u] > t
                ]
            if not c_units:
                continue
            td = [cells[(u, t)] - cells[(u, base)] for u in g_units]
            cd = [cells[(u, t)] - cells[(u, base)] for u in c_units]
            t_mean = sum(td, Fraction(0)) / Fraction(len(td))
            c_mean = sum(cd, Fraction(0)) / Fraction(len(cd))
            att = t_mean - c_mean
            se_dec_r1: Decimal | None = None
            if len(td) >= 2 and len(cd) >= 2:
                tv = sum((x - t_mean) ** 2 for x in td) / Fraction(len(td) - 1)
                cv = sum((x - c_mean) ** 2 for x in cd) / Fraction(len(cd) - 1)
                var_f = tv / Fraction(len(td)) + cv / Fraction(len(cd))
                with localcontext() as ctx:
                    ctx.prec = 70
                    se_dec_r1 = frac_to_dec(var_f).sqrt()

            # Check: 70-digit Decimal IPW sample analogue (eqs. 2.2 / 2.5). Without covariates it is
            # the same difference in means.
            with localcontext() as ctx:
                ctx.prec = 70
                n_all = Decimal(len(units))
                mean_gg = Decimal(len(g_units)) / n_all
                mean_cc = Decimal(len(c_units)) / n_all
                c_set = set(c_units)
                g_set = set(g_units)
                ipw_sum = Decimal(0)
                for u in units:
                    dy = frac_to_dec(cells[(u, t)] - cells[(u, base)])
                    w_g = Decimal(1) / mean_gg if u in g_set else Decimal(0)
                    w_c = Decimal(1) / mean_cc if u in c_set else Decimal(0)
                    ipw_sum += (w_g - w_c) * dy
                att_r2 = ipw_sum / n_all
                if abs(float(att) - float(att_r2)) > 1e-14 * max(1.0, abs(float(att))):
                    fail(f"CS route mismatch at ({g}, {t}): {float(att)} vs {float(att_r2)}")

            gt_rows.append(
                {
                    "cohort": g,
                    "period": t,
                    "event_time": t - g,
                    "base_period": base,
                    "treated_n": len(g_units),
                    "control_n": len(c_units),
                    "treated_change": t_mean,
                    "control_change": c_mean,
                    "att": att,
                    "standard_error": None if se_dec_r1 is None else float(se_dec_r1),
                }
            )

    # Aggregations in exact Fractions. Only the two overall effects are checked, further down.
    simple_num = sum(Fraction(r["treated_n"]) * r["att"] for r in gt_rows)
    simple_den = sum(Fraction(r["treated_n"]) for r in gt_rows)
    simple_overall = simple_num / simple_den

    grp_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in gt_rows:
        grp_map[r["cohort"]].append(r)
    group_effects = []
    for g in sorted(grp_map.keys()):
        rows = grp_map[g]
        avg = sum((r["att"] for r in rows), Fraction(0)) / Fraction(len(rows))
        group_effects.append(
            {
                "cohort": g,
                "cohort_n": rows[0]["treated_n"],
                "period_count": len(rows),
                "att": avg,
            }
        )
    group_overall = sum(
        (Fraction(r["cohort_n"]) * r["att"] for r in group_effects), Fraction(0)
    ) / sum((Fraction(r["cohort_n"]) for r in group_effects), Fraction(0))

    es_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in gt_rows:
        es_map[r["event_time"]].append(r)
    event_study = []
    for e in sorted(es_map.keys()):
        rows = es_map[e]
        tot_u = sum(r["treated_n"] for r in rows)
        att_e = sum((Fraction(r["treated_n"]) * r["att"] for r in rows), Fraction(0)) / Fraction(tot_u)
        event_study.append(
            {
                "event_time": e,
                "cohort_count": len(rows),
                "unit_count": tot_u,
                "att": att_e,
            }
        )

    cal_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in gt_rows:
        cal_map[r["period"]].append(r)
    calendar_effects = []
    cum_cal = Fraction(0)
    for t in sorted(cal_map.keys()):
        rows = cal_map[t]
        tot_u = sum(r["treated_n"] for r in rows)
        att_t = sum((Fraction(r["treated_n"]) * r["att"] for r in rows), Fraction(0)) / Fraction(tot_u)
        cum_cal += att_t
        calendar_effects.append(
            {
                "period": t,
                "cohort_count": len(rows),
                "unit_count": tot_u,
                "att": att_t,
                "cumulative_att": cum_cal,
            }
        )

    # Check of simple_overall and group_overall with Table 1 weights on the same ATT(g, t) values
    with localcontext() as ctx:
        ctx.prec = 70
        w_simple_sum = sum(Decimal(r["treated_n"]) for r in gt_rows)
        simple_r2 = sum(
            (Decimal(r["treated_n"]) / w_simple_sum) * frac_to_dec(r["att"])
            for r in gt_rows
        )
        if abs(float(simple_overall) - float(simple_r2)) > 1e-14 * max(1.0, abs(float(simple_overall))):
            fail("simple_overall route mismatch")
        total_treated_u = sum(Decimal(r["cohort_n"]) for r in group_effects)
        group_r2 = Decimal(0)
        for r in gt_rows:
            t_g = Decimal(len(grp_map[r["cohort"]]))
            w_gt = (Decimal(r["treated_n"]) / total_treated_u) / t_g
            group_r2 += w_gt * frac_to_dec(r["att"])
        if abs(float(group_overall) - float(group_r2)) > 1e-14 * max(1.0, abs(float(group_overall))):
            fail("group_overall route mismatch")

    return {
        "unit_count": len(units),
        "period_count": len(periods),
        "never_treated_count": len(never_units),
        "group_time_effects": [
            {
                **r,
                "treated_change": float(r["treated_change"]),
                "control_change": float(r["control_change"]),
                "att": float(r["att"]),
            }
            for r in gt_rows
        ],
        "group_effects": [{**r, "att": float(r["att"])} for r in group_effects],
        "event_study": [{**r, "att": float(r["att"])} for r in event_study],
        "calendar_effects": [
            {**r, "att": float(r["att"]), "cumulative_att": float(r["cumulative_att"])}
            for r in calendar_effects
        ],
        "simple_overall_att": float(simple_overall),
        "group_overall_att": float(group_overall),
    }


def eval_sa_case(case: dict[str, Any]) -> dict[str, Any]:
    obs = case["observations"]
    periods = sorted({int(r["period"]) for r in obs})
    unit_cohort: dict[int, int | None] = {}
    cells: dict[tuple[int, int], Fraction] = {}
    for r in obs:
        uid = int(r["unit_id"])
        per = int(r["period"])
        coh = None if r["cohort"] is None else int(r["cohort"])
        unit_cohort[uid] = coh
        cells[(uid, per)] = Fraction(float(r["outcome"]))

    units = sorted(unit_cohort.keys())
    by_cohort: dict[int | None, list[int]] = defaultdict(list)
    for u in units:
        by_cohort[unit_cohort[u]].append(u)
    treated_cohorts = sorted(k for k in by_cohort.keys() if k is not None)

    if None in by_cohort:
        control_kind = "never_treated"
        control_cohort_val = None
        control_units = by_cohort[None]
        retained_periods = list(periods)
        active_cohorts = list(treated_cohorts)
    else:
        max_g = treated_cohorts[-1]
        control_kind = "latest_treated"
        control_cohort_val = max_g
        control_units = by_cohort[max_g]
        retained_periods = [t for t in periods if t < max_g]
        active_cohorts = [g for g in treated_cohorts if g < max_g]

    # Route 1: exact rational closed-form DiD
    rel_map: dict[int, list[tuple[int, int, int, Fraction]]] = defaultdict(list)
    for g in active_cohorts:
        base = g - 1
        g_units = by_cohort[g]
        for t in retained_periods:
            rel = t - g
            if rel == -1:
                continue
            td = sum((cells[(u, t)] - cells[(u, base)] for u in g_units), Fraction(0)) / Fraction(len(g_units))
            cd = sum((cells[(u, t)] - cells[(u, base)] for u in control_units), Fraction(0)) / Fraction(len(control_units))
            rel_map[rel].append((g, t, len(g_units), td - cd))

    # Route 2: literal Sun & Abraham eq. (26) Two-Way Fixed Effects OLS in 70-digit Decimal.
    # Y_{i,t} = alpha_i + lambda_t + sum_{e in active} sum_{l != -1} delta_{e,l} 1{E_i=e} 1{t-e=l}
    # Drop one time dummy (t = retained_periods[0]) for full rank with all unit dummies.
    with localcontext() as ctx:
        ctx.prec = 70
        unit_idx = {u: idx for idx, u in enumerate(units)}
        n_u = len(units)
        time_dummies = retained_periods[1:]
        time_idx = {t: n_u + idx for idx, t in enumerate(time_dummies)}
        delta_keys: list[tuple[int, int]] = []
        for rel in sorted(rel_map.keys()):
            for g, _t, _n, _catt in rel_map[rel]:
                delta_keys.append((g, rel))
        delta_idx = {k: n_u + len(time_dummies) + idx for idx, k in enumerate(delta_keys)}
        p_dim = n_u + len(time_dummies) + len(delta_keys)

        xtx = [[Decimal(0) for _ in range(p_dim)] for _ in range(p_dim)]
        xty = [Decimal(0) for _ in range(p_dim)]

        for u in units:
            coh = unit_cohort[u]
            for t in retained_periods:
                active_cols = [unit_idx[u]]
                if t in time_idx:
                    active_cols.append(time_idx[t])
                if coh in active_cohorts:
                    rel = t - coh
                    if (coh, rel) in delta_idx:
                        active_cols.append(delta_idx[(coh, rel)])
                y_dec = frac_to_dec(cells[(u, t)])
                for c1 in active_cols:
                    xty[c1] += y_dec
                    for c2 in active_cols:
                        xtx[c1][c2] += Decimal(1)

        beta = solve_linear_dec(xtx, xty)
        for rel in sorted(rel_map.keys()):
            for g, _t, _n, catt_r1 in rel_map[rel]:
                catt_r2 = beta[delta_idx[(g, rel)]]
                if abs(float(catt_r1) - float(catt_r2)) > 1e-13 * max(1.0, abs(float(catt_r1))):
                    fail(
                        f"SA TWFE OLS vs closed-form mismatch at ({g}, {rel}): "
                        f"{float(catt_r1)} vs {float(catt_r2)}"
                    )

    cohort_effects = []
    event_study = []
    for rel in sorted(rel_map.keys()):
        entries = rel_map[rel]
        tot_u = sum(e[2] for e in entries)
        est = sum((Fraction(e[2]) * e[3] for e in entries), Fraction(0)) / Fraction(tot_u)
        for g, t, cn, catt in entries:
            cohort_effects.append(
                {
                    "cohort": g,
                    "relative_period": rel,
                    "period": t,
                    "cohort_n": cn,
                    "cohort_weight": float(Fraction(cn, tot_u)),
                    "catt": float(catt),
                }
            )
        event_study.append(
            {
                "relative_period": rel,
                "cohort_count": len(entries),
                "unit_count": tot_u,
                "estimate": float(est),
            }
        )

    return {
        "control_kind": control_kind,
        "control_cohort": control_cohort_val,
        "control_unit_count": len(control_units),
        "unit_count": len(units),
        "retained_period_count": len(retained_periods),
        "cohort_effects": cohort_effects,
        "event_study": event_study,
    }


def main() -> int:
    # Panel 1: 3 periods, cohort 2 (2 units), cohort 3 (1 unit), never-treated (1 unit)
    panel_worked = [
        {"unit_id": 1, "period": 1, "outcome": 10.0, "cohort": 2},
        {"unit_id": 1, "period": 2, "outcome": 12.0, "cohort": 2},
        {"unit_id": 1, "period": 3, "outcome": 15.0, "cohort": 2},
        {"unit_id": 2, "period": 1, "outcome": 10.0, "cohort": 2},
        {"unit_id": 2, "period": 2, "outcome": 12.0, "cohort": 2},
        {"unit_id": 2, "period": 3, "outcome": 15.0, "cohort": 2},
        {"unit_id": 3, "period": 1, "outcome": 9.0, "cohort": 3},
        {"unit_id": 3, "period": 2, "outcome": 10.0, "cohort": 3},
        {"unit_id": 3, "period": 3, "outcome": 13.0, "cohort": 3},
        {"unit_id": 4, "period": 1, "outcome": 7.0, "cohort": None},
        {"unit_id": 4, "period": 2, "outcome": 8.0, "cohort": None},
        {"unit_id": 4, "period": 3, "outcome": 9.0, "cohort": None},
    ]

    # Panel 2: 4 periods, multi-unit heterogeneous cohorts (triggers SE calculation and leads/lags)
    panel_multi = [
        # Cohort 2 (2 units): heterogeneous dynamic effects
        {"unit_id": 10, "period": 1, "outcome": 5.0, "cohort": 2},
        {"unit_id": 10, "period": 2, "outcome": 9.0, "cohort": 2},
        {"unit_id": 10, "period": 3, "outcome": 13.5, "cohort": 2},
        {"unit_id": 10, "period": 4, "outcome": 17.0, "cohort": 2},
        {"unit_id": 11, "period": 1, "outcome": 7.0, "cohort": 2},
        {"unit_id": 11, "period": 2, "outcome": 12.0, "cohort": 2},
        {"unit_id": 11, "period": 3, "outcome": 15.5, "cohort": 2},
        {"unit_id": 11, "period": 4, "outcome": 20.0, "cohort": 2},
        # Cohort 3 (3 units)
        {"unit_id": 20, "period": 1, "outcome": 4.0, "cohort": 3},
        {"unit_id": 20, "period": 2, "outcome": 5.0, "cohort": 3},
        {"unit_id": 20, "period": 3, "outcome": 10.0, "cohort": 3},
        {"unit_id": 20, "period": 4, "outcome": 12.0, "cohort": 3},
        {"unit_id": 21, "period": 1, "outcome": 6.0, "cohort": 3},
        {"unit_id": 21, "period": 2, "outcome": 8.0, "cohort": 3},
        {"unit_id": 21, "period": 3, "outcome": 11.0, "cohort": 3},
        {"unit_id": 21, "period": 4, "outcome": 15.0, "cohort": 3},
        {"unit_id": 22, "period": 1, "outcome": 5.0, "cohort": 3},
        {"unit_id": 22, "period": 2, "outcome": 6.5, "cohort": 3},
        {"unit_id": 22, "period": 3, "outcome": 12.0, "cohort": 3},
        {"unit_id": 22, "period": 4, "outcome": 14.5, "cohort": 3},
        # Never-treated (2 units)
        {"unit_id": 30, "period": 1, "outcome": 2.0, "cohort": None},
        {"unit_id": 30, "period": 2, "outcome": 3.0, "cohort": None},
        {"unit_id": 30, "period": 3, "outcome": 4.5, "cohort": None},
        {"unit_id": 30, "period": 4, "outcome": 6.0, "cohort": None},
        {"unit_id": 31, "period": 1, "outcome": 4.0, "cohort": None},
        {"unit_id": 31, "period": 2, "outcome": 5.5, "cohort": None},
        {"unit_id": 31, "period": 3, "outcome": 6.5, "cohort": None},
        {"unit_id": 31, "period": 4, "outcome": 8.5, "cohort": None},
    ]

    # Panel 3: No never-treated units (cohorts 2, 3, and latest cohort 4)
    panel_no_never = [
        {"unit_id": 1, "period": 1, "outcome": 10.0, "cohort": 2},
        {"unit_id": 1, "period": 2, "outcome": 15.0, "cohort": 2},
        {"unit_id": 1, "period": 3, "outcome": 20.0, "cohort": 2},
        {"unit_id": 1, "period": 4, "outcome": 25.0, "cohort": 2},
        {"unit_id": 2, "period": 1, "outcome": 12.0, "cohort": 2},
        {"unit_id": 2, "period": 2, "outcome": 16.0, "cohort": 2},
        {"unit_id": 2, "period": 3, "outcome": 22.0, "cohort": 2},
        {"unit_id": 2, "period": 4, "outcome": 27.0, "cohort": 2},
        {"unit_id": 3, "period": 1, "outcome": 8.0, "cohort": 3},
        {"unit_id": 3, "period": 2, "outcome": 9.0, "cohort": 3},
        {"unit_id": 3, "period": 3, "outcome": 14.0, "cohort": 3},
        {"unit_id": 3, "period": 4, "outcome": 18.0, "cohort": 3},
        {"unit_id": 4, "period": 1, "outcome": 5.0, "cohort": 4},
        {"unit_id": 4, "period": 2, "outcome": 6.0, "cohort": 4},
        {"unit_id": 4, "period": 3, "outcome": 7.5, "cohort": 4},
        {"unit_id": 4, "period": 4, "outcome": 13.0, "cohort": 4},
        {"unit_id": 5, "period": 1, "outcome": 7.0, "cohort": 4},
        {"unit_id": 5, "period": 2, "outcome": 8.5, "cohort": 4},
        {"unit_id": 5, "period": 3, "outcome": 9.5, "cohort": 4},
        {"unit_id": 5, "period": 4, "outcome": 16.0, "cohort": 4},
    ]

    cs_cases = [
        {
            "name": "worked_never_treated",
            "control_group": "never_treated",
            "observations": panel_worked,
        },
        {
            "name": "multi_cohort_never_treated",
            "control_group": "never_treated",
            "observations": panel_multi,
        },
        {
            "name": "multi_cohort_not_yet_treated",
            "control_group": "not_yet_treated",
            "observations": panel_multi,
        },
        {
            "name": "no_never_treated_not_yet_treated",
            "control_group": "not_yet_treated",
            "observations": panel_no_never,
        },
    ]

    sa_cases = [
        {"name": "sa_worked_never_treated", "observations": panel_worked},
        {"name": "sa_multi_cohort_never_treated", "observations": panel_multi},
        {"name": "sa_no_never_treated_latest_control", "observations": panel_no_never},
    ]

    payload = {
        "schema_version": 1,
        "method": "staggered_did",
        "source": (
            "Callaway & Sant'Anna (2021, J. Econometrics 225(2):200-230, arXiv:1803.09015 Sec. 2 "
            "Thm. 1 and eqs. 2.2-2.5, Sec. 3 Table 1 and eqs. 3.1, 3.4, 3.9-3.11); Sun & Abraham (2021, J. Econometrics "
            "225(2):175-199, arXiv:1804.05785 Sec. 4 eq. 25, Sec. 4.1 eqs. 26-27, "
            "Sec. 4.2 eq. 28 and Prop. 5)"
        ),
        "callaway_santanna_cases": [{**c, "expected": eval_cs_case(c)} for c in cs_cases],
        "sun_abraham_cases": [{**c, "expected": eval_sa_case(c)} for c in sa_cases],
    }

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_dir = Path("tests/fixtures/staggered_did")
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
        f"wrote {out_path} (CS={len(cs_cases)}, SA={len(sa_cases)}) "
        f"raw_sha256={seal['raw_sha256']} payload_sha256={seal['payload_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
