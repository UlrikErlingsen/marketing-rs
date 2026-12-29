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
"""Independent 80-digit Decimal reference key generator for src/projections.rs.

Every reference key is computed in 80-digit `decimal.Decimal` arithmetic. Where a second route
exists it must agree to 1e-50, relative to the larger of the value and 1, before writing binary64
JSON outputs:

  - NPV: direct discounted series `sum_{t=0}^T CF_t / (1 + d)^t` cross-checked against backward
    Horner evaluation in `v = 1 / (1 + d)`.
  - IRR: one route, 80-digit bisection + Newton refinement, accepted when
    `|npv(cf, irr)| <= 1e-60 * max(1, max |CF_t|)`.
  - Profitability index: `PV(future) / (-CF_0)` from the direct series against
    `1 + NPV / (-CF_0)` from Horner.
  - Payback period, discounted and undiscounted: one cumulative-crossover calculation
    (`payback_dec`) serves both; there is no second route.
  - Multi-cohort projections: the ledger's customer-equity NPV against a per-cohort
    present-value sum, the customer roll-forward and carryover identities in every period, and
    the operating NPV against the direct and Horner NPV of the free cash flows. The other period
    fields, totals, terminal value and enterprise value have one calculation.
  - Unit economics: net LTV against the direct and Horner NPV of the per-customer cash-flow
    stream. Gross LTV, the LTV/CAC ratio, payback, first-year gross margin and the cohort IRR
    have one calculation (the IRR with the residual check above).

Sources:
  - I. Fisher (1930, not opened), The Theory of Interest, Macmillan, New York.
  - R. A. Brealey, S. C. Myers, and F. Allen (2020, not opened), Principles of Corporate Finance, 13th ed.,
    McGraw-Hill.
  - S. Gupta, D. R. Lehmann, and J. A. Stuart (2004), "Valuing Customers", Journal of Marketing
    Research 41(1), 7-18.
  - D. M. McCarthy, P. S. Fader, and B. G. S. Hardie (2017), "Valuing Subscription-Based
    Businesses Using Publicly Disclosed Customer Data", Journal of Marketing 81(1), 17-35.
  - P. S. Fader and B. G. S. Hardie (2007), "How to Project Customer Retention", Journal of
    Interactive Marketing 21(1), 76-90.

Usage:
    python3 tools/reference/projections/generate_keys.py

Writes tests/fixtures/projections_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import decimal
import json
from decimal import Decimal
from pathlib import Path

decimal.getcontext().prec = 80

CROSS_CHECK_TOL = Decimal("1e-50")
ROOT_TOL = Decimal("1e-60")


def D(x: str | int | float | Decimal) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if isinstance(x, float):
        return Decimal.from_float(x)
    return Decimal(str(x))


def assert_close(a: Decimal, b: Decimal, label: str, tol: Decimal = CROSS_CHECK_TOL) -> None:
    scale = max(abs(a), abs(b), Decimal(1))
    if abs(a - b) > tol * scale:
        raise AssertionError(f"Cross-check failed for {label}: a={a}, b={b}, diff={abs(a - b)}")


# ---------------------------------------------------------------------------
# Capital budgeting kernels (dual route: direct power series + Horner)
# ---------------------------------------------------------------------------


def npv_direct(cfs: list[Decimal], d: Decimal) -> Decimal:
    one_plus_d = Decimal(1) + d
    total = Decimal(0)
    for t, cf in enumerate(cfs):
        total += cf / (one_plus_d ** t)
    return total


def npv_horner(cfs: list[Decimal], d: Decimal) -> Decimal:
    v = Decimal(1) / (Decimal(1) + d)
    acc = Decimal(0)
    for cf in reversed(cfs):
        acc = acc * v + cf
    return acc


def npv_checked(cfs: list[Decimal], d: Decimal, label: str) -> Decimal:
    r1 = npv_direct(cfs, d)
    r2 = npv_horner(cfs, d)
    assert_close(r1, r2, f"npv({label}, d={d})")
    return r1


def npv_and_deriv_d(cfs: list[Decimal], d: Decimal) -> tuple[Decimal, Decimal]:
    one_plus_d = Decimal(1) + d
    val = Decimal(0)
    deriv = Decimal(0)
    for t, cf in enumerate(cfs):
        p = one_plus_d ** t
        val += cf / p
        if t > 0:
            deriv -= Decimal(t) * cf / (p * one_plus_d)
    return val, deriv


def solve_irr_bracket(cfs: list[Decimal], lo: Decimal, hi: Decimal, label: str) -> Decimal:
    flo = npv_direct(cfs, lo)
    fhi = npv_direct(cfs, hi)
    if flo == 0:
        return lo
    if fhi == 0:
        return hi
    if (flo > 0) == (fhi > 0):
        raise AssertionError(f"Bracket does not straddle root for {label}: [{lo}, {hi}]")

    a, b = lo, hi
    fa = flo
    for _ in range(300):
        mid = (a + b) / Decimal(2)
        fmid = npv_direct(cfs, mid)
        if fmid == 0 or abs(b - a) <= Decimal("1e-70") * max(Decimal(1), abs(mid)):
            break
        if (fmid > 0) == (fa > 0):
            a, fa = mid, fmid
        else:
            b = mid

    # Polish with Newton iterations at 80 digits.
    x = (a + b) / Decimal(2)
    for _ in range(30):
        fx, dfx = npv_and_deriv_d(cfs, x)
        if abs(fx) <= ROOT_TOL * max(Decimal(1), max(abs(c) for c in cfs)):
            break
        if dfx == 0:
            break
        x_next = x - fx / dfx
        if lo <= x_next <= hi:
            x = x_next
        else:
            break

    residual = abs(npv_direct(cfs, x))
    scale = max(Decimal(1), max(abs(c) for c in cfs))
    if residual > ROOT_TOL * scale:
        raise AssertionError(f"IRR residual too large for {label}: x={x}, res={residual}")
    return x


def solve_irr_unique(cfs: list[Decimal], label: str) -> Decimal:
    # Find unique root for conventional single-sign-change cash flows.
    nz = [c for c in cfs if c != 0]
    changes = sum(1 for i in range(1, len(nz)) if (nz[i] > 0) != (nz[i - 1] > 0))
    if changes != 1:
        raise AssertionError(f"Expected 1 sign change for {label}, got {changes}")
    f0 = sum(cfs, Decimal(0))
    if f0 == 0:
        return Decimal(0)
    first_pos = nz[0] > 0
    if (f0 > 0) != first_pos:
        lo = Decimal(0)
        hi = Decimal("0.25")
        while (npv_direct(cfs, hi) > 0) == (f0 > 0):
            lo = hi
            hi *= Decimal(2)
        return solve_irr_bracket(cfs, lo, hi, label)
    else:
        hi = Decimal(0)
        lo = Decimal("-0.25")
        step = Decimal("0.5")
        while (npv_direct(cfs, lo) > 0) == (f0 > 0):
            hi = lo
            step /= Decimal(2)
            lo = Decimal(-1) + step
        return solve_irr_bracket(cfs, lo, hi, label)


def payback_dec(cfs: list[Decimal], d: Decimal | None) -> Decimal | None:
    cum = Decimal(0)
    had_negative = False
    one_plus_d = Decimal(1) + d if d is not None else None
    for t, cf in enumerate(cfs):
        prev = cum
        term = cf if one_plus_d is None else cf / (one_plus_d ** t)
        cum += term
        if cum < 0:
            had_negative = True
        elif had_negative:
            return Decimal(t - 1) + (-prev) / term
    return None if had_negative else Decimal(0)


def pi_dec(cfs: list[Decimal], d: Decimal, label: str) -> Decimal:
    assert cfs[0] < 0
    pv_future = npv_direct(cfs, d) - cfs[0]
    pi1 = pv_future / (-cfs[0])
    pi2 = Decimal(1) + npv_horner(cfs, d) / (-cfs[0])
    assert_close(pi1, pi2, f"pi({label})")
    return pi1


# ---------------------------------------------------------------------------
# Survival models (80-digit Decimal)
# ---------------------------------------------------------------------------


def survival_dec(model: dict, age: int) -> Decimal:
    if age == 0:
        return Decimal(1)
    kind = model["type"]
    if kind == "constant_retention":
        r = D(model["r"])
        return r ** age
    if kind == "sbg":
        alpha = D(model["alpha"])
        beta = D(model["beta"])
        s = Decimal(1)
        for k in range(1, age + 1):
            s *= (beta + Decimal(k - 1)) / (alpha + beta + Decimal(k - 1))
        return s
    if kind == "explicit_curve":
        return D(model["curve"][age])
    raise ValueError(f"Unknown survival model: {kind}")


# ---------------------------------------------------------------------------
# Multi-cohort accounting projections & corporate valuation
# ---------------------------------------------------------------------------


def project_cohorts_dec(cohorts: list[dict], cfg: dict, label: str) -> dict:
    horizon = int(cfg["horizon"])
    d = D(cfg["discount_rate"])
    one_plus_d = Decimal(1) + d
    fixed_oh = D(cfg["fixed_overhead_per_period"])
    tax_rate = D(cfg["tax_rate"])
    tg = D(cfg["terminal_growth_rate"]) if cfg["terminal_growth_rate"] is not None else None

    n_periods = horizon + 1
    starting = [Decimal(0)] * n_periods
    new_acq = [Decimal(0)] * n_periods
    ending = [Decimal(0)] * n_periods
    churned = [Decimal(0)] * n_periods
    rev = [Decimal(0)] * n_periods
    vc = [Decimal(0)] * n_periods
    ret = [Decimal(0)] * n_periods
    acq_spend = [Decimal(0)] * n_periods

    # Route 2 cross-check: direct cohort-by-cohort customer equity PV.
    direct_ce_npv = Decimal(0)

    for c in cohorts:
        a = int(c["acquisition_period"])
        if a > horizon:
            continue
        n0 = D(c["initial_customers"])
        cac = D(c["cac_per_customer"])
        r0 = D(c["revenue_per_active"])
        vcr = D(c["variable_cost_rate"])
        rc = D(c["retention_cost_per_active"])
        gr = D(c["revenue_growth_rate"])
        surv = c["survival"]

        s_prev = Decimal(1)
        for age in range(0, horizon - a + 1):
            t = a + age
            s_curr = survival_dec(surv, age)
            curr_act = n0 * s_curr
            if age == 0:
                new_acq[t] += curr_act
                ending[t] += curr_act
                a_spend = n0 * cac
                acq_spend[t] += a_spend
            else:
                prev_act = n0 * s_prev
                starting[t] += prev_act
                ending[t] += curr_act
                churned[t] += prev_act - curr_act
                a_spend = Decimal(0)

            arpu = r0 * ((Decimal(1) + gr) ** age)
            g_rev = curr_act * arpu
            v_cost = g_rev * vcr
            r_cost = curr_act * rc
            rev[t] += g_rev
            vc[t] += v_cost
            ret[t] += r_cost

            cohort_cf_t = (g_rev - v_cost) - r_cost - a_spend
            direct_ce_npv += cohort_cf_t / (one_plus_d ** t)
            s_prev = s_curr

    periods_out = []
    tot_rev = Decimal(0)
    tot_gp = Decimal(0)
    tot_acq = Decimal(0)
    cum_cf = Decimal(0)
    cum_dcf = Decimal(0)
    ledger_ce_npv = Decimal(0)

    for t in range(n_periods):
        assert_close(
            starting[t] + new_acq[t] - churned[t],
            ending[t],
            f"{label}.period[{t}].customer_balance",
        )
        if t > 0:
            assert_close(starting[t], ending[t - 1], f"{label}.period[{t}].carryover")

        gp = rev[t] - vc[t]
        cohort_net = gp - ret[t] - acq_spend[t]
        ocf = cohort_net - fixed_oh
        tax = ocf * tax_rate if ocf > 0 else Decimal(0)
        fcf = ocf - tax
        dcf = fcf / (one_plus_d ** t)

        tot_rev += rev[t]
        tot_gp += gp
        tot_acq += acq_spend[t]
        cum_cf += fcf
        cum_dcf += dcf
        ledger_ce_npv += cohort_net / (one_plus_d ** t)

        periods_out.append(
            {
                "period": t,
                "starting_active_customers": float(starting[t]),
                "new_customers_acquired": float(new_acq[t]),
                "ending_active_customers": float(ending[t]),
                "churned_customers": float(churned[t]),
                "gross_revenue": float(rev[t]),
                "variable_cost": float(vc[t]),
                "gross_profit": float(gp),
                "retention_spend": float(ret[t]),
                "acquisition_spend": float(acq_spend[t]),
                "fixed_overhead": float(fixed_oh),
                "operating_cash_flow": float(ocf),
                "tax_expense": float(tax),
                "free_cash_flow": float(fcf),
                "discounted_cash_flow": float(dcf),
                "cumulative_cash_flow": float(cum_cf),
                "cumulative_discounted_cash_flow": float(cum_dcf),
            }
        )

    assert_close(ledger_ce_npv, direct_ce_npv, f"{label}.customer_equity_npv")

    # Cross-check operating_npv via npv_checked over the FCF stream.
    fcf_stream = [D(p["free_cash_flow"]) for p in periods_out]
    # Recompute exact Decimal fcf stream for strict 80-digit cross-check.
    exact_fcf = []
    for t in range(n_periods):
        gp = rev[t] - vc[t]
        ocf = gp - ret[t] - acq_spend[t] - fixed_oh
        tax = ocf * tax_rate if ocf > 0 else Decimal(0)
        exact_fcf.append(ocf - tax)
    assert_close(cum_dcf, npv_checked(exact_fcf, d, f"{label}.operating_npv"), f"{label}.op_npv")

    if tg is None:
        tv_pv = Decimal(0)
    else:
        tv_h = exact_fcf[horizon] * (Decimal(1) + tg) / (d - tg)
        tv_pv = tv_h / (one_plus_d ** horizon)

    ev = cum_dcf + tv_pv

    return {
        "periods": periods_out,
        "total_revenue": float(tot_rev),
        "total_gross_profit": float(tot_gp),
        "total_acquisition_spend": float(tot_acq),
        "total_free_cash_flow": float(cum_cf),
        "customer_equity_npv": float(ledger_ce_npv),
        "operating_npv": float(cum_dcf),
        "terminal_value_pv": float(tv_pv),
        "enterprise_value": float(ev),
    }


def unit_economics_dec(
    cohort: dict, horizon: int, discount_rate: Decimal, periods_per_year: int, label: str
) -> dict:
    cac = D(cohort["cac_per_customer"])
    r0 = D(cohort["revenue_per_active"])
    vcr = D(cohort["variable_cost_rate"])
    rc = D(cohort["retention_cost_per_active"])
    gr = D(cohort["revenue_growth_rate"])
    surv = cohort["survival"]
    one_plus_d = Decimal(1) + discount_rate

    gross_ltv = Decimal(0)
    first_year_gm = Decimal(0)
    first_year_len = min(periods_per_year, horizon + 1)
    cfs: list[Decimal] = []

    for age in range(0, horizon + 1):
        s = survival_dec(surv, age)
        arpu = r0 * ((Decimal(1) + gr) ** age)
        rev = s * arpu
        vc = rev * vcr
        gp = rev - vc
        contrib = gp - s * rc
        gross_ltv += contrib / (one_plus_d ** age)
        if age < first_year_len:
            first_year_gm += gp
        cfs.append(contrib - cac if age == 0 else contrib)

    net_ltv = gross_ltv - cac
    assert_close(net_ltv, npv_checked(cfs, discount_rate, f"{label}.net_ltv"), f"{label}.net_ltv")

    ltv_cac = float(gross_ltv / cac) if cac != 0 else None
    pb_u = payback_dec(cfs, None)
    pb_d = payback_dec(cfs, discount_rate)

    nz = [c for c in cfs if c != 0]
    changes = sum(1 for i in range(1, len(nz)) if (nz[i] > 0) != (nz[i - 1] > 0))
    c_irr = float(solve_irr_unique(cfs, f"{label}.cohort_irr")) if changes == 1 else None

    return {
        "gross_ltv": float(gross_ltv),
        "net_ltv": float(net_ltv),
        "ltv_cac_ratio": ltv_cac,
        "cac_payback_periods_undiscounted": float(pb_u) if pb_u is not None else None,
        "cac_payback_periods_discounted": float(pb_d) if pb_d is not None else None,
        "first_year_gross_margin": float(first_year_gm),
        "cohort_irr": c_irr,
    }


def main() -> None:
    # 1. Capital budgeting cases
    capital_budgeting_cases = []

    cb_specs = [
        (
            "conventional_positive_npv",
            [-1000.0, 320.0, 350.0, 380.0, 410.0, 440.0],
            [0.08, 0.12, 0.0, -0.05],
            True,
            [],
        ),
        (
            "conventional_negative_irr",
            [-500.0, 120.0, 130.0, 110.0],
            [0.05, 0.0, -0.10],
            True,
            [],
        ),
        (
            "zero_irr_exact",
            [-250.0, 100.0, 75.0, 75.0],
            [0.0, 0.10],
            True,
            [],
        ),
        (
            "tiny_positive_irr",
            [-1000.0, 500.0005, 500.0005],
            [0.0, 1e-7],
            True,
            [],
        ),
        (
            "high_return_stream",
            [-50.0, 200.0, 300.0, 400.0],
            [0.25, 1.0],
            True,
            [],
        ),
        (
            "financing_loan_stream",
            [1000.0, -300.0, -350.0, -450.0, -200.0],
            [0.05, 0.15],
            True,
            [],
        ),
        (
            "delayed_start_stream",
            [0.0, 0.0, -200.0, 90.0, 90.0, 90.0],
            [0.10, 0.0],
            True,
            [],
        ),
        (
            # For x = 1 + rate, x² NPV = -384(x - 35/32)(x - 43/32).
            # The brackets separate the two positive rates.
            "two_positive_rates_in_separate_brackets",
            [-384.0, 936.0, -564.375],
            [0.031, 0.179, 0.397],
            False,
            [(0.017, 0.219), (0.219, 0.413)],
        ),
        (
            # A third sign change gives three distinct positive rates here.
            # x³ NPV = -1792(x - 67/64)(x - 19/16)(x - 45/32).
            "three_positive_rates_in_separate_brackets",
            [-1792.0, 6524.0, -7858.375, 3132.7734375],
            [0.023, 0.119, 0.293, 0.479],
            False,
            [(0.013, 0.097), (0.097, 0.263), (0.263, 0.487)],
        ),
        (
            "never_payback_discounted",
            [-100.0, 40.0, 40.0, 35.0],
            [0.15, 0.05],
            True,
            [],
        ),
        (
            "exact_payback_boundary",
            [-150.0, 50.0, 100.0, 50.0],
            [0.08],
            True,
            [],
        ),
    ]

    for name, cfs_f, rates, has_unique_irr, brackets in cb_specs:
        cfs_d = [D(x) for x in cfs_f]
        npv_entries = []
        for r in rates:
            rd = D(r)
            v = npv_checked(cfs_d, rd, f"{name}@{r}")
            pb_d = payback_dec(cfs_d, rd)
            pi_val = float(pi_dec(cfs_d, rd, f"{name}@{r}")) if cfs_d[0] < 0 else None
            npv_entries.append(
                {
                    "discount_rate": r,
                    "npv": float(v),
                    "discounted_payback": float(pb_d) if pb_d is not None else None,
                    "profitability_index": pi_val,
                }
            )
        pb_u = payback_dec(cfs_d, None)
        irr_val = float(solve_irr_unique(cfs_d, name)) if has_unique_irr else None
        bracket_entries = []
        for lo, hi in brackets:
            root = solve_irr_bracket(cfs_d, D(lo), D(hi), f"{name}[{lo},{hi}]")
            bracket_entries.append({"lo": lo, "hi": hi, "irr": float(root)})
        capital_budgeting_cases.append(
            {
                "name": name,
                "cash_flows": cfs_f,
                "undiscounted_payback": float(pb_u) if pb_u is not None else None,
                "irr": irr_val,
                "bracketed_irrs": bracket_entries,
                "evaluations": npv_entries,
            }
        )

    # 2. Multi-cohort accounting projection cases
    projection_specs = [
        (
            "existing_plus_future_constant_retention",
            [
                {
                    "acquisition_period": 0,
                    "initial_customers": 500.0,
                    "cac_per_customer": 0.0,
                    "revenue_per_active": 120.0,
                    "variable_cost_rate": 0.25,
                    "retention_cost_per_active": 8.0,
                    "revenue_growth_rate": 0.0,
                    "survival": {"type": "constant_retention", "r": 0.85},
                },
                {
                    "acquisition_period": 0,
                    "initial_customers": 200.0,
                    "cac_per_customer": 180.0,
                    "revenue_per_active": 110.0,
                    "variable_cost_rate": 0.20,
                    "retention_cost_per_active": 10.0,
                    "revenue_growth_rate": 0.04,
                    "survival": {"type": "constant_retention", "r": 0.80},
                },
                {
                    "acquisition_period": 1,
                    "initial_customers": 250.0,
                    "cac_per_customer": 185.0,
                    "revenue_per_active": 110.0,
                    "variable_cost_rate": 0.20,
                    "retention_cost_per_active": 10.0,
                    "revenue_growth_rate": 0.04,
                    "survival": {"type": "constant_retention", "r": 0.80},
                },
                {
                    "acquisition_period": 2,
                    "initial_customers": 300.0,
                    "cac_per_customer": 190.0,
                    "revenue_per_active": 110.0,
                    "variable_cost_rate": 0.20,
                    "retention_cost_per_active": 10.0,
                    "revenue_growth_rate": 0.04,
                    "survival": {"type": "constant_retention", "r": 0.80},
                },
            ],
            {
                "horizon": 6,
                "discount_rate": 0.10,
                "fixed_overhead_per_period": 12000.0,
                "tax_rate": 0.22,
                "terminal_growth_rate": 0.03,
            },
        ),
        (
            "sbg_multi_cohort_cbcv",
            [
                {
                    "acquisition_period": 0,
                    "initial_customers": 1000.0,
                    "cac_per_customer": 0.0,
                    "revenue_per_active": 90.0,
                    "variable_cost_rate": 0.30,
                    "retention_cost_per_active": 5.0,
                    "revenue_growth_rate": 0.02,
                    "survival": {"type": "sbg", "alpha": 0.85, "beta": 1.45},
                },
                {
                    "acquisition_period": 1,
                    "initial_customers": 400.0,
                    "cac_per_customer": 140.0,
                    "revenue_per_active": 95.0,
                    "variable_cost_rate": 0.28,
                    "retention_cost_per_active": 6.0,
                    "revenue_growth_rate": 0.03,
                    "survival": {"type": "sbg", "alpha": 1.5, "beta": 4.5},
                },
                {
                    "acquisition_period": 2,
                    "initial_customers": 450.0,
                    "cac_per_customer": 145.0,
                    "revenue_per_active": 95.0,
                    "variable_cost_rate": 0.28,
                    "retention_cost_per_active": 6.0,
                    "revenue_growth_rate": 0.03,
                    "survival": {"type": "sbg", "alpha": 1.5, "beta": 4.5},
                },
                {
                    "acquisition_period": 3,
                    "initial_customers": 500.0,
                    "cac_per_customer": 150.0,
                    "revenue_per_active": 95.0,
                    "variable_cost_rate": 0.28,
                    "retention_cost_per_active": 6.0,
                    "revenue_growth_rate": 0.03,
                    "survival": {"type": "sbg", "alpha": 1.5, "beta": 4.5},
                },
            ],
            {
                "horizon": 8,
                "discount_rate": 0.12,
                "fixed_overhead_per_period": 5000.0,
                "tax_rate": 0.25,
                "terminal_growth_rate": 0.025,
            },
        ),
        (
            "explicit_curve_zero_overhead",
            [
                {
                    "acquisition_period": 0,
                    "initial_customers": 300.0,
                    "cac_per_customer": 90.0,
                    "revenue_per_active": 80.0,
                    "variable_cost_rate": 0.25,
                    "retention_cost_per_active": 4.0,
                    "revenue_growth_rate": 0.0,
                    "survival": {
                        "type": "explicit_curve",
                        "curve": [1.0, 0.88, 0.79, 0.72, 0.67, 0.63],
                    },
                },
                {
                    "acquisition_period": 2,
                    "initial_customers": 200.0,
                    "cac_per_customer": 95.0,
                    "revenue_per_active": 85.0,
                    "variable_cost_rate": 0.25,
                    "retention_cost_per_active": 4.0,
                    "revenue_growth_rate": 0.05,
                    "survival": {
                        "type": "explicit_curve",
                        "curve": [1.0, 0.90, 0.82, 0.76],
                    },
                },
            ],
            {
                "horizon": 5,
                "discount_rate": 0.09,
                "fixed_overhead_per_period": 0.0,
                "tax_rate": 0.0,
                "terminal_growth_rate": None,
            },
        ),
        (
            "loss_making_early_zero_tax_on_losses",
            [
                {
                    "acquisition_period": 0,
                    "initial_customers": 500.0,
                    "cac_per_customer": 300.0,
                    "revenue_per_active": 100.0,
                    "variable_cost_rate": 0.20,
                    "retention_cost_per_active": 5.0,
                    "revenue_growth_rate": 0.05,
                    "survival": {"type": "constant_retention", "r": 0.90},
                },
                {
                    "acquisition_period": 1,
                    "initial_customers": 400.0,
                    "cac_per_customer": 300.0,
                    "revenue_per_active": 100.0,
                    "variable_cost_rate": 0.20,
                    "retention_cost_per_active": 5.0,
                    "revenue_growth_rate": 0.05,
                    "survival": {"type": "constant_retention", "r": 0.90},
                },
            ],
            {
                "horizon": 5,
                "discount_rate": 0.10,
                "fixed_overhead_per_period": 15000.0,
                "tax_rate": 0.22,
                "terminal_growth_rate": None,
            },
        ),
        (
            "future_cohort_beyond_horizon",
            [
                {
                    "acquisition_period": 0,
                    "initial_customers": 100.0,
                    "cac_per_customer": 50.0,
                    "revenue_per_active": 60.0,
                    "variable_cost_rate": 0.25,
                    "retention_cost_per_active": 5.0,
                    "revenue_growth_rate": 0.0,
                    "survival": {"type": "constant_retention", "r": 0.80},
                },
                {
                    "acquisition_period": 5,
                    "initial_customers": 999.0,
                    "cac_per_customer": 100.0,
                    "revenue_per_active": 200.0,
                    "variable_cost_rate": 0.10,
                    "retention_cost_per_active": 2.0,
                    "revenue_growth_rate": 0.10,
                    "survival": {"type": "constant_retention", "r": 0.95},
                },
            ],
            {
                "horizon": 3,
                "discount_rate": 0.08,
                "fixed_overhead_per_period": 1000.0,
                "tax_rate": 0.20,
                "terminal_growth_rate": None,
            },
        ),
    ]

    projection_cases = []
    for name, cohorts, cfg in projection_specs:
        expected = project_cohorts_dec(cohorts, cfg, name)
        projection_cases.append(
            {
                "name": name,
                "cohorts": cohorts,
                "config": cfg,
                "expected": expected,
            }
        )

    # 3. Unit economics cases
    ue_specs = [
        (
            "saas_monthly_constant_retention",
            {
                "acquisition_period": 0,
                "initial_customers": 250.0,
                "cac_per_customer": 480.0,
                "revenue_per_active": 95.0,
                "variable_cost_rate": 0.20,
                "retention_cost_per_active": 6.0,
                "revenue_growth_rate": 0.005,
                "survival": {"type": "constant_retention", "r": 0.94},
            },
            36,
            0.01,
            12,
        ),
        (
            "sbg_annual_cohort",
            {
                "acquisition_period": 0,
                "initial_customers": 100.0,
                "cac_per_customer": 250.0,
                "revenue_per_active": 140.0,
                "variable_cost_rate": 0.30,
                "retention_cost_per_active": 12.0,
                "revenue_growth_rate": 0.02,
                "survival": {"type": "sbg", "alpha": 1.5, "beta": 4.5},
            },
            10,
            0.10,
            1,
        ),
        (
            "zero_cac_existing_cohort",
            {
                "acquisition_period": 0,
                "initial_customers": 500.0,
                "cac_per_customer": 0.0,
                "revenue_per_active": 100.0,
                "variable_cost_rate": 0.25,
                "retention_cost_per_active": 5.0,
                "revenue_growth_rate": 0.0,
                "survival": {"type": "constant_retention", "r": 0.85},
            },
            6,
            0.10,
            1,
        ),
        (
            "explicit_curve_short_horizon_unrecovered",
            {
                "acquisition_period": 0,
                "initial_customers": 100.0,
                "cac_per_customer": 300.0,
                "revenue_per_active": 100.0,
                "variable_cost_rate": 0.35,
                "retention_cost_per_active": 10.0,
                "revenue_growth_rate": -0.05,
                "survival": {"type": "explicit_curve", "curve": [1.0, 0.80, 0.65]},
            },
            2,
            0.08,
            4,
        ),
    ]

    unit_economics_cases = []
    for name, cohort, horizon, d, ppy in ue_specs:
        expected = unit_economics_dec(cohort, horizon, D(d), ppy, name)
        unit_economics_cases.append(
            {
                "name": name,
                "cohort": cohort,
                "horizon": horizon,
                "discount_rate": d,
                "periods_per_year": ppy,
                "expected": expected,
            }
        )

    payload = {
        "module": "projections",
        "precision_digits": 80,
        "capital_budgeting": capital_budgeting_cases,
        "projections": projection_cases,
        "unit_economics": unit_economics_cases,
    }

    repo_root = Path(__file__).resolve().parents[3]
    out_path = repo_root / "tests" / "fixtures" / "projections_keys.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path.relative_to(repo_root)} "
        f"({len(capital_budgeting_cases)} capital-budgeting, "
        f"{len(projection_cases)} projection, "
        f"{len(unit_economics_cases)} unit-economics cases)"
    )


if __name__ == "__main__":
    main()
