#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent 60-digit dual-route answer-key generator for `src/clv_extended.rs`.

Computes high-precision reference values for every kernel in
`marketing::clv_extended`, with the cross-checks listed under each item and
after the list:

  1. Effective per-period and continuous discount-rate conversions
     (Route 1: 70-digit mpmath; Route 2: 80-digit Decimal).
  2. Time-varying schedule CLV with BeginningOfPeriod / EndOfPeriod timing and
     optional Perpetuity terminal value
     (Route 1: exact Fraction; Route 2: 80-digit Decimal).
  3. Growing-margin CLV (finite & infinite horizon, near-one ratio stress cases)
     and exact analytical partial derivatives and elasticities
     (Route 1: 70-digit mpmath closed form; Route 2: 80-digit Decimal direct sum
     + 80-digit central finite differences with step h = 1e-25).
  4. BG/NBD finite discrete-period DERT, continuous infinite-horizon DERT, and
     combined BG/NBD + Gamma-Gamma residual CLV (including x == 0 fallbacks)
     (Continuous Route 1: Laplace integral int_0^inf e^{-u} E[X(u/delta)] du
     via 2F1; Continuous Route 2: exact Beta-Gamma posterior mixture integral
     using exp(z) * E_{r+x+1}(z)).
  5. Pareto/NBD finite discrete-period DERT, continuous infinite-horizon DERT,
     and combined Pareto/NBD + Gamma-Gamma residual CLV
     (Continuous Route 1: closed-form exp(z) * E_s(z); Continuous Route 2:
     Laplace integral int_0^inf e^{-u} E[X(u/delta)] du).
  6. BG/CNBD-k finite discrete-period DERT and combined BG/CNBD-k + Gamma-Gamma
     residual CLV (k = 1, 2, 3, including x == 0 fallbacks)
     (Route 1: positive Negative-Binomial mixture series; Route 2: 1D Beta
     integral by quadrature via k-th roots of unity Erlang-k filter, compared
     at t = 1 and t = H only).
  7. BG/BB finite and infinite DERT and combined BG/BB + Gamma-Gamma residual CLV
     (Route 1: 2F1 closed form / direct sum; Route 2: explicit series / Abel sum).
  8. sBG contractual CLV across all four valuation points, cohort value, and
     time-varying cohort cash-flow schedules
     (Route 1: 2F1 closed form; Route 2: direct survival-series summation, or a
     Beta integral by quadrature when d = 0).

The routes must agree within tolerances from 1e-20 to 1e-45 that each check
names, relative to the larger of the value and 1. The finite discrete-period
DERTs of items 4 to 7 add the same per-period expected purchases in two ways
(period by period and Abel summation), so they check the summation, not the
expected purchases themselves. P(alive), the
expected purchases of items 4 and 5, the Gamma-Gamma expected spend and the
product that forms each residual CLV are computed by one formula each.

Primary sources:
  - S. Gupta and D. R. Lehmann (2003), "Customers as Assets",
    Journal of Interactive Marketing 17(1), 9-24.
  - S. Gupta, D. R. Lehmann, and J. A. Stuart (2004), "Valuing Customers",
    Journal of Marketing Research 41(1), 7-18.
  - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "'Counting Your
    Customers' the Easy Way: An Alternative to the Pareto/NBD Model",
    Marketing Science 24(2), 275-284.
  - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "RFM and CLV: Using
    Iso-Value Curves for Customer Base Analysis", Journal of Marketing Research
    42(4), 415-430.
  - P. S. Fader and B. G. S. Hardie (2007), "How to Project Customer Retention",
    Journal of Interactive Marketing 21(1), 76-90.
  - P. S. Fader and B. G. S. Hardie (2010), "Customer-Base Valuation in a
    Contractual Setting: The Perils of Ignoring Heterogeneity",
    Marketing Science 29(1), 85-93.
  - P. S. Fader, B. G. S. Hardie, and J. Shang (2010), "Customer-Base Analysis
    in a Discrete-Time Noncontractual Setting", Marketing Science 29(6),
    1086-1108.
  - T. Reutterer, M. Platzer, and N. Schröder (2021), "Leveraging Purchase
    Regularity for Predicting Customer Behavior the Easy Way",
    International Journal of Research in Marketing 38(1), 194-215.

Usage:
    python3 tools/reference/clv_extended/generate_keys.py

Writes tests/fixtures/clv_extended_keys.json with no machine-local paths or
identifiers.
"""

from __future__ import annotations

import decimal
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import mpmath as mp

mp.mp.dps = 45
decimal.getcontext().prec = 65


def mpf(x: str | int | float) -> mp.mpf:
    return mp.mpf(str(x))


def dec(x: str | int | float | Fraction | Decimal) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(str(x))


def assert_close_mp(a: mp.mpf, b: mp.mpf, tol: str, label: str) -> None:
    scale = max(abs(a), abs(b), mp.mpf(1))
    err = abs(a - b)
    if err > mp.mpf(tol) * scale:
        raise AssertionError(
            f"Dual-route mismatch for {label}: r1={mp.nstr(a, 30)}, r2={mp.nstr(b, 30)}, err={mp.nstr(err, 10)}"
        )


def assert_close_dec(a: Decimal, b: Decimal, tol: str, label: str) -> None:
    scale = max(abs(a), abs(b), Decimal(1))
    err = abs(a - b)
    if err > Decimal(tol) * scale:
        raise AssertionError(f"Dual-route mismatch for {label}: r1={a}, r2={b}, err={err}")


# ---------------------------------------------------------------------------
# 1. Rate conversions
# ---------------------------------------------------------------------------


def build_rate_conversions() -> list[dict]:
    cases = [
        ("annual_10pct_monthly", "0.10", 12),
        ("annual_12pct_quarterly", "0.12", 4),
        ("annual_15pct_weekly", "0.15", 52),
        ("annual_8pct_daily", "0.08", 365),
        ("tiny_1e-6_monthly", "1e-6", 12),
        ("tiny_1e-9_daily", "1e-9", 365),
        ("negative_5pct_monthly", "-0.05", 12),
        ("zero_rate_monthly", "0.0", 12),
    ]
    out = []
    for name, a_s, m in cases:
        a_mp = mpf(a_s)
        m_mp = mp.mpf(m)
        eff_r1 = mp.expm1(mp.log1p(a_mp) / m_mp)
        cont_r1 = mp.log1p(a_mp) / m_mp

        a_d = dec(a_s)
        m_d = Decimal(m)
        eff_r2 = (Decimal(1) + a_d) ** (Decimal(1) / m_d) - Decimal(1)
        cont_r2 = (Decimal(1) + a_d).ln() / m_d

        assert_close_mp(eff_r1, mpf(str(eff_r2)), "1e-35", f"rate.eff.{name}")
        assert_close_mp(cont_r1, mpf(str(cont_r2)), "1e-35", f"rate.cont.{name}")
        out.append(
            {
                "name": name,
                "annual_rate": float(a_mp),
                "periods_per_year": m,
                "effective_period_rate": float(eff_r1),
                "continuous_rate": float(cont_r1),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 2. Schedule CLV (Route 1: exact Fraction, Route 2: 80-digit Decimal)
# ---------------------------------------------------------------------------


def eval_schedule_frac(periods: list[dict], acq: str, timing: str, terminal: dict | None) -> dict:
    s = Fraction(1)
    df = Fraction(1)
    cum = Fraction(0)
    rows = []
    for idx, p in enumerate(periods):
        m = Fraction(p["margin"])
        r = Fraction(p["retention"])
        c = Fraction(p["retention_cost"])
        d = Fraction(p["discount_rate"])
        if timing == "BeginningOfPeriod":
            per = idx
            s_cur, df_cur = s, df
            s = s * r
            df = df / (Fraction(1) + d)
        else:
            per = idx + 1
            s = s * r
            df = df / (Fraction(1) + d)
            s_cur, df_cur = s, df
        exp_net = s_cur * (m - c)
        disc = df_cur * exp_net
        cum += disc
        rows.append(
            {
                "period": per,
                "survival_probability": s_cur,
                "discount_factor": df_cur,
                "expected_net_cashflow": exp_net,
                "discounted_expected_cashflow": disc,
                "cumulative_gross_clv": cum,
            }
        )
    finite_gross = cum
    term_val = Fraction(0)
    if terminal is not None:
        r = Fraction(terminal["retention"])
        m = Fraction(terminal["margin"])
        c = Fraction(terminal["retention_cost"])
        d = Fraction(terminal["discount_rate"])
        g = Fraction(terminal["growth_rate"])
        qm = r * (Fraction(1) + g) / (Fraction(1) + d)
        qc = r / (Fraction(1) + d)
        if timing == "BeginningOfPeriod":
            fm = Fraction(1) / (Fraction(1) - qm)
            fc = Fraction(1) / (Fraction(1) - qc)
        else:
            fm = qm / (Fraction(1) - qm)
            fc = qc / (Fraction(1) - qc)
        term_val = s * df * (m * fm - c * fc)
    gross = finite_gross + term_val
    net = gross - Fraction(acq)
    return {
        "rows": rows,
        "finite_gross_clv": finite_gross,
        "terminal_value": term_val,
        "gross_clv": gross,
        "net_clv": net,
        "ending_survival": s,
        "ending_discount_factor": df,
    }


def eval_schedule_dec(periods: list[dict], acq: str, timing: str, terminal: dict | None) -> dict:
    s = Decimal(1)
    df = Decimal(1)
    cum = Decimal(0)
    rows = []
    for idx, p in enumerate(periods):
        m = dec(p["margin"])
        r = dec(p["retention"])
        c = dec(p["retention_cost"])
        d = dec(p["discount_rate"])
        if timing == "BeginningOfPeriod":
            per = idx
            s_cur, df_cur = s, df
            s = s * r
            df = df / (Decimal(1) + d)
        else:
            per = idx + 1
            s = s * r
            df = df / (Decimal(1) + d)
            s_cur, df_cur = s, df
        exp_net = s_cur * (m - c)
        disc = df_cur * exp_net
        cum += disc
        rows.append(
            {
                "period": per,
                "survival_probability": s_cur,
                "discount_factor": df_cur,
                "expected_net_cashflow": exp_net,
                "discounted_expected_cashflow": disc,
                "cumulative_gross_clv": cum,
            }
        )
    finite_gross = cum
    term_val = Decimal(0)
    if terminal is not None:
        r = dec(terminal["retention"])
        m = dec(terminal["margin"])
        c = dec(terminal["retention_cost"])
        d = dec(terminal["discount_rate"])
        g = dec(terminal["growth_rate"])
        qm = r * (Decimal(1) + g) / (Decimal(1) + d)
        qc = r / (Decimal(1) + d)
        if timing == "BeginningOfPeriod":
            fm = Decimal(1) / (Decimal(1) - qm)
            fc = Decimal(1) / (Decimal(1) - qc)
        else:
            fm = qm / (Decimal(1) - qm)
            fc = qc / (Decimal(1) - qc)
        term_val = s * df * (m * fm - c * fc)
    gross = finite_gross + term_val
    net = gross - dec(acq)
    return {
        "rows": rows,
        "finite_gross_clv": finite_gross,
        "terminal_value": term_val,
        "gross_clv": gross,
        "net_clv": net,
        "ending_survival": s,
        "ending_discount_factor": df,
    }


def build_schedule_cases() -> list[dict]:
    specs = [
        {
            "name": "varying_end_of_period_finite",
            "timing": "EndOfPeriod",
            "acquisition_cost": "120",
            "periods": [
                {"margin": "60", "retention": "0.70", "retention_cost": "10", "discount_rate": "0.10"},
                {"margin": "80", "retention": "0.80", "retention_cost": "12", "discount_rate": "0.10"},
                {"margin": "100", "retention": "0.85", "retention_cost": "12", "discount_rate": "0.12"},
                {"margin": "110", "retention": "0.90", "retention_cost": "15", "discount_rate": "0.12"},
            ],
            "terminal": None,
        },
        {
            "name": "varying_beginning_negative_initial_margin",
            "timing": "BeginningOfPeriod",
            "acquisition_cost": "50",
            "periods": [
                {"margin": "-20", "retention": "0.75", "retention_cost": "5", "discount_rate": "0.08"},
                {"margin": "90", "retention": "0.85", "retention_cost": "10", "discount_rate": "0.08"},
                {"margin": "130", "retention": "0.90", "retention_cost": "10", "discount_rate": "0.09"},
            ],
            "terminal": None,
        },
        {
            "name": "ramp_plus_perpetuity_end_of_period",
            "timing": "EndOfPeriod",
            "acquisition_cost": "200",
            "periods": [
                {"margin": "50", "retention": "0.65", "retention_cost": "8", "discount_rate": "0.10"},
                {"margin": "90", "retention": "0.78", "retention_cost": "10", "discount_rate": "0.10"},
                {"margin": "120", "retention": "0.85", "retention_cost": "10", "discount_rate": "0.10"},
            ],
            "terminal": {
                "retention": "0.88",
                "margin": "120",
                "retention_cost": "10",
                "discount_rate": "0.10",
                "growth_rate": "0.03",
            },
        },
        {
            "name": "ramp_plus_perpetuity_beginning_of_period",
            "timing": "BeginningOfPeriod",
            "acquisition_cost": "150",
            "periods": [
                {"margin": "40", "retention": "0.70", "retention_cost": "5", "discount_rate": "0.09"},
                {"margin": "85", "retention": "0.82", "retention_cost": "8", "discount_rate": "0.09"},
            ],
            "terminal": {
                "retention": "0.86",
                "margin": "110",
                "retention_cost": "8",
                "discount_rate": "0.09",
                "growth_rate": "0.025",
            },
        },
    ]

    out = []
    for sp in specs:
        r1 = eval_schedule_frac(sp["periods"], sp["acquisition_cost"], sp["timing"], sp["terminal"])
        r2 = eval_schedule_dec(sp["periods"], sp["acquisition_cost"], sp["timing"], sp["terminal"])
        for k in [
            "finite_gross_clv",
            "terminal_value",
            "gross_clv",
            "net_clv",
            "ending_survival",
            "ending_discount_factor",
        ]:
            assert_close_dec(dec(r1[k]), r2[k], "1e-45", f"schedule.{sp['name']}.{k}")
        for i, (row1, row2) in enumerate(zip(r1["rows"], r2["rows"])):
            for rk in [
                "survival_probability",
                "discount_factor",
                "expected_net_cashflow",
                "discounted_expected_cashflow",
                "cumulative_gross_clv",
            ]:
                assert_close_dec(dec(row1[rk]), row2[rk], "1e-45", f"schedule.{sp['name']}[{i}].{rk}")

        out.append(
            {
                "name": sp["name"],
                "timing": sp["timing"],
                "acquisition_cost": float(Fraction(sp["acquisition_cost"])),
                "periods": [
                    {k: float(Fraction(v)) for k, v in p.items()} for p in sp["periods"]
                ],
                "terminal": (
                    {k: float(Fraction(v)) for k, v in sp["terminal"].items()}
                    if sp["terminal"] is not None
                    else None
                ),
                "expected": {
                    "periods": [
                        {
                            "period": row["period"],
                            "survival_probability": float(row["survival_probability"]),
                            "discount_factor": float(row["discount_factor"]),
                            "expected_net_cashflow": float(row["expected_net_cashflow"]),
                            "discounted_expected_cashflow": float(
                                row["discounted_expected_cashflow"]
                            ),
                            "cumulative_gross_clv": float(row["cumulative_gross_clv"]),
                        }
                        for row in r1["rows"]
                    ],
                    "finite_gross_clv": float(r1["finite_gross_clv"]),
                    "terminal_value": float(r1["terminal_value"]),
                    "gross_clv": float(r1["gross_clv"]),
                    "net_clv": float(r1["net_clv"]),
                    "ending_survival": float(r1["ending_survival"]),
                    "ending_discount_factor": float(r1["ending_discount_factor"]),
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# 3. Growing-margin CLV and exact elasticities
# ---------------------------------------------------------------------------


def geom_mp(q: mp.mpf, timing: str, horizon: int | None) -> tuple[mp.mpf, mp.mpf]:
    if horizon is None:
        one_m_q = mp.mpf(1) - q
        f = (mp.mpf(1) if timing == "BeginningOfPeriod" else q) / one_m_q
        df = mp.mpf(1) / (one_m_q * one_m_q)
        return f, df
    if horizon == 0:
        return mp.mpf(0), mp.mpf(0)
    if timing == "BeginningOfPeriod":
        f = mp.fsum(q**t for t in range(horizon))
        df = mp.fsum(t * q ** (t - 1) for t in range(1, horizon))
        return f, df
    f = mp.fsum(q**t for t in range(1, horizon + 1))
    df = mp.fsum(t * q ** (t - 1) for t in range(1, horizon + 1))
    return f, df


def growing_clv_dec(
    m0: Decimal, r: Decimal, g: Decimal, d: Decimal, c: Decimal, acq: Decimal, timing: str, horizon: int | None
) -> Decimal:
    qm = r * (Decimal(1) + g) / (Decimal(1) + d)
    qc = r / (Decimal(1) + d)
    if horizon is None:
        fm = (Decimal(1) if timing == "BeginningOfPeriod" else qm) / (Decimal(1) - qm)
        fc = (Decimal(1) if timing == "BeginningOfPeriod" else qc) / (Decimal(1) - qc)
    else:
        if timing == "BeginningOfPeriod":
            fm = sum((qm**t for t in range(horizon)), Decimal(0))
            fc = sum((qc**t for t in range(horizon)), Decimal(0))
        else:
            fm = sum((qm**t for t in range(1, horizon + 1)), Decimal(0))
            fc = sum((qc**t for t in range(1, horizon + 1)), Decimal(0))
    return m0 * fm - c * fc - acq


def build_growing_margin_cases() -> list[dict]:
    specs = [
        {
            # The margin grows but the retention cost stays fixed. Their separate
            # end-of-period sums are 151.38 and 21.75 before the acquisition cost.
            "name": "infinite_end_with_growth_and_costs",
            "initial_margin": "69.22",
            "retention": "0.725",
            "growth_rate": "0.044",
            "discount_rate": "0.103",
            "retention_cost": "11.34",
            "acquisition_cost": "58.79",
            "timing": "EndOfPeriod",
            "horizon": None,
        },
        {
            "name": "infinite_beginning_negative_growth",
            "initial_margin": "150",
            "retention": "0.85",
            "growth_rate": "-0.04",
            "discount_rate": "0.08",
            "retention_cost": "10",
            "acquisition_cost": "100",
            "timing": "BeginningOfPeriod",
            "horizon": None,
        },
        {
            "name": "infinite_end_zero_growth_classical",
            "initial_margin": "64",
            "retention": "0.81",
            "growth_rate": "0",
            "discount_rate": "0.08",
            "retention_cost": "0",
            "acquisition_cost": "0",
            "timing": "EndOfPeriod",
            "horizon": None,
        },
        {
            "name": "finite_end_standard",
            "initial_margin": "120",
            "retention": "0.82",
            "growth_rate": "0.04",
            "discount_rate": "0.10",
            "retention_cost": "15",
            "acquisition_cost": "80",
            "timing": "EndOfPeriod",
            "horizon": 10,
        },
        {
            "name": "finite_beginning_divergent_ratio_gt_one",
            "initial_margin": "50",
            "retention": "0.95",
            "growth_rate": "0.20",
            "discount_rate": "0.05",
            "retention_cost": "5",
            "acquisition_cost": "40",
            "timing": "BeginningOfPeriod",
            "horizon": 8,
        },
        {
            "name": "finite_end_exact_unit_ratio",
            "initial_margin": "80",
            "retention": "0.80",
            "growth_rate": "0.35",
            "discount_rate": "0.08",
            "retention_cost": "6",
            "acquisition_cost": "30",
            "timing": "EndOfPeriod",
            "horizon": 15,
        },
        {
            "name": "finite_end_near_one_ratio_plus_1e-10",
            "initial_margin": "100",
            "retention": "0.80",
            "growth_rate": "0.350000000135",
            "discount_rate": "0.08",
            "retention_cost": "5",
            "acquisition_cost": "25",
            "timing": "EndOfPeriod",
            "horizon": 60,
        },
        {
            "name": "finite_beginning_near_one_ratio_minus_1e-10",
            "initial_margin": "100",
            "retention": "0.80",
            "growth_rate": "0.349999999865",
            "discount_rate": "0.08",
            "retention_cost": "5",
            "acquisition_cost": "25",
            "timing": "BeginningOfPeriod",
            "horizon": 60,
        },
    ]

    out = []
    h_fd = Decimal("1e-25")
    for sp in specs:
        m0 = mpf(sp["initial_margin"])
        r = mpf(sp["retention"])
        g = mpf(sp["growth_rate"])
        d = mpf(sp["discount_rate"])
        c = mpf(sp["retention_cost"])
        acq = mpf(sp["acquisition_cost"])
        timing = sp["timing"]
        horizon = sp["horizon"]

        qm = r * (1 + g) / (1 + d)
        qc = r / (1 + d)
        fm, dfm = geom_mp(qm, timing, horizon)
        fc, dfc = geom_mp(qc, timing, horizon)
        margin_pv = m0 * fm
        ret_cost_pv = c * fc
        gross = margin_pv - ret_cost_pv
        net = gross - acq

        d_m = fm
        d_r = m0 * dfm * (1 + g) / (1 + d) - c * dfc / (1 + d)
        d_d = -m0 * dfm * r * (1 + g) / (1 + d) ** 2 + c * dfc * r / (1 + d) ** 2
        d_g = m0 * dfm * r / (1 + d)
        d_c = -fc
        d_a = mp.mpf(-1)

        # Route 2: 80-digit Decimal direct sum + central finite differences with h = 1e-25.
        m0_d, r_d, g_d, d_d_val, c_d, acq_d = (
            dec(sp["initial_margin"]),
            dec(sp["retention"]),
            dec(sp["growth_rate"]),
            dec(sp["discount_rate"]),
            dec(sp["retention_cost"]),
            dec(sp["acquisition_cost"]),
        )
        net_r2 = growing_clv_dec(m0_d, r_d, g_d, d_d_val, c_d, acq_d, timing, horizon)
        assert_close_mp(net, mpf(str(net_r2)), "1e-35", f"growing.{sp['name']}.net")

        fd_m = (
            growing_clv_dec(m0_d + h_fd, r_d, g_d, d_d_val, c_d, acq_d, timing, horizon)
            - growing_clv_dec(m0_d - h_fd, r_d, g_d, d_d_val, c_d, acq_d, timing, horizon)
        ) / (2 * h_fd)
        fd_r = (
            growing_clv_dec(m0_d, r_d + h_fd, g_d, d_d_val, c_d, acq_d, timing, horizon)
            - growing_clv_dec(m0_d, r_d - h_fd, g_d, d_d_val, c_d, acq_d, timing, horizon)
        ) / (2 * h_fd)
        fd_d = (
            growing_clv_dec(m0_d, r_d, g_d, d_d_val + h_fd, c_d, acq_d, timing, horizon)
            - growing_clv_dec(m0_d, r_d, g_d, d_d_val - h_fd, c_d, acq_d, timing, horizon)
        ) / (2 * h_fd)
        fd_g = (
            growing_clv_dec(m0_d, r_d, g_d + h_fd, d_d_val, c_d, acq_d, timing, horizon)
            - growing_clv_dec(m0_d, r_d, g_d - h_fd, d_d_val, c_d, acq_d, timing, horizon)
        ) / (2 * h_fd)
        fd_c = (
            growing_clv_dec(m0_d, r_d, g_d, d_d_val, c_d + h_fd, acq_d, timing, horizon)
            - growing_clv_dec(m0_d, r_d, g_d, d_d_val, c_d - h_fd, acq_d, timing, horizon)
        ) / (2 * h_fd)

        assert_close_mp(d_m, mpf(str(fd_m)), "1e-20", f"growing.{sp['name']}.d_m")
        assert_close_mp(d_r, mpf(str(fd_r)), "1e-20", f"growing.{sp['name']}.d_r")
        assert_close_mp(d_d, mpf(str(fd_d)), "1e-20", f"growing.{sp['name']}.d_d")
        assert_close_mp(d_g, mpf(str(fd_g)), "1e-20", f"growing.{sp['name']}.d_g")
        assert_close_mp(d_c, mpf(str(fd_c)), "1e-20", f"growing.{sp['name']}.d_c")

        out.append(
            {
                "name": sp["name"],
                "spec": {
                    "initial_margin": float(m0),
                    "retention": float(r),
                    "growth_rate": float(g),
                    "discount_rate": float(d),
                    "retention_cost": float(c),
                    "acquisition_cost": float(acq),
                    "timing": timing,
                    "horizon": horizon,
                },
                "expected_clv": {
                    "margin_pv": float(margin_pv),
                    "retention_cost_pv": float(ret_cost_pv),
                    "gross_clv": float(gross),
                    "net_clv": float(net),
                    "margin_ratio": float(qm),
                },
                "expected_elasticities": {
                    "net_clv": float(net),
                    "gross_clv": float(gross),
                    "d_margin": float(d_m),
                    "d_retention": float(d_r),
                    "d_discount": float(d_d),
                    "d_growth": float(d_g),
                    "d_retention_cost": float(d_c),
                    "d_acquisition_cost": float(d_a),
                    "margin_elasticity": float((m0 / net) * d_m),
                    "retention_elasticity": float((r / net) * d_r),
                    "discount_elasticity": float((d / net) * d_d),
                    "growth_elasticity": float((g / net) * d_g),
                    "retention_cost_elasticity": float((c / net) * d_c),
                    "acquisition_cost_elasticity": float((-acq / net)),
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# Gamma-Gamma spend helper (60-digit)
# ---------------------------------------------------------------------------


def gamma_gamma_spend_mp(gg: dict, x: int, obs_mean: str | None, fallback: dict) -> tuple[mp.mpf, str]:
    p = mpf(gg["p"])
    q = mpf(gg["q"])
    v = mpf(gg["v"])
    if x == 0:
        if fallback["kind"] == "PriorMean":
            return p * v / (q - 1), "GammaGammaPriorFallback"
        return mpf(fallback["value"]), "CallerFallback"
    assert obs_mean is not None
    m = mpf(obs_mean)
    return p * (v + x * m) / (p * x + q - 1), "GammaGammaConditional"


# ---------------------------------------------------------------------------
# 4. BG/NBD discrete & continuous DERT + Gamma-Gamma CLV
# ---------------------------------------------------------------------------


def bgnbd_p_alive_mp(r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, tx: mp.mpf, T: mp.mpf) -> mp.mpf:
    if x == 0:
        return mp.mpf(1)
    ratio = (a / (b + x - 1)) * ((alpha + T) / (alpha + tx)) ** (r + x)
    return mp.mpf(1) / (1 + ratio)


def exp_scaled_expint(nu: mp.mpf, z: mp.mpf) -> mp.mpf:
    """Computes exp(z) * E_nu(z) to working precision rapidly for all z > 0."""
    if z >= mp.mpf(2):
        # Continued fraction (DLMF 8.19.17, even contraction) via modified Lentz's algorithm.
        tiny = mp.mpf("1e-60")
        b0 = z + nu
        f = b0 if b0 != 0 else tiny
        c = f
        d = mp.mpf(0)
        for k in range(1, 300):
            a_k = -mp.mpf(k) * (nu + k - 1)
            b_k = z + nu + 2 * k
            d = b_k + a_k * d
            if abs(d) < tiny:
                d = tiny
            c = b_k + a_k / c
            if abs(c) < tiny:
                c = tiny
            d = mp.mpf(1) / d
            delta = c * d
            f *= delta
            if abs(delta - 1) < mp.mpf("1e-42"):
                break
        return mp.mpf(1) / f
    return mp.exp(z) * mp.expint(nu, z)


def bgnbd_expected_purchases_mp(
    r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, tx: mp.mpf, T: mp.mpf, t: mp.mpf
) -> mp.mpf:
    if t == 0:
        return mp.mpf(0)
    alive = bgnbd_p_alive_mp(r, alpha, a, b, x, tx, T)
    z = t / (alpha + T + t)
    if abs(a - 1) < mp.mpf("1e-12"):
        # Symmetric limit a = 1 +- h at elevated precision using fast analytic-continuation 2F1:
        # truncation error O(h^2) ~ 1e-44, cancellation 22 digits out of 75 -> > 45 exact digits.
        with mp.workdps(75):
            r_, alpha_, b_, T_, t_ = mp.mpf(r), mp.mpf(alpha), mp.mpf(b), mp.mpf(T), mp.mpf(t)
            z_ = t_ / (alpha_ + T_ + t_)
            base_pow = ((alpha_ + T_) / (alpha_ + T_ + t_)) ** (r_ + x)
            h = mp.mpf("1e-22")

            def f_a(a_val: mp.mpf) -> mp.mpf:
                return ((a_val + b_ + x - 1) / (a_val - 1)) * (
                    1 - base_pow * mp.hyp2f1(r_ + x, b_ + x, a_val + b_ + x - 1, z_)
                )

            e_active = (f_a(1 + h) + f_a(1 - h)) / 2
        return alive * mp.mpf(e_active)
    h21 = mp.hyp2f1(r + x, b + x, a + b + x - 1, z)
    e_active = ((a + b + x - 1) / (a - 1)) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * h21)
    return alive * e_active


def bgnbd_dert_continuous_route1(
    r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, tx: mp.mpf, T: mp.mpf, delta: mp.mpf
) -> mp.mpf:
    # Laplace integral: int_0^inf e^{-u} E[X(u / delta)] du.
    pts = [mp.mpf(0), mp.mpf("0.5"), mp.mpf(5), mp.mpf(30), mp.inf]
    return mp.quad(
        lambda u: mp.exp(-u) * bgnbd_expected_purchases_mp(r, alpha, a, b, x, tx, T, u / delta),
        pts,
        maxdegree=6,
    )


def bgnbd_dert_continuous_route2(
    r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, tx: mp.mpf, T: mp.mpf, delta: mp.mpf
) -> mp.mpf:
    # Exact posterior Beta-Gamma mixture:
    # DERT = P(alive) * (r + x) / B(a, b + x) * int_0^1 p^{a-2} (1 - p)^{b+x-1} exp(z) E_{r+x+1}(z) dp,
    # where z = (alpha + T) * delta / p.
    alive = bgnbd_p_alive_mp(r, alpha, a, b, x, tx, T)
    k = r + x
    A_delta = (alpha + T) * delta
    bx = b + x
    inv_beta = mp.mpf(1) / mp.beta(a, bx)

    def integrand(p_val: mp.mpf) -> mp.mpf:
        if p_val <= 0 or p_val >= 1:
            return mp.mpf(0)
        z = A_delta / p_val
        scaled = exp_scaled_expint(k + 1, z)
        return (p_val ** (a - 2)) * ((1 - p_val) ** (bx - 1)) * scaled

    integral = mp.quad(integrand, [0, mp.mpf("0.05"), mp.mpf("0.5"), 1], maxdegree=6)
    return alive * k * inv_beta * integral


def discrete_dert_dual(expected_fn, d: mp.mpf, H: int, label: str) -> mp.mpf:
    vals = [mp.mpf(0)] + [expected_fn(t) for t in range(1, H + 1)]
    # Route 1: direct incremental sum sum_{t=1}^H (1+d)^{-t} (E(t) - E(t-1)).
    r1 = mp.fsum((1 + d) ** (-t) * (vals[t] - vals[t - 1]) for t in range(1, H + 1))
    # Route 2: Abel summation (1+d)^{-H} E(H) + (d/(1+d)) sum_{t=1}^{H-1} (1+d)^{-t} E(t).
    r2 = (1 + d) ** (-H) * vals[H] + (d / (1 + d)) * mp.fsum(
        (1 + d) ** (-t) * vals[t] for t in range(1, H)
    )
    assert_close_mp(r1, r2, "1e-35", label)
    return r1


def build_bgnbd_cases() -> list[dict]:
    gg = {"p": "4.2", "q": "3.5", "v": "18.0"}
    specs = [
        {
            "name": "discrete_standard_repeat",
            "params": {"r": "0.35", "alpha": "5.25", "a": "0.72", "b": "2.65"},
            "history": {"x": 3, "tx": "12.0", "T": "20.0"},
            "horizon": {"kind": "DiscreteFinite", "rate_per_period": "0.01", "periods": 12},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": "42.5", "profit_margin": "0.35", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "discrete_zero_repeat_prior_fallback",
            "params": {"r": "0.8", "alpha": "7.5", "a": "1.6", "b": "3.2"},
            "history": {"x": 0, "tx": "0.0", "T": "10.0"},
            "horizon": {"kind": "DiscreteFinite", "rate_per_period": "0.02", "periods": 12},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": None, "profit_margin": "0.30", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "discrete_zero_repeat_fixed_fallback",
            "params": {"r": "0.8", "alpha": "7.5", "a": "1.6", "b": "3.2"},
            "history": {"x": 0, "tx": "0.0", "T": "10.0"},
            "horizon": {"kind": "DiscreteFinite", "rate_per_period": "0.02", "periods": 12},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": None, "profit_margin": "0.30", "fallback": {"kind": "FixedSpend", "value": "55.0"}},
        },
        {
            "name": "continuous_a_lt_1_synthetic_regime",
            "params": {"r": "0.35", "alpha": "5.25", "a": "0.72", "b": "2.65"},
            "history": {"x": 3, "tx": "12.0", "T": "20.0"},
            "horizon": {"kind": "ContinuousInfinite", "continuous_rate": "0.01"},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": "42.5", "profit_margin": "0.35", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "continuous_a_eq_1_boundary",
            "params": {"r": "0.9", "alpha": "6.0", "a": "1.0", "b": "2.5"},
            "history": {"x": 4, "tx": "9.0", "T": "14.0"},
            "horizon": {"kind": "ContinuousInfinite", "continuous_rate": "0.02"},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": "30.0", "profit_margin": "0.40", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "continuous_a_gt_1_zero_repeat",
            "params": {"r": "0.8", "alpha": "7.5", "a": "1.6", "b": "3.2"},
            "history": {"x": 0, "tx": "0.0", "T": "10.0"},
            "horizon": {"kind": "ContinuousInfinite", "continuous_rate": "0.005"},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": None, "profit_margin": "0.25", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "continuous_high_frequency_fast_discount",
            "params": {"r": "1.2", "alpha": "5.0", "a": "1.4", "b": "4.0"},
            "history": {"x": 12, "tx": "18.0", "T": "20.0"},
            "horizon": {"kind": "ContinuousInfinite", "continuous_rate": "0.15"},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": "65.0", "profit_margin": "0.28", "fallback": {"kind": "PriorMean"}},
        },
    ]

    out = []
    for sp in specs:
        p = {k: mpf(v) for k, v in sp["params"].items()}
        h = sp["history"]
        x, tx, T = h["x"], mpf(h["tx"]), mpf(h["T"])
        hor = sp["horizon"]
        if hor["kind"] == "DiscreteFinite":
            d = mpf(hor["rate_per_period"])
            H = hor["periods"]
            dert = discrete_dert_dual(
                lambda t: bgnbd_expected_purchases_mp(p["r"], p["alpha"], p["a"], p["b"], x, tx, T, mp.mpf(t)),
                d,
                H,
                f"bgnbd.disc.{sp['name']}",
            )
        else:
            delta = mpf(hor["continuous_rate"])
            r1 = bgnbd_dert_continuous_route1(p["r"], p["alpha"], p["a"], p["b"], x, tx, T, delta)
            r2 = bgnbd_dert_continuous_route2(p["r"], p["alpha"], p["a"], p["b"], x, tx, T, delta)
            assert_close_mp(r1, r2, "1e-25", f"bgnbd.cont.{sp['name']}")
            dert = r1

        spend_val, spend_src = gamma_gamma_spend_mp(
            sp["spend"]["gamma_gamma"], x, sp["spend"]["observed_mean_spend"], sp["spend"]["fallback"]
        )
        pm = mpf(sp["spend"]["profit_margin"])
        clv_val = pm * spend_val * dert
        out.append(
            {
                "name": sp["name"],
                "params": {k: float(v) for k, v in p.items()},
                "history": {"x": x, "tx": float(tx), "T": float(T)},
                "horizon": (
                    {"kind": "DiscreteFinite", "rate_per_period": float(mpf(hor["rate_per_period"])), "periods": hor["periods"]}
                    if hor["kind"] == "DiscreteFinite"
                    else {"kind": "ContinuousInfinite", "continuous_rate": float(mpf(hor["continuous_rate"]))}
                ),
                "spend": {
                    "gamma_gamma": {k: float(mpf(v)) for k, v in sp["spend"]["gamma_gamma"].items()},
                    "observed_mean_spend": (
                        float(mpf(sp["spend"]["observed_mean_spend"]))
                        if sp["spend"]["observed_mean_spend"] is not None
                        else None
                    ),
                    "profit_margin": float(pm),
                    "fallback": (
                        {"kind": "PriorMean"}
                        if sp["spend"]["fallback"]["kind"] == "PriorMean"
                        else {"kind": "FixedSpend", "value": float(mpf(sp["spend"]["fallback"]["value"]))}
                    ),
                },
                "expected": {
                    "discounted_transactions": float(dert),
                    "expected_spend": float(spend_val),
                    "spend_source": spend_src,
                    "clv": float(clv_val),
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# 5. Pareto/NBD discrete & continuous DERT + Gamma-Gamma CLV
# ---------------------------------------------------------------------------


def pareto_nbd_p_active_mp(r: mp.mpf, alpha: mp.mpf, s: mp.mpf, beta: mp.mpf, x: int, tx: mp.mpf, T: mp.mpf) -> mp.mpf:
    # Exact likelihood L = L_active + L_inactive via direct integral for L_inactive.
    rx = r + x
    # Factor out Gamma(r+x)/Gamma(r) * alpha^r * beta^s:
    # Active term = (alpha + T)^{-(r+x)} * (beta + T)^{-s}
    # Inactive term = s * int_{tx}^{T} (alpha + tau)^{-(r+x)} * (beta + tau)^{-(s+1)} d tau
    active = (alpha + T) ** (-rx) * (beta + T) ** (-s)
    inactive = s * mp.quad(lambda tau: (alpha + tau) ** (-rx) * (beta + tau) ** (-(s + 1)), [tx, T])
    return active / (active + inactive)


def pareto_nbd_expected_purchases_mp(
    r: mp.mpf,
    alpha: mp.mpf,
    s: mp.mpf,
    beta: mp.mpf,
    x: int,
    tx: mp.mpf,
    T: mp.mpf,
    t: mp.mpf,
    p_act: mp.mpf | None = None,
) -> mp.mpf:
    if t == 0:
        return mp.mpf(0)
    if p_act is None:
        p_act = pareto_nbd_p_active_mp(r, alpha, s, beta, x, tx, T)
    bT = beta + T
    aT = alpha + T
    if abs(s - 1) < mp.mpf("1e-12"):
        factor = mp.log1p(t / bT)
    else:
        factor = (1 - (bT / (bT + t)) ** (s - 1)) / (s - 1)
    return p_act * ((r + x) / aT) * bT * factor


def build_pareto_nbd_cases() -> list[dict]:
    gg = {"p": "5.0", "q": "4.0", "v": "20.0"}
    specs = [
        {
            "name": "continuous_standard_repeat",
            # Chosen near the CDNOW estimates (0.55, 10.58, 0.61, 11.67) of Fader,
            # Hardie and Lee (2005), Journal of Marketing Research 42(4), p. 420,
            # also in Table 2 of their Marketing Science 24(2), p. 281.
            # The repeat-purchase history was chosen for this test.
            "params": {"r": "0.55", "alpha": "10.5", "s": "0.61", "beta": "11.6"},
            "history": {"x": 4, "tx": "28.0", "T": "36.0"},
            "horizon": {"kind": "ContinuousInfinite", "continuous_rate": "0.005"},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": "40.0", "profit_margin": "0.30", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "continuous_s_eq_1_zero_repeat_prior",
            "params": {"r": "0.7", "alpha": "8.0", "s": "1.0", "beta": "12.0"},
            "history": {"x": 0, "tx": "0.0", "T": "15.0"},
            "horizon": {"kind": "ContinuousInfinite", "continuous_rate": "0.01"},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": None, "profit_margin": "0.35", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "discrete_s_gt_1_repeat",
            "params": {"r": "0.6", "alpha": "9.0", "s": "1.4", "beta": "14.0"},
            "history": {"x": 5, "tx": "20.0", "T": "25.0"},
            "horizon": {"kind": "DiscreteFinite", "rate_per_period": "0.015", "periods": 12},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": "52.0", "profit_margin": "0.32", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "discrete_s_eq_1_zero_repeat_fixed",
            "params": {"r": "0.7", "alpha": "8.0", "s": "1.0", "beta": "12.0"},
            "history": {"x": 0, "tx": "0.0", "T": "15.0"},
            "horizon": {"kind": "DiscreteFinite", "rate_per_period": "0.01", "periods": 10},
            "spend": {"gamma_gamma": gg, "observed_mean_spend": None, "profit_margin": "0.25", "fallback": {"kind": "FixedSpend", "value": "38.0"}},
        },
    ]

    out = []
    for sp in specs:
        p = {k: mpf(v) for k, v in sp["params"].items()}
        h = sp["history"]
        x, tx, T = h["x"], mpf(h["tx"]), mpf(h["T"])
        hor = sp["horizon"]
        if hor["kind"] == "ContinuousInfinite":
            delta = mpf(hor["continuous_rate"])
            p_act = pareto_nbd_p_active_mp(p["r"], p["alpha"], p["s"], p["beta"], x, tx, T)
            z = delta * (p["beta"] + T)
            # Route 1: Fader, Hardie & Lee (2005) closed form via exp(z) * E_s(z).
            r1 = p_act * ((p["r"] + x) / (p["alpha"] + T)) * (p["beta"] + T) * mp.exp(z) * mp.expint(p["s"], z)
            # Route 2: Laplace integral int_0^inf e^{-u} E[X(u/delta)] du (reusing precomputed p_act).
            r2 = mp.quad(
                lambda u: mp.exp(-u)
                * pareto_nbd_expected_purchases_mp(
                    p["r"], p["alpha"], p["s"], p["beta"], x, tx, T, u / delta, p_act=p_act
                ),
                [0, mp.mpf("0.5"), 5, 30, mp.inf],
                maxdegree=6,
            )
            assert_close_mp(r1, r2, "1e-25", f"pareto_nbd.cont.{sp['name']}")
            dert = r1
        else:
            d = mpf(hor["rate_per_period"])
            H = hor["periods"]
            p_act = pareto_nbd_p_active_mp(p["r"], p["alpha"], p["s"], p["beta"], x, tx, T)
            dert = discrete_dert_dual(
                lambda t: pareto_nbd_expected_purchases_mp(
                    p["r"], p["alpha"], p["s"], p["beta"], x, tx, T, mp.mpf(t), p_act=p_act
                ),
                d,
                H,
                f"pareto_nbd.disc.{sp['name']}",
            )

        spend_val, spend_src = gamma_gamma_spend_mp(
            sp["spend"]["gamma_gamma"], x, sp["spend"]["observed_mean_spend"], sp["spend"]["fallback"]
        )
        pm = mpf(sp["spend"]["profit_margin"])
        clv_val = pm * spend_val * dert
        out.append(
            {
                "name": sp["name"],
                "params": {k: float(v) for k, v in p.items()},
                "history": {"x": x, "tx": float(tx), "T": float(T)},
                "horizon": (
                    {"kind": "DiscreteFinite", "rate_per_period": float(mpf(hor["rate_per_period"])), "periods": hor["periods"]}
                    if hor["kind"] == "DiscreteFinite"
                    else {"kind": "ContinuousInfinite", "continuous_rate": float(mpf(hor["continuous_rate"]))}
                ),
                "spend": {
                    "gamma_gamma": {k: float(mpf(v)) for k, v in sp["spend"]["gamma_gamma"].items()},
                    "observed_mean_spend": (
                        float(mpf(sp["spend"]["observed_mean_spend"]))
                        if sp["spend"]["observed_mean_spend"] is not None
                        else None
                    ),
                    "profit_margin": float(pm),
                    "fallback": (
                        {"kind": "PriorMean"}
                        if sp["spend"]["fallback"]["kind"] == "PriorMean"
                        else {"kind": "FixedSpend", "value": float(mpf(sp["spend"]["fallback"]["value"]))}
                    ),
                },
                "expected": {
                    "discounted_transactions": float(dert),
                    "expected_spend": float(spend_val),
                    "spend_source": spend_src,
                    "clv": float(clv_val),
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# 6. BG/CNBD-k finite DERT + Gamma-Gamma CLV (dual-route)
# ---------------------------------------------------------------------------


def bgcnbdk_phase_weights_mp(k: int, shape: mp.mpf, u: mp.mpf) -> tuple[mp.mpf, list[mp.mpf]]:
    terms = [mp.mpf(1)]
    for j in range(1, k):
        terms.append(terms[-1] * (shape + (j - 1)) / mp.mpf(j) * u)
    total = mp.fsum(terms)
    return total, [t / total for t in terms]


def bgcnbdk_p_alive_mp(
    k: int, r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, tx: mp.mpf, T: mp.mpf
) -> mp.mpf:
    if x == 0:
        return mp.mpf(1)
    rkx = r + k * x
    u = (T - tx) / (alpha + T)
    sk, _ = bgcnbdk_phase_weights_mp(k, rkx, u)
    delta = mp.log(a) - mp.log(b + x - 1) + rkx * mp.log1p((T - tx) / (alpha + tx)) - mp.log(sk)
    if delta > 0:
        e = mp.exp(-delta)
        return e / (1 + e)
    return mp.mpf(1) / (1 + mp.exp(delta))


def bgcnbdk_expected_if_active_route1(
    k: int, r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, tx: mp.mpf, T: mp.mpf, horizon: mp.mpf
) -> mp.mpf:
    # Phase-weighted Negative-Binomial survival series (Reutterer, Platzer & Schröder 2021):
    # Given active at T, residual phase j in {0..k-1} has weight w_j and lambda | j ~ Gamma(r+kx+j, alpha+T),
    # needing k*m - j further Erlang stages for the m-th future purchase.
    rkx = r + k * x
    u_obs = (T - tx) / (alpha + T)
    _, weights = bgcnbdk_phase_weights_mp(k, rkx, u_obs)
    z = horizon / (alpha + T + horizon)
    bx = b + x
    grand = mp.mpf(0)
    for j, wj in enumerate(weights):
        s_j = rkx + j
        total = mp.mpf(0)
        surv = mp.mpf(1)
        m = 1
        while True:
            tail = mp.betainc(k * m - j, s_j, 0, z, regularized=True)
            term = surv * tail
            total += term
            if term < mp.mpf("1e-40") * max(total, mp.mpf(1)) and m > 10:
                break
            surv *= (bx + m - 1) / (a + bx + m - 1)
            m += 1
            if m > 5000:
                raise RuntimeError("BG/CNBD-k Route 1 series did not converge")
        grand += wj * total
    return grand


def bgcnbdk_expected_if_active_route2(
    k: int, r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, tx: mp.mpf, T: mp.mpf, horizon: mp.mpf
) -> mp.mpf:
    # Phase-weighted 1D Beta integral over dropout p via k-th roots of unity Erlang-k filter.
    rkx = r + k * x
    u_obs = (T - tx) / (alpha + T)
    _, weights = bgcnbdk_phase_weights_mp(k, rkx, u_obs)
    u_h = horizon / (alpha + T)
    z = horizon / (alpha + T + horizon)
    bx = b + x
    inv_beta = mp.mpf(1) / mp.beta(a, bx)
    omegas = [mp.exp(2j * mp.pi * ell / k) for ell in range(k)]

    def f_j(j: int, s_j: mp.mpf, p_val: mp.mpf) -> mp.mpf:
        q = 1 - p_val
        if k == 1:
            return -mp.expm1(-s_j * mp.log1p(u_h * p_val)) / p_val
        if q < mp.mpf("1e-3"):
            acc = mp.mpf(0)
            q_pow = mp.mpf(1)
            n = 1
            while True:
                term = q_pow * mp.betainc(n * k - j, s_j, 0, z, regularized=True)
                acc += term
                if term < mp.mpf("1e-42") * max(acc, mp.mpf("1e-300")):
                    break
                q_pow *= q
                n += 1
            return acc
        log_q = mp.log1p(-p_val) if p_val < mp.mpf("0.5") else mp.log(q)
        zeta = mp.exp(log_q / k)
        dz = -mp.expm1(log_q / k)
        term0 = (zeta ** (j + 1) / (k * q)) * (-mp.expm1(-s_j * mp.log1p(u_h * dz))) / dz
        acc = mp.mpc(term0)
        for ell in range(1, k):
            zw = zeta * omegas[ell]
            omzw = 1 - zw
            acc += (zw ** (j + 1) / (k * q * omzw)) * (1 - (1 + u_h * omzw) ** (-s_j))
        return mp.re(acc)

    grand = mp.mpf(0)
    for j, wj in enumerate(weights):
        s_j = rkx + j

        def integrand(p_val: mp.mpf, j=j, s_j=s_j) -> mp.mpf:
            if p_val <= 0 or p_val >= 1:
                return mp.mpf(0)
            return f_j(j, s_j, p_val) * (p_val ** (a - 1)) * ((1 - p_val) ** (bx - 1)) * inv_beta

        grand += wj * mp.quad(integrand, [0, mp.mpf("0.05"), mp.mpf("0.5"), 1], maxdegree=6)
    return grand


def build_bgcnbdk_cases() -> list[dict]:
    gg = {"p": "4.2", "q": "3.5", "v": "18.0"}
    specs = [
        {
            "name": "k1_matches_bgnbd",
            "params": {"k": 1, "r": "0.8", "alpha": "7.5", "a": "1.6", "b": "3.2"},
            "history": {"x": 3, "tx": "8.0", "t": "12.0"},
            "rate_per_period": "0.015",
            "horizon_periods": 8,
            "spend": {"gamma_gamma": gg, "observed_mean_spend": "45.0", "profit_margin": "0.35", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "k2_regular_repeat",
            "params": {"k": 2, "r": "1.1", "alpha": "6.5", "a": "0.9", "b": "2.8"},
            "history": {"x": 4, "tx": "10.0", "t": "14.0"},
            "rate_per_period": "0.02",
            "horizon_periods": 8,
            "spend": {"gamma_gamma": gg, "observed_mean_spend": "50.0", "profit_margin": "0.30", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "k3_zero_repeat_prior_fallback",
            "params": {"k": 3, "r": "1.5", "alpha": "8.0", "a": "1.2", "b": "3.5"},
            "history": {"x": 0, "tx": "0.0", "t": "10.0"},
            "rate_per_period": "0.01",
            "horizon_periods": 6,
            "spend": {"gamma_gamma": gg, "observed_mean_spend": None, "profit_margin": "0.25", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "k2_zero_repeat_fixed_fallback",
            "params": {"k": 2, "r": "1.1", "alpha": "6.5", "a": "0.9", "b": "2.8"},
            "history": {"x": 0, "tx": "0.0", "t": "10.0"},
            "rate_per_period": "0.02",
            "horizon_periods": 6,
            "spend": {"gamma_gamma": gg, "observed_mean_spend": None, "profit_margin": "0.25", "fallback": {"kind": "FixedSpend", "value": "60.0"}},
        },
    ]

    out = []
    for sp in specs:
        k = sp["params"]["k"]
        r = mpf(sp["params"]["r"])
        alpha = mpf(sp["params"]["alpha"])
        a = mpf(sp["params"]["a"])
        b = mpf(sp["params"]["b"])
        h = sp["history"]
        x, tx, T = h["x"], mpf(h["tx"]), mpf(h["t"])
        d = mpf(sp["rate_per_period"])
        H = sp["horizon_periods"]
        alive = bgcnbdk_p_alive_mp(k, r, alpha, a, b, x, tx, T)

        def expected_at(t_int: int) -> mp.mpf:
            t_mp = mp.mpf(t_int)
            e1 = bgcnbdk_expected_if_active_route1(k, r, alpha, a, b, x, tx, T, t_mp)
            if t_int in (1, H):
                e2 = bgcnbdk_expected_if_active_route2(k, r, alpha, a, b, x, tx, T, t_mp)
                assert_close_mp(e1, e2, "1e-25", f"bgcnbdk.{sp['name']}.t{t_int}")
            return alive * e1

        dert = discrete_dert_dual(expected_at, d, H, f"bgcnbdk.disc.{sp['name']}")
        spend_val, spend_src = gamma_gamma_spend_mp(
            sp["spend"]["gamma_gamma"], x, sp["spend"]["observed_mean_spend"], sp["spend"]["fallback"]
        )
        pm = mpf(sp["spend"]["profit_margin"])
        clv_val = pm * spend_val * dert
        out.append(
            {
                "name": sp["name"],
                "params": {"k": k, "r": float(r), "alpha": float(alpha), "a": float(a), "b": float(b)},
                "history": {"x": x, "tx": float(tx), "t": float(T)},
                "rate_per_period": float(d),
                "horizon_periods": H,
                "spend": {
                    "gamma_gamma": {kk: float(mpf(vv)) for kk, vv in sp["spend"]["gamma_gamma"].items()},
                    "observed_mean_spend": (
                        float(mpf(sp["spend"]["observed_mean_spend"]))
                        if sp["spend"]["observed_mean_spend"] is not None
                        else None
                    ),
                    "profit_margin": float(pm),
                    "fallback": (
                        {"kind": "PriorMean"}
                        if sp["spend"]["fallback"]["kind"] == "PriorMean"
                        else {"kind": "FixedSpend", "value": float(mpf(sp["spend"]["fallback"]["value"]))}
                    ),
                },
                "expected": {
                    "discounted_transactions": float(dert),
                    "expected_spend": float(spend_val),
                    "spend_source": spend_src,
                    "clv": float(clv_val),
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# 7. BG/BB finite & infinite DERT + Gamma-Gamma CLV
# ---------------------------------------------------------------------------


def bgbb_likelihood_mp(alpha: mp.mpf, beta: mp.mpf, gamma: mp.mpf, delta: mp.mpf, x: int, tx: int, n: int) -> mp.mpf:
    # Fader, Hardie & Shang (2010):
    b_ab = mp.beta(alpha, beta)
    b_gd = mp.beta(gamma, delta)
    term_alive = (mp.beta(alpha + x, beta + n - x) / b_ab) * (mp.beta(gamma, delta + n) / b_gd)
    term_dead = mp.fsum(
        (mp.beta(alpha + x, beta + i - x) / b_ab) * (mp.beta(gamma + 1, delta + i) / b_gd)
        for i in range(tx, n)
    )
    return term_alive + term_dead


def build_bgbb_cases() -> list[dict]:
    gg = {"p": "4.2", "q": "3.5", "v": "18.0"}
    specs = [
        {
            "name": "infinite_repeat",
            "params": {"alpha": "1.35", "beta": "0.90", "gamma": "0.74", "delta": "2.95"},
            "history": {"x": 4, "tx": 5, "n": 6},
            "rate_per_period": "0.10",
            "future_periods": None,
            "spend": {"gamma_gamma": gg, "observed_mean_spend": "35.0", "profit_margin": "0.40", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "finite_repeat",
            "params": {"alpha": "1.35", "beta": "0.90", "gamma": "0.74", "delta": "2.95"},
            "history": {"x": 4, "tx": 5, "n": 6},
            "rate_per_period": "0.10",
            "future_periods": 10,
            "spend": {"gamma_gamma": gg, "observed_mean_spend": "35.0", "profit_margin": "0.40", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "infinite_zero_repeat_prior_fallback",
            "params": {"alpha": "1.5", "beta": "2.0", "gamma": "0.8", "delta": "3.0"},
            "history": {"x": 0, "tx": 0, "n": 4},
            "rate_per_period": "0.08",
            "future_periods": None,
            "spend": {"gamma_gamma": gg, "observed_mean_spend": None, "profit_margin": "0.30", "fallback": {"kind": "PriorMean"}},
        },
        {
            "name": "finite_zero_repeat_fixed_fallback",
            "params": {"alpha": "1.5", "beta": "2.0", "gamma": "0.8", "delta": "3.0"},
            "history": {"x": 0, "tx": 0, "n": 4},
            "rate_per_period": "0.08",
            "future_periods": 8,
            "spend": {"gamma_gamma": gg, "observed_mean_spend": None, "profit_margin": "0.30", "fallback": {"kind": "FixedSpend", "value": "48.0"}},
        },
    ]

    out = []
    for sp in specs:
        p = {k: mpf(v) for k, v in sp["params"].items()}
        h = sp["history"]
        x, tx, n = h["x"], h["tx"], h["n"]
        d = mpf(sp["rate_per_period"])
        z = mp.mpf(1) / (1 + d)
        L = bgbb_likelihood_mp(p["alpha"], p["beta"], p["gamma"], p["delta"], x, tx, n)
        lead = (
            (mp.beta(p["alpha"] + x + 1, p["beta"] + n - x) / mp.beta(p["alpha"], p["beta"]))
            * (mp.beta(p["gamma"], p["delta"] + n + 1) / mp.beta(p["gamma"], p["delta"]))
            / L
        )
        if sp["future_periods"] is None:
            # Route 1: closed-form 2F1.
            r1 = lead * z * mp.hyp2f1(1, p["delta"] + n + 1, p["gamma"] + p["delta"] + n + 1, z)
            # Route 2: direct series summation.
            term = mp.mpf(1)
            s_sum = mp.mpf(1)
            j = 1
            while True:
                term *= ((p["delta"] + n + j) / (p["gamma"] + p["delta"] + n + j)) * z
                s_sum += term
                if term * z / (1 - z) < mp.mpf("1e-40") * s_sum:
                    break
                j += 1
            r2 = lead * z * s_sum
            assert_close_mp(r1, r2, "1e-35", f"bgbb.inf.{sp['name']}")
            dert = r1
        else:
            H = sp["future_periods"]
            # Route 1: direct term-by-term sum.
            term = lead * z
            r1 = term
            for k in range(1, H):
                term *= ((p["delta"] + n + k) / (p["gamma"] + p["delta"] + n + k)) * z
                r1 += term
            # Route 2: Abel sum of cumulative undiscounted expected purchases.
            cum = [mp.mpf(0)]
            u_term = lead
            for k in range(H):
                cum.append(cum[-1] + u_term)
                u_term *= (p["delta"] + n + 1 + k) / (p["gamma"] + p["delta"] + n + 1 + k)
            r2 = (1 + d) ** (-H) * cum[H] + (d / (1 + d)) * mp.fsum(
                (1 + d) ** (-t) * cum[t] for t in range(1, H)
            )
            assert_close_mp(r1, r2, "1e-35", f"bgbb.fin.{sp['name']}")
            dert = r1

        spend_val, spend_src = gamma_gamma_spend_mp(
            sp["spend"]["gamma_gamma"], x, sp["spend"]["observed_mean_spend"], sp["spend"]["fallback"]
        )
        pm = mpf(sp["spend"]["profit_margin"])
        clv_val = pm * spend_val * dert
        out.append(
            {
                "name": sp["name"],
                "params": {k: float(v) for k, v in p.items()},
                "history": h,
                "rate_per_period": float(d),
                "future_periods": sp["future_periods"],
                "spend": {
                    "gamma_gamma": {kk: float(mpf(vv)) for kk, vv in sp["spend"]["gamma_gamma"].items()},
                    "observed_mean_spend": (
                        float(mpf(sp["spend"]["observed_mean_spend"]))
                        if sp["spend"]["observed_mean_spend"] is not None
                        else None
                    ),
                    "profit_margin": float(pm),
                    "fallback": (
                        {"kind": "PriorMean"}
                        if sp["spend"]["fallback"]["kind"] == "PriorMean"
                        else {"kind": "FixedSpend", "value": float(mpf(sp["spend"]["fallback"]["value"]))}
                    ),
                },
                "expected": {
                    "discounted_transactions": float(dert),
                    "expected_spend": float(spend_val),
                    "spend_source": spend_src,
                    "clv": float(clv_val),
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# 8. sBG CLV, cohort value, and cohort cashflows
# ---------------------------------------------------------------------------


def sbg_discounted_periods_dual(alpha: mp.mpf, beta: mp.mpf, d: mp.mpf, point: dict, label: str) -> mp.mpf:
    z = mp.mpf(1) / (1 + d)
    kind = point["kind"]
    if kind == "BeforeAcquisition":
        r1 = (alpha + beta - 1) / (alpha - 1) if d == 0 else mp.hyp2f1(1, beta, alpha + beta, z)
        # Route 2: direct survival series (for d > 0) or Beta integral.
        if d == 0:
            r2 = mp.quad(lambda theta: (1 / theta) * (theta ** (alpha - 1)) * ((1 - theta) ** (beta - 1)) / mp.beta(alpha, beta), [0, 1])
        else:
            term = mp.mpf(1)
            r2 = term
            k = 1
            while True:
                term *= ((beta + k - 1) / (alpha + beta + k - 1)) * z
                r2 += term
                if term * z / (1 - z) < mp.mpf("1e-40") * r2:
                    break
                k += 1
        assert_close_mp(r1, r2, "1e-25", label)
        return r1
    if kind == "AfterAcquisition":
        n = 1
        base = sbg_discounted_periods_dual(alpha, beta, d, {"kind": "BeforeRenewal", "n": n}, label + ".base")
        return base / (1 + d)
    if kind == "BeforeRenewal":
        n = point["n"]
        if d == 0:
            r1 = (beta + n - 1) / (alpha - 1)
            r2 = mp.quad(
                lambda theta: ((1 - theta) / theta) * (theta ** (alpha - 1)) * ((1 - theta) ** (beta + n - 2)) / mp.beta(alpha, beta + n - 1),
                [0, 1],
            )
        else:
            lead = (beta + n - 1) / (alpha + beta + n - 1)
            r1 = lead * mp.hyp2f1(1, beta + n, alpha + beta + n, z)
            term = lead
            r2 = term
            k = 1
            while True:
                term *= ((beta + n + k - 1) / (alpha + beta + n + k - 1)) * z
                r2 += term
                if term * z / (1 - z) < mp.mpf("1e-40") * r2:
                    break
                k += 1
        assert_close_mp(r1, r2, "1e-25", label)
        return r1
    if kind == "AfterRenewal":
        n = point["n"]
        base = sbg_discounted_periods_dual(alpha, beta, d, {"kind": "BeforeRenewal", "n": n + 1}, label + ".base")
        return base / (1 + d)
    raise ValueError(kind)


def build_sbg_cases() -> dict:
    clv_specs = [
        {
            "name": "before_acquisition_alpha_lt_1",
            "params": {"alpha": "0.65", "beta": "1.35"},
            "rate_per_period": "0.10",
            "point": {"kind": "BeforeAcquisition"},
            "margin": "100",
            "retention_cost": "10",
            "acquisition_cost": "120",
        },
        {
            "name": "after_acquisition_alpha_lt_1",
            "params": {"alpha": "0.65", "beta": "1.35"},
            "rate_per_period": "0.10",
            "point": {"kind": "AfterAcquisition"},
            "margin": "100",
            "retention_cost": "10",
            "acquisition_cost": "0",
        },
        {
            "name": "before_renewal_4",
            "params": {"alpha": "0.65", "beta": "1.35"},
            "rate_per_period": "0.10",
            "point": {"kind": "BeforeRenewal", "n": 4},
            "margin": "100",
            "retention_cost": "10",
            "acquisition_cost": "0",
        },
        {
            "name": "after_renewal_4",
            "params": {"alpha": "0.65", "beta": "1.35"},
            "rate_per_period": "0.10",
            "point": {"kind": "AfterRenewal", "n": 4},
            "margin": "100",
            "retention_cost": "10",
            "acquisition_cost": "0",
        },
        {
            "name": "zero_discount_alpha_gt_1",
            "params": {"alpha": "2.0", "beta": "3.0"},
            "rate_per_period": "0.0",
            "point": {"kind": "BeforeAcquisition"},
            "margin": "80",
            "retention_cost": "5",
            "acquisition_cost": "50",
        },
    ]

    clv_out = []
    for sp in clv_specs:
        a = mpf(sp["params"]["alpha"])
        b = mpf(sp["params"]["beta"])
        d = mpf(sp["rate_per_period"])
        m = mpf(sp["margin"])
        c = mpf(sp["retention_cost"])
        acq = mpf(sp["acquisition_cost"])
        dp = sbg_discounted_periods_dual(a, b, d, sp["point"], f"sbg.{sp['name']}")
        gross = (m - c) * dp
        net = gross - acq
        clv_out.append(
            {
                "name": sp["name"],
                "params": {"alpha": float(a), "beta": float(b)},
                "rate_per_period": float(d),
                "point": sp["point"],
                "margin": float(m),
                "retention_cost": float(c),
                "acquisition_cost": float(acq),
                "expected": {
                    "discounted_periods": float(dp),
                    "gross_clv": float(gross),
                    "net_clv": float(net),
                },
            }
        )

    # Cohort cashflows with time-varying margins (exact Fraction vs 80-digit Decimal)
    cf_a = Fraction("0.65")
    cf_b = Fraction("1.35")
    cf_d = Fraction("0.10")
    cf_size = Fraction("1000")
    cf_acq = Fraction("80")
    cf_specs = [
        {"margin": "60", "retention_cost": "8"},
        {"margin": "75", "retention_cost": "8"},
        {"margin": "90", "retention_cost": "10"},
        {"margin": "100", "retention_cost": "10"},
        {"margin": "110", "retention_cost": "12"},
    ]
    surv_f = Fraction(1)
    cum_f = Fraction(0)
    rows_f = []
    surv_d = Decimal(1)
    cum_d = Decimal(0)
    for t, ps in enumerate(cf_specs):
        if t == 0:
            r_f = None
            r_d = None
        else:
            r_f = (cf_b + t - 1) / (cf_a + cf_b + t - 1)
            surv_f *= r_f
            r_d = (dec(cf_b) + t - 1) / (dec(cf_a) + dec(cf_b) + t - 1)
            surv_d *= r_d
        active_f = cf_size * surv_f
        df_f = (Fraction(1) + cf_d) ** (-t)
        exp_net_f = active_f * (Fraction(ps["margin"]) - Fraction(ps["retention_cost"]))
        disc_f = df_f * exp_net_f
        cum_f += disc_f

        active_d = dec(cf_size) * surv_d
        df_d = (Decimal(1) + dec(cf_d)) ** (-t)
        exp_net_d = active_d * (dec(ps["margin"]) - dec(ps["retention_cost"]))
        disc_d = df_d * exp_net_d
        cum_d += disc_d
        assert_close_dec(dec(cum_f), cum_d, "1e-45", f"sbg_cf[{t}]")

        rows_f.append(
            {
                "period": t,
                "survival_probability": float(surv_f),
                "conditional_retention": float(r_f) if r_f is not None else None,
                "expected_active": float(active_f),
                "discount_factor": float(df_f),
                "expected_net_cashflow": float(exp_net_f),
                "discounted_cashflow": float(disc_f),
                "cumulative_gross_value": float(cum_f),
            }
        )
    tot_acq_f = cf_size * cf_acq
    fin_net_f = cum_f - tot_acq_f

    return {
        "clv_cases": clv_out,
        "cohort_cashflows_case": {
            "params": {"alpha": float(cf_a), "beta": float(cf_b)},
            "rate_per_period": float(cf_d),
            "cohort_size": float(cf_size),
            "acquisition_cost": float(cf_acq),
            "period_specs": [
                {"margin": float(Fraction(ps["margin"])), "retention_cost": float(Fraction(ps["retention_cost"]))}
                for ps in cf_specs
            ],
            "expected": {
                "periods": rows_f,
                "finite_gross_value": float(cum_f),
                "total_acquisition_cost": float(tot_acq_f),
                "finite_net_value": float(fin_net_f),
            },
        },
    }


def main() -> None:
    payload = {
        "schema_version": 1,
        "rate_conversions": build_rate_conversions(),
        "schedule_clv": build_schedule_cases(),
        "growing_margin": build_growing_margin_cases(),
        "bgnbd_clv": build_bgnbd_cases(),
        "pareto_nbd_clv": build_pareto_nbd_cases(),
        "bgcnbdk_clv": build_bgcnbdk_cases(),
        "bgbb_clv": build_bgbb_cases(),
        "sbg": build_sbg_cases(),
    }
    repo_root = Path(__file__).resolve().parents[3]
    out_path = repo_root / "tests" / "fixtures" / "clv_extended_keys.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path.relative_to(repo_root)} with all dual-route cross-checks passing.")


if __name__ == "__main__":
    main()
