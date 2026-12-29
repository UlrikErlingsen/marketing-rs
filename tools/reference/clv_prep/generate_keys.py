#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for the CLV/RFM/cohort data-prep module.

Most fractional answers are computed by two routes and cross-checked before emitting binary64
values; counts and a few other answers have one calculation, as listed below.

  - Civil date & Unix timestamp conversions:
      Epoch days: Python `datetime.date` (UTC) calendar arithmetic and direct Hinnant (2021)
      `days_from_civil` integer arithmetic must agree, and `civil_from_days` must return the
      date. Unix timestamps: floor division by 86400 and `datetime.datetime.fromtimestamp` must
      agree. Day spans are differences of those epoch days. The leap-year flag comes from one
      Gregorian rule.
  - Time units, CBS, CBS split, BG/BB, sBG survivor tables, and RFM raw metrics:
      Route 1: Exact rational arithmetic (`fractions.Fraction`) for sums, means, ratios and
               durations.
      Route 2: 80-digit `decimal.Decimal` arithmetic, which must agree with route 1 to `1e-40`
               relative to the larger of the value and 1. Completed-period counts are floored
               on both routes and must be equal.
      Order counts, frequencies, first and last days, recency in days and exclusion counts have
      one calculation.

Sources:
  - H. Hinnant (2021), chrono-Compatible Low-Level Date Algorithms.
  - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "'Counting Your Customers' the Easy Way:
    An Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284.
  - P. S. Fader, B. G. S. Hardie, and J. Shang (2010), "Customer-Base Analysis in a Discrete-Time
    Noncontractual Setting", Marketing Science 29(6), 1086-1108.
  - P. S. Fader and B. G. S. Hardie (2007), "How to Project Customer Retention", Journal of
    Interactive Marketing 21(1), 76-90.

Usage:
    python3 tools/reference/clv_prep/generate_keys.py

Writes tests/fixtures/clv_prep_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import bisect
import datetime as dt
import decimal
import json
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

decimal.getcontext().prec = 80

CROSS_CHECK_TOL = Decimal("1e-40")
EPOCH = dt.date(1970, 1, 1)


def frac(x: str | int | float) -> Fraction:
    return Fraction(str(x))


def dec(x: str | int | float | Fraction | Decimal) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    return Decimal(str(x))


def assert_close_dec(val1: Fraction | Decimal, val2: Decimal, label: str) -> None:
    d1 = dec(val1)
    scale = max(abs(d1), Decimal(1))
    err = abs(d1 - val2)
    if err > CROSS_CHECK_TOL * scale:
        raise AssertionError(
            f"Dual-route mismatch for {label}: route1={d1}, route2={val2}, err={err}"
        )


def to_f64(x: Fraction | Decimal) -> float:
    out = float(x)
    return 0.0 if out == 0.0 else out


# ---------------------------------------------------------------------------
# Route 2: Independent Hinnant (2021) civil-date integer arithmetic
# ---------------------------------------------------------------------------


def hinnant_days_from_civil(y: int, m: int, d: int) -> int:
    y_adj = y - (1 if m <= 2 else 0)
    # Python floor division `// 400` matches Hinnant's `(y >= 0 ? y : y - 399) / 400`.
    era = y_adj // 400
    yoe = y_adj - era * 400
    mp = m - 3 if m > 2 else m + 9
    doy = (153 * mp + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def hinnant_civil_from_days(days: int) -> tuple[int, int, int]:
    z = days + 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + 3 if mp < 10 else mp - 9
    y += 1 if m <= 2 else 0
    return (y, m, d)


def iso_to_day(iso_str: str) -> int:
    y, m, d = (int(part) for part in iso_str.split("-"))
    r1 = (dt.date(y, m, d) - EPOCH).days
    r2 = hinnant_days_from_civil(y, m, d)
    assert r1 == r2, f"Date mismatch for {iso_str}: {r1} vs {r2}"
    assert hinnant_civil_from_days(r1) == (y, m, d)
    return r1


# ---------------------------------------------------------------------------
# Dual-route CBS, CBS split, BG/BB, sBG, and RFM builders
# ---------------------------------------------------------------------------


def aggregate_window(
    txns: list[tuple[int, str]],
    window_days: int,
    policy: str,
) -> tuple[list[tuple[int, int, Fraction, Decimal]], Fraction, Decimal, int]:
    """Input `txns` is sorted stably by ascending day: list of (day, amount_str)."""
    total_f = Fraction(0)
    total_d = Decimal(0)
    valid: list[tuple[int, int, Fraction, Decimal]] = []
    cancelled_buckets = 0

    if window_days == 0:
        for day, amt_s in txns:
            af = frac(amt_s)
            ad = dec(amt_s)
            total_f += af
            total_d += ad
            if policy == "NetWithinBucket" and af < 0:
                cancelled_buckets += 1
            else:
                valid.append((day, day, af, ad))
    else:
        i = 0
        while i < len(txns):
            bkey = txns[i][0] // window_days
            min_day = txns[i][0]
            max_day = min_day
            bf = Fraction(0)
            bd = Decimal(0)
            had_neg = False
            while i < len(txns) and txns[i][0] // window_days == bkey:
                d, amt_s = txns[i]
                max_day = d
                af = frac(amt_s)
                ad = dec(amt_s)
                bf += af
                bd += ad
                total_f += af
                total_d += ad
                if af < 0:
                    had_neg = True
                i += 1
            assert_close_dec(bf, bd, "bucket_net")
            if policy == "NetWithinBucket" and (bf < 0 or (bf == 0 and had_neg)):
                cancelled_buckets += 1
            else:
                valid.append((min_day, max_day, bf, bd))

    assert_close_dec(total_f, total_d, "window_total_spend")
    return valid, total_f, total_d, cancelled_buckets


def build_customer_cbs_dual(
    cid: int,
    valid: list[tuple[int, int, Fraction, Decimal]],
    total_f: Fraction,
    total_d: Decimal,
    calibration_end: int,
    period_days_str: str,
) -> dict:
    p_f = frac(period_days_str)
    p_d = dec(period_days_str)

    total_orders = len(valid)
    x = total_orders - 1
    first_day = valid[0][0]
    last_day = valid[-1][0]

    tx_f = Fraction(0) if x == 0 else Fraction(last_day - first_day) / p_f
    tx_d = Decimal(0) if x == 0 else Decimal(last_day - first_day) / p_d
    assert_close_dec(tx_f, tx_d, f"cbs[{cid}].t_x")

    tcal_f = Fraction(calibration_end - first_day) / p_f
    tcal_d = Decimal(calibration_end - first_day) / p_d
    assert_close_dec(tcal_f, tcal_d, f"cbs[{cid}].t_cal")

    init_f, init_d = valid[0][2], valid[0][3]
    assert_close_dec(init_f, init_d, f"cbs[{cid}].initial_spend")

    if x == 0:
        m_mean = None
    else:
        rep_f = sum((b[2] for b in valid[1:]), Fraction(0)) / Fraction(x)
        rep_d = sum((b[3] for b in valid[1:]), Decimal(0)) / Decimal(x)
        assert_close_dec(rep_f, rep_d, f"cbs[{cid}].monetary_mean")
        m_mean = to_f64(rep_f)

    return {
        "customer_id": cid,
        "first_day": first_day,
        "last_day": last_day,
        "total_orders": total_orders,
        "x": x,
        "t_x": to_f64(tx_f),
        "t_cal": to_f64(tcal_f),
        "monetary_mean": m_mean,
        "total_spend": to_f64(total_f),
        "initial_spend": to_f64(init_f),
    }


def compute_cbs_case(
    name: str,
    txns_raw: list[dict],
    calibration_end: int,
    period_days_str: str,
    aggregation_window_days: int,
    negative_policy: str,
    zero_tenure_policy: str,
) -> dict:
    in_cal = [t for t in txns_raw if t["day"] <= calibration_end]
    post_excluded = len(txns_raw) - len(in_cal)

    by_cid: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for idx, t in enumerate(in_cal):
        by_cid[t["customer_id"]].append((t["day"], idx, str(t["amount"])))

    customers = []
    zero_tenure_excluded = 0
    cancelled_customers_excluded = 0
    cancelled_buckets_excluded = 0

    for cid in sorted(by_cid):
        rows = sorted(by_cid[cid], key=lambda item: (item[0], item[1]))
        valid, tot_f, tot_d, canc_b = aggregate_window(
            [(r[0], r[2]) for r in rows], aggregation_window_days, negative_policy
        )
        cancelled_buckets_excluded += canc_b
        if not valid:
            cancelled_customers_excluded += 1
            continue
        if valid[0][0] == calibration_end and zero_tenure_policy == "Exclude":
            zero_tenure_excluded += 1
            continue
        customers.append(
            build_customer_cbs_dual(cid, valid, tot_f, tot_d, calibration_end, period_days_str)
        )

    return {
        "name": name,
        "config": {
            "calibration_end": calibration_end,
            "holdout_end": None,
            "period_days": float(period_days_str),
            "aggregation_window_days": aggregation_window_days,
            "negative_amount_policy": negative_policy,
            "zero_tenure_policy": zero_tenure_policy,
        },
        "transactions": txns_raw,
        "expected": {
            "customers": customers,
            "post_calibration_excluded": post_excluded,
            "zero_tenure_excluded": zero_tenure_excluded,
            "cancelled_customers_excluded": cancelled_customers_excluded,
            "cancelled_buckets_excluded": cancelled_buckets_excluded,
        },
    }


def compute_cbs_split_case(
    name: str,
    txns_raw: list[dict],
    calibration_end: int,
    holdout_end: int,
    period_days_str: str,
    aggregation_window_days: int,
    negative_policy: str,
    zero_tenure_policy: str,
) -> dict:
    in_range = [t for t in txns_raw if t["day"] <= holdout_end]
    post_holdout_excluded = len(txns_raw) - len(in_range)

    h_dur_f = Fraction(holdout_end - calibration_end) / frac(period_days_str)
    h_dur_d = Decimal(holdout_end - calibration_end) / dec(period_days_str)
    assert_close_dec(h_dur_f, h_dur_d, f"split[{name}].holdout_duration")
    h_dur = to_f64(h_dur_f)

    by_cid: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for idx, t in enumerate(in_range):
        by_cid[t["customer_id"]].append((t["day"], idx, str(t["amount"])))

    customers = []
    zero_tenure_excluded = 0
    holdout_only_excluded = 0
    cancelled_customers_excluded = 0
    cancelled_buckets_excluded = 0

    for cid in sorted(by_cid):
        rows = sorted(by_cid[cid], key=lambda item: (item[0], item[1]))
        cal_rows = [(r[0], r[2]) for r in rows if r[0] <= calibration_end]
        hold_rows = [(r[0], r[2]) for r in rows if r[0] > calibration_end]

        if not cal_rows:
            holdout_only_excluded += 1
            continue
        cal_valid, cal_tot_f, cal_tot_d, cal_canc_b = aggregate_window(
            cal_rows, aggregation_window_days, negative_policy
        )
        cancelled_buckets_excluded += cal_canc_b
        if not cal_valid:
            cancelled_customers_excluded += 1
            continue
        if cal_valid[0][0] == calibration_end and zero_tenure_policy == "Exclude":
            zero_tenure_excluded += 1
            continue

        cal_obj = build_customer_cbs_dual(
            cid, cal_valid, cal_tot_f, cal_tot_d, calibration_end, period_days_str
        )
        if not hold_rows:
            h_txns = 0
            h_spend = 0.0
        else:
            h_valid, h_tot_f, h_tot_d, h_canc_b = aggregate_window(
                hold_rows, aggregation_window_days, negative_policy
            )
            cancelled_buckets_excluded += h_canc_b
            h_txns = len(h_valid)
            h_spend = to_f64(h_tot_f)

        customers.append(
            {
                "calibration": cal_obj,
                "holdout_transactions": h_txns,
                "holdout_spend": h_spend,
                "holdout_duration": h_dur,
            }
        )

    return {
        "name": name,
        "config": {
            "calibration_end": calibration_end,
            "holdout_end": holdout_end,
            "period_days": float(period_days_str),
            "aggregation_window_days": aggregation_window_days,
            "negative_amount_policy": negative_policy,
            "zero_tenure_policy": zero_tenure_policy,
        },
        "transactions": txns_raw,
        "expected": {
            "customers": customers,
            "post_holdout_excluded": post_holdout_excluded,
            "zero_tenure_excluded": zero_tenure_excluded,
            "holdout_only_customers_excluded": holdout_only_excluded,
            "cancelled_customers_excluded": cancelled_customers_excluded,
            "cancelled_buckets_excluded": cancelled_buckets_excluded,
        },
    }


def compute_bgbb_case(
    name: str,
    txns_raw: list[dict],
    boundaries: list[int],
    first_opportunity: int,
    last_opportunity: int,
    negative_policy: str,
    zero_policy: str,
) -> dict:
    w_start = boundaries[first_opportunity]
    w_end = boundaries[last_opportunity + 1]
    active_bounds = boundaries[first_opportunity : last_opportunity + 2]

    in_win = [t for t in txns_raw if w_start <= t["day"] < w_end]
    out_of_window = len(txns_raw) - len(in_win)

    by_cid: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for idx, t in enumerate(in_win):
        by_cid[t["customer_id"]].append((t["day"], idx, str(t["amount"])))

    customers = []
    zero_opp_excluded = 0
    cancelled_customers = 0
    cancelled_opps = 0

    for cid in sorted(by_cid):
        rows = sorted(by_cid[cid], key=lambda item: (item[0], item[1]))
        opps: dict[int, list[str]] = defaultdict(list)
        for day, _, amt_s in rows:
            opp_rel = bisect.bisect_right(active_bounds, day) - 1
            opps[first_opportunity + opp_rel].append(amt_s)

        valid_opps: list[tuple[int, Fraction, Decimal]] = []
        for opp_idx in sorted(opps):
            amts = opps[opp_idx]
            nf = sum((frac(a) for a in amts), Fraction(0))
            nd = sum((dec(a) for a in amts), Decimal(0))
            assert_close_dec(nf, nd, f"bgbb[{name}][{cid}][{opp_idx}]")
            had_neg = any(frac(a) < 0 for a in amts)
            if negative_policy == "NetWithinBucket" and (nf < 0 or (nf == 0 and had_neg)):
                cancelled_opps += 1
            else:
                valid_opps.append((opp_idx, nf, nd))

        if not valid_opps:
            cancelled_customers += 1
            continue
        acq_opp = valid_opps[0][0]
        n = last_opportunity - acq_opp
        if n == 0 and zero_policy == "Exclude":
            zero_opp_excluded += 1
            continue
        x = len(valid_opps) - 1
        t_x = 0 if x == 0 else valid_opps[-1][0] - acq_opp
        if x == 0:
            m_mean = None
        else:
            mf = sum((v[1] for v in valid_opps[1:]), Fraction(0)) / Fraction(x)
            md = sum((v[2] for v in valid_opps[1:]), Decimal(0)) / Decimal(x)
            assert_close_dec(mf, md, f"bgbb[{name}][{cid}].monetary_mean")
            m_mean = to_f64(mf)

        customers.append(
            {
                "customer_id": cid,
                "x": x,
                "t_x": t_x,
                "n": n,
                "monetary_mean": m_mean,
            }
        )

    return {
        "name": name,
        "config": {
            "opportunity_boundaries": boundaries,
            "first_opportunity": first_opportunity,
            "last_opportunity": last_opportunity,
            "negative_amount_policy": negative_policy,
            "zero_opportunity_policy": zero_policy,
        },
        "transactions": txns_raw,
        "expected": {
            "customers": customers,
            "out_of_window_excluded": out_of_window,
            "zero_opportunity_excluded": zero_opp_excluded,
            "cancelled_customers_excluded": cancelled_customers,
            "cancelled_opportunities_excluded": cancelled_opps,
        },
    }


def completed_periods_dual(duration_days: int, period_days_str: str) -> int:
    # Exact floor for the period as written. The crate floors the binary64 quotient instead
    # (src/clv_prep.rs, prepare_sbg_cohort). The two agree for the periods in these keys, 30 and
    # 365.25. For other periods they can differ by one, for example for 365/12, which binary64
    # cannot store exactly.
    if duration_days <= 0:
        return 0
    pf = frac(period_days_str)
    pd = dec(period_days_str)
    q_f = int(Fraction(duration_days) // pf)
    q_d = int(Decimal(duration_days) // pd)
    assert q_f == q_d, f"Period floor mismatch: {q_f} vs {q_d}"
    return q_f


def renewals_dual(start_day: int, end_day: int, period_days_str: str) -> int:
    # Service is bought for one period at a time, and `end_day` is the first day without it. Count the renewal
    # days, one after the other, on which the member still had service afterwards.
    counts = []
    for period in (frac(period_days_str), dec(period_days_str)):
        renewals = 0
        while start_day + (renewals + 1) * period < end_day:
            renewals += 1
        counts.append(renewals)
    assert counts[0] == counts[1], f"Renewal count mismatch: {counts}"
    return counts[0]


def build_sbg_cohort_dual(
    subs: list[dict],
    observation_end: int,
    period_days_str: str,
    anchor_override: int | None = None,
) -> dict:
    active = [s for s in subs if s["start_day"] <= observation_end]
    post_excluded = len(subs) - len(active)
    earliest = min(s["start_day"] for s in active)
    latest = max(s["start_day"] for s in active)
    t_common = completed_periods_dual(observation_end - latest, period_days_str)

    survivors = []
    for k in range(t_common + 1):
        count = 0
        for s in active:
            end_d = s["end_day"]
            if end_d is None or end_d > observation_end:
                survived = t_common
            else:
                survived = min(renewals_dual(s["start_day"], end_d, period_days_str), t_common)
            if survived >= k:
                count += 1
        survivors.append(count)

    # Monotonicity invariant check
    for a, b in zip(survivors, survivors[1:]):
        assert a >= b

    n0 = survivors[0]
    surv_rates = []
    for n in survivors:
        rf = Fraction(n, n0)
        rd = Decimal(n) / Decimal(n0)
        assert_close_dec(rf, rd, "sbg.survival_rate")
        surv_rates.append(to_f64(rf))

    ret_rates = []
    for a, b in zip(survivors, survivors[1:]):
        if a == 0:
            ret_rates.append(None)
        else:
            rf = Fraction(b, a)
            rd = Decimal(b) / Decimal(a)
            assert_close_dec(rf, rd, "sbg.retention_rate")
            ret_rates.append(to_f64(rf))

    return {
        "cohort_start_day": earliest if anchor_override is None else anchor_override,
        "earliest_start_day": earliest,
        "latest_start_day": latest,
        "survivors": survivors,
        "post_observation_excluded": post_excluded,
        "survival_rates": surv_rates,
        "retention_rates": ret_rates,
    }


def cohort_anchor_py(start_day: int, grouping: dict) -> int:
    kind = grouping["kind"]
    if kind == "FixedDays":
        w = grouping["window_days"]
        return (start_day // w) * w
    y, m, _ = hinnant_civil_from_days(start_day)
    if kind == "CalendarMonth":
        return hinnant_days_from_civil(y, m, 1)
    if kind == "CalendarQuarter":
        sm = ((m - 1) // 3) * 3 + 1
        return hinnant_days_from_civil(y, sm, 1)
    if kind == "CalendarYear":
        return hinnant_days_from_civil(y, 1, 1)
    raise ValueError(f"Unknown grouping: {grouping}")


def compute_sbg_matrix_case(
    name: str,
    subs: list[dict],
    observation_end: int,
    period_days_str: str,
    grouping: dict,
) -> dict:
    groups: dict[int, list[dict]] = defaultdict(list)
    post_excluded = 0
    for s in subs:
        if s["start_day"] > observation_end:
            post_excluded += 1
            continue
        anchor = cohort_anchor_py(s["start_day"], grouping)
        groups[anchor].append(s)

    cohorts = []
    for anchor in sorted(groups):
        cohorts.append(
            build_sbg_cohort_dual(groups[anchor], observation_end, period_days_str, anchor_override=anchor)
        )

    return {
        "name": name,
        "observation_end": observation_end,
        "period_days": float(period_days_str),
        "grouping": grouping,
        "subscriptions": subs,
        "expected": {
            "cohorts": cohorts,
            "post_observation_excluded": post_excluded,
        },
    }


def compute_rfm_case(
    name: str,
    txns_raw: list[dict],
    as_of_day: int,
    window_start: int | None,
    aggregation_window_days: int,
    negative_policy: str,
    monetary_agg: str,
) -> dict:
    in_win = [
        t
        for t in txns_raw
        if (window_start is None or t["day"] >= window_start) and t["day"] <= as_of_day
    ]
    out_of_window = len(txns_raw) - len(in_win)

    by_cid: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for idx, t in enumerate(in_win):
        by_cid[t["customer_id"]].append((t["day"], idx, str(t["amount"])))

    customers = []
    cancelled_customers = 0
    cancelled_buckets = 0

    for cid in sorted(by_cid):
        rows = sorted(by_cid[cid], key=lambda item: (item[0], item[1]))
        valid, tot_f, tot_d, canc_b = aggregate_window(
            [(r[0], r[2]) for r in rows], aggregation_window_days, negative_policy
        )
        cancelled_buckets += canc_b
        if not valid:
            cancelled_customers += 1
            continue
        freq = len(valid)
        last_day = valid[-1][1]
        recency_days = float(as_of_day - last_day)
        if monetary_agg == "Sum":
            monetary = to_f64(tot_f)
        else:
            mf = tot_f / Fraction(freq)
            md = tot_d / Decimal(freq)
            assert_close_dec(mf, md, f"rfm[{name}][{cid}].monetary_mean")
            monetary = to_f64(mf)

        customers.append(
            {
                "customer_id": cid,
                "recency_days": recency_days,
                "frequency": freq,
                "monetary": monetary,
            }
        )

    return {
        "name": name,
        "config": {
            "as_of_day": as_of_day,
            "window_start": window_start,
            "aggregation_window_days": aggregation_window_days,
            "negative_amount_policy": negative_policy,
            "monetary_aggregation": monetary_agg,
        },
        "transactions": txns_raw,
        "expected": {
            "customers": customers,
            "out_of_window_excluded": out_of_window,
            "cancelled_customers_excluded": cancelled_customers,
            "cancelled_buckets_excluded": cancelled_buckets,
        },
    }


def main() -> None:
    # 1. Civil dates, leap-year rules, Unix timestamps, and TimeUnit conversions
    iso_dates = [
        "0001-01-01",
        "1600-02-29",
        "1900-02-28",
        "1900-03-01",
        "1969-12-31",
        "1970-01-01",
        "1970-01-02",
        "1999-12-31",
        "2000-02-28",
        "2000-02-29",
        "2000-03-01",
        "2023-02-28",
        "2023-03-01",
        "2024-02-28",
        "2024-02-29",
        "2024-03-01",
        "2100-02-28",
        "2100-03-01",
        "2400-02-29",
        "9999-12-31",
    ]
    civil_dates = []
    for s in iso_dates:
        y, m, d = (int(p) for p in s.split("-"))
        epoch_day = iso_to_day(s)
        is_leap = (y % 4 == 0) and (y % 100 != 0 or y % 400 == 0)
        civil_dates.append(
            {
                "iso": s,
                "year": y,
                "month": m,
                "day": d,
                "epoch_day": epoch_day,
                "is_leap_year": is_leap,
            }
        )

    day_spans = []
    span_pairs = [
        ("1900-02-28", "1900-03-01"),
        ("2000-02-28", "2000-03-01"),
        ("2024-01-01", "2025-01-01"),
        ("2023-01-01", "2024-01-01"),
        ("2024-03-01", "2024-02-28"),
        ("1970-01-01", "2024-02-29"),
        ("1969-12-31", "1970-01-01"),
    ]
    for a, b in span_pairs:
        diff = iso_to_day(b) - iso_to_day(a)
        day_spans.append({"start": a, "end": b, "days": diff})

    unix_cases = []
    for ts in [-172801, -86401, -86400, -1, 0, 86399, 86400, 1709164799, 1709164800]:
        day_r1 = ts // 86400
        day_r2 = (dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).date() - EPOCH).days
        assert day_r1 == day_r2
        unix_cases.append({"unix_seconds": ts, "epoch_day": day_r1})

    time_unit_cases = []
    unit_defs = [
        ("Days", "1"),
        ("Weeks", "7"),
        ("Months30", "30"),
        ("Years365", "365"),
        ("Years36525", "365.25"),
        ("CustomDays", "14"),
        ("CustomDays", "30.4375"),
    ]
    for unit_name, pd_s in unit_defs:
        for days_s in ["0", "7", "30", "90", "365", "1461", "-14.5"]:
            pf_val = frac(days_s) / frac(pd_s)
            pd_val = dec(days_s) / dec(pd_s)
            assert_close_dec(pf_val, pd_val, f"time_unit[{unit_name}]({days_s})")
            back_f = pf_val * frac(pd_s)
            back_d = pd_val * dec(pd_s)
            assert_close_dec(back_f, back_d, f"time_unit_inv[{unit_name}]({days_s})")
            time_unit_cases.append(
                {
                    "unit": unit_name,
                    "period_days": float(pd_s),
                    "days": float(days_s),
                    "periods": to_f64(pf_val),
                }
            )

    # 2. CBS cases
    d_jan1 = iso_to_day("2024-01-01")
    d_jan8 = iso_to_day("2024-01-08")
    d_jan15 = iso_to_day("2024-01-15")
    d_jan22 = iso_to_day("2024-01-22")
    d_feb1 = iso_to_day("2024-02-01")
    d_feb29 = iso_to_day("2024-02-29")
    d_mar15 = iso_to_day("2024-03-15")
    d_mar31 = iso_to_day("2024-03-31")
    d_apr15 = iso_to_day("2024-04-15")

    txns_basic = [
        # Unsorted intentionally to verify deterministic sorting by (customer_id, day).
        {"customer_id": 30, "day": d_mar31, "amount": 55.0},  # Zero-tenure on calibration_end!
        {"customer_id": 10, "day": d_feb29, "amount": 35.5},
        {"customer_id": 10, "day": d_jan1, "amount": 20.25},
        {"customer_id": 10, "day": d_jan1, "amount": 29.75},  # Same-day acquisition line item
        {"customer_id": 10, "day": d_jan15, "amount": 40.0},
        {"customer_id": 10, "day": d_jan15, "amount": 10.0},  # Same-day repeat line item
        {"customer_id": 10, "day": d_apr15, "amount": 99.0},  # Post-calibration (excluded)
        {"customer_id": 20, "day": d_feb1, "amount": 80.0},   # Single-order customer (x=0)
        {"customer_id": 20, "day": d_feb1, "amount": 20.0},   # Same-day acquisition line item
        {"customer_id": 40, "day": d_apr15, "amount": 15.0},  # Post-calibration only
    ]

    txns_credit_notes = [
        # Customer 1: partial same-day refund on repeat purchase
        {"customer_id": 1, "day": 100, "amount": 100.0},
        {"customer_id": 1, "day": 114, "amount": 80.0},
        {"customer_id": 1, "day": 114, "amount": -30.0},
        # Customer 2: full same-day cancellation on repeat day -> x stays 0
        {"customer_id": 2, "day": 100, "amount": 120.0},
        {"customer_id": 2, "day": 121, "amount": 60.0},
        {"customer_id": 2, "day": 121, "amount": -60.0},
        # Customer 3: standalone later refund on day 128 -> not a repeat order, debits total_spend
        {"customer_id": 3, "day": 100, "amount": 100.0},
        {"customer_id": 3, "day": 114, "amount": 75.0},
        {"customer_id": 3, "day": 128, "amount": -25.0},
        # Customer 4: fully cancelled customer (only bucket nets to 0 with negative)
        {"customer_id": 4, "day": 107, "amount": 50.0},
        {"customer_id": 4, "day": 107, "amount": -50.0},
        # Customer 5: pure $0.00 order (no negative transaction -> kept!)
        {"customer_id": 5, "day": 107, "amount": 0.0},
        {"customer_id": 5, "day": 121, "amount": 42.5},
    ]

    txns_weekly_neg_epoch = [
        # Negative epoch days (1969) to verify Euclidean floor division!
        {"customer_id": 7, "day": -14, "amount": 10.0},
        {"customer_id": 7, "day": -10, "amount": 15.0},  # Same 7-day bucket [-14..-8]
        {"customer_id": 7, "day": -7, "amount": 30.0},   # Bucket [-7..-1]
        {"customer_id": 7, "day": -2, "amount": 20.0},   # Same bucket [-7..-1]
        {"customer_id": 7, "day": 0, "amount": 40.0},    # Bucket [0..6]
        {"customer_id": 8, "day": -5, "amount": 12.5},
        {"customer_id": 8, "day": -1, "amount": 7.5},    # Same bucket [-7..-1] -> x=0
    ]

    cbs_cases = [
        compute_cbs_case(
            "same_day_dedup_weeks_exclude_zero_tenure",
            txns_basic,
            d_mar31,
            "7",
            1,
            "Refuse",
            "Exclude",
        ),
        compute_cbs_case(
            "same_day_dedup_days_keep_zero_tenure",
            txns_basic,
            d_mar31,
            "1",
            1,
            "Refuse",
            "Keep",
        ),
        compute_cbs_case(
            "raw_events_window_zero",
            [
                {"customer_id": 1, "day": d_jan1, "amount": 12.5},
                {"customer_id": 1, "day": d_jan1, "amount": 17.5},
                {"customer_id": 2, "day": d_jan1, "amount": 10.0},
                {"customer_id": 2, "day": d_jan8, "amount": 20.0},
                {"customer_id": 2, "day": d_jan8, "amount": 30.0},
            ],
            d_jan22,
            "7",
            0,
            "Refuse",
            "Exclude",
        ),
        compute_cbs_case(
            "weekly_buckets_negative_epoch_days",
            txns_weekly_neg_epoch,
            14,
            "7",
            7,
            "Refuse",
            "Exclude",
        ),
        compute_cbs_case(
            "net_within_bucket_credit_notes",
            txns_credit_notes,
            142,
            "7",
            1,
            "NetWithinBucket",
            "Exclude",
        ),
        compute_cbs_case(
            "keep_signed_credit_notes",
            txns_credit_notes,
            142,
            "7",
            1,
            "KeepSigned",
            "Exclude",
        ),
    ]

    # 3. CBS split cases
    txns_split = [
        # Customer 101: active in calibration and holdout (with same-day dedup & partial refund in holdout)
        {"customer_id": 101, "day": d_jan1, "amount": 50.0},
        {"customer_id": 101, "day": d_jan1, "amount": 25.0},
        {"customer_id": 101, "day": d_feb1, "amount": 60.0},
        {"customer_id": 101, "day": d_apr15, "amount": 80.0},
        {"customer_id": 101, "day": d_apr15, "amount": -20.0},
        {"customer_id": 101, "day": iso_to_day("2024-05-10"), "amount": 45.0},
        {"customer_id": 101, "day": iso_to_day("2024-07-05"), "amount": 999.0},  # Post-holdout
        # Customer 102: active in calibration, zero holdout orders
        {"customer_id": 102, "day": d_jan15, "amount": 30.0},
        # Customer 103: active in calibration, standalone holdout refund -> holdout_transactions=0, holdout_spend=-15
        {"customer_id": 103, "day": d_jan8, "amount": 40.0},
        {"customer_id": 103, "day": d_mar15, "amount": 55.0},
        {"customer_id": 103, "day": d_apr15, "amount": -15.0},
        # Customer 104: zero-tenure on calibration_end (excluded)
        {"customer_id": 104, "day": d_mar31, "amount": 20.0},
        {"customer_id": 104, "day": d_apr15, "amount": 30.0},
        # Customer 105: holdout-only customer (excluded)
        {"customer_id": 105, "day": d_apr15, "amount": 70.0},
        # Customer 106: fully cancelled in calibration (excluded)
        {"customer_id": 106, "day": d_feb1, "amount": 50.0},
        {"customer_id": 106, "day": d_feb1, "amount": -50.0},
        {"customer_id": 106, "day": d_apr15, "amount": 90.0},
    ]

    cbs_split_cases = [
        compute_cbs_split_case(
            "calibration_holdout_net_credit_notes",
            txns_split,
            d_mar31,
            iso_to_day("2024-06-30"),
            "7",
            1,
            "NetWithinBucket",
            "Exclude",
        ),
        compute_cbs_split_case(
            "calibration_holdout_keep_signed_keep_zero_tenure",
            txns_split,
            d_mar31,
            iso_to_day("2024-06-30"),
            "30",
            7,
            "KeepSigned",
            "Keep",
        ),
    ]

    # 4. BG/BB discrete opportunity cases
    annual_bounds = [
        iso_to_day("2020-01-01"),
        iso_to_day("2021-01-01"),
        iso_to_day("2022-01-01"),
        iso_to_day("2023-01-01"),
        iso_to_day("2024-01-01"),
        iso_to_day("2025-01-01"),
        iso_to_day("2026-01-01"),
    ]
    txns_bgbb_annual = [
        # Out of window (before 2020 and on/after 2026-01-01)
        {"customer_id": 1, "day": iso_to_day("2019-12-31"), "amount": 10.0},
        {"customer_id": 1, "day": iso_to_day("2026-01-01"), "amount": 10.0},
        # Customer 1: acquired 2020 (opp 0), repeats in 2021 (two gifts collapsed!), 2024 (leap day!)
        {"customer_id": 1, "day": iso_to_day("2020-02-29"), "amount": 50.0},
        {"customer_id": 1, "day": iso_to_day("2021-03-10"), "amount": 30.0},
        {"customer_id": 1, "day": iso_to_day("2021-11-20"), "amount": 45.0},
        {"customer_id": 1, "day": iso_to_day("2024-02-29"), "amount": 65.0},
        # Customer 2: acquired 2020 (opp 0), never repeated -> x=0, t_x=0, n=5
        {"customer_id": 2, "day": iso_to_day("2020-07-04"), "amount": 25.0},
        # Customer 3: acquired 2022 (opp 2), repeated 2023 and 2025 -> x=2, t_x=3, n=3
        {"customer_id": 3, "day": iso_to_day("2022-06-01"), "amount": 40.0},
        {"customer_id": 3, "day": iso_to_day("2023-01-01"), "amount": 50.0},
        {"customer_id": 3, "day": iso_to_day("2025-12-31"), "amount": 70.0},
        # Customer 4: acquired in final opp 5 (2025) -> n=0 (excluded)
        {"customer_id": 4, "day": iso_to_day("2025-05-05"), "amount": 35.0},
    ]

    bgbb_cases = [
        compute_bgbb_case(
            "annual_calendar_full_window",
            txns_bgbb_annual,
            annual_bounds,
            0,
            5,
            "Refuse",
            "Exclude",
        ),
        compute_bgbb_case(
            "annual_calendar_sub_window",
            txns_bgbb_annual,
            annual_bounds,
            1,
            4,
            "Refuse",
            "Exclude",
        ),
        compute_bgbb_case(
            "uniform_opportunities_net_returns",
            [
                # Opp 0: [0, 30), Opp 1: [30, 60), Opp 2: [60, 90), Opp 3: [90, 120)
                {"customer_id": 11, "day": 5, "amount": 100.0},
                {"customer_id": 11, "day": 35, "amount": 80.0},
                {"customer_id": 11, "day": 40, "amount": -20.0},  # Net +60 in opp 1
                {"customer_id": 11, "day": 95, "amount": 50.0},
                {"customer_id": 11, "day": 100, "amount": -50.0}, # Cancelled opp 3! t_x stays 1!
                {"customer_id": 12, "day": 10, "amount": 40.0},
                {"customer_id": 12, "day": 20, "amount": -40.0},  # Fully cancelled
            ],
            [0, 30, 60, 90, 120],
            0,
            3,
            "NetWithinBucket",
            "Exclude",
        ),
    ]

    # 5. sBG cohort survivor cases
    sbg_single_subs = [
        {"start_day": 0, "end_day": 0},      # Never served (survived 0)
        {"start_day": 0, "end_day": 29},     # Leaves in period 1 (survived 0)
        {"start_day": 0, "end_day": 30},     # Served for days 0 to 29, not renewed (survived 0)
        {"start_day": 0, "end_day": 59},     # Survived 1
        {"start_day": 0, "end_day": 60},     # Renewed once (survived 1)
        {"start_day": 0, "end_day": 89},     # Survived 2
        {"start_day": 0, "end_day": 90},     # Survived 2
        {"start_day": 0, "end_day": 120},    # Survived 3
        {"start_day": 0, "end_day": 160},    # Future churn > obs_end=150 -> right-censored active!
        {"start_day": 0, "end_day": None},   # Active -> right-censored active!
        {"start_day": 151, "end_day": None}, # Post-observation start -> excluded!
    ]

    sbg_staggered_subs = [
        {"start_day": 0, "end_day": None},   # Obs 3 periods, capped to T_common=2
        {"start_day": 5, "end_day": 20},     # Churned at day 15 -> survived 0
        {"start_day": 10, "end_day": 45},    # Duration 35 -> survived 1
        {"start_day": 14, "end_day": None},  # Latest start: 90 - 14 = 76 -> T_common = 2!
        {"start_day": 14, "end_day": 74},    # Duration 60 -> survived 1
    ]

    sbg_cohort_cases = [
        {
            "name": "single_cohort_30d_right_censored",
            "observation_end": 150,
            "period_days": 30.0,
            "subscriptions": sbg_single_subs,
            "expected": build_sbg_cohort_dual(sbg_single_subs, 150, "30"),
        },
        {
            "name": "staggered_start_common_horizon",
            "observation_end": 90,
            "period_days": 30.0,
            "subscriptions": sbg_staggered_subs,
            "expected": build_sbg_cohort_dual(sbg_staggered_subs, 90, "30"),
        },
        {
            "name": "fractional_year_36525_period",
            "observation_end": 1461,
            "period_days": 365.25,
            "subscriptions": [
                {"start_day": 0, "end_day": 365},   # 365 / 365.25 < 1 -> survived 0
                {"start_day": 0, "end_day": 366},   # 366 / 365.25 >= 1 -> survived 1
                {"start_day": 0, "end_day": 731},   # 731 / 365.25 >= 2 -> survived 2
                {"start_day": 0, "end_day": 1096},  # 1096 / 365.25 >= 3 -> survived 3
                {"start_day": 0, "end_day": None},  # 1461 / 365.25 == 4 -> survived 4
            ],
            "expected": build_sbg_cohort_dual(
                [
                    {"start_day": 0, "end_day": 365},
                    {"start_day": 0, "end_day": 366},
                    {"start_day": 0, "end_day": 731},
                    {"start_day": 0, "end_day": 1096},
                    {"start_day": 0, "end_day": None},
                ],
                1461,
                "365.25",
            ),
        },
    ]

    matrix_subs_calendar = [
        # Jan 2024 cohort
        {"start_day": iso_to_day("2024-01-05"), "end_day": iso_to_day("2024-01-20")},
        {"start_day": iso_to_day("2024-01-10"), "end_day": iso_to_day("2024-02-25")},
        {"start_day": iso_to_day("2024-01-15"), "end_day": None},
        # Feb 2024 cohort (leap month!)
        {"start_day": iso_to_day("2024-02-10"), "end_day": iso_to_day("2024-03-20")},
        {"start_day": iso_to_day("2024-02-29"), "end_day": None},
        # Mar 2024 cohort
        {"start_day": iso_to_day("2024-03-15"), "end_day": iso_to_day("2024-04-20")},
        {"start_day": iso_to_day("2024-03-25"), "end_day": None},
        # Post-observation (excluded)
        {"start_day": iso_to_day("2024-07-05"), "end_day": None},
    ]

    sbg_matrix_cases = [
        compute_sbg_matrix_case(
            "calendar_month_triangle",
            matrix_subs_calendar,
            iso_to_day("2024-06-30"),
            "30",
            {"kind": "CalendarMonth"},
        ),
        compute_sbg_matrix_case(
            "calendar_quarter_grouping",
            matrix_subs_calendar
            + [
                {"start_day": iso_to_day("2024-04-05"), "end_day": None},
                {"start_day": iso_to_day("2024-05-01"), "end_day": iso_to_day("2024-06-05")},
            ],
            iso_to_day("2024-09-30"),
            "30",
            {"kind": "CalendarQuarter"},
        ),
        compute_sbg_matrix_case(
            "fixed_days_negative_epoch",
            [
                {"start_day": -14, "end_day": -5},
                {"start_day": -10, "end_day": None},
                {"start_day": -7, "end_day": 5},
                {"start_day": -1, "end_day": None},
            ],
            30,
            "7",
            {"kind": "FixedDays", "window_days": 7},
        ),
    ]

    # 6. RFM cases
    txns_rfm = [
        {"customer_id": 1, "day": 90, "amount": 50.0},   # Before window_start=100 (excluded in windowed)
        {"customer_id": 1, "day": 100, "amount": 25.0},
        {"customer_id": 1, "day": 100, "amount": 75.0},  # Same day -> 100.0
        {"customer_id": 1, "day": 120, "amount": 50.0},
        {"customer_id": 1, "day": 135, "amount": 200.0}, # After as_of_day=130 (excluded)
        {"customer_id": 2, "day": 110, "amount": 80.0},
        {"customer_id": 2, "day": 125, "amount": -20.0}, # Standalone credit note
        {"customer_id": 3, "day": 128, "amount": 40.0},
        {"customer_id": 3, "day": 128, "amount": -40.0}, # Fully cancelled
        {"customer_id": 4, "day": 130, "amount": 15.0},  # Bought on as_of_day -> recency 0
    ]

    rfm_cases = [
        compute_rfm_case(
            "rfm_sum_windowed_net_returns",
            txns_rfm,
            130,
            100,
            1,
            "NetWithinBucket",
            "Sum",
        ),
        compute_rfm_case(
            "rfm_mean_windowed_net_returns",
            txns_rfm,
            130,
            100,
            1,
            "NetWithinBucket",
            "Mean",
        ),
        compute_rfm_case(
            "rfm_weekly_bucket_max_day_recency",
            [
                {"customer_id": 10, "day": 0, "amount": 20.0},
                {"customer_id": 10, "day": 5, "amount": 30.0},   # Same 7-day bucket; max_day = 5
                {"customer_id": 10, "day": 14, "amount": 40.0},
                {"customer_id": 10, "day": 19, "amount": 60.0},  # Same 7-day bucket; max_day = 19
            ],
            25,
            None,
            7,
            "Refuse",
            "Sum",
        ),
    ]

    payload = {
        "schema_version": 1,
        "civil_dates": civil_dates,
        "day_spans": day_spans,
        "unix_timestamps": unix_cases,
        "time_units": time_unit_cases,
        "cbs_cases": cbs_cases,
        "cbs_split_cases": cbs_split_cases,
        "bgbb_cases": bgbb_cases,
        "sbg_cohort_cases": sbg_cohort_cases,
        "sbg_matrix_cases": sbg_matrix_cases,
        "rfm_cases": rfm_cases,
    }

    repo_root = Path(__file__).resolve().parents[3]
    out_path = repo_root / "tests" / "fixtures" / "clv_prep_keys.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path.relative_to(repo_root)} successfully.")


if __name__ == "__main__":
    main()
