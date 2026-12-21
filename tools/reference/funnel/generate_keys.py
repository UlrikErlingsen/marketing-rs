#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for the conversion funnel and survival module.

Most answers are computed by two routes that must agree to 1e-40, relative to the larger of the
value and 1, before emitting binary64 values. The answers with one calculation are listed below.

  - Multi-step conversion funnels & Wilson (1927) score intervals:
      Route 1: Exact rational arithmetic (`fractions.Fraction`) for conversion/drop-off rates,
               combined with 80-digit `decimal.Decimal` rationalized Wilson bounds using an
               80-digit inverse standard normal critical value `z` solved by Halley iteration
               on a positive-term series for `erf` (on `erfc` above a confidence of 0.5).
      Route 2: 80-digit `decimal.Decimal` classic center +/- half-width Wilson formula using
               `z` solved by bisection on `erfc` (series, or continued fraction above 2.5);
               `z` must also match Python's `statistics.NormalDist` to 1e-13.
  - Kaplan-Meier (1958) survival, Greenwood variance, log-log CI, Nelson-Aalen
    cumulative hazard, median survival, and RMST, in this crate's formulas:
      Route 1: Exact rational `fractions.Fraction` product-limit survival `S(t_j)`, exact
               rational Greenwood sum `G_j` and variance `S(t_j)^2 * G_j`, exact rational
               Nelson-Aalen cumulative hazard `H(t_j)`, and exact rational RMST integral; plus
               80-digit `Decimal` standard errors and log-log CI via `S^{exp(+- z * SE_ll)}`.
      Route 2: 80-digit `decimal.Decimal` log-space accumulation `exp(sum ln(1 - d_k / n_k))`,
               a step-function sum over breakpoints for RMST, and
               `exp(ln_S * exp(+- z * sqrt(G_j) / (-ln_S)))` for the log-log CI.
      One calculation (route 1 only): the median survival (the first time with
      `S(t_j) <= 1/2`), the survival and cumulative hazard at the query times (read from the
      route-1 steps), and the event and censoring counts.
  - Two-sample Mantel-Haenszel log-rank test, in this crate's formula:
      Route 1: Exact rational `fractions.Fraction` hypergeometric expectations `E_a, E_b`,
               variance `V = sum_j n_a n_b d (n - d) / (n^2 (n - 1))`, and statistic
               `chi^2 = (O_a - E_a)^2 / V`; plus 80-digit `Decimal` `erfc(sqrt(chi^2 / 2))`
               by a series up to 3.5 and a continued fraction above.
      Route 2: 80-digit `decimal.Decimal` sums of the expectations, the variance and the
               score `sum_j (d_a n_b - d_b n_a) / n`, and `erfc` by an alternating series up to
               2.5 and the same continued fraction above. Above 3.5 both `erfc` routes use that
               continued fraction; the p-value must also match Python's `math.erfc` to 1e-13.
               The observed counts and the number of distinct event times are counted once.

Sources:
  - E. B. Wilson (1927), "Probable Inference, the Law of Succession, and Statistical Inference,"
    Journal of the American Statistical Association 22(158), 209-212.
  - M. Greenwood (1926, not opened), "The Natural Duration of Cancer," Reports on Public Health and Medical
    Subjects, No. 33, HMSO, London.
  - E. L. Kaplan and P. Meier (1958), "Nonparametric Estimation from Incomplete Observations,"
    Journal of the American Statistical Association 53(282), 457-481.
  - N. Mantel (1966, not opened), "Evaluation of Survival Data and Two New Rank Order Statistics Arising in
    Its Consideration," Cancer Chemotherapy Reports 50(3), 163-170.
  - W. Nelson (1972, not opened), "Theory and Applications of Hazard Plotting for Censored Failure Data,"
    Technometrics 14(4), 945-966.
  - O. O. Aalen (1978, not opened), "Nonparametric Inference for a Family of Counting Processes," The Annals
    of Statistics 6(4), 701-726.
  - J. D. Kalbfleisch and R. L. Prentice (1980, not opened), The Statistical Analysis of Failure Time Data,
    John Wiley & Sons, New York.

Usage:
    python3 tools/reference/funnel/generate_keys.py

Writes tests/fixtures/funnel_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import decimal
import json
import math
import statistics
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

decimal.getcontext().prec = 80

CROSS_CHECK_TOL = Decimal("1e-40")


def compute_pi_dec() -> Decimal:
    """Machin-like formula for pi to 80 digits in Decimal."""
    with decimal.localcontext() as ctx:
        ctx.prec = 100

        def arctan_inv(inv_x: int) -> Decimal:
            x2 = Decimal(inv_x * inv_x)
            term = Decimal(1) / Decimal(inv_x)
            total = term
            k = 1
            while True:
                term = -term / x2
                add = term / Decimal(2 * k + 1)
                if add == 0:
                    break
                total += add
                k += 1
            return total

        pi = Decimal(4) * (Decimal(4) * arctan_inv(5) - arctan_inv(239))
    return +pi


PI_DEC = compute_pi_dec()
SQRT_PI_DEC = PI_DEC.sqrt()
TWO_OVER_SQRT_PI_DEC = Decimal(2) / SQRT_PI_DEC
SQRT_2_DEC = Decimal(2).sqrt()


def dec(x: str | int | float | Fraction | Decimal) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if isinstance(x, Fraction):
        return Decimal(x.numerator) / Decimal(x.denominator)
    if isinstance(x, float):
        return Decimal(repr(x))
    return Decimal(str(x))


def frac_from_str(s: str) -> Fraction:
    return Fraction(s)


def assert_close_dec(expected_val: Fraction | Decimal, actual_dec: Decimal, label: str) -> None:
    expected_dec = dec(expected_val)
    scale = max(abs(expected_dec), Decimal(1))
    err = abs(expected_dec - actual_dec)
    if err > CROSS_CHECK_TOL * scale:
        raise AssertionError(
            f"Dual-route mismatch for {label}: route1={expected_dec}, route2={actual_dec}, err={err}"
        )


# ---------------------------------------------------------------------------
# 80-digit erf / erfc / inverse standard normal CDF (two independent routes)
# ---------------------------------------------------------------------------


def erf_series_dec(x: Decimal) -> Decimal:
    """Route 1: Positive-term Kummer/Maclaurin series for erf(x) at 100-digit working precision."""
    if x == 0:
        return Decimal(0)
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        x = +x
        x2 = x * x
        two_x2 = Decimal(2) * x2
        term = x
        total = x
        n = 1
        while True:
            term = term * two_x2 / Decimal(2 * n + 1)
            nxt = total + term
            if nxt == total:
                break
            total = nxt
            n += 1
        res = (Decimal(2) / PI_DEC.sqrt()) * (-x2).exp() * total
    return +res


def erfc_cf_dec(x: Decimal) -> Decimal:
    """Laplace continued fraction for erfc(x) (x > 0) via modified Lentz at 100 digits; both routes use it for large x."""
    if x == 0:
        return Decimal(1)
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        x = +x
        tiny = Decimal("1e-90")
        f = x
        c = x
        d = Decimal(0)
        n = 1
        while n <= 2000:
            an = Decimal(n) / Decimal(2)
            d = x + an * d
            if abs(d) < tiny:
                d = tiny
            c = x + an / c
            if abs(c) < tiny:
                c = tiny
            d = Decimal(1) / d
            delta = c * d
            f *= delta
            if abs(delta - Decimal(1)) < Decimal("1e-95"):
                break
            n += 1
        res = (-x * x).exp() / (PI_DEC.sqrt() * f)
    return +res


def erfc_dec_route1(x: Decimal) -> Decimal:
    if x == 0:
        return Decimal(1)
    if x <= Decimal("3.5"):
        return Decimal(1) - erf_series_dec(x)
    return erfc_cf_dec(x)


def erfc_dec_route2(x: Decimal) -> Decimal:
    """Independent alternating power series for erf(x) (small x) or continued fraction (large x)."""
    if x == 0:
        return Decimal(1)
    if x <= Decimal("2.5"):
        with decimal.localcontext() as ctx:
            ctx.prec = 100
            x = +x
            x2 = x * x
            term = x
            total = x
            n = 1
            while True:
                term = -term * x2 / Decimal(n)
                add = term / Decimal(2 * n + 1)
                nxt = total + add
                if nxt == total:
                    break
                total = nxt
                n += 1
            erf_val = (Decimal(2) / PI_DEC.sqrt()) * total
            res = Decimal(1) - erf_val
        return +res
    return erfc_cf_dec(x)


def normal_z_route1(conf: Decimal) -> Decimal:
    """Route 1: Solve erf(u) = conf via Halley iteration at 100-digit working precision."""
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        conf = +conf
        nd = statistics.NormalDist()
        p_init = 0.5 + 0.5 * float(conf)
        u = Decimal(repr(nd.inv_cdf(p_init))) / SQRT_2_DEC
        two_over_sqrt_pi = Decimal(2) / PI_DEC.sqrt()
        alpha = Decimal(1) - conf
        for _ in range(12):
            if conf <= Decimal("0.5"):
                diff = erf_series_dec(u) - conf
                fp = two_over_sqrt_pi * (-u * u).exp()
            else:
                diff = erfc_dec_route1(u) - alpha
                fp = -two_over_sqrt_pi * (-u * u).exp()
            w = diff / fp
            step = w / (Decimal(1) + u * w)
            u -= step
            if abs(step) < Decimal("1e-92") * max(abs(u), Decimal(1)):
                break
        z = SQRT_2_DEC * u
    return +z


def normal_z_route2(conf: Decimal) -> Decimal:
    """Route 2: Pure bisection on erfc_dec_route2(u) = 1 - conf at 100-digit precision."""
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        conf = +conf
        alpha = Decimal(1) - conf
        lo = Decimal(0)
        hi = Decimal(1)
        while erfc_dec_route2(hi) > alpha:
            hi *= Decimal(2)
        for _ in range(340):
            mid = (lo + hi) / Decimal(2)
            if erfc_dec_route2(mid) > alpha:
                lo = mid
            else:
                hi = mid
        z = SQRT_2_DEC * (lo + hi) / Decimal(2)
    return +z


def get_checked_z(conf_str: str) -> Decimal:
    c = Decimal(conf_str)
    z1 = normal_z_route1(c)
    z2 = normal_z_route2(c)
    assert_close_dec(z1, z2, f"normal_z({conf_str})")
    # Also cross-check against Python stdlib NormalDist to 1e-13.
    z_std = statistics.NormalDist().inv_cdf(0.5 + 0.5 * float(conf_str))
    if abs(float(z1) - z_std) > 1e-13 * max(1.0, abs(z_std)):
        raise AssertionError(f"NormalDist mismatch for {conf_str}: {float(z1)} vs {z_std}")
    return z1


# ---------------------------------------------------------------------------
# Wilson (1927) score interval & multi-step funnel
# ---------------------------------------------------------------------------


def wilson_route1(k: int, n: int, z: Decimal) -> tuple[Decimal, Decimal]:
    """Route 1: Rationalized cancellation-free Wilson bounds."""
    if k == 0:
        z2 = z * z
        return Decimal(0), z2 / (Decimal(n) + z2)
    if k == n:
        z2 = z * z
        return Decimal(n) / (Decimal(n) + z2), Decimal(1)
    kf = Decimal(k)
    nf = Decimal(n)
    p = dec(Fraction(k, n))
    q = dec(Fraction(n - k, n))
    z2 = z * z
    a = kf + z2 / Decimal(2)
    b = z * (kf * q + z2 / Decimal(4)).sqrt()
    lo = (kf * p) / (a + b)
    hi = (a + b) / (nf + z2)
    return lo, hi


def wilson_route2(k: int, n: int, z: Decimal) -> tuple[Decimal, Decimal]:
    """Route 2: Classic Wilson (1927) center +/- half-width formula."""
    nf = Decimal(n)
    p = Decimal(k) / nf
    z2 = z * z
    denom = Decimal(1) + z2 / nf
    center = (p + z2 / (Decimal(2) * nf)) / denom
    half = (z / denom) * ((p * (Decimal(1) - p)) / nf + z2 / (Decimal(4) * nf * nf)).sqrt()
    return center - half, center + half


def compute_funnel_case(name: str, counts: list[int], conf_str: str) -> dict:
    z = get_checked_z(conf_str)
    initial = counts[0]
    final = counts[-1]

    overall_f = Fraction(final, initial)
    overall_d = Decimal(final) / Decimal(initial)
    assert_close_dec(overall_f, overall_d, f"{name}.overall_rate")

    ov_lo1, ov_hi1 = wilson_route1(final, initial, z)
    ov_lo2, ov_hi2 = wilson_route2(final, initial, z)
    assert_close_dec(ov_lo1, ov_lo2, f"{name}.overall_ci.lower")
    assert_close_dec(ov_hi1, ov_hi2, f"{name}.overall_ci.upper")

    steps_out = []
    for idx in range(len(counts) - 1):
        entered = counts[idx]
        converted = counts[idx + 1]
        dropped = entered - converted
        cum_f = Fraction(converted, initial)
        cum_d = Decimal(converted) / Decimal(initial)
        assert_close_dec(cum_f, cum_d, f"{name}.step[{idx}].cum")

        if entered == 0:
            step_rate = None
            drop_rate = None
            step_ci = None
        else:
            sr_f = Fraction(converted, entered)
            sr_d = Decimal(converted) / Decimal(entered)
            dr_f = Fraction(dropped, entered)
            dr_d = Decimal(dropped) / Decimal(entered)
            assert_close_dec(sr_f, sr_d, f"{name}.step[{idx}].rate")
            assert_close_dec(dr_f, dr_d, f"{name}.step[{idx}].drop")
            lo1, hi1 = wilson_route1(converted, entered, z)
            lo2, hi2 = wilson_route2(converted, entered, z)
            assert_close_dec(lo1, lo2, f"{name}.step[{idx}].ci.lower")
            assert_close_dec(hi1, hi2, f"{name}.step[{idx}].ci.upper")
            step_rate = float(sr_d)
            drop_rate = float(dr_d)
            step_ci = {"lower": float(lo1), "upper": float(hi1)}

        steps_out.append(
            {
                "entered": entered,
                "converted": converted,
                "dropped": dropped,
                "step_conversion_rate": step_rate,
                "drop_off_rate": drop_rate,
                "cumulative_conversion_rate": float(cum_d),
                "step_ci": step_ci,
            }
        )

    return {
        "name": name,
        "counts": counts,
        "confidence": float(conf_str),
        "expected": {
            "initial_count": initial,
            "final_count": final,
            "overall_conversion_rate": float(overall_d),
            "overall_ci": {"lower": float(ov_lo1), "upper": float(ov_hi1)},
            "steps": steps_out,
        },
    }


# ---------------------------------------------------------------------------
# Kaplan-Meier (1958), Greenwood variance, log-log CI, Nelson-Aalen, RMST
# ---------------------------------------------------------------------------


def compute_km_case(
    name: str,
    obs_raw: list[tuple[str, bool]],
    conf_str: str,
    rmst_horizons: list[str],
    query_times: list[str],
) -> dict:
    z = get_checked_z(conf_str)
    obs_frac = [(frac_from_str(t), ev) for t, ev in obs_raw]
    obs_dec = [(Decimal(t), ev) for t, ev in obs_raw]

    # Group by distinct timestamp.
    by_time_f: dict[Fraction, list[bool]] = {}
    for t, ev in obs_frac:
        by_time_f.setdefault(t, []).append(ev)
    distinct_times_f = sorted(by_time_f.keys())
    max_time_f = distinct_times_f[-1]

    # Route 1: Exact rational arithmetic (plus 80-digit Decimal for log-log CI).
    n_at_risk = len(obs_frac)
    s_f = Fraction(1, 1)
    g_f = Fraction(0, 1)
    h_f = Fraction(0, 1)
    median_f: Fraction | None = None
    steps_r1 = []
    total_events = 0
    total_censored = 0

    for t in distinct_times_f:
        evs = by_time_f[t]
        d_j = sum(1 for e in evs if e)
        c_j = len(evs) - d_j
        total_events += d_j
        total_censored += c_j
        if d_j > 0:
            n_j = n_at_risk
            h_f += Fraction(d_j, n_j)
            if d_j == n_j:
                s_f = Fraction(0, 1)
                var_f = Fraction(0, 1)
                se_d = Decimal(0)
                ci_r1 = None
                if median_f is None:
                    median_f = t
            else:
                s_f *= Fraction(n_j - d_j, n_j)
                g_f += Fraction(d_j, n_j * (n_j - d_j))
                var_f = s_f * s_f * g_f
                se_d = dec(var_f).sqrt()
                s_d = dec(s_f)
                ln_s_d = s_d.ln()
                se_ll = dec(g_f).sqrt() / (-ln_s_d)
                lo = s_d ** ((z * se_ll).exp())
                hi = s_d ** ((-z * se_ll).exp())
                ci_r1 = (lo, hi)
                if median_f is None and s_f <= Fraction(1, 2):
                    median_f = t
            steps_r1.append(
                {
                    "time_f": t,
                    "at_risk": n_j,
                    "events": d_j,
                    "censored": c_j,
                    "survival_f": s_f,
                    "variance_f": var_f,
                    "std_error_d": se_d,
                    "ci": ci_r1,
                    "cum_hazard_f": h_f,
                }
            )
        n_at_risk -= d_j + c_j

    # Route 2: Independent 80-digit Decimal log-space formulation.
    by_time_d: dict[Decimal, list[bool]] = {}
    for t, ev in obs_dec:
        by_time_d.setdefault(t, []).append(ev)
    distinct_times_d = sorted(by_time_d.keys())

    n_at_risk_2 = len(obs_dec)
    log_s_2 = Decimal(0)
    g_2 = Decimal(0)
    h_2 = Decimal(0)
    steps_r2 = []

    for t in distinct_times_d:
        evs = by_time_d[t]
        d_j = sum(1 for e in evs if e)
        c_j = len(evs) - d_j
        if d_j > 0:
            n_j = n_at_risk_2
            h_2 += Decimal(d_j) / Decimal(n_j)
            if d_j == n_j:
                s_2 = Decimal(0)
                var_2 = Decimal(0)
                se_2 = Decimal(0)
                ci_r2 = None
            else:
                log_s_2 += (Decimal(n_j - d_j) / Decimal(n_j)).ln()
                s_2 = log_s_2.exp()
                g_2 += Decimal(d_j) / (Decimal(n_j) * Decimal(n_j - d_j))
                var_2 = s_2 * s_2 * g_2
                se_2 = s_2 * g_2.sqrt()
                se_ll_2 = g_2.sqrt() / (-log_s_2)
                lo_2 = (log_s_2 * (z * se_ll_2).exp()).exp()
                hi_2 = (log_s_2 * (-z * se_ll_2).exp()).exp()
                ci_r2 = (lo_2, hi_2)
            steps_r2.append(
                {
                    "time_d": t,
                    "survival_d": s_2,
                    "variance_d": var_2,
                    "std_error_d": se_2,
                    "ci": ci_r2,
                    "cum_hazard_d": h_2,
                }
            )
        n_at_risk_2 -= d_j + c_j

    assert len(steps_r1) == len(steps_r2)
    steps_out = []
    for i, (r1, r2) in enumerate(zip(steps_r1, steps_r2)):
        assert_close_dec(r1["time_f"], r2["time_d"], f"{name}.step[{i}].time")
        assert_close_dec(r1["survival_f"], r2["survival_d"], f"{name}.step[{i}].survival")
        assert_close_dec(r1["variance_f"], r2["variance_d"], f"{name}.step[{i}].variance")
        assert_close_dec(r1["std_error_d"], r2["std_error_d"], f"{name}.step[{i}].std_error")
        assert_close_dec(r1["cum_hazard_f"], r2["cum_hazard_d"], f"{name}.step[{i}].cum_hazard")
        if r1["ci"] is None:
            assert r2["ci"] is None
            ci_out = None
        else:
            assert r2["ci"] is not None
            assert_close_dec(r1["ci"][0], r2["ci"][0], f"{name}.step[{i}].ci.lower")
            assert_close_dec(r1["ci"][1], r2["ci"][1], f"{name}.step[{i}].ci.upper")
            ci_out = {"lower": float(r1["ci"][0]), "upper": float(r1["ci"][1])}
        steps_out.append(
            {
                "time": float(dec(r1["time_f"])),
                "at_risk": r1["at_risk"],
                "events": r1["events"],
                "censored": r1["censored"],
                "survival": float(dec(r1["survival_f"])),
                "variance": float(dec(r1["variance_f"])),
                "std_error": float(r1["std_error_d"]),
                "ci": ci_out,
                "cumulative_hazard": float(dec(r1["cum_hazard_f"])),
            }
        )

    def rmst_route1(tau_f: Fraction) -> Fraction:
        area = Fraction(0, 1)
        prev_t = Fraction(0, 1)
        prev_s = Fraction(1, 1)
        for st in steps_r1:
            if st["time_f"] >= tau_f:
                break
            area += prev_s * (st["time_f"] - prev_t)
            prev_t = st["time_f"]
            prev_s = st["survival_f"]
        area += prev_s * (tau_f - prev_t)
        return area

    def rmst_route2(tau_d: Decimal) -> Decimal:
        # Independent evaluation by integrating over breakpoint grid [0, t_1, ..., tau].
        pts = [Decimal(0)] + [st["time_d"] for st in steps_r2 if st["time_d"] < tau_d] + [tau_d]
        area = Decimal(0)
        for a, b in zip(pts, pts[1:]):
            if b <= a:
                continue
            # Survival on [a, b) is survival at largest step with time <= a.
            s_val = Decimal(1)
            for st in steps_r2:
                if st["time_d"] <= a:
                    s_val = st["survival_d"]
                else:
                    break
            area += s_val * (b - a)
        return area

    rmst_max_f = rmst_route1(max_time_f)
    rmst_max_d = rmst_route2(dec(max_time_f))
    assert_close_dec(rmst_max_f, rmst_max_d, f"{name}.rmst_at_max_time")

    rmst_checks = []
    for tau_str in rmst_horizons:
        r1 = rmst_route1(frac_from_str(tau_str))
        r2 = rmst_route2(Decimal(tau_str))
        assert_close_dec(r1, r2, f"{name}.rmst({tau_str})")
        rmst_checks.append({"tau": float(tau_str), "rmst": float(dec(r1))})

    query_checks = []
    for qt_str in query_times:
        qt_f = frac_from_str(qt_str)
        s_q = Fraction(1, 1)
        h_q = Fraction(0, 1)
        for st in steps_r1:
            if st["time_f"] <= qt_f:
                s_q = st["survival_f"]
                h_q = st["cum_hazard_f"]
            else:
                break
        query_checks.append(
            {
                "time": float(qt_str),
                "survival": float(dec(s_q)),
                "cumulative_hazard": float(dec(h_q)),
            }
        )

    return {
        "name": name,
        "observations": [{"time": float(t), "event": ev} for t, ev in obs_raw],
        "confidence": float(conf_str),
        "expected": {
            "n_observations": len(obs_raw),
            "total_events": total_events,
            "total_censored": total_censored,
            "max_time": float(dec(max_time_f)),
            "median_survival": None if median_f is None else float(dec(median_f)),
            "rmst_at_max_time": float(dec(rmst_max_f)),
            "steps": steps_out,
            "rmst_checks": rmst_checks,
            "query_checks": query_checks,
        },
    }


# ---------------------------------------------------------------------------
# Two-sample Mantel-Haenszel log-rank test
# ---------------------------------------------------------------------------


def compute_log_rank_case(
    name: str,
    group_a_raw: list[tuple[str, bool]],
    group_b_raw: list[tuple[str, bool]],
) -> dict:
    a_frac = [(frac_from_str(t), ev) for t, ev in group_a_raw]
    b_frac = [(frac_from_str(t), ev) for t, ev in group_b_raw]

    all_times = sorted({t for t, _ in a_frac} | {t for t, _ in b_frac})

    # Route 1: Exact rational Fraction hypergeometric calculation.
    n_a = len(a_frac)
    n_b = len(b_frac)
    obs_a = 0
    obs_b = 0
    exp_a_f = Fraction(0, 1)
    exp_b_f = Fraction(0, 1)
    var_f = Fraction(0, 1)
    distinct_ev = 0

    # Route 2: Independent 80-digit Decimal antisymmetric score sum.
    score_a_2 = Decimal(0)
    exp_a_2 = Decimal(0)
    exp_b_2 = Decimal(0)
    var_2 = Decimal(0)

    for t in all_times:
        d_a = sum(1 for ti, ev in a_frac if ti == t and ev)
        c_a = sum(1 for ti, ev in a_frac if ti == t and not ev)
        d_b = sum(1 for ti, ev in b_frac if ti == t and ev)
        c_b = sum(1 for ti, ev in b_frac if ti == t and not ev)
        d = d_a + d_b
        if d > 0:
            distinct_ev += 1
            n = n_a + n_b
            obs_a += d_a
            obs_b += d_b
            exp_a_f += Fraction(n_a * d, n)
            exp_b_f += Fraction(n_b * d, n)
            if n > 1:
                var_f += Fraction(n_a * n_b * d * (n - d), n * n * (n - 1))

            exp_a_2 += (Decimal(n_a) * Decimal(d)) / Decimal(n)
            exp_b_2 += (Decimal(n_b) * Decimal(d)) / Decimal(n)
            score_a_2 += Decimal(d_a * n_b - d_b * n_a) / Decimal(n)
            if n > 1:
                var_2 += (
                    (Decimal(n_a) / Decimal(n))
                    * (Decimal(n_b) / Decimal(n))
                    * Decimal(d)
                    * (Decimal(n - d) / Decimal(n - 1))
                )
        n_a -= d_a + c_a
        n_b -= d_b + c_b

    assert var_f > 0, f"{name}: zero variance"
    diff_f = Fraction(obs_a, 1) - exp_a_f
    stat_f = (diff_f * diff_f) / var_f

    assert_close_dec(exp_a_f, exp_a_2, f"{name}.expected_a")
    assert_close_dec(exp_b_f, exp_b_2, f"{name}.expected_b")
    assert_close_dec(diff_f, score_a_2, f"{name}.score_a")
    assert_close_dec(var_f, var_2, f"{name}.variance")

    stat_2 = (score_a_2 * score_a_2) / var_2
    assert_close_dec(stat_f, stat_2, f"{name}.statistic")

    z_1 = dec(diff_f) / dec(var_f).sqrt()
    z_2 = score_a_2 / var_2.sqrt()
    assert_close_dec(z_1, z_2, f"{name}.z_statistic")

    arg = (dec(stat_f) / Decimal(2)).sqrt()
    p_1 = erfc_dec_route1(arg)
    p_2 = erfc_dec_route2(arg)
    assert_close_dec(p_1, p_2, f"{name}.p_value")

    # Cross-check against Python math.erfc to 1e-13.
    p_math = math.erfc(math.sqrt(0.5 * float(dec(stat_f))))
    if abs(float(p_1) - p_math) > 1e-13 * max(1e-300, abs(p_math)):
        raise AssertionError(f"math.erfc mismatch for {name}: {float(p_1)} vs {p_math}")

    return {
        "name": name,
        "group_a": [{"time": float(t), "event": ev} for t, ev in group_a_raw],
        "group_b": [{"time": float(t), "event": ev} for t, ev in group_b_raw],
        "expected": {
            "statistic": float(dec(stat_f)),
            "z_statistic": float(z_1),
            "p_value": float(p_1),
            "observed_a": obs_a,
            "observed_b": obs_b,
            "expected_a": float(dec(exp_a_f)),
            "expected_b": float(dec(exp_b_f)),
            "variance": float(dec(var_f)),
            "distinct_event_times": distinct_ev,
        },
    }


def main() -> None:
    funnels = [
        compute_funnel_case("saas_onboarding_95", [5000, 2150, 860, 301, 120], "0.95"),
        compute_funnel_case("ecommerce_checkout_99", [12500, 4000, 1800, 900, 450, 270], "0.99"),
        compute_funnel_case("zero_tail_funnel_90", [200, 45, 0, 0], "0.90"),
        compute_funnel_case("all_convert_funnel_95", [50, 50, 50], "0.95"),
        compute_funnel_case("single_conversion_rare_95", [1_000_000, 3, 1], "0.95"),
        compute_funnel_case("two_stage_small_80", [7, 3], "0.80"),
    ]

    kaplan_meier_cases = [
        compute_km_case(
            "trial_cohort_basic_95",
            [
                ("1", True),
                ("2", True),
                ("2.5", False),
                ("4", True),
                ("5", False),
                ("6", True),
                ("7", True),
                ("8", False),
                ("9", True),
                ("10", False),
                ("12", True),
                ("15", False),
            ],
            "0.95",
            rmst_horizons=["0", "0.5", "4", "10", "15", "20"],
            query_times=["0", "0.5", "1", "2", "3", "6", "12", "20"],
        ),
        compute_km_case(
            "tied_events_and_censorings_95",
            [
                ("0", True),
                ("0", False),
                ("2", True),
                ("2", True),
                ("2", False),
                ("2", False),
                ("5", True),
                ("5", True),
                ("5", True),
                ("5", False),
                ("8", True),
                ("10", False),
            ],
            "0.95",
            rmst_horizons=["0", "2", "5", "8", "10"],
            query_times=["0", "1", "2", "4.5", "5", "8", "12"],
        ),
        compute_km_case(
            "terminal_event_zero_survival_95",
            [
                ("1", True),
                ("2", False),
                ("3", True),
                ("4", True),
                ("6", True),
                ("6", True),
            ],
            "0.95",
            rmst_horizons=["0", "3", "6", "10"],
            query_times=["0", "1", "3", "6", "9"],
        ),
        compute_km_case(
            "heavy_censoring_no_median_90",
            [
                ("1", True),
                ("2", False),
                ("3", False),
                ("4", True),
                ("5", False),
                ("6", False),
                ("7", False),
                ("8", False),
                ("9", False),
                ("10", False),
            ],
            "0.90",
            rmst_horizons=["0", "4", "10", "14"],
            query_times=["0", "1", "4", "10"],
        ),
        compute_km_case(
            "exact_half_median_99",
            [
                ("1.5", True),
                ("3", True),
                ("3", True),
                ("4.5", True),
                ("6", False),
                ("7.5", False),
            ],
            "0.99",
            rmst_horizons=["1.5", "3", "4.5", "7.5"],
            query_times=["0", "1.5", "3", "4.5", "7.5"],
        ),
        compute_km_case(
            "all_censored_95",
            [("1", False), ("3.5", False), ("7", False)],
            "0.95",
            rmst_horizons=["0", "3.5", "7", "12"],
            query_times=["0", "3.5", "10"],
        ),
        compute_km_case(
            "synthetic_onboarding_30_95",
            [
                ("0.5", True),
                ("0.5", True),
                ("1", False),
                ("1.25", True),
                ("1.5", True),
                ("1.5", False),
                ("2", True),
                ("2.5", True),
                ("2.5", True),
                ("2.5", False),
                ("3", True),
                ("3.5", False),
                ("4", True),
                ("4", True),
                ("4.5", False),
                ("5", True),
                ("5.5", False),
                ("6", True),
                ("6", False),
                ("7", True),
                ("7.5", False),
                ("8", True),
                ("9", False),
                ("10", True),
                ("11", False),
                ("12", True),
                ("13", False),
                ("14", True),
                ("15", False),
                ("16", False),
            ],
            "0.95",
            rmst_horizons=["1", "4", "8", "14", "16"],
            query_times=["0", "0.5", "2.5", "6", "14", "16"],
        ),
    ]

    log_rank_cases = [
        compute_log_rank_case(
            "clear_separation",
            [
                ("1", True),
                ("1.5", True),
                ("2", True),
                ("2", True),
                ("2.5", False),
                ("3", True),
                ("3.5", True),
                ("4", True),
                ("4.5", False),
                ("5", True),
                ("6", True),
                ("7", False),
            ],
            [
                ("3", False),
                ("5", True),
                ("6", False),
                ("7", True),
                ("8", True),
                ("8.5", False),
                ("9", True),
                ("10", True),
                ("11", False),
                ("12", True),
                ("13", False),
                ("14", True),
            ],
        ),
        compute_log_rank_case(
            "heavily_tied_groups",
            [
                ("1", True),
                ("1", True),
                ("1", False),
                ("2", True),
                ("2", False),
                ("3", True),
                ("3", True),
                ("4", False),
                ("5", True),
                ("5", False),
            ],
            [
                ("1", True),
                ("1", False),
                ("2", True),
                ("2", True),
                ("3", False),
                ("3", False),
                ("4", True),
                ("4", True),
                ("5", True),
                ("5", True),
            ],
        ),
        compute_log_rank_case(
            "identical_groups",
            [
                ("1", True),
                ("2", False),
                ("3", True),
                ("4", True),
                ("5", False),
                ("6", True),
            ],
            [
                ("1", True),
                ("2", False),
                ("3", True),
                ("4", True),
                ("5", False),
                ("6", True),
            ],
        ),
        compute_log_rank_case(
            "unbalanced_with_early_censoring",
            [
                ("0", True),
                ("2", True),
                ("4", False),
                ("6", True),
                ("9", True),
            ],
            [
                ("0", False),
                ("0.5", False),
                ("1", True),
                ("1.5", False),
                ("2", False),
                ("2.5", True),
                ("3", False),
                ("4", True),
                ("5", True),
                ("6", False),
                ("7", True),
                ("8", True),
                ("9", False),
                ("10", True),
                ("12", False),
            ],
        ),
        compute_log_rank_case(
            "minimal_two_subjects",
            [("1", True)],
            [("2", True)],
        ),
        compute_log_rank_case(
            "crossing_hazards_balanced",
            [
                ("1", True),
                ("2", True),
                ("3", True),
                ("10", True),
                ("11", True),
                ("12", True),
                ("13", False),
                ("14", False),
            ],
            [
                ("4", True),
                ("5", True),
                ("6", True),
                ("7", True),
                ("8", True),
                ("9", True),
                ("13", False),
                ("14", False),
            ],
        ),
    ]

    payload = {
        "schema_version": 1,
        "module": "funnel",
        "description": (
            "Independent dual-route reference keys (exact Fraction + 80-digit Decimal) for "
            "conversion_funnel, wilson_interval, kaplan_meier, and log_rank_test."
        ),
        "funnels": funnels,
        "kaplan_meier": kaplan_meier_cases,
        "log_rank": log_rank_cases,
    }

    repo_root = Path(__file__).resolve().parents[3]
    out_path = repo_root / "tests" / "fixtures" / "funnel_keys.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path.name}: {len(funnels)} funnel cases, "
        f"{len(kaplan_meier_cases)} KM cases, {len(log_rank_cases)} log-rank cases."
    )


if __name__ == "__main__":
    main()
