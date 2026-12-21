#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent high-precision answer-key generator for market response curves and
marketing resource allocation.

Sources:
- J. D. C. Little (1970), "Models and Managers: The Concept of a Decision Calculus",
  Management Science 16(8), B466-B485. https://doi.org/10.1287/mnsc.16.8.B466
- L. M. Lodish (1971, not opened), "CALLPLAN: An Interactive Salesman's Call Planning System",
  Management Science 18(4), P25-P40. https://doi.org/10.1287/mnsc.18.4.P25
- L. M. Lodish (1980, not opened), "A User-Oriented Model for Sales Force Size, Product, and
  Market Allocation Decisions", Journal of Marketing 44(3), 70-78.
  https://doi.org/10.2307/1251113

Every numeric answer in tests/fixtures/allocation_keys.json is computed in Python, without
the crate, by one route each: 40-digit decimal arithmetic for response curves, analytic
derivatives (checked against 40-digit central differences to 1e-15), closed-form anchor
calibrations (checked by a round trip to 1e-30), and a KKT solver that enumerates the
active sets of S-shaped channels (some candidates are screened in binary64 and the winners
refined in 40-digit decimal); binary64 grid and damped Gauss-Newton search for the ADBUDG
least-squares fits. When scipy is installed, fixed-budget optima are also compared with
scipy.optimize, which must not beat them by more than 1e-8 relative; without scipy that
comparison is skipped.

Usage:
    python3 tools/reference/allocation/generate_keys.py
"""

from decimal import Decimal, getcontext
import json
import math
from pathlib import Path

getcontext().prec = 40

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_PATH = ROOT / "tests" / "fixtures" / "allocation_keys.json"

ZERO = Decimal(0)
ONE = Decimal(1)
TWO = Decimal(2)
FOUR = Decimal(4)
HALF = Decimal("0.5")


def dec(v):
    if isinstance(v, Decimal):
        return v
    return Decimal(str(v))


def dec_exp(x: Decimal) -> Decimal:
    if x < Decimal(-150):
        return ZERO
    return x.exp()


def dec_ln(x: Decimal) -> Decimal:
    return x.ln()


def dec_pow(base: Decimal, exp: Decimal) -> Decimal:
    if base == ZERO:
        return ZERO if exp > ZERO else ONE
    return dec_exp(exp * dec_ln(base))


def dec_sigmoid(z: Decimal) -> Decimal:
    if z > Decimal(150):
        return ONE
    if z < Decimal(-150):
        return ZERO
    if z >= ZERO:
        return ONE / (ONE + dec_exp(-z))
    ez = dec_exp(z)
    return ez / (ONE + ez)


def dec_softplus(z: Decimal) -> Decimal:
    if z > Decimal(150):
        return z
    if z < Decimal(-150):
        return ZERO
    if z >= ZERO:
        return z + dec_ln(ONE + dec_exp(-z))
    return dec_ln(ONE + dec_exp(z))


def curve_eval(curve: dict, x: Decimal) -> Decimal:
    kind = curve["kind"]
    lo = dec(curve["min"])
    hi = dec(curve["max"])
    span = hi - lo
    if span == ZERO:
        return lo
    if kind == "adbudg":
        if x == ZERO:
            return lo
        c = dec(curve["shape"])
        d = dec(curve["half_saturation"])
        xc = dec_pow(x, c)
        return lo + span * xc / (d + xc)
    if kind == "exponential":
        if x == ZERO:
            return lo
        rate = dec(curve["rate"])
        return lo + span * (ONE - dec_exp(-rate * x))
    if kind == "logistic":
        k = dec(curve["steepness"])
        x0 = dec(curve["midpoint"])
        return lo + span * dec_sigmoid(k * (x - x0))
    raise ValueError(f"unknown curve kind: {kind}")


def curve_deriv(curve: dict, x: Decimal):
    kind = curve["kind"]
    lo = dec(curve["min"])
    hi = dec(curve["max"])
    span = hi - lo
    if span == ZERO:
        return ZERO
    if kind == "adbudg":
        c = dec(curve["shape"])
        d = dec(curve["half_saturation"])
        if x == ZERO:
            if c > ONE:
                return ZERO
            if c == ONE:
                return span / d
            return None  # +inf
        xc = dec_pow(x, c)
        denom = d + xc
        return span * c * d * dec_pow(x, c - ONE) / (denom * denom)
    if kind == "exponential":
        rate = dec(curve["rate"])
        return span * rate * dec_exp(-rate * x)
    if kind == "logistic":
        k = dec(curve["steepness"])
        x0 = dec(curve["midpoint"])
        s = dec_sigmoid(k * (x - x0))
        return span * k * s * (ONE - s)
    raise ValueError(f"unknown curve kind: {kind}")


def curve_elasticity(curve: dict, x: Decimal):
    y = curve_eval(curve, x)
    if y == ZERO:
        return None
    if x == ZERO:
        return ZERO
    d = curve_deriv(curve, x)
    if d is None:
        return None
    return (x / y) * d


def curve_inflection(curve: dict):
    kind = curve["kind"]
    lo = dec(curve["min"])
    hi = dec(curve["max"])
    if hi == lo:
        return None
    if kind == "adbudg":
        c = dec(curve["shape"])
        d = dec(curve["half_saturation"])
        if c <= ONE:
            return None
        return dec_pow(d * (c - ONE) / (c + ONE), ONE / c)
    if kind == "exponential":
        return None
    if kind == "logistic":
        x0 = dec(curve["midpoint"])
        return x0 if x0 > ZERO else None
    raise ValueError(f"unknown curve kind: {kind}")


def concave_root(curve: dict, target: Decimal):
    """40-digit root of f'(x) == target on the concave branch, or None."""
    kind = curve["kind"]
    lo = dec(curve["min"])
    hi = dec(curve["max"])
    span = hi - lo
    if span == ZERO:
        return None
    if kind == "exponential":
        rate = dec(curve["rate"])
        peak = span * rate
        if target >= peak:
            return None
        return dec_ln(peak / target) / rate
    if kind == "logistic":
        k = dec(curve["steepness"])
        x0 = dec(curve["midpoint"])
        r = target / (span * k)
        if r >= Decimal("0.25"):
            return None
        delta = (Decimal("0.25") - r).sqrt()
        s_high = HALF + delta
        s_low = r / s_high
        x_max = x0 + dec_ln(s_high / s_low) / k
        return x_max if x_max > ZERO else None
    if kind == "adbudg":
        c = dec(curve["shape"])
        d = dec(curve["half_saturation"])
        if c == ONE:
            rad = (span * d / target).sqrt()
            return rad - d if rad > d else None
        ln_d = dec_ln(d)
        ln_sc = dec_ln(span) + dec_ln(c)
        ln_t = dec_ln(target)

        def g(u: Decimal) -> Decimal:
            z = c * u - ln_d
            return ln_sc - ln_t - ln_d + (c - ONE) * u - TWO * dec_softplus(z)

        if c > ONE:
            u_inf = (ln_d + dec_ln((c - ONE) / (c + ONE))) / c
            if g(u_inf) <= ZERO:
                return None
            u_lo = u_inf
            step = ONE
            u_hi = u_lo + step
            while g(u_hi) > ZERO:
                u_lo = u_hi
                step *= TWO
                u_hi = u_lo + step
        else:
            u0 = ln_d / c
            g0 = g(u0)
            if g0 == ZERO:
                return dec_exp(u0)
            if g0 > ZERO:
                u_lo = u0
                step = ONE
                u_hi = u_lo + step
                while g(u_hi) > ZERO:
                    u_lo = u_hi
                    step *= TWO
                    u_hi = u_lo + step
            else:
                u_hi = u0
                step = ONE
                u_lo = u_hi - step
                while g(u_lo) < ZERO:
                    u_hi = u_lo
                    step *= TWO
                    u_lo = u_hi - step

        def dg(u: Decimal) -> Decimal:
            z = c * u - ln_d
            return (c - ONE) - TWO * c * dec_sigmoid(z)

        u = HALF * (u_lo + u_hi)
        for _ in range(80):
            gu = g(u)
            if gu == ZERO:
                break
            if gu > ZERO:
                u_lo = u
            else:
                u_hi = u
            if abs(u_hi - u_lo) <= Decimal("1e-28") * (ONE + abs(u)):
                u = HALF * (u_lo + u_hi)
                break
            dgu = dg(u)
            cand = u - gu / dgu if dgu < ZERO else HALF * (u_lo + u_hi)
            if u_lo < cand < u_hi:
                u = cand
            else:
                u = HALF * (u_lo + u_hi)
        return dec_exp(u)
    raise ValueError(f"unknown curve kind: {kind}")


def channel_profit(ch: dict, x: Decimal) -> Decimal:
    return dec(ch["unit_margin"]) * curve_eval(ch["curve"], x) - dec(ch["unit_cost"]) * x


def channel_maximize(ch: dict, tau: Decimal, lo: Decimal, hi):
    """Global maximizer of m * f(x) - tau * c * x on [lo, hi]."""
    if hi is not None and lo >= hi:
        return lo
    target = tau * dec(ch["unit_cost"]) / dec(ch["unit_margin"])
    cands = [lo]
    r = concave_root(ch["curve"], target)
    if r is not None:
        x_c = max(r, lo)
        if hi is not None:
            x_c = min(x_c, hi)
        cands.append(x_c)
    if hi is not None:
        cands.append(hi)

    def lag(x):
        return dec(ch["unit_margin"]) * curve_eval(ch["curve"], x) - tau * dec(ch["unit_cost"]) * x

    best_x = cands[0]
    best_v = lag(best_x)
    for x in cands[1:]:
        v = lag(x)
        if v > best_v:
            best_v = v
            best_x = x
    return best_x


def channel_concave_argmax(ch: dict, tau: Decimal, lo: Decimal, hi):
    if hi is not None and lo >= hi:
        return lo
    target = tau * dec(ch["unit_cost"]) / dec(ch["unit_margin"])
    r = concave_root(ch["curve"], target)
    if r is None:
        return lo
    x = max(r, lo)
    if hi is not None:
        x = min(x, hi)
    return x


def solve_concave_kkt_dec(channels, los, his, budget: Decimal):
    min_cost = sum(dec(ch["unit_cost"]) * lo for ch, lo in zip(channels, los))
    if min_cost > budget:
        return None
    if min_cost == budget:
        return list(los), ZERO

    def eval_lam(lam: Decimal):
        tau = ONE + lam
        xs = [channel_concave_argmax(ch, tau, lo, hi) for ch, lo, hi in zip(channels, los, his)]
        cost = sum(dec(ch["unit_cost"]) * x for ch, x in zip(channels, xs))
        return xs, cost

    xs0, cost0 = eval_lam(ZERO)
    if cost0 <= budget:
        return xs0, ZERO

    lam_lo = ZERO
    lam_hi = ONE
    for _ in range(120):
        _, c_hi = eval_lam(lam_hi)
        if c_hi <= budget:
            break
        lam_lo = lam_hi
        lam_hi *= TWO
    else:
        return list(los), lam_hi

    for _ in range(120):
        mid = HALF * (lam_lo + lam_hi)
        _, c_mid = eval_lam(mid)
        if c_mid <= budget:
            lam_hi = mid
        else:
            lam_lo = mid
        if abs(lam_hi - lam_lo) <= Decimal("1e-26") * (ONE + lam_hi):
            break

    xs_opt, _ = eval_lam(lam_hi)
    return xs_opt, lam_hi


def _float_eval_curve(curve: dict, x: float) -> float:
    kind = curve["kind"]
    lo, hi = float(curve["min"]), float(curve["max"])
    span = hi - lo
    if span == 0.0:
        return lo
    if kind == "adbudg":
        if x == 0.0:
            return lo
        c, d = float(curve["shape"]), float(curve["half_saturation"])
        z = c * math.log(x) - math.log(d)
        s = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
        return lo + span * s
    if kind == "exponential":
        return lo + span * (-math.expm1(-float(curve["rate"]) * x))
    if kind == "logistic":
        z = float(curve["steepness"]) * (x - float(curve["midpoint"]))
        s = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
        return lo + span * s
    raise ValueError(kind)


def _float_concave_root(curve: dict, target: float):
    kind = curve["kind"]
    lo, hi = float(curve["min"]), float(curve["max"])
    span = hi - lo
    if span == 0.0:
        return None
    if kind == "exponential":
        rate = float(curve["rate"])
        peak = span * rate
        return None if target >= peak else math.log(peak / target) / rate
    if kind == "logistic":
        k, x0 = float(curve["steepness"]), float(curve["midpoint"])
        r = target / (span * k)
        if r >= 0.25:
            return None
        s_hi = 0.5 + math.sqrt(max(0.0, 0.25 - r))
        s_lo = r / s_hi
        xm = x0 + math.log(s_hi / s_lo) / k
        return xm if xm > 0.0 else None
    if kind == "adbudg":
        c, d = float(curve["shape"]), float(curve["half_saturation"])
        if c == 1.0:
            rad = math.sqrt(span * d / target)
            return rad - d if rad > d else None
        ln_d = math.log(d)
        ln_sc = math.log(span * c)
        ln_t = math.log(target)

        def g(u):
            z = c * u - ln_d
            sp = z + math.log1p(math.exp(-z)) if z >= 0.0 else math.log1p(math.exp(z))
            return ln_sc - ln_t - ln_d + (c - 1.0) * u - 2.0 * sp

        if c > 1.0:
            u_lo = (ln_d + math.log((c - 1.0) / (c + 1.0))) / c
            if g(u_lo) <= 0.0:
                return None
            step = 1.0
            u_hi = u_lo + step
            while g(u_hi) > 0.0:
                u_lo = u_hi
                step *= 2.0
                u_hi = u_lo + step
        else:
            u0 = ln_d / c
            if g(u0) > 0.0:
                u_lo = u0
                step = 1.0
                u_hi = u_lo + step
                while g(u_hi) > 0.0:
                    u_lo = u_hi
                    step *= 2.0
                    u_hi = u_lo + step
            else:
                u_hi = u0
                step = 1.0
                u_lo = u_hi - step
                while g(u_lo) < 0.0:
                    u_hi = u_lo
                    step *= 2.0
                    u_lo = u_hi - step
        for _ in range(60):
            mid = 0.5 * (u_lo + u_hi)
            if g(mid) > 0.0:
                u_lo = mid
            else:
                u_hi = mid
        return math.exp(0.5 * (u_lo + u_hi))
    raise ValueError(kind)


def _float_solve_concave_kkt(channels, los, his, budget: float):
    min_c = sum(ch["unit_cost"] * lo for ch, lo in zip(channels, los))
    if min_c > budget:
        return None
    if min_c == budget:
        return list(los)

    def eval_l(lam):
        tau = 1.0 + lam
        xs = []
        c_sum = 0.0
        for ch, lo, hi in zip(channels, los, his):
            if hi is not None and lo >= hi:
                x = lo
            else:
                r = _float_concave_root(ch["curve"], tau * ch["unit_cost"] / ch["unit_margin"])
                x = lo if r is None else max(r, lo)
                if hi is not None:
                    x = min(x, hi)
            xs.append(x)
            c_sum += ch["unit_cost"] * x
        return xs, c_sum

    xs0, c0 = eval_l(0.0)
    if c0 <= budget:
        return xs0
    lo_l, hi_l = 0.0, 1.0
    for _ in range(80):
        _, ch_c = eval_l(hi_l)
        if ch_c <= budget:
            break
        lo_l = hi_l
        hi_l *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo_l + hi_l)
        _, cm = eval_l(mid)
        if cm <= budget:
            hi_l = mid
        else:
            lo_l = mid
    return eval_l(hi_l)[0]


def solve_fixed_budget_exact(channels, budget: Decimal):
    """40-digit solver for concave and S-shaped portfolios (small n)."""
    los = [dec(ch["min_effort"]) for ch in channels]
    his = [None if ch["max_effort"] is None else dec(ch["max_effort"]) for ch in channels]
    min_cost = sum(dec(ch["unit_cost"]) * lo for ch, lo in zip(channels, los))
    assert min_cost <= budget

    # Unconstrained profit optimum.
    xs_u = [channel_maximize(ch, ONE, lo, hi) for ch, lo, hi in zip(channels, los, his)]
    cost_u = sum(dec(ch["unit_cost"]) * x for ch, x in zip(channels, xs_u))
    if cost_u <= budget:
        return xs_u, ZERO

    non_concave = []
    for idx, (ch, lo, hi) in enumerate(zip(channels, los, his)):
        x_inf = curve_inflection(ch["curve"])
        if x_inf is not None and lo < x_inf and (hi is None or hi > lo):
            non_concave.append((idx, x_inf))

    if not non_concave:
        return solve_concave_kkt_dec(channels, los, his, budget)

    best_xs = list(los)
    best_profit = sum(channel_profit(ch, x) for ch, x in zip(channels, best_xs))
    best_lam = None

    # Enumerate all 2^s ON/OFF active sets for non-concave channels in full Decimal precision.
    for mask in range(1 << len(non_concave)):
        sub_los = list(los)
        sub_his = list(his)
        for bit, (idx, x_inf) in enumerate(non_concave):
            if mask & (1 << bit):
                if his[idx] is not None and x_inf >= his[idx]:
                    sub_los[idx] = his[idx]
                    sub_his[idx] = his[idx]
                else:
                    sub_los[idx] = max(los[idx], x_inf)
            else:
                sub_his[idx] = los[idx]
        res = solve_concave_kkt_dec(channels, sub_los, sub_his, budget)
        if res is None:
            continue
        xs, lam = res
        profit = sum(channel_profit(ch, x) for ch, x in zip(channels, xs))
        if profit > best_profit:
            best_profit = profit
            best_xs = xs
            best_lam = lam

    # Screen single convex-region channel candidates in fast float; refine only winners in Decimal.
    flos = [float(x) for x in los]
    fhis = [None if x is None else float(x) for x in his]
    fbudget = float(budget)
    best_f_profit = float(best_profit)

    for k_idx, k_inf_dec in non_concave:
        k_inf = float(k_inf_dec)
        other_nc = [(idx, float(xi)) for idx, xi in non_concave if idx != k_idx]
        for mask in range(1 << len(other_nc)):
            sub_los = list(flos)
            sub_his = list(fhis)
            for bit, (idx, x_inf) in enumerate(other_nc):
                if mask & (1 << bit):
                    if fhis[idx] is not None and x_inf >= fhis[idx]:
                        sub_los[idx] = fhis[idx]
                        sub_his[idx] = fhis[idx]
                    else:
                        sub_los[idx] = max(flos[idx], x_inf)
                else:
                    sub_his[idx] = flos[idx]
            rem_min = sum(channels[i]["unit_cost"] * sub_los[i] for i in range(len(channels)) if i != k_idx)
            k_hi = min(k_inf, (fbudget - rem_min) / channels[k_idx]["unit_cost"])
            if fhis[k_idx] is not None:
                k_hi = min(k_hi, fhis[k_idx])
            if k_hi <= flos[k_idx]:
                continue

            def eval_xk_f(xk):
                c_los = list(sub_los)
                c_his = list(sub_his)
                c_los[k_idx] = xk
                c_his[k_idx] = xk
                xs = _float_solve_concave_kkt(channels, c_los, c_his, fbudget)
                if xs is None:
                    return -float("inf")
                return sum(
                    ch["unit_margin"] * _float_eval_curve(ch["curve"], x) - ch["unit_cost"] * x
                    for ch, x in zip(channels, xs)
                )

            steps = 30
            grid = [flos[k_idx] + (k_hi - flos[k_idx]) * j / steps for j in range(steps + 1)]
            vals = [eval_xk_f(g) for g in grid]
            best_j = max(range(len(grid)), key=lambda j: vals[j])
            a, b = grid[max(0, best_j - 1)], grid[min(steps, best_j + 1)]
            phi = (math.sqrt(5.0) - 1.0) / 2.0
            for _ in range(55):
                c1, c2 = b - phi * (b - a), a + phi * (b - a)
                if eval_xk_f(c1) >= eval_xk_f(c2):
                    b = c2
                else:
                    a = c1
            xk_opt = 0.5 * (a + b)
            p_opt = eval_xk_f(xk_opt)
            if p_opt > best_f_profit + 1e-10:
                # Refine this winning convex-region configuration in Decimal.
                d_los = list(los)
                d_his = list(his)
                for bit, (idx, _) in enumerate(other_nc):
                    idx_inf = [xi for i2, xi in non_concave if i2 == idx][0]
                    if mask & (1 << bit):
                        if his[idx] is not None and idx_inf >= his[idx]:
                            d_los[idx] = his[idx]
                            d_his[idx] = his[idx]
                        else:
                            d_los[idx] = max(los[idx], idx_inf)
                    else:
                        d_his[idx] = los[idx]
                d_a = dec(max(flos[k_idx], xk_opt - 1e-6 * (1.0 + abs(xk_opt))))
                d_b = dec(min(k_hi, xk_opt + 1e-6 * (1.0 + abs(xk_opt))))
                d_phi = (Decimal(5).sqrt() - ONE) / TWO

                def eval_xk_d(xk_dec):
                    c_los = list(d_los)
                    c_his = list(d_his)
                    c_los[k_idx] = xk_dec
                    c_his[k_idx] = xk_dec
                    res = solve_concave_kkt_dec(channels, c_los, c_his, budget)
                    if res is None:
                        return None, None, None
                    xs, lam = res
                    return xs, lam, sum(channel_profit(ch, x) for ch, x in zip(channels, xs))

                for _ in range(40):
                    c1 = d_b - d_phi * (d_b - d_a)
                    c2 = d_a + d_phi * (d_b - d_a)
                    _, _, p1 = eval_xk_d(c1)
                    _, _, p2 = eval_xk_d(c2)
                    if p1 is not None and (p2 is None or p1 >= p2):
                        d_b = c2
                    else:
                        d_a = c1
                xs_m, lam_m, p_m = eval_xk_d(HALF * (d_a + d_b))
                if p_m is not None and p_m > best_profit:
                    best_profit = p_m
                    best_f_profit = float(p_m)
                    best_xs = xs_m
                    best_lam = lam_m

    return best_xs, best_lam


def summarize_allocation(channels, xs):
    responses = [curve_eval(ch["curve"], x) for ch, x in zip(channels, xs)]
    gross_margins = [dec(ch["unit_margin"]) * y for ch, y in zip(channels, responses)]
    costs = [dec(ch["unit_cost"]) * x for ch, x in zip(channels, xs)]
    net_profits = [gm - c for gm, c in zip(gross_margins, costs)]
    marginal_returns = []
    elasticities = []
    for ch, x, y in zip(channels, xs, responses):
        d = curve_deriv(ch["curve"], x)
        mr = None if d is None else float((dec(ch["unit_margin"]) / dec(ch["unit_cost"])) * d)
        el = ZERO if y == ZERO else curve_elasticity(ch["curve"], x)
        marginal_returns.append(mr)
        elasticities.append(0.0 if el is None else float(el))
    return {
        "efforts": [float(x) for x in xs],
        "responses": [float(y) for y in responses],
        "gross_margins": [float(g) for g in gross_margins],
        "costs": [float(c) for c in costs],
        "net_profits": [float(p) for p in net_profits],
        "total_cost": float(sum(costs)),
        "total_gross_margin": float(sum(gross_margins)),
        "total_net_profit": float(sum(net_profits)),
        "marginal_returns": marginal_returns,
        "elasticities": elasticities,
    }


def solve_ls_adbudg_python(points):
    """Independent binary64 nonlinear least-squares solver for ADBUDG via grid + Gauss-Newton."""
    xs = [float(x) for x, _ in points]
    ys = [float(y) for _, y in points]
    pos_x = [x for x in xs if x > 0.0]
    ln_x_min, ln_x_max = math.log(min(pos_x)), math.log(max(pos_x))

    def sigmoid_f(z):
        if z >= 0.0:
            return 1.0 / (1.0 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def varproj(u, v):
        c = math.exp(u)
        bs = [0.0 if x == 0.0 else sigmoid_f(c * (math.log(x) - v)) for x in xs]
        mb = sum(bs) / len(bs)
        my = sum(ys) / len(ys)
        sbb = sum((b - mb) ** 2 for b in bs)
        sby = sum((b - mb) * (y - my) for b, y in zip(bs, ys))
        if sbb <= 1e-30 or sby <= 0.0:
            return my, 0.0, float("inf")
        span = sby / sbb
        mn = my - span * mb
        rss = sum((mn + span * b - y) ** 2 for b, y in zip(bs, ys))
        return mn, span, rss

    def solve4(mat, rhs):
        a = [row[:] + [r] for row, r in zip(mat, rhs)]
        for col in range(4):
            piv = max(range(col, 4), key=lambda r: abs(a[r][col]))
            if abs(a[piv][col]) < 1e-30:
                return None
            a[col], a[piv] = a[piv], a[col]
            d = a[col][col]
            for r in range(col + 1, 4):
                f = a[r][col] / d
                for k in range(col, 5):
                    a[r][k] -= f * a[col][k]
        sol = [0.0] * 4
        for i in range(3, -1, -1):
            sol[i] = (a[i][4] - sum(a[i][k] * sol[k] for k in range(i + 1, 4))) / a[i][i]
        return sol

    best = None
    for c_init in [0.3, 0.6, 1.0, 1.6, 2.5, 4.0]:
        u0 = math.log(c_init)
        for k in range(17):
            v0 = (ln_x_min - 1.5) + (ln_x_max - ln_x_min + 3.0) * k / 16.0
            mn, span, rss = varproj(u0, v0)
            if not math.isfinite(rss):
                continue
            u, v = u0, v0
            damp = 1e-4
            for _ in range(150):
                c = math.exp(u)
                jtj = [[0.0] * 4 for _ in range(4)]
                jtr = [0.0] * 4
                for x, y in zip(xs, ys):
                    if x == 0.0:
                        b, j2, j3 = 0.0, 0.0, 0.0
                    else:
                        z = c * (math.log(x) - v)
                        p = sigmoid_f(z)
                        e = math.exp(-abs(z))
                        pq = e / ((1.0 + e) ** 2)
                        b, j2, j3 = p, span * pq * z, -span * pq * c
                    r = (mn + span * b) - y
                    row = [1.0, b, j2, j3]
                    for a_i in range(4):
                        jtr[a_i] += row[a_i] * r
                        for b_i in range(4):
                            jtj[a_i][b_i] += row[a_i] * row[b_i]
                if max(abs(g) for g in jtr) < 1e-13:
                    break
                accepted = False
                for _ in range(12):
                    mat = [row[:] for row in jtj]
                    for i in range(4):
                        mat[i][i] += damp * max(mat[i][i], 1e-6)
                    step = solve4(mat, [-g for g in jtr])
                    if step is None:
                        damp *= 10.0
                        continue
                    n_mn, n_sp, n_u, n_v = mn + step[0], span + step[1], u + step[2], v + step[3]
                    if n_sp > 0.0 and -4.0 <= n_u <= 4.0:
                        nc = math.exp(n_u)
                        n_rss = sum(
                            (n_mn + n_sp * (0.0 if x == 0.0 else sigmoid_f(nc * (math.log(x) - n_v))) - y) ** 2
                            for x, y in zip(xs, ys)
                        )
                        if n_rss < rss:
                            mn, span, u, v, rss = n_mn, n_sp, n_u, n_v, n_rss
                            damp = max(damp * 0.3, 1e-14)
                            accepted = True
                            break
                    damp *= 10.0
                if not accepted:
                    break
            if best is None or rss < best[4]:
                best = (mn, span, u, v, rss)

    mn, span, u, v, rss = best
    shape = math.exp(u)
    half_sat = math.exp(shape * v)
    return {
        "min": mn,
        "max": mn + span,
        "shape": shape,
        "half_saturation": half_sat,
        "rss": rss,
    }


def optional_scipy_crosscheck(fixed_cases):
    """If scipy is installed, verify fixed-budget cases with scipy.optimize.minimize."""
    try:
        import numpy as np
        from scipy.optimize import minimize
    except ImportError:
        return False

    for case in fixed_cases:
        channels = case["channels"]
        budget = case["total_budget"]
        n = len(channels)
        bounds = [(ch["min_effort"], ch["max_effort"]) for ch in channels]

        def neg_profit(xs):
            total = 0.0
            for ch, x in zip(channels, xs):
                y = float(curve_eval(ch["curve"], dec(x)))
                total += ch["unit_margin"] * y - ch["unit_cost"] * x
            return -total

        cons = {
            "type": "ineq",
            "fun": lambda xs: budget - sum(ch["unit_cost"] * x for ch, x in zip(channels, xs)),
        }
        x0 = np.array(case["expected"]["efforts"], dtype=float)
        res = minimize(neg_profit, x0, method="SLSQP", bounds=bounds, constraints=[cons],
                       options={"ftol": 1e-13, "maxiter": 500})
        if res.success:
            scipy_profit = -res.fun
            ref_profit = case["expected"]["total_net_profit"]
            assert scipy_profit <= ref_profit + 1e-8 * (1.0 + abs(ref_profit)), (
                f"scipy beat exact solver on {case['name']}: {scipy_profit} > {ref_profit}"
            )
    return True


def build_fixtures():
    # 1. Response curve evaluation, analytic derivatives, and elasticities.
    raw_curves = [
        (
            "adbudg_concave",
            {"kind": "adbudg", "min": 20.0, "max": 200.0, "shape": 0.6, "half_saturation": 15.0},
            [0.0, 0.5, 5.0, 50.0, 500.0],
        ),
        (
            "adbudg_hyperbolic",
            {"kind": "adbudg", "min": 0.0, "max": 120.0, "shape": 1.0, "half_saturation": 25.0},
            [0.0, 1.0, 25.0, 100.0],
        ),
        (
            "adbudg_s_shaped",
            {"kind": "adbudg", "min": 50.0, "max": 500.0, "shape": 2.5, "half_saturation": 1000.0},
            [0.0, 2.0, 10.0, 15.848931924611133, 40.0, 200.0],
        ),
        (
            "adbudg_steep_s",
            {"kind": "adbudg", "min": 10.0, "max": 110.0, "shape": 4.0, "half_saturation": 16.0},
            [0.0, 1.0, 2.0, 5.0],
        ),
        (
            "adbudg_flat",
            {"kind": "adbudg", "min": 42.0, "max": 42.0, "shape": 1.5, "half_saturation": 10.0},
            [0.0, 3.0],
        ),
        (
            "exponential_standard",
            {"kind": "exponential", "min": 15.0, "max": 165.0, "rate": 0.08},
            [0.0, 1.0, 10.0, 50.0],
        ),
        (
            "exponential_zero_min",
            {"kind": "exponential", "min": 0.0, "max": 80.0, "rate": 0.5},
            [0.0, 0.1, 2.0, 12.0],
        ),
        (
            "exponential_small_rate",
            {"kind": "exponential", "min": 100.0, "max": 1000.0, "rate": 0.0001},
            [0.0, 1.0, 5000.0],
        ),
        (
            "logistic_standard",
            {"kind": "logistic", "min": 20.0, "max": 220.0, "steepness": 0.4, "midpoint": 10.0},
            [-5.0, 0.0, 5.0, 10.0, 15.0, 30.0],
        ),
        (
            "logistic_negative_midpoint",
            {"kind": "logistic", "min": 0.0, "max": 100.0, "steepness": 1.2, "midpoint": -2.0},
            [0.0, 1.0, 4.0],
        ),
        (
            "logistic_steep",
            {"kind": "logistic", "min": 5.0, "max": 55.0, "steepness": 2.5, "midpoint": 4.0},
            [0.0, 3.0, 4.0, 5.0, 10.0],
        ),
    ]

    curve_cases = []
    h_fd = Decimal("1e-12")
    for name, curve, efforts in raw_curves:
        pts = []
        for x_f in efforts:
            x = dec(x_f)
            y = curve_eval(curve, x)
            d = curve_deriv(curve, x)
            # Cross-check analytic derivative against 40-digit central finite difference when interior.
            if d is not None and (curve["kind"] == "logistic" or x > Decimal("1e-10")):
                fd = (curve_eval(curve, x + h_fd) - curve_eval(curve, x - h_fd)) / (TWO * h_fd)
                err = abs(d - fd)
                assert err <= Decimal("1e-15") * (ONE + abs(d)), (
                    f"derivative mismatch on {name} x={x}: analytic={d} fd={fd}"
                )
            e = curve_elasticity(curve, x)
            pts.append(
                {
                    "effort": x_f,
                    "response": float(y),
                    "derivative": None if d is None else float(d),
                    "elasticity": None if e is None else float(e),
                }
            )
        curve_cases.append({"name": name, "curve": curve, "points": pts})

    # 2. Closed-form 4-anchor ADBUDG calibration.
    adbudg_anchors = [
        ("concave_unit_ref", 20.0, 1.0, 65.0, 1.5, 76.0, 110.0),
        ("s_shaped_unit_ref", 10.0, 1.0, 50.0, 1.5, 75.0, 100.0),
        ("s_shaped_scaled_effort", 100.0, 10.0, 260.0, 25.0, 480.0, 600.0),
        ("steep_zero_base", 0.0, 2.0, 15.0, 4.0, 75.0, 100.0),
    ]
    calibration_adbudg_cases = []
    for name, z0, x1, y1, x2, y2, sat in adbudg_anchors:
        dz0, dx1, dy1, dx2, dy2, dsat = map(dec, (z0, x1, y1, x2, y2, sat))
        r1 = (dy1 - dz0) / (dsat - dy1)
        r2 = (dy2 - dz0) / (dsat - dy2)
        c = dec_ln(r2 / r1) / dec_ln(dx2 / dx1)
        d = dec_pow(dx1, c) / r1
        # Verify the round trip to 1e-30 at 40 digits.
        cal_curve = {
            "kind": "adbudg",
            "min": z0,
            "max": sat,
            "shape": float(c),
            "half_saturation": float(d),
        }
        assert abs(curve_eval({"kind": "adbudg", "min": dz0, "max": dsat, "shape": c, "half_saturation": d}, dx1) - dy1) < Decimal("1e-30")
        assert abs(curve_eval({"kind": "adbudg", "min": dz0, "max": dsat, "shape": c, "half_saturation": d}, dx2) - dy2) < Decimal("1e-30")
        calibration_adbudg_cases.append(
            {
                "name": name,
                "zero_sales": z0,
                "ref_effort": x1,
                "ref_sales": y1,
                "high_effort": x2,
                "high_sales": y2,
                "saturation_sales": sat,
                "expected": cal_curve,
            }
        )

    # 3. Closed-form Exponential calibration.
    exp_anchors = [
        ("standard", 10.0, 5.0, 55.0, 110.0),
        ("zero_baseline", 0.0, 2.0, 40.0, 100.0),
        ("near_min", 50.0, 1.0, 50.01, 150.0),
        ("near_saturation", 10.0, 20.0, 109.9, 110.0),
    ]
    calibration_exponential_cases = []
    for name, z0, x1, y1, sat in exp_anchors:
        dz0, dx1, dy1, dsat = map(dec, (z0, x1, y1, sat))
        rate = -dec_ln((dsat - dy1) / (dsat - dz0)) / dx1
        calibration_exponential_cases.append(
            {
                "name": name,
                "zero_sales": z0,
                "ref_effort": x1,
                "ref_sales": y1,
                "saturation_sales": sat,
                "expected": {"kind": "exponential", "min": z0, "max": sat, "rate": float(rate)},
            }
        )

    # 4. Least-squares ADBUDG calibration.
    ls_concave_true = {"kind": "adbudg", "min": 25.0, "max": 225.0, "shape": 0.75, "half_saturation": 12.0}
    ls_concave_pts = [[x, float(curve_eval(ls_concave_true, dec(x)))] for x in [0.0, 2.0, 8.0, 20.0, 60.0, 180.0]]

    ls_s_true = {"kind": "adbudg", "min": 15.0, "max": 165.0, "shape": 2.4, "half_saturation": 250.0}
    ls_s_pts = [[x, float(curve_eval(ls_s_true, dec(x)))] for x in [0.0, 3.0, 6.0, 10.0, 16.0, 28.0, 60.0]]

    ls_noisy_pts = [
        [0.0, 19.2],
        [2.0, 24.8],
        [5.0, 46.5],
        [8.0, 74.1],
        [12.0, 99.4],
        [18.0, 114.2],
        [28.0, 121.0],
        [45.0, 124.1],
    ]
    ls_noisy_fit = solve_ls_adbudg_python(ls_noisy_pts)

    calibration_adbudg_ls_cases = [
        {
            "name": "exact_concave_6pts",
            "points": ls_concave_pts,
            "expected": {**ls_concave_true, "rss": 0.0},
        },
        {
            "name": "exact_s_shaped_7pts",
            "points": ls_s_pts,
            "expected": {**ls_s_true, "rss": 0.0},
        },
        {
            "name": "noisy_s_shaped_8pts",
            "points": ls_noisy_pts,
            "expected": {"kind": "adbudg", **ls_noisy_fit},
        },
    ]

    # 5. Unconstrained profit optimization cases.
    profit_specs = [
        (
            "single_concave_adbudg",
            [
                {
                    "curve": {"kind": "adbudg", "min": 10.0, "max": 310.0, "shape": 0.65, "half_saturation": 8.0},
                    "unit_cost": 4.0,
                    "unit_margin": 1.5,
                    "min_effort": 0.0,
                    "max_effort": None,
                }
            ],
        ),
        (
            "single_s_shaped_profitable",
            [
                {
                    "curve": {"kind": "adbudg", "min": 20.0, "max": 420.0, "shape": 2.5, "half_saturation": 500.0},
                    "unit_cost": 8.0,
                    "unit_margin": 1.2,
                    "min_effort": 0.0,
                    "max_effort": None,
                }
            ],
        ),
        (
            "single_s_shaped_unprofitable_hump",
            [
                {
                    "curve": {"kind": "adbudg", "min": 20.0, "max": 120.0, "shape": 3.0, "half_saturation": 1000.0},
                    "unit_cost": 12.0,
                    "unit_margin": 1.0,
                    "min_effort": 0.0,
                    "max_effort": None,
                }
            ],
        ),
        (
            "mixed_4channel_with_bounds",
            [
                {
                    "curve": {"kind": "adbudg", "min": 15.0, "max": 265.0, "shape": 0.7, "half_saturation": 10.0},
                    "unit_cost": 3.0,
                    "unit_margin": 1.8,
                    "min_effort": 2.0,
                    "max_effort": 25.0,
                },
                {
                    "curve": {"kind": "adbudg", "min": 30.0, "max": 430.0, "shape": 2.2, "half_saturation": 300.0},
                    "unit_cost": 5.0,
                    "unit_margin": 1.0,
                    "min_effort": 0.0,
                    "max_effort": None,
                },
                {
                    "curve": {"kind": "exponential", "min": 10.0, "max": 210.0, "rate": 0.12},
                    "unit_cost": 2.5,
                    "unit_margin": 0.8,
                    "min_effort": 1.0,
                    "max_effort": 10.0,
                },
                {
                    "curve": {"kind": "logistic", "min": 0.0, "max": 300.0, "steepness": 0.5, "midpoint": 8.0},
                    "unit_cost": 6.0,
                    "unit_margin": 0.9,
                    "min_effort": 0.0,
                    "max_effort": 40.0,
                },
            ],
        ),
    ]
    profit_optimization_cases = []
    for name, channels in profit_specs:
        xs = [
            channel_maximize(
                ch,
                ONE,
                dec(ch["min_effort"]),
                None if ch["max_effort"] is None else dec(ch["max_effort"]),
            )
            for ch in channels
        ]
        profit_optimization_cases.append(
            {
                "name": name,
                "channels": channels,
                "expected": summarize_allocation(channels, xs),
            }
        )

    # 6. Fixed-budget constrained allocation cases.
    concave_3ch = [
        {
            "curve": {"kind": "exponential", "min": 10.0, "max": 210.0, "rate": 0.15},
            "unit_cost": 4.0,
            "unit_margin": 2.0,
            "min_effort": 0.0,
            "max_effort": None,
        },
        {
            "curve": {"kind": "adbudg", "min": 20.0, "max": 320.0, "shape": 0.7, "half_saturation": 12.0},
            "unit_cost": 5.0,
            "unit_margin": 1.8,
            "min_effort": 0.0,
            "max_effort": None,
        },
        {
            "curve": {"kind": "adbudg", "min": 0.0, "max": 250.0, "shape": 1.0, "half_saturation": 20.0},
            "unit_cost": 3.0,
            "unit_margin": 1.5,
            "min_effort": 0.0,
            "max_effort": None,
        },
    ]

    concave_4ch_bounded = [
        {
            "curve": {"kind": "exponential", "min": 5.0, "max": 185.0, "rate": 0.25},
            "unit_cost": 2.0,
            "unit_margin": 2.5,
            "min_effort": 1.0,
            "max_effort": 6.0,
        },
        {
            "curve": {"kind": "exponential", "min": 0.0, "max": 60.0, "rate": 0.05},
            "unit_cost": 10.0,
            "unit_margin": 1.0,
            "min_effort": 2.0,
            "max_effort": 20.0,
        },
        {
            "curve": {"kind": "adbudg", "min": 10.0, "max": 260.0, "shape": 0.8, "half_saturation": 10.0},
            "unit_cost": 3.0,
            "unit_margin": 2.0,
            "min_effort": 0.0,
            "max_effort": 30.0,
        },
        {
            "curve": {"kind": "adbudg", "min": 0.0, "max": 200.0, "shape": 1.0, "half_saturation": 15.0},
            "unit_cost": 4.0,
            "unit_margin": 2.2,
            "min_effort": 0.5,
            "max_effort": None,
        },
    ]

    s_shaped_3ch = [
        {
            "curve": {"kind": "adbudg", "min": 0.0, "max": 300.0, "shape": 2.8, "half_saturation": 800.0},
            "unit_cost": 4.0,
            "unit_margin": 1.2,
            "min_effort": 0.0,
            "max_effort": None,
        },
        {
            "curve": {"kind": "adbudg", "min": 10.0, "max": 260.0, "shape": 2.5, "half_saturation": 400.0},
            "unit_cost": 5.0,
            "unit_margin": 1.4,
            "min_effort": 0.0,
            "max_effort": None,
        },
        {
            "curve": {"kind": "adbudg", "min": 5.0, "max": 240.0, "shape": 3.0, "half_saturation": 1200.0},
            "unit_cost": 4.5,
            "unit_margin": 1.1,
            "min_effort": 0.0,
            "max_effort": None,
        },
    ]

    mixed_s_concave_4ch = [
        {
            "curve": {"kind": "adbudg", "min": 10.0, "max": 310.0, "shape": 2.4, "half_saturation": 350.0},
            "unit_cost": 4.0,
            "unit_margin": 1.3,
            "min_effort": 0.0,
            "max_effort": 40.0,
        },
        {
            "curve": {"kind": "adbudg", "min": 0.0, "max": 220.0, "shape": 2.6, "half_saturation": 600.0},
            "unit_cost": 4.5,
            "unit_margin": 1.1,
            "min_effort": 0.0,
            "max_effort": 40.0,
        },
        {
            "curve": {"kind": "logistic", "min": 15.0, "max": 295.0, "steepness": 0.55, "midpoint": 9.0},
            "unit_cost": 5.0,
            "unit_margin": 1.5,
            "min_effort": 0.0,
            "max_effort": 30.0,
        },
        {
            "curve": {"kind": "exponential", "min": 20.0, "max": 180.0, "rate": 0.12},
            "unit_cost": 3.5,
            "unit_margin": 1.4,
            "min_effort": 0.0,
            "max_effort": None,
        },
    ]

    convex_bridge_2ch = [
        {
            "curve": {"kind": "exponential", "min": 0.0, "max": 40.0, "rate": 0.4},
            "unit_cost": 1.0,
            "unit_margin": 1.0,
            "min_effort": 0.0,
            "max_effort": None,
        },
        {
            "curve": {"kind": "logistic", "min": 0.0, "max": 200.0, "steepness": 0.35, "midpoint": 12.0},
            "unit_cost": 1.0,
            "unit_margin": 1.0,
            "min_effort": 0.0,
            "max_effort": None,
        },
    ]

    capped_s_5ch = [
        {
            "curve": {"kind": "exponential", "min": 0.0, "max": 90.0, "rate": 0.12},
            "unit_cost": 1.0,
            "unit_margin": 1.0,
            "min_effort": 0.0,
            "max_effort": None,
        },
        {
            "curve": {"kind": "adbudg", "min": 0.0, "max": 150.0, "shape": 3.0, "half_saturation": 250.0},
            "unit_cost": 1.0,
            "unit_margin": 1.0,
            "min_effort": 0.0,
            "max_effort": 4.5,
        },
        {
            "curve": {"kind": "adbudg", "min": 0.0, "max": 150.0, "shape": 3.0, "half_saturation": 250.0},
            "unit_cost": 1.0,
            "unit_margin": 1.0,
            "min_effort": 0.0,
            "max_effort": 4.5,
        },
        {
            "curve": {"kind": "adbudg", "min": 0.0, "max": 150.0, "shape": 3.0, "half_saturation": 250.0},
            "unit_cost": 1.0,
            "unit_margin": 1.0,
            "min_effort": 0.0,
            "max_effort": 4.5,
        },
        {
            "curve": {"kind": "adbudg", "min": 0.0, "max": 150.0, "shape": 3.0, "half_saturation": 250.0},
            "unit_cost": 1.0,
            "unit_margin": 1.0,
            "min_effort": 0.0,
            "max_effort": 4.5,
        },
    ]

    fixed_specs = [
        ("concave_3ch_binding", concave_3ch, 100.0),
        ("concave_4ch_box_bounds", concave_4ch_bounded, 75.0),
        ("concave_3ch_non_binding", concave_3ch, 1000.0),
        ("s_shaped_3ch_tight_concentrated", s_shaped_3ch, 95.0),
        ("s_shaped_3ch_medium", s_shaped_3ch, 190.0),
        ("mixed_4ch_s_and_concave", mixed_s_concave_4ch, 140.0),
        ("convex_bridge_tight_budget", convex_bridge_2ch, 9.0),
        ("capped_s_shaped_5ch", capped_s_5ch, 18.0),
        ("exact_min_budget", concave_4ch_bounded, 24.0),
    ]

    fixed_budget_cases = []
    for name, channels, budget in fixed_specs:
        xs, lam = solve_fixed_budget_exact(channels, dec(budget))
        summary = summarize_allocation(channels, xs)
        summary["lambda"] = None if lam is None else float(lam)
        fixed_budget_cases.append(
            {
                "name": name,
                "total_budget": budget,
                "channels": channels,
                "expected": summary,
            }
        )

    optional_scipy_crosscheck(fixed_budget_cases)

    return {
        "schema_version": 1,
        "curve_cases": curve_cases,
        "calibration_adbudg_cases": calibration_adbudg_cases,
        "calibration_exponential_cases": calibration_exponential_cases,
        "calibration_adbudg_ls_cases": calibration_adbudg_ls_cases,
        "profit_optimization_cases": profit_optimization_cases,
        "fixed_budget_cases": fixed_budget_cases,
    }


def main():
    fixtures = build_fixtures()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(fixtures, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)}")
    print(
        f"  curve_cases={len(fixtures['curve_cases'])}, "
        f"cal_adbudg={len(fixtures['calibration_adbudg_cases'])}, "
        f"cal_exp={len(fixtures['calibration_exponential_cases'])}, "
        f"cal_ls={len(fixtures['calibration_adbudg_ls_cases'])}, "
        f"profit={len(fixtures['profit_optimization_cases'])}, "
        f"fixed_budget={len(fixtures['fixed_budget_cases'])}"
    )


if __name__ == "__main__":
    main()
