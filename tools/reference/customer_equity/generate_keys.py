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
"""Independent high-precision two-route answer-key generator for src/customer_equity.rs.

Route A computes the closed-form quantities of src/customer_equity.rs (background
references: Blattberg & Deighton 1996, Berger & Nasr 1998, Berger & Nasr-Bechwati 2001,
and Rust, Lemon & Zeithaml 2004, none opened; Pfeifer 2005) in 64-digit Decimal arithmetic: closed
forms, a closed-form acquisition optimum, golden-section searches for the retention optimum and
the budget split, and a central finite difference in the budget for the shadow price.

Route B checks some of these values before writing the key:
- Curve calibration: the calibrated curve must return the observed rate within 1e-40, and its
  derivative must match a central finite difference within 1e-25.
- The future CLV at the optimal retention spend of each joint case must match a direct
  period-by-period discounted cash-flow sum within 1e-20 (an infinite sum stops when a term is
  below 1e-35, or after 5000 periods). The other future CLVs have the closed form only.
- Optima: no point of a 401-point grid may beat the acquisition optimum by more than 1e-20, the
  retention optimum must reach the best of its 2000-point bracketing grid within 1e-20, and no
  feasible point of a 61 x 61 grid of (A, R) may beat the budget-constrained total equity by more
  than 1e-18. These grids check the objective only; the shadow price, the derived spends, rates
  and equities, and the ROMI cases have one calculation.

All inputs are 100% synthetic. Output carries a self-contained SHA-256 digest of
its canonical payload.

Usage:
    python3 tools/reference/customer_equity/generate_keys.py
"""

from __future__ import annotations

from decimal import Decimal, getcontext
import hashlib
import json
from pathlib import Path

getcontext().prec = 64

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "customer_equity_keys.json"

D0 = Decimal(0)
D1 = Decimal(1)


def d(x: float | int | str) -> Decimal:
    return Decimal(str(x))


def f(x: Decimal) -> float:
    v = float(x)
    return 0.0 if v == 0.0 else v


def curve_prob(floor: Decimal, ceiling: Decimal, rate: Decimal, spend: Decimal) -> Decimal:
    return ceiling - (ceiling - floor) * (-rate * spend).exp()


def curve_deriv(floor: Decimal, ceiling: Decimal, rate: Decimal, spend: Decimal) -> Decimal:
    return (ceiling - floor) * rate * (-rate * spend).exp()


def curve_calibrate(floor: Decimal, ceiling: Decimal, spend: Decimal, obs: Decimal) -> Decimal:
    # floor + (ceiling - floor)*(1 - exp(-k*S)) = obs => exp(-k*S) = (ceiling - obs)/(ceiling - floor)
    return -((ceiling - obs) / (ceiling - floor)).ln() / spend


def future_clv_closed(
    r: Decimal,
    m: Decimal,
    R: Decimal,
    disc: Decimal,
    horizon: int | None,
    timing: str,
) -> Decimal:
    """Route A: closed-form geometric valuation."""
    if timing == "IncurredBeforeRenewal":
        c = m * r - R
        first = c / (D1 + disc)
    elif timing == "IncurredOnRetained":
        c = (m - R) * r
        first = c / (D1 + disc)
    else:
        raise ValueError(timing)

    q = r / (D1 + disc)
    if horizon is None:
        return first / (D1 - q)
    if q == D1:
        return first * Decimal(horizon)
    return first * (D1 - q**horizon) / (D1 - q)


def future_clv_direct_sum(
    r: Decimal,
    m: Decimal,
    R: Decimal,
    disc: Decimal,
    horizon: int | None,
    timing: str,
) -> Decimal:
    """Route B: independent period-by-period discounted cash-flow summation."""
    total = D0
    surv = D1  # probability customer enters period t active: r^(t-1)
    df = D1 / (D1 + disc)  # discount factor 1/(1+d)^t
    max_t = horizon if horizon is not None else 5000
    for t in range(1, max_t + 1):
        if timing == "IncurredBeforeRenewal":
            # Incur R before seeing renewal, earn m if retained (prob r)
            cf = surv * (m * r - R)
        else:
            # Incur R and earn m only on retained customers (prob r)
            cf = surv * r * (m - R)
        term = cf * df
        total += term
        if horizon is None and abs(term) < Decimal("1e-35"):
            break
        surv *= r
        df /= D1 + disc
    return total


def opt_acquisition(
    a_floor: Decimal, a_ceil: Decimal, a_rate: Decimal, value: Decimal
) -> tuple[Decimal, Decimal, Decimal, bool]:
    """Closed-form optimal acquisition spend maximizing a(A)*V - A, this crate's formula."""
    # a'(0)*V = (a_ceil - a_floor)*a_rate*V
    slope0 = (a_ceil - a_floor) * a_rate * value
    if slope0 <= D1:
        a_star = D0
        at_zero = True
    else:
        a_star = slope0.ln() / a_rate
        at_zero = False
    a_prob = curve_prob(a_floor, a_ceil, a_rate, a_star)
    ce = a_prob * value - a_star
    # Route B verification: check dense grid around a_star
    hi = max(Decimal(200), a_star * Decimal(3) + Decimal(20))
    for i in range(401):
        cand = hi * Decimal(i) / Decimal(400)
        cand_ce = curve_prob(a_floor, a_ceil, a_rate, cand) * value - cand
        assert cand_ce <= ce + Decimal("1e-20"), f"Route B beat acquisition optimum: {cand_ce} > {ce}"
    return a_star, a_prob, ce, at_zero


def opt_retention(
    r_floor: Decimal,
    r_ceil: Decimal,
    r_rate: Decimal,
    m: Decimal,
    disc: Decimal,
    horizon: int | None,
    timing: str,
) -> tuple[Decimal, Decimal, Decimal, bool]:
    """A 2000-point grid bracket and a golden-section search on CLV(R), at 64 digits."""
    def obj(R: Decimal) -> Decimal:
        r = curve_prob(r_floor, r_ceil, r_rate, R)
        return future_clv_closed(r, m, R, disc, horizon, timing)

    # Upper bracket where marginal benefit is strictly negative (R > m always gives negative cash flows)
    ub = max(m * Decimal(2), Decimal(10) / r_rate)
    # Coarse grid to bracket global maximum safely
    best_grid_r = D0
    best_grid_v = obj(D0)
    n_grid = 2000
    for i in range(1, n_grid + 1):
        cand = ub * Decimal(i) / Decimal(n_grid)
        v = obj(cand)
        if v > best_grid_v:
            best_grid_v = v
            best_grid_r = cand

    lo = max(D0, best_grid_r - ub / Decimal(n_grid) * Decimal(2))
    hi = min(ub, best_grid_r + ub / Decimal(n_grid) * Decimal(2))
    phi = (Decimal(5).sqrt() - D1) / Decimal(2)
    for _ in range(160):
        x1 = hi - phi * (hi - lo)
        x2 = lo + phi * (hi - lo)
        if obj(x1) > obj(x2):
            hi = x2
        else:
            lo = x1
    r_star = (lo + hi) / Decimal(2)
    v_star = obj(r_star)
    if obj(D0) >= v_star - Decimal("1e-24"):
        r_star = D0
        v_star = obj(D0)
        at_zero = True
    else:
        at_zero = False

    # Route B cross-check against direct cash-flow sum and grid
    r_prob = curve_prob(r_floor, r_ceil, r_rate, r_star)
    v_sum = future_clv_direct_sum(r_prob, m, r_star, disc, horizon, timing)
    assert abs(v_star - v_sum) < Decimal("1e-20"), f"CLV Route A/B mismatch: {v_star} vs {v_sum}"
    assert v_star >= best_grid_v - Decimal("1e-20")
    return r_star, r_prob, v_star, at_zero


def solve_constrained_budget(
    a_floor: Decimal,
    a_ceil: Decimal,
    a_rate: Decimal,
    r_floor: Decimal,
    r_ceil: Decimal,
    r_rate: Decimal,
    m0: Decimal,
    m: Decimal,
    disc: Decimal,
    horizon: int | None,
    timing: str,
    prospects: Decimal,
    existing: Decimal,
    budget: Decimal,
) -> dict:
    """Solve max_{A>=0, R>=0, Np*A + Ne*R <= B} Np*(a(A)*(m0+CLV(R)) - A) + Ne*CLV(R).

    Route A: 1D profile optimization over R in [0, B/Ne] (exact optimal A*(R) in closed form
    capped at (B - Ne*R)/Np), followed by golden-section refinement.
    Route B: dense 2D primal feasibility sweep verifying no (A, R) beats the optimum.
    """
    def total_eq(A: Decimal, R: Decimal) -> Decimal:
        a = curve_prob(a_floor, a_ceil, a_rate, A)
        r = curve_prob(r_floor, r_ceil, r_rate, R)
        clv = future_clv_closed(r, m, R, disc, horizon, timing)
        return prospects * (a * (m0 + clv) - A) + existing * clv

    def best_A_for_R(R: Decimal) -> tuple[Decimal, Decimal]:
        r = curve_prob(r_floor, r_ceil, r_rate, R)
        clv = future_clv_closed(r, m, R, disc, horizon, timing)
        val = m0 + clv
        if prospects == D0:
            return D0, total_eq(D0, R)
        a_max = (budget - existing * R) / prospects
        if a_max < D0:
            a_max = D0
        slope0 = (a_ceil - a_floor) * a_rate * val
        if slope0 <= D1:
            a_uncon = D0
        else:
            a_uncon = slope0.ln() / a_rate
        A = min(a_uncon, a_max)
        return A, total_eq(A, R)

    r_max = budget / existing if existing > D0 else max(m * Decimal(2), Decimal(10) / r_rate)
    # Check unconstrained first
    r_uncon, _, clv_uncon, _ = opt_retention(r_floor, r_ceil, r_rate, m, disc, horizon, timing)
    a_uncon, _, _, _ = opt_acquisition(a_floor, a_ceil, a_rate, m0 + clv_uncon)
    if prospects * a_uncon + existing * r_uncon <= budget + Decimal("1e-24"):
        A_star, R_star = a_uncon, r_uncon
        binding = False
        shadow = D0
    else:
        binding = True
        # Profile search over R in [0, r_max]
        n_scan = 2500
        best_r = D0
        best_val = best_A_for_R(D0)[1]
        for i in range(1, n_scan + 1):
            cand_r = r_max * Decimal(i) / Decimal(n_scan)
            v = best_A_for_R(cand_r)[1]
            if v > best_val:
                best_val = v
                best_r = cand_r
        lo = max(D0, best_r - r_max / Decimal(n_scan) * Decimal(2))
        hi = min(r_max, best_r + r_max / Decimal(n_scan) * Decimal(2))
        phi = (Decimal(5).sqrt() - D1) / Decimal(2)
        for _ in range(160):
            x1 = hi - phi * (hi - lo)
            x2 = lo + phi * (hi - lo)
            if best_A_for_R(x1)[1] > best_A_for_R(x2)[1]:
                hi = x2
            else:
                lo = x1
        R_star = (lo + hi) / Decimal(2)
        A_star, best_eq = best_A_for_R(R_star)
        if best_A_for_R(D0)[1] >= best_eq:
            R_star = D0
            A_star, best_eq = best_A_for_R(D0)
        if existing > D0 and best_A_for_R(r_max)[1] >= best_eq:
            R_star = r_max
            A_star, best_eq = best_A_for_R(r_max)
        # Shadow price lambda = dV*/dB via a central difference with step max(1e-10, 1e-11 * B)
        eps = max(Decimal("1e-10"), budget * Decimal("1e-11"))
        def eq_at_B(B_val: Decimal) -> Decimal:
            rm = B_val / existing if existing > D0 else r_max
            # Local refine around R_star
            lo2 = max(D0, R_star - eps * Decimal(50) / max(existing, D1))
            hi2 = min(rm, R_star + eps * Decimal(50) / max(existing, D1))
            def ba(rv: Decimal) -> Decimal:
                rv_p = curve_prob(r_floor, r_ceil, r_rate, rv)
                clv_v = future_clv_closed(rv_p, m, rv, disc, horizon, timing)
                val_v = m0 + clv_v
                am = (B_val - existing * rv) / prospects if prospects > D0 else D0
                if am < D0:
                    am = D0
                sl = (a_ceil - a_floor) * a_rate * val_v
                au = sl.ln() / a_rate if sl > D1 else D0
                av = min(au, am)
                return prospects * (curve_prob(a_floor, a_ceil, a_rate, av) * val_v - av) + existing * clv_v
            for _ in range(120):
                x1 = hi2 - phi * (hi2 - lo2)
                x2 = lo2 + phi * (hi2 - lo2)
                if ba(x1) > ba(x2):
                    hi2 = x2
                else:
                    lo2 = x1
            return ba((lo2 + hi2) / Decimal(2))
        shadow = (eq_at_B(budget + eps) - eq_at_B(budget - eps)) / (Decimal(2) * eps)
        if shadow < D0:
            shadow = D0

    # Route B: 2D primal feasibility sweep
    opt_eq = total_eq(A_star, R_star)
    a_cap = budget / prospects if prospects > D0 else D0
    for i in range(61):
        R_cand = r_max * Decimal(i) / Decimal(60)
        rem = budget - existing * R_cand
        if rem < D0:
            continue
        a_hi = rem / prospects if prospects > D0 else D0
        for j in range(61):
            A_cand = a_hi * Decimal(j) / Decimal(60)
            cand_eq = total_eq(A_cand, R_cand)
            assert cand_eq <= opt_eq + Decimal("1e-18"), (
                f"2D primal sweep beat constrained optimum: {cand_eq} > {opt_eq}"
            )

    a_prob = curve_prob(a_floor, a_ceil, a_rate, A_star)
    r_prob = curve_prob(r_floor, r_ceil, r_rate, R_star)
    clv = future_clv_closed(r_prob, m, R_star, disc, horizon, timing)
    pe = prospects * (a_prob * (m0 + clv) - A_star)
    ee = existing * clv
    tot_a = prospects * A_star
    tot_r = existing * R_star
    return {
        "acquisition_spend_per_prospect": f(A_star),
        "retention_spend_per_customer": f(R_star),
        "total_acquisition_spend": f(tot_a),
        "total_retention_spend": f(tot_r),
        "unused_budget": f(max(D0, budget - tot_a - tot_r)),
        "budget_binding": binding,
        "shadow_price": f(shadow),
        "acquisition_rate": f(a_prob),
        "retention_rate": f(r_prob),
        "future_clv": f(clv),
        "prospect_equity": f(pe),
        "existing_base_equity": f(ee),
        "total_customer_equity": f(pe + ee),
    }


def main() -> None:
    # 1. CeilingCurve calibration & evaluation cases
    curve_cases = []
    for name, floor, ceil, spend, obs, eval_s in [
        ("zero_floor_acq", 0.0, 0.40, 20.0, 0.25, 15.0),
        ("nonzero_floor_ret", 0.30, 0.85, 10.0, 0.65, 18.0),
        ("steep_acq", 0.05, 0.50, 5.0, 0.35, 12.0),
        ("high_ceiling_ret", 0.15, 0.95, 25.0, 0.80, 40.0),
    ]:
        fl, cl, sp, ob, ev = d(floor), d(ceil), d(spend), d(obs), d(eval_s)
        rate = curve_calibrate(fl, cl, sp, ob)
        prob_at_obs = curve_prob(fl, cl, rate, sp)
        assert abs(prob_at_obs - ob) < Decimal("1e-40")
        prob_ev = curve_prob(fl, cl, rate, ev)
        deriv_ev = curve_deriv(fl, cl, rate, ev)
        # Route B finite-difference derivative check
        h = Decimal("1e-20")
        deriv_fd = (curve_prob(fl, cl, rate, ev + h) - curve_prob(fl, cl, rate, ev - h)) / (Decimal(2) * h)
        assert abs(deriv_ev - deriv_fd) < Decimal("1e-25")
        curve_cases.append({
            "name": name,
            "floor": floor,
            "ceiling": ceil,
            "cal_spend": spend,
            "cal_observed_rate": obs,
            "eval_spend": eval_s,
            "expected": {
                "rate": f(rate),
                "probability": f(prob_ev),
                "derivative": f(deriv_ev),
            },
        })

    # 2. Future CLV & joint unconstrained optimization cases (both timings, finite & infinite)
    joint_cases = []
    specs = [
        ("infinite_before_renewal_standard", 0.0, 0.35, 0.04, 0.20, 0.85, 0.06, 40.0, 120.0, 0.10, None, "IncurredBeforeRenewal"),
        ("infinite_on_retained_standard", 0.05, 0.45, 0.05, 0.25, 0.88, 0.05, 25.0, 100.0, 0.12, None, "IncurredOnRetained"),
        ("finite_5_before_renewal", 0.0, 0.40, 0.03, 0.30, 0.90, 0.07, 50.0, 90.0, 0.08, 5, "IncurredBeforeRenewal"),
        ("finite_12_on_retained", 0.02, 0.30, 0.06, 0.15, 0.80, 0.04, 0.0, 150.0, 0.15, 12, "IncurredOnRetained"),
        ("boundary_zero_acq_spend", 0.10, 0.12, 0.002, 0.40, 0.80, 0.03, 5.0, 30.0, 0.20, None, "IncurredBeforeRenewal"),
        ("boundary_zero_ret_spend", 0.0, 0.40, 0.05, 0.70, 0.72, 0.005, 20.0, 40.0, 0.15, None, "IncurredBeforeRenewal"),
    ]
    for (
        name, a_fl, a_cl, a_k, r_fl, r_cl, r_k, m0, m, disc, horizon, timing
    ) in specs:
        r_star, r_prob, clv_star, r_zero = opt_retention(
            d(r_fl), d(r_cl), d(r_k), d(m), d(disc), horizon, timing
        )
        v_tot = d(m0) + clv_star
        a_star, a_prob, ce_star, a_zero = opt_acquisition(d(a_fl), d(a_cl), d(a_k), v_tot)
        a_myop, a_myop_prob, _, _ = opt_acquisition(d(a_fl), d(a_cl), d(a_k), d(m0))
        ce_myop = a_myop_prob * v_tot - a_myop
        aac = a_star / a_prob if a_prob > D0 else None
        # What one active customer is expected to cost in a period, per customer retained in it.
        paid = r_star if timing == "IncurredBeforeRenewal" else r_star * r_prob
        arc = paid / r_prob if r_prob > D0 else None
        mac = D1 / curve_deriv(d(a_fl), d(a_cl), d(a_k), a_star)
        acr = (aac / arc) if (aac is not None and arc is not None and aac > D0 and arc > D0) else None
        joint_cases.append({
            "name": name,
            "acquisition": {"floor": a_fl, "ceiling": a_cl, "rate": a_k},
            "retention": {"floor": r_fl, "ceiling": r_cl, "rate": r_k},
            "initial_margin": m0,
            "recurring_margin": m,
            "discount_rate": disc,
            "horizon": horizon,
            "timing": timing,
            "expected": {
                "optimal_retention_spend": f(r_star),
                "retention_rate": f(r_prob),
                "future_clv": f(clv_star),
                "retention_at_zero": r_zero,
                "optimal_acquisition_spend": f(a_star),
                "acquisition_rate": f(a_prob),
                "acquisition_at_zero": a_zero,
                "acquired_customer_value": f(v_tot),
                "optimal_equity_per_prospect": f(ce_star),
                "myopic_acquisition_spend": f(a_myop),
                "myopic_equity_per_prospect": f(ce_myop),
                "long_term_acquisition_gain": f(ce_star - ce_myop),
                "average_acquisition_cost": f(aac) if aac is not None else None,
                "average_retention_cost": f(arc) if arc is not None else None,
                "marginal_acquisition_cost": f(mac),
                "average_cost_ratio": f(acr) if acr is not None else None,
            },
        })

    # 3. Constrained portfolio budget optimization cases (binding & non-binding)
    budget_cases = []
    for name, a_fl, a_cl, a_k, r_fl, r_cl, r_k, m0, m, disc, horizon, timing, np_, ne_, bud in [
        ("binding_tight_budget", 0.0, 0.35, 0.04, 0.20, 0.85, 0.06, 40.0, 120.0, 0.10, None, "IncurredBeforeRenewal", 1000.0, 500.0, 35000.0),
        ("non_binding_ample_budget", 0.0, 0.35, 0.04, 0.20, 0.85, 0.06, 40.0, 120.0, 0.10, None, "IncurredBeforeRenewal", 1000.0, 500.0, 250000.0),
        ("near_boundary_non_binding_budget", 0.0, 0.35, 0.04, 0.20, 0.85, 0.06, 40.0, 120.0, 0.10, None, "IncurredBeforeRenewal", 1000.0, 500.0, 50000.0),
        ("binding_finite_on_retained", 0.05, 0.45, 0.05, 0.25, 0.88, 0.05, 25.0, 100.0, 0.12, 8, "IncurredOnRetained", 800.0, 600.0, 22000.0),
        ("binding_retention_heavy_base", 0.0, 0.30, 0.03, 0.20, 0.90, 0.05, 10.0, 150.0, 0.10, None, "IncurredBeforeRenewal", 200.0, 2000.0, 40000.0),
    ]:
        expected = solve_constrained_budget(
            d(a_fl), d(a_cl), d(a_k), d(r_fl), d(r_cl), d(r_k),
            d(m0), d(m), d(disc), horizon, timing, d(np_), d(ne_), d(bud),
        )
        budget_cases.append({
            "name": name,
            "acquisition": {"floor": a_fl, "ceiling": a_cl, "rate": a_k},
            "retention": {"floor": r_fl, "ceiling": r_cl, "rate": r_k},
            "initial_margin": m0,
            "recurring_margin": m,
            "discount_rate": disc,
            "horizon": horizon,
            "timing": timing,
            "prospects": np_,
            "existing_customers": ne_,
            "total_budget": bud,
            "expected": expected,
        })

    # 4. ROMI
    romi_cases = []
    for name, base_eq, post_eq, exp in [
        ("positive_romi", 1_000_000.0, 1_350_000.0, 200_000.0),
        ("negative_romi", 500_000.0, 540_000.0, 100_000.0),
        ("breakeven_romi", 800_000.0, 850_000.0, 50_000.0),
    ]:
        delta = d(post_eq) - d(base_eq)
        e = d(exp)
        romi_cases.append({
            "name": name,
            "baseline_equity": base_eq,
            "post_initiative_equity": post_eq,
            "discounted_expenditure": exp,
            "expected": {
                "delta_customer_equity": f(delta),
                "net_value_created": f(delta - e),
                "romi": f((delta - e) / e),
                "benefit_cost_ratio": f(delta / e),
            },
        })

    body = {
        "schema_version": 1,
        "generator": "tools/reference/customer_equity/generate_keys.py",
        "method": "64-digit Decimal closed-form + direct cash-flow summation & 2D primal grid verification",
        "curve_cases": curve_cases,
        "joint_cases": joint_cases,
        "budget_cases": budget_cases,
        "romi_cases": romi_cases,
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {"payload_sha256": digest, **body}
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} (sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
