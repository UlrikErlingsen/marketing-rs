#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for geo_experiment::time_based_regression. The regression is computed in two ways.

Route 1 (exact Fraction, with 70-digit Decimal square roots):
  Centered exact rational OLS (S_xx, S_xy, alpha, beta, RSS, Delta(T)) and the
  scale s * sqrt(T + T^2 / n + T^2 * (xbar_T - xbar_n)^2 / S_xx).

Route 2 (70-digit Decimal matrix normal equations):
  For X = [1, x_i], computes V = (X^T X)^{-1} (Kerman et al. 2017 eq. 9) from uncentered sums,
  solves (alpha, beta) = V X^T y, and evaluates eq. (6) directly as
  T * s * sqrt(v_alpha + 2 * xbar_T * v_{alpha,beta} + v_beta * xbar_T^2 + 1/T).

The two must agree to 1e-13, after rounding to binary64, on `intercept`, `slope`, `residual_std`,
`cumulative_effect` and `cumulative_scale`.

The other fields come from one computation: `pre_r_squared`, the counterfactual, the pointwise
effects, the cumulative observed and counterfactual totals, the interval, `prob_positive` and the
iROAS values. The Student-t distribution function is the closed form for whole degrees of freedom
in 70-digit Decimal, and its quantile is found by bisection. Neither has a second route.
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


def frac_to_dec(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


def dec_pi() -> Decimal:
    def atan_inv(m: int) -> Decimal:
        inv_m = Decimal(1) / Decimal(m)
        inv_m2 = inv_m * inv_m
        term = inv_m
        total = term
        k = 1
        while True:
            term = -term * inv_m2
            add = term / Decimal(2 * k + 1)
            if abs(add) < Decimal("1e-65"):
                break
            total += add
            k += 1
        return total

    return Decimal(4) * (Decimal(4) * atan_inv(5) - atan_inv(239))


def dec_atan(x: Decimal) -> Decimal:
    if x < 0:
        return -dec_atan(-x)
    if x > Decimal(1):
        return dec_pi() / Decimal(2) - dec_atan(Decimal(1) / x)
    scale = 1
    y = x
    while y > Decimal("0.1"):
        y = y / (Decimal(1) + (Decimal(1) + y * y).sqrt())
        scale *= 2
    y2 = y * y
    term = y
    total = term
    k = 1
    while True:
        term = -term * y2
        add = term / Decimal(2 * k + 1)
        if abs(add) < Decimal("1e-65"):
            break
        total += add
        k += 1
    return Decimal(scale) * total


def student_t_cdf(t: Decimal, df: int) -> Decimal:
    """Student-t CDF P(T_df <= t) from the closed form for integer df, in 70-digit Decimal."""
    if t == 0:
        return Decimal("0.5")
    sign = Decimal(1) if t > 0 else Decimal(-1)
    at = abs(t)
    nu = Decimal(df)
    denom = (nu + at * at).sqrt()
    s = at / denom
    c = nu.sqrt() / denom
    c2 = c * c
    if df % 2 == 1:
        k = (df - 1) // 2
        theta = dec_atan(at / nu.sqrt())
        acc = Decimal(0)
        coeff = Decimal(1)
        pow_c2 = Decimal(1)
        for j in range(k):
            if j > 0:
                coeff = coeff * Decimal(2 * j) / Decimal(2 * j + 1)
                pow_c2 *= c2
            acc += coeff * pow_c2
        two_sided = (Decimal(2) / dec_pi()) * (theta + s * c * acc)
    else:
        k = df // 2
        acc = Decimal(0)
        coeff = Decimal(1)
        pow_c2 = Decimal(1)
        for j in range(k):
            if j > 0:
                coeff = coeff * Decimal(2 * j - 1) / Decimal(2 * j)
                pow_c2 *= c2
            acc += coeff * pow_c2
        two_sided = s * acc
    return Decimal("0.5") + sign * two_sided / Decimal(2)


def student_t_quantile_two_sided(conf: Decimal, df: int) -> Decimal:
    target = (Decimal(1) + conf) / Decimal(2)
    lo = Decimal(0)
    hi = Decimal(1)
    while student_t_cdf(hi, df) < target:
        hi *= Decimal(2)
    for _ in range(240):
        mid = (lo + hi) / Decimal(2)
        if student_t_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / Decimal(2)


def solve_case(case: dict[str, Any]) -> dict[str, Any]:
    pre_x_f = [Fraction(str(v)) for v in case["pre_control"]]
    pre_y_f = [Fraction(str(v)) for v in case["pre_treated"]]
    post_x_f = [Fraction(str(v)) for v in case["post_control"]]
    post_y_f = [Fraction(str(v)) for v in case["post_treated"]]
    conf_raw = case["confidence"]
    cost_raw = case["incremental_cost"]

    n = len(pre_x_f)
    t_len = len(post_x_f)
    df = n - 2

    # Route 1: exact centered Fraction
    x_bar = sum(pre_x_f, Fraction(0)) / n
    y_bar = sum(pre_y_f, Fraction(0)) / n
    s_xx = sum(((x - x_bar) ** 2 for x in pre_x_f), Fraction(0))
    s_xy = sum(((x - x_bar) * (y - y_bar) for x, y in zip(pre_x_f, pre_y_f)), Fraction(0))
    s_yy = sum(((y - y_bar) ** 2 for y in pre_y_f), Fraction(0))
    beta_r1 = s_xy / s_xx
    alpha_r1 = y_bar - beta_r1 * x_bar
    rss_r1 = sum(((y - (alpha_r1 + beta_r1 * x)) ** 2 for x, y in zip(pre_x_f, pre_y_f)), Fraction(0))
    r2_r1 = Fraction(1) - rss_r1 / s_yy if s_yy > 0 else (Fraction(1) if rss_r1 == 0 else Fraction(0))

    cf_r1 = [alpha_r1 + beta_r1 * x for x in post_x_f]
    phi_r1 = [y - yh for y, yh in zip(post_y_f, cf_r1)]
    cum_obs_r1 = sum(post_y_f, Fraction(0))
    cum_cf_r1 = sum(cf_r1, Fraction(0))
    cum_eff_r1 = sum(phi_r1, Fraction(0))
    x_post_bar = sum(post_x_f, Fraction(0)) / t_len
    scale_sq_r1 = (rss_r1 / df) * (
        Fraction(t_len)
        + Fraction(t_len * t_len, n)
        + Fraction(t_len * t_len) * (x_post_bar - x_bar) ** 2 / s_xx
    )

    with localcontext() as ctx:
        ctx.prec = 70
        # Route 2: V = (X^T X)^{-1} from uncentered sums, and eq. (6)
        pre_x_d = [frac_to_dec(v) for v in pre_x_f]
        pre_y_d = [frac_to_dec(v) for v in pre_y_f]
        post_x_d = [frac_to_dec(v) for v in post_x_f]
        post_y_d = [frac_to_dec(v) for v in post_y_f]

        a11 = Decimal(n)
        a12 = sum(pre_x_d, Decimal(0))
        a22 = sum((x * x for x in pre_x_d), Decimal(0))
        det = a11 * a22 - a12 * a12
        v_a = a22 / det
        v_ab = -a12 / det
        v_b = a11 / det

        b1 = sum(pre_y_d, Decimal(0))
        b2 = sum((x * y for x, y in zip(pre_x_d, pre_y_d)), Decimal(0))
        alpha_r2 = v_a * b1 + v_ab * b2
        beta_r2 = v_ab * b1 + v_b * b2
        rss_r2 = sum(((y - (alpha_r2 + beta_r2 * x)) ** 2 for x, y in zip(pre_x_d, pre_y_d)), Decimal(0))
        s_r2 = (rss_r2 / Decimal(df)).sqrt()
        x_post_bar_d = sum(post_x_d, Decimal(0)) / Decimal(t_len)
        y_post_bar_d = sum(post_y_d, Decimal(0)) / Decimal(t_len)
        cum_eff_r2 = Decimal(t_len) * (y_post_bar_d - alpha_r2 - beta_r2 * x_post_bar_d)
        inside = v_a + Decimal(2) * x_post_bar_d * v_ab + v_b * x_post_bar_d * x_post_bar_d + Decimal(1) / Decimal(t_len)
        scale_r2 = Decimal(t_len) * s_r2 * inside.sqrt()

        scale_r1 = frac_to_dec(scale_sq_r1).sqrt()
        s_r1 = (frac_to_dec(rss_r1) / Decimal(df)).sqrt()

        for label, v1, v2 in [
            ("alpha", frac_to_dec(alpha_r1), alpha_r2),
            ("beta", frac_to_dec(beta_r1), beta_r2),
            ("s", s_r1, s_r2),
            ("cum_eff", frac_to_dec(cum_eff_r1), cum_eff_r2),
            ("scale", scale_r1, scale_r2),
        ]:
            if abs(float(v1) - float(v2)) > 1e-13 * max(1.0, abs(float(v1))):
                fail(f"{case['name']} {label} mismatch: {float(v1)} vs {float(v2)}")

        t_crit = student_t_quantile_two_sided(Decimal(str(conf_raw)), df)
        half = t_crit * scale_r1
        cum_eff_d = frac_to_dec(cum_eff_r1)
        ci_lo = cum_eff_d - half
        ci_hi = cum_eff_d + half

        if scale_r1 > 0:
            prob_pos = student_t_cdf(cum_eff_d / scale_r1, df)
        elif cum_eff_d > 0:
            prob_pos = Decimal(1)
        elif cum_eff_d < 0:
            prob_pos = Decimal(0)
        else:
            prob_pos = Decimal("0.5")

        if cost_raw is not None:
            cost_d = Decimal(str(cost_raw))
            iroas = float(cum_eff_d / cost_d)
            iroas_scale = float(scale_r1 / cost_d)
            iroas_lo = float(ci_lo / cost_d)
            iroas_hi = float(ci_hi / cost_d)
        else:
            iroas = iroas_scale = iroas_lo = iroas_hi = None

        return {
            "name": case["name"],
            "pre_control": case["pre_control"],
            "pre_treated": case["pre_treated"],
            "post_control": case["post_control"],
            "post_treated": case["post_treated"],
            "confidence": conf_raw,
            "incremental_cost": cost_raw,
            "expected": {
                "pre_periods": n,
                "post_periods": t_len,
                "intercept": float(alpha_r1),
                "slope": float(beta_r1),
                "residual_std": float(s_r1),
                "pre_r_squared": float(r2_r1),
                "degrees_of_freedom": df,
                "counterfactual": [float(v) for v in cf_r1],
                "pointwise_effect": [float(v) for v in phi_r1],
                "cumulative_observed": float(cum_obs_r1),
                "cumulative_counterfactual": float(cum_cf_r1),
                "cumulative_effect": float(cum_eff_r1),
                "cumulative_scale": float(scale_r1),
                "ci_lower": float(ci_lo),
                "ci_upper": float(ci_hi),
                "prob_positive": float(prob_pos),
                "iroas": iroas,
                "iroas_scale": iroas_scale,
                "iroas_ci_lower": iroas_lo,
                "iroas_ci_upper": iroas_hi,
            },
        }


def main() -> int:
    cases = [
        {
            "name": "noiseless_pre_positive_lift_with_iroas",
            "pre_control": [10.0, 20.0, 30.0, 40.0],
            "pre_treated": [25.0, 45.0, 65.0, 85.0],
            "post_control": [20.0, 30.0],
            "post_treated": [55.0, 75.0],
            "confidence": 0.95,
            "incremental_cost": 10.0,
        },
        {
            "name": "noisy_pre_even_df_with_iroas",
            "pre_control": [100.0, 112.0, 95.0, 125.0, 108.0, 130.0, 118.0, 102.0],
            "pre_treated": [210.0, 232.0, 196.0, 261.0, 224.0, 269.0, 248.0, 213.0],
            "post_control": [115.0, 128.0, 122.0],
            "post_treated": [255.0, 282.0, 269.0],
            "confidence": 0.95,
            "incremental_cost": 25.0,
        },
        {
            "name": "odd_df_negative_effect_no_cost",
            "pre_control": [50.0, 60.0, 75.0, 65.0, 80.0],
            "pre_treated": [105.0, 121.0, 152.0, 128.0, 161.0],
            "post_control": [70.0, 85.0],
            "post_treated": [132.0, 160.0],
            "confidence": 0.90,
            "incremental_cost": None,
        },
        {
            "name": "large_offset_cancellation_test",
            "pre_control": [1000001.0, 1000002.0, 1000004.0, 1000006.0, 1000008.0, 1000009.0],
            "pre_treated": [2000003.5, 2000005.0, 2000009.5, 2000013.0, 2000017.5, 2000019.0],
            "post_control": [1000005.0, 1000007.0],
            "post_treated": [2000021.0, 2000025.0],
            "confidence": 0.95,
            "incremental_cost": 5.0,
        },
    ]

    results = [solve_case(c) for c in cases]
    payload = {
        "schema_version": 1,
        "method": "geo_experiment::time_based_regression",
        "source": "Kerman, Wang, and Vaver (2017), Google Research technical report 45950 (eqs. 1-9, 12)",
        "cases": results,
    }

    out_dir = Path("tests/fixtures/tbr")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "expected.json").write_bytes(raw)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    seal = {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "payload_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    (out_dir / "expected.seal.json").write_text(
        json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(results)} tbr cases: raw={seal['raw_sha256']} payload={seal['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
