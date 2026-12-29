#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for tracking::randomized_response. The prevalence MLE is computed in two ways.

Source:
  - G. Blair, K. Imai, and Y.-Y. Zhou (2015), "Design and Analysis of the Randomized
    Response Technique", Journal of the American Statistical Association 110(511),
    1304-1319 (https://imai.fas.harvard.edu/research/files/randresp.pdf, Sec. 2.1-2.4
    eqs. 1-5 & Table 1 pp. 1305-1308, Sec. 3.1 eq. 7 p. 1308, Sec. 4 eqs. 13-15 p. 1311).

Route 1 (exact Fraction and 70-digit Decimal): Closed-form Table 1 (c, d), unbiased MoM
  estimate, boundary-clamped MLE, eq. (13) Fisher information, eq. (14) SE, and the
  Wilson score interval mapped linearly through (p_Y - d)/c. The normal quantile in the
  interval is a binary64 value.
Route 2 (binary64): Golden-section maximization of the eq. (7) log-likelihood over f in
  [0, 1]. It must match `prevalence_mle` to 1e-7. It takes (c, d) from route 1.

`fisher_information_per_obs` is compared with a finite-difference second derivative of the
expected log-likelihood, to 1e-6. This is done at the MLE of route 1, and only when that MLE is
not at a boundary. The two clamped cases have no such check.

These have no second route: `design_c`, `design_d`, `observed_yes_rate`,
`prevalence_unconstrained`, `in_bounds`, `std_error`, all interval ends, and the power cases.
The power cases evaluate eq. (15) once, in binary64, with the `math.erfc` of the platform. Their
last digits can differ between platforms.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def normal_inv_cdf(p: float) -> float:
    # Bisection on math.erfc in binary64. The result can be off by a few units in the last place.
    if p <= 0.0 or p >= 1.0:
        fail(f"invalid probability {p}")
    lo, hi = -40.0, 40.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def design_cd(design: dict[str, Any]) -> tuple[Fraction, Fraction]:
    kind = design["kind"]
    if kind in ("mirrored", "disguised"):
        p = Fraction(str(design["p"]))
        return (2 * p - 1, 1 - p)
    if kind == "forced":
        p1 = Fraction(str(design["p_forced_yes"]))
        p0 = Fraction(str(design["p_forced_no"]))
        return (1 - p1 - p0, p1)
    if kind == "unrelated":
        p = Fraction(str(design["p_sensitive"]))
        q = Fraction(str(design["p_unrelated_yes"]))
        return (p, (1 - p) * q)
    fail(f"unknown design kind: {kind}")
    raise AssertionError


def golden_section_mle(y: int, n: int, c: float, d: float) -> float:
    def ll(f: float) -> float:
        p = c * f + d
        if p <= 0.0:
            return 0.0 if y == 0 else -1e300
        if p >= 1.0:
            return 0.0 if y == n else -1e300
        val = 0.0
        if y > 0:
            val += y * math.log(p)
        if y < n:
            val += (n - y) * math.log(1.0 - p)
        return val

    a, b = 0.0, 1.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = b - gr * (b - a)
    x2 = a + gr * (b - a)
    f1, f2 = ll(x1), ll(x2)
    for _ in range(120):
        if f1 < f2:
            a = x1
            x1, f1 = x2, f2
            x2 = a + gr * (b - a)
            f2 = ll(x2)
        else:
            b = x2
            x2, f2 = x1, f1
            x1 = b - gr * (b - a)
            f1 = ll(x1)
    best = 0.5 * (a + b)
    # Also check exact boundary points 0.0 and 1.0
    cands = [(ll(0.0), 0.0), (ll(1.0), 1.0), (ll(best), best)]
    return max(cands, key=lambda pair: pair[0])[1]


def solve_prevalence_case(case: dict[str, Any]) -> dict[str, Any]:
    y = int(case["yes_count"])
    n = int(case["total_count"])
    conf = float(case["confidence_level"])
    c_f, d_f = design_cd(case["design"])
    p_obs_f = Fraction(y, n)
    pi_unc_f = (p_obs_f - d_f) / c_f
    in_bounds = Fraction(0) <= pi_unc_f <= Fraction(1)
    pi_mle_f = min(Fraction(1), max(Fraction(0), pi_unc_f))

    # Route 2: numerical MLE of eq. (7). The score at the route 1 MLE is a check of that result.
    c_fl = float(c_f)
    d_fl = float(d_f)
    mle_num = golden_section_mle(y, n, c_fl, d_fl)
    if abs(mle_num - float(pi_mle_f)) > 1e-7:
        fail(f"Route 2 MLE mismatch for {case['name']}: {mle_num} vs {float(pi_mle_f)}")
    if in_bounds and 0 < y < n:
        p_hat = c_fl * float(pi_mle_f) + d_fl
        score = c_fl * (y / p_hat - (n - y) / (1.0 - p_hat))
        if abs(score) > 1e-10 * n:
            fail(f"Route 2 score nonzero at interior MLE: {score}")

    with localcontext() as ctx:
        ctx.prec = 70
        c_d = Decimal(c_f.numerator) / Decimal(c_f.denominator)
        d_d = Decimal(d_f.numerator) / Decimal(d_f.denominator)
        p_obs_d = Decimal(y) / Decimal(n)
        n_d = Decimal(n)
        se_d = (p_obs_d * (Decimal(1) - p_obs_d) / n_d).sqrt() / abs(c_d)

        p_mle_obs_d = c_d * (Decimal(pi_mle_f.numerator) / Decimal(pi_mle_f.denominator)) + d_d
        if p_mle_obs_d > 0 and p_mle_obs_d < 1:
            fisher_d: Decimal | None = (c_d * c_d) / (p_mle_obs_d * (Decimal(1) - p_mle_obs_d))
            # Check: finite-difference second derivative of the expected log-likelihood per
            # observation at the route 1 MLE
            f_pt = float(pi_mle_f)
            if 1e-3 < f_pt < 1.0 - 1e-3:
                h = 1e-4
                p0 = c_fl * f_pt + d_fl
                pp = c_fl * (f_pt + h) + d_fl
                pm = c_fl * (f_pt - h) + d_fl

                def expected_ll_obs(p_cand: float) -> float:
                    return p0 * math.log(p_cand) + (1.0 - p0) * math.log(1.0 - p_cand)

                num_info = -(
                    expected_ll_obs(pp) - 2.0 * expected_ll_obs(p0) + expected_ll_obs(pm)
                ) / (h * h)
                if abs(num_info - float(fisher_d)) > 1e-6 * max(1.0, float(fisher_d)):
                    fail(
                        f"Fisher info Route 2 mismatch: {num_info} vs {float(fisher_d)}"
                    )
        else:
            fisher_d = None

        z = Decimal(str(normal_inv_cdf(0.5 * (1.0 + conf))))
        z2 = z * z
        denom = Decimal(1) + z2 / n_d
        center = (p_obs_d + z2 / (Decimal(2) * n_d)) / denom
        margin = (
            z * (p_obs_d * (Decimal(1) - p_obs_d) / n_d + z2 / (Decimal(4) * n_d * n_d)).sqrt()
        ) / denom
        w_lo = max(Decimal(0), center - margin)
        w_hi = min(Decimal(1), center + margin)
        m1 = (w_lo - d_d) / c_d
        m2 = (w_hi - d_d) / c_d
        raw_lo = min(m1, m2)
        raw_hi = max(m1, m2)
        if raw_hi <= 0 or raw_lo >= 1:
            ci_lo = None
            ci_hi = None
        else:
            ci_lo = float(max(Decimal(0), raw_lo))
            ci_hi = float(min(Decimal(1), raw_hi))

        return {
            "observed_yes_rate": float(p_obs_d),
            "design_c": float(c_d),
            "design_d": float(d_d),
            "prevalence_unconstrained": float(pi_unc_f),
            "prevalence_mle": float(pi_mle_f),
            "in_bounds": in_bounds,
            "std_error": float(se_d),
            "fisher_information_per_obs": float(fisher_d) if fisher_d is not None else None,
            "unconstrained_ci_lower": float(raw_lo),
            "unconstrained_ci_upper": float(raw_hi),
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
        }


def solve_power_case(case: dict[str, Any]) -> dict[str, Any]:
    c_f, d_f = design_cd(case["design"])
    c = float(c_f)
    d = float(d_f)
    n = int(case["n"])
    f0 = float(case["null_prevalence"])
    f_star = float(case["alt_prevalence"])
    alpha = float(case["alpha"])

    def sigma(f: float) -> float:
        p = c * f + d
        return math.sqrt(p * (1.0 - p) / n) / abs(c)

    s0 = sigma(f0)
    s1 = sigma(f_star)
    z_crit = normal_inv_cdf(1.0 - alpha)
    if f_star > f0:
        arg = (f0 - f_star + z_crit * s0) / s1
        power = 1.0 - normal_cdf(arg)
    else:
        arg = (f0 - f_star - z_crit * s0) / s1
        power = normal_cdf(arg)
    # The power has no second route.
    return {"power": power, "sigma_null": s0, "sigma_alt": s1}


def main() -> int:
    prevalence_cases = [
        {
            "name": "mirrored_standard_p075",
            "yes_count": 380,
            "total_count": 1000,
            "design": {"kind": "mirrored", "p": 0.75},
            "confidence_level": 0.95,
        },
        {
            "name": "mirrored_negative_c_p020",
            "yes_count": 620,
            "total_count": 1000,
            "design": {"kind": "mirrored", "p": 0.2},
            "confidence_level": 0.95,
        },
        {
            "name": "forced_response_dice",
            "yes_count": 290,
            "total_count": 900,
            "design": {"kind": "forced", "p_forced_yes": 0.16666666666666666, "p_forced_no": 0.16666666666666666},
            "confidence_level": 0.95,
        },
        {
            "name": "disguised_kuk_p080",
            "yes_count": 260,
            "total_count": 500,
            "design": {"kind": "disguised", "p": 0.8},
            "confidence_level": 0.90,
        },
        {
            "name": "unrelated_question_coin",
            "yes_count": 220,
            "total_count": 600,
            "design": {"kind": "unrelated", "p_sensitive": 0.6, "p_unrelated_yes": 0.5},
            "confidence_level": 0.95,
        },
        {
            "name": "forced_out_of_bounds_clamped_zero",
            "yes_count": 20,
            "total_count": 200,
            "design": {"kind": "forced", "p_forced_yes": 0.2, "p_forced_no": 0.2},
            "confidence_level": 0.95,
        },
        {
            "name": "forced_out_of_bounds_clamped_one",
            "yes_count": 170,
            "total_count": 200,
            "design": {"kind": "forced", "p_forced_yes": 0.2, "p_forced_no": 0.2},
            "confidence_level": 0.95,
        },
    ]

    power_cases = [
        {
            # Even at zero prevalence, the mirrored answers have positive variance.
            "name": "mirrored_upper_tail_from_zero",
            "design": {"kind": "mirrored", "p": 0.817},
            "n": 683,
            "null_prevalence": 0.0,
            "alt_prevalence": 0.067,
            "alpha": 0.043,
        },
        {
            "name": "forced_dice_n1000_005_vs_015",
            "design": {"kind": "forced", "p_forced_yes": 0.16666666666666666, "p_forced_no": 0.16666666666666666},
            "n": 1000,
            "null_prevalence": 0.05,
            "alt_prevalence": 0.15,
            "alpha": 0.05,
        },
        {
            "name": "unrelated_lower_tail_n400_040_vs_025",
            "design": {"kind": "unrelated", "p_sensitive": 0.7, "p_unrelated_yes": 0.5},
            "n": 400,
            "null_prevalence": 0.4,
            "alt_prevalence": 0.25,
            "alpha": 0.025,
        },
    ]

    payload = {
        "prevalence_cases": [
            {**c, "expected": solve_prevalence_case(c)} for c in prevalence_cases
        ],
        "power_cases": [
            {**c, "expected": solve_power_case(c)} for c in power_cases
        ],
    }

    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    doc = {
        "schema": "marketing.randomized_response.v1",
        "payload_sha256": payload_sha,
        **payload,
    }
    raw_text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    raw_sha = hashlib.sha256(raw_text.encode()).hexdigest()

    out_dir = Path("tests/fixtures/randomized_response")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "expected.json").write_text(raw_text, encoding="utf-8")
    seal = {
        "file": "tests/fixtures/randomized_response/expected.json",
        "raw_sha256": raw_sha,
        "payload_sha256": payload_sha,
    }
    (out_dir / "expected.seal.json").write_text(
        json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"randomized_response raw_sha256={raw_sha}")
    print(f"randomized_response payload_sha256={payload_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
