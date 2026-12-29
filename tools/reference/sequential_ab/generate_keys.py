#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Reference keys for experiment::sequential. Some of the recorded fields have a second route.

Sources:
  - R. Johari, P. Koomen, L. Pekelis, and D. Walsh (2022), "Always Valid Inference:
    Continuous Monitoring of A/B Tests", Operations Research 70(3), 1806-1821
    (arXiv:1512.04922v3, Defs. 1-2, Thm. 1, Prop. 1, Sec. 5.2 eqs. 7-9, Sec. 5.4/5.6,
    Sec. 6.1 pp. 29-30).
  - S. R. Howard, A. Ramdas, J. McAuliffe, and J. Sekhon (2021), "Time-Uniform,
    Nonparametric, Nonasymptotic Confidence Sequences", Annals of Statistics 49(2),
    1055-1080 (arXiv:1810.08240v10, Sec. 3.2 eq. 14, Sec. 3.5 Prop. 3 eq. 21,
    Sec. 5 item 1, Sec. A.3 Prop. 5 eq. 51).

Route 1 (70-digit Decimal): Closed-form log-mixture likelihood ratio, monotone
  running p-values, intersected always-valid CIs, conjugate-mixture normal/Hoeffding
  CS boundaries, and a Newton solve for optimal rho*.
Route 2:
  - `log_likelihood_ratio`: binary64 midpoint quadrature of the defining mSPRT mixture
    integral (eq. 7), to 1e-9, at the first, middle and last step of each case.
  - `half_width` of the confidence sequences: the Johari CI formula at
    rho = sigma^4 / tau^2 must give the Howard CS half-width, to 1e-55, at every step.

Checks of a result, which are not a second computation:
  - mSPRT `half_width`: each end of the CI, used as the null value in the closed-form
    likelihood ratio, must give Lambda_n == 1/alpha, to 1e-50 in the logarithm, at the
    same three steps.
  - `rho`: the boundary u(m) at rho* must not exceed its value at 0.999 rho* and at
    1.001 rho*. This places rho* only to about one part in a thousand.

These have no second route: the p-values, the running and final limits, the clipping to the
bounds, `first_rejection_step`, `variance_time`, the sample means, and `boundary_at_target`,
which is computed in binary64.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def dec_optimal_rho(m: Decimal, alpha: Decimal) -> Decimal:
    # Solve d - ln(1 + d) = -2 * ln(alpha) for d > 0; rho* = m / d.
    target = Decimal(-2) * alpha.ln()
    if target < Decimal("1e-4"):
        d = (Decimal(2) * target).sqrt()
    else:
        y = Decimal(1) + target
        d = y + y.ln() - Decimal(1)
    for _ in range(80):
        f = d - (Decimal(1) + d).ln() - target
        fp = d / (Decimal(1) + d)
        step = f / fp
        d -= step
        if abs(step) <= Decimal("1e-62") * max(Decimal(1), d):
            break
    return m / d


def dec_msprt_step(
    mean: Decimal,
    n: int,
    null_mean: Decimal,
    variance: Decimal,
    mixing_variance: Decimal,
    alpha: Decimal,
) -> dict[str, Decimal]:
    n_d = Decimal(n)
    r = (n_d * mixing_variance) / variance
    diff = mean - null_mean
    z_sq = (n_d * diff * diff) / variance
    log1p_r = (Decimal(1) + r).ln()
    log_lr = Decimal("-0.5") * log1p_r + Decimal("0.5") * (z_sq * r) / (Decimal(1) + r)
    if log_lr <= Decimal(0):
        p_val = Decimal(1)
    elif log_lr > Decimal(1000):
        p_val = Decimal(0)
    else:
        p_val = min(Decimal(1), (-log_lr).exp())
    hw = (
        (variance / n_d)
        * (Decimal(1) + Decimal(1) / r)
        * (log1p_r - Decimal(2) * alpha.ln())
    ).sqrt()
    return {
        "log_lr": log_lr,
        "p_value": p_val,
        "half_width": hw,
        "ci_lower": mean - hw,
        "ci_upper": mean + hw,
    }


def quad_msprt_log_lr(
    mean: float,
    n: int,
    null_mean: float,
    variance: float,
    mixing_variance: float,
) -> float:
    """Route 2: binary64 midpoint quadrature of the Johari et al. eq. (7) mixture integral.

    The window is 12 posterior standard deviations to each side of the posterior mean.
    """
    tau = math.sqrt(mixing_variance)
    # Center the quadrature window around the posterior mode of the integrand
    post_var = 1.0 / (n / variance + 1.0 / mixing_variance)
    post_sd = math.sqrt(post_var)
    post_mean = post_var * (n * (mean - null_mean) / variance)
    lo = post_mean - 12.0 * post_sd
    hi = post_mean + 12.0 * post_sd
    steps = 4000
    h = (hi - lo) / steps

    def log_integrand(theta: float) -> float:
        ll_ratio = (n * (mean - null_mean) * theta - 0.5 * n * theta * theta) / variance
        log_prior = -0.5 * math.log(2.0 * math.pi * mixing_variance) - 0.5 * (
            theta * theta / mixing_variance
        )
        return ll_ratio + log_prior

    xs = [lo + (i + 0.5) * h for i in range(steps)]
    vals = [log_integrand(x) for x in xs]
    m_val = max(vals)
    s = sum(math.exp(v - m_val) for v in vals) * h
    return m_val + math.log(s)


def solve_optimal_rho_case(case: dict[str, Any]) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 70
        m = Decimal(str(case["target_variance_time"]))
        alpha = Decimal(str(case["alpha"]))
        rho = dec_optimal_rho(m, alpha)
        rho_f = float(rho)
        m_f = float(case["target_variance_time"])
        a_f = float(case["alpha"])

        # Check: u(m) = sqrt((m + rho) * ln((m + rho)/(alpha^2 * rho))) is not smaller at rho* +/- 0.1%
        def u_val(r_try: float) -> float:
            return math.sqrt(
                (m_f + r_try) * (math.log1p(m_f / r_try) - 2.0 * math.log(a_f))
            )

        u_opt = u_val(rho_f)
        if not (u_opt <= u_val(rho_f * 0.999) and u_opt <= u_val(rho_f * 1.001)):
            fail(f"Route 2 optimality failed for {case['name']}")
        return {
            "rho": rho_f,
            "boundary_at_target": u_opt,
        }


def solve_msprt_traj_case(case: dict[str, Any]) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 70
        if "control" in case:
            obs = [
                Decimal(str(y)) - Decimal(str(x))
                for x, y in zip(case["control"], case["treatment"])
            ]
            var_eff = Decimal(2) * Decimal(str(case["variance"]))
            null_val = Decimal(str(case["null_diff"]))
        else:
            obs = [Decimal(str(x)) for x in case["observations"]]
            var_eff = Decimal(str(case["variance"]))
            null_val = Decimal(str(case["null_mean"]))
        tau2 = Decimal(str(case["mixing_variance"]))
        alpha = Decimal(str(case["alpha"]))

        acc = Decimal(0)
        run_p = Decimal(1)
        run_lo = Decimal("-1e1000")
        run_hi = Decimal("1e1000")
        first_rej = None
        steps_out = []

        for idx, x in enumerate(obs, 1):
            acc += x
            mean = acc / Decimal(idx)
            st = dec_msprt_step(mean, idx, null_val, var_eff, tau2, alpha)
            # Route 2 quadrature verification on selected steps
            if idx in (1, len(obs), len(obs) // 2 + 1):
                q_llr = quad_msprt_log_lr(
                    float(mean), idx, float(null_val), float(var_eff), float(tau2)
                )
                if abs(q_llr - float(st["log_lr"])) > 1e-9 * max(1.0, abs(q_llr)):
                    fail(
                        f"mSPRT quadrature mismatch at step {idx}: {q_llr} vs {float(st['log_lr'])}"
                    )
                # Check that the CI endpoints give Lambda_n == 1/alpha, to 1e-50 in the logarithm
                inv_lo = dec_msprt_step(mean, idx, st["ci_lower"], var_eff, tau2, alpha)
                inv_hi = dec_msprt_step(mean, idx, st["ci_upper"], var_eff, tau2, alpha)
                target_llr = -alpha.ln()
                if abs(inv_lo["log_lr"] - target_llr) > Decimal("1e-50"):
                    fail("CI lower test-inversion mismatch")
                if abs(inv_hi["log_lr"] - target_llr) > Decimal("1e-50"):
                    fail("CI upper test-inversion mismatch")

            if st["p_value"] < run_p:
                run_p = st["p_value"]
            if st["ci_lower"] > run_lo:
                run_lo = st["ci_lower"]
            if st["ci_upper"] < run_hi:
                run_hi = st["ci_upper"]
            if first_rej is None and run_p <= alpha:
                first_rej = idx

            steps_out.append(
                {
                    "n": idx,
                    "sample_mean": float(mean),
                    "log_likelihood_ratio": float(st["log_lr"]),
                    "instantaneous_p_value": float(st["p_value"]),
                    "running_p_value": float(run_p),
                    "half_width": float(st["half_width"]),
                    "running_ci_lower": float(run_lo),
                    "running_ci_upper": float(run_hi),
                }
            )

        return {
            "first_rejection_step": first_rej,
            "final_p_value": float(run_p),
            "final_ci_lower": float(run_lo),
            "final_ci_upper": float(run_hi),
            "steps": steps_out,
        }


def solve_cs_case(case: dict[str, Any]) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = 70
        obs = [Decimal(str(x)) for x in case["observations"]]
        bounded = "lower_bound" in case
        if bounded:
            lo_b = Decimal(str(case["lower_bound"]))
            hi_b = Decimal(str(case["upper_bound"]))
            sigma = (hi_b - lo_b) / Decimal(2)
        else:
            lo_b = None
            hi_b = None
            sigma = Decimal(str(case["sub_gaussian_scale"]))
        rho = Decimal(str(case["rho"]))
        alpha = Decimal(str(case["alpha"]))

        acc = Decimal(0)
        run_lo = lo_b if lo_b is not None else Decimal("-1e1000")
        run_hi = hi_b if hi_b is not None else Decimal("1e1000")
        steps_out = []

        # Route 2: the Howard CS with sigma & rho equals the Johari CI with tau^2 = sigma^4 / rho
        tau2_equiv = (sigma ** 4) / rho

        for idx, x in enumerate(obs, 1):
            acc += x
            t_d = Decimal(idx)
            mean = acc / t_d
            v_t = sigma * sigma * t_d
            u_t = ((v_t + rho) * ((v_t + rho) / (alpha * alpha * rho)).ln()).sqrt()
            hw = u_t / t_d

            # Route 2: the half-width from the Johari mSPRT CI formula
            j_check = dec_msprt_step(mean, idx, Decimal(0), sigma * sigma, tau2_equiv, alpha)
            if abs(hw - j_check["half_width"]) > Decimal("1e-55") * max(Decimal(1), hw):
                fail(f"Howard-Johari identity mismatch at step {idx}")

            step_lo = mean - hw
            step_hi = mean + hw
            if lo_b is not None:
                step_lo = max(lo_b, step_lo)
                step_hi = min(hi_b, step_hi)
            if step_lo > run_lo:
                run_lo = step_lo
            if step_hi < run_hi:
                run_hi = step_hi
            steps_out.append(
                {
                    "n": idx,
                    "sample_mean": float(mean),
                    "variance_time": float(v_t),
                    "half_width": float(hw),
                    "lower": float(run_lo),
                    "upper": float(run_hi),
                }
            )
        return {
            "final_mean": float(acc / Decimal(len(obs))),
            "final_lower": float(run_lo),
            "final_upper": float(run_hi),
            "steps": steps_out,
        }


def main() -> int:
    rho_cases = [
        {"name": "rho_m300_alpha005", "target_variance_time": 300.0, "alpha": 0.05},
        {"name": "rho_m5000_alpha0025", "target_variance_time": 5000.0, "alpha": 0.025},
        {"name": "rho_m1_alpha001", "target_variance_time": 1.0, "alpha": 0.01},
        {"name": "rho_m100_alpha1e_12", "target_variance_time": 100.0, "alpha": 1e-12},
    ]

    msprt_single_cases = [
        {
            "name": "single_stream_strong_signal",
            "observations": [1.8, 1.4, 2.1, 1.6, 1.9, 2.3, 1.5, 2.0],
            "null_mean": 0.0,
            "variance": 1.0,
            "mixing_variance": 0.5,
            "alpha": 0.05,
        },
        {
            "name": "single_stream_null_no_reject",
            "observations": [0.2, -0.3, 0.1, -0.1, 0.25, -0.2],
            "null_mean": 0.0,
            "variance": 4.0,
            "mixing_variance": 1.0,
            "alpha": 0.05,
        },
        {
            "name": "single_stream_nonzero_null",
            "observations": [12.5, 13.0, 11.8, 12.7, 13.2],
            "null_mean": 10.0,
            "variance": 2.25,
            "mixing_variance": 1.5,
            "alpha": 0.01,
        },
    ]

    msprt_two_sample_cases = [
        {
            "name": "paired_ab_clear_lift",
            "control": [10.0, 10.5, 9.8, 10.2, 10.1, 9.9, 10.3, 10.0],
            "treatment": [12.2, 12.8, 11.9, 12.5, 12.1, 12.4, 12.6, 12.3],
            "null_diff": 0.0,
            "variance": 1.0,
            "mixing_variance": 1.0,
            "alpha": 0.05,
        },
        {
            "name": "paired_ab_null_overlap",
            "control": [5.0, 5.4, 4.9, 5.1, 5.3],
            "treatment": [5.1, 5.2, 5.0, 5.2, 5.1],
            "null_diff": 0.0,
            "variance": 1.44,
            "mixing_variance": 0.25,
            "alpha": 0.05,
        },
    ]

    cs_cases = [
        {
            "name": "subgaussian_normal_mixture_cs",
            "observations": [0.5, 1.2, 0.8, 1.1, 0.9, 1.4],
            "sub_gaussian_scale": 1.0,
            "rho": 4.0,
            "alpha": 0.05,
        },
        {
            "name": "bounded_bernoulli_conversion_cs",
            "observations": [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
            "lower_bound": 0.0,
            "upper_bound": 1.0,
            "rho": 2.0,
            "alpha": 0.05,
        },
        {
            "name": "bounded_revenue_cs",
            "observations": [20.0, 45.0, 30.0, 55.0, 40.0],
            "lower_bound": 0.0,
            "upper_bound": 100.0,
            "rho": 1000.0,
            "alpha": 0.10,
        },
    ]

    payload = {
        "optimal_rho_cases": [
            {**c, "expected": solve_optimal_rho_case(c)} for c in rho_cases
        ],
        "msprt_single_cases": [
            {**c, "expected": solve_msprt_traj_case(c)} for c in msprt_single_cases
        ],
        "msprt_two_sample_cases": [
            {**c, "expected": solve_msprt_traj_case(c)} for c in msprt_two_sample_cases
        ],
        "confidence_sequence_cases": [
            {**c, "expected": solve_cs_case(c)} for c in cs_cases
        ],
    }

    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    doc = {
        "schema": "marketing.sequential_ab.v1",
        "payload_sha256": payload_sha,
        **payload,
    }
    raw_text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    raw_sha = hashlib.sha256(raw_text.encode()).hexdigest()

    out_dir = Path("tests/fixtures/sequential_ab")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "expected.json").write_text(raw_text, encoding="utf-8")
    seal = {
        "file": "tests/fixtures/sequential_ab/expected.json",
        "raw_sha256": raw_sha,
        "payload_sha256": payload_sha,
    }
    (out_dir / "expected.seal.json").write_text(
        json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"sequential_ab raw_sha256={raw_sha}")
    print(f"sequential_ab payload_sha256={payload_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
