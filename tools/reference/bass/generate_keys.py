#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answer-key generator for the Bass new-product diffusion module.

Computes:
  1. Forward cumulative adoption, instantaneous rate, discrete incremental adoption,
     and peak analytics in 60-digit decimal arithmetic (Bass, 1969).
  2. Nonlinear least-squares parameter estimates, goodness-of-fit statistics, and
     asymptotic Jacobian-based standard errors via SciPy on synthetic period-by-period
     adoption series (Srinivasan and Mason, 1986).
  3. Purchase-intention adjusted probabilities and trial market potentials in exact
     decimal arithmetic. Weighted sum of Jamieson and Bass (1989), equation (1).

Usage:
    python3 tools/reference/bass/generate_keys.py

Writes tests/fixtures/bass_keys.json with no machine-local paths or identifiers.
"""

from __future__ import annotations

import decimal
import json
import math
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

decimal.getcontext().prec = 60


def dec(x: float | int | str) -> Decimal:
    return Decimal(str(x))


def bass_f_dec(p: Decimal, q: Decimal, t: Decimal) -> Decimal:
    if t == 0:
        return Decimal(0)
    u = (p + q) * t
    if u > Decimal(5000):
        return Decimal(1)
    em = (-u).exp()
    return (p * (Decimal(1) - em)) / (p + q * em)


def bass_rate_dec(p: Decimal, q: Decimal, m: Decimal, t: Decimal) -> Decimal:
    r = p + q
    u = r * t
    if u > Decimal(5000):
        return Decimal(0)
    em = (-u).exp()
    denom = p + q * em
    return m * p * r * r * em / (denom * denom)


def bass_incremental_dec(p: Decimal, q: Decimal, m: Decimal, period: int) -> Decimal:
    return m * (bass_f_dec(p, q, Decimal(period)) - bass_f_dec(p, q, Decimal(period - 1)))


def bass_peak_dec(p: Decimal, q: Decimal, m: Decimal) -> tuple[Decimal, Decimal, Decimal]:
    if q <= p:
        return Decimal(0), m * p, Decimal(0)
    t_star = (q / p).ln() / (p + q)
    rate_star = m * (p + q) * (p + q) / (Decimal(4) * q)
    cum_star = m * (q - p) / (Decimal(2) * q)
    return t_star, rate_star, cum_star


def build_forward_cases() -> list[dict]:
    specs = [
        {
            # The adoption rate peaks between the samples at times 3 and 6.
            "name": "interior_peak_between_samples",
            "p": 0.0467,
            "q": 0.4931,
            "m": 13879.0,
            "times": [0.0, 0.5, 1.0, 3.0, 6.0, 10.0, 20.0],
            "periods": [1, 2, 3, 5, 8, 12, 20],
        },
        {
            "name": "fast_imitation",
            "p": 0.005,
            "q": 0.75,
            "m": 50000.0,
            "times": [0.0, 1.0, 4.0, 6.6, 10.0, 25.0],
            "periods": [1, 3, 6, 7, 10, 15],
        },
        {
            "name": "pure_innovation_q_zero",
            "p": 0.12,
            "q": 0.0,
            "m": 2500.0,
            "times": [0.0, 0.25, 1.0, 5.0, 15.0, 40.0],
            "periods": [1, 2, 5, 10, 25],
        },
        {
            "name": "equal_p_and_q",
            "p": 0.15,
            "q": 0.15,
            "m": 8000.0,
            "times": [0.0, 0.5, 2.0, 8.0, 20.0],
            "periods": [1, 2, 4, 8, 16],
        },
        {
            "name": "innovation_dominated",
            "p": 0.25,
            "q": 0.10,
            "m": 1200.0,
            "times": [0.0, 1.0, 3.0, 10.0, 30.0],
            "periods": [1, 2, 5, 10, 20],
        },
        {
            "name": "slow_monthly_diffusion",
            "p": 0.0008,
            "q": 0.04,
            "m": 1000000.0,
            "times": [0.0, 1.0, 24.0, 60.0, 96.0, 180.0],
            "periods": [1, 12, 48, 96, 144],
        },
        {
            "name": "large_pq_t_tail",
            "p": 0.4,
            "q": 1.6,
            "m": 500.0,
            "times": [0.0, 0.5, 1.0, 5.0, 50.0, 500.0],
            "periods": [1, 2, 5, 20, 50],
        },
        {
            "name": "near_equal_q_above_p",
            "p": 0.1,
            "q": 0.100001,
            "m": 1000.0,
            "times": [0.0, 0.01, 1.0, 5.0],
            "periods": [1, 2, 5, 10],
        },
    ]

    cases = []
    for spec in specs:
        p, q, m = dec(spec["p"]), dec(spec["q"]), dec(spec["m"])
        t_star, r_star, c_star = bass_peak_dec(p, q, m)
        cases.append(
            {
                "name": spec["name"],
                "p": spec["p"],
                "q": spec["q"],
                "m": spec["m"],
                "peak_time": float(t_star),
                "peak_rate": float(r_star),
                "cumulative_at_peak": float(c_star),
                "continuous": [
                    {
                        "t": t,
                        "cumulative": float(m * bass_f_dec(p, q, dec(t))),
                        "rate": float(bass_rate_dec(p, q, m, dec(t))),
                    }
                    for t in spec["times"]
                ],
                "incremental": [
                    {
                        "period": period,
                        "value": float(bass_incremental_dec(p, q, m, period)),
                    }
                    for period in spec["periods"]
                ],
            }
        )
    return cases


def bass_delta_f_np(p: float, q: float, periods: np.ndarray) -> np.ndarray:
    r = p + q
    u_prev = r * (periods - 1.0)
    u_curr = r * periods
    e_prev = np.exp(-u_prev)
    e_curr = np.exp(-u_curr)
    one_minus_er = -np.expm1(-r)
    if q == 0.0:
        return e_prev * one_minus_er
    return (p / (p + q * e_curr)) * ((r * e_prev) / (p + q * e_prev)) * one_minus_er


def bass_jacobian_np(p: float, q: float, m: float, periods: np.ndarray) -> np.ndarray:
    def f_partials(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = p + q
        u = r * t
        em = np.exp(-u)
        one_minus_em = -np.expm1(-u)
        u_diff = np.where(u < 1e-4, u * u * (0.5 - u / 6.0 + u * u / 24.0), u + np.expm1(-u))
        if q == 0.0:
            return t * em, (em * u_diff) / p
        denom = p + q * em
        inv_d2 = 1.0 / (denom * denom)
        return em * (q * one_minus_em + p * u) * inv_d2, (p * em * u_diff) * inv_d2

    fp_curr, fq_curr = f_partials(periods)
    fp_prev, fq_prev = f_partials(periods - 1.0)
    df = bass_delta_f_np(p, q, periods)
    return np.column_stack([m * (fp_curr - fp_prev), m * (fq_curr - fq_prev), df])


def fit_scipy_reference(adoptions: list[float]) -> dict:
    y = np.asarray(adoptions, dtype=np.float64)
    n = len(y)
    total = float(np.sum(y))
    y_scaled = y / total
    periods = np.arange(1, n + 1, dtype=np.float64)

    def residuals(theta: np.ndarray) -> np.ndarray:
        p, q, m_s = float(theta[0]), float(theta[1]), float(theta[2])
        return m_s * bass_delta_f_np(p, q, periods) - y_scaled

    def jac(theta: np.ndarray) -> np.ndarray:
        p, q, m_s = float(theta[0]), float(theta[1]), float(theta[2])
        return bass_jacobian_np(p, q, m_s, periods)

    starts = [
        (0.01, 0.3, 1.2),
        (0.03, 0.4, 1.1),
        (0.1, 0.0, 1.2),
        (0.15, 0.1, 1.1),
        (0.002, 0.12, 1.3),
        (0.05, 0.6, 1.05),
    ]
    best = None
    for p0, q0, m0 in starts:
        res = least_squares(
            residuals,
            x0=np.array([p0, q0, m0], dtype=np.float64),
            jac=jac,
            bounds=([1e-12, 0.0, 1e-6], [1e3, 1e3, 1e8]),
            method="trf",
            ftol=1e-15,
            xtol=1e-15,
            gtol=1e-15,
            max_nfev=10000,
        )
        if best is None or res.cost < best.cost:
            best = res

    assert best is not None
    p_hat, q_hat, m_scaled_hat = (float(best.x[0]), float(best.x[1]), float(best.x[2]))
    m_hat = m_scaled_hat * total
    fitted_scaled = m_scaled_hat * bass_delta_f_np(p_hat, q_hat, periods)
    fitted = fitted_scaled * total
    sse_scaled = float(np.sum((y_scaled - fitted_scaled) ** 2))
    sst_scaled = float(np.sum((y_scaled - np.mean(y_scaled)) ** 2))
    r_squared = 1.0 - sse_scaled / sst_scaled if sst_scaled > 0.0 else 1.0
    rmse = math.sqrt(sse_scaled / n) * total
    sse = sse_scaled * total * total

    j_mat = bass_jacobian_np(p_hat, q_hat, m_scaled_hat, periods)
    jtj = j_mat.T @ j_mat
    cov_scaled = (sse_scaled / (n - 3)) * np.linalg.inv(jtj)
    se_p = float(math.sqrt(max(cov_scaled[0, 0], 0.0)))
    se_q = float(math.sqrt(max(cov_scaled[1, 1], 0.0)))
    se_m = float(math.sqrt(max(cov_scaled[2, 2], 0.0)) * total)

    return {
        "p": p_hat,
        "q": q_hat,
        "m": m_hat,
        "sse": sse,
        "rmse": rmse,
        "r_squared": r_squared,
        "std_errors": {"p": se_p, "q": se_q, "m": se_m},
        "fitted": [float(v) for v in fitted],
    }


def make_synthetic_series(
    p: float, q: float, m: float, n: int, noise_rel: float, seed: int
) -> list[float]:
    rng = np.random.default_rng(seed)
    periods = np.arange(1, n + 1, dtype=np.float64)
    clean = m * bass_delta_f_np(p, q, periods)
    if noise_rel == 0.0:
        return [float(v) for v in clean]
    peak = float(np.max(clean))
    noise = rng.normal(0.0, noise_rel * peak, size=n)
    noisy = np.maximum(clean + noise, 1e-6 * peak)
    return [float(round(v, 4)) for v in noisy]


def build_fit_cases() -> list[dict]:
    specs = [
        # Observe both sides of the peak, first for exact parameter recovery
        # and then with measurement noise for a fit with nonzero residuals.
        ("noiseless_series_spanning_the_peak", 0.0467, 0.4931, 13879.0, 15, 0.0, 101),
        ("noisy_series_spanning_the_peak", 0.0327, 0.3743, 18317.0, 16, 0.0183, 263),
        ("noisy_fast_imitation", 0.012, 0.55, 8500.0, 14, 0.02, 303),
        ("noiseless_pure_innovation", 0.14, 0.0, 4000.0, 12, 0.0, 404),
        ("noisy_innovation_dominated", 0.18, 0.08, 3200.0, 12, 0.015, 505),
        ("noisy_short_8_periods", 0.04, 0.35, 6000.0, 8, 0.015, 606),
        ("noisy_monthly_48_periods", 0.002, 0.12, 25000.0, 48, 0.02, 707),
        ("noiseless_minimum_4_periods", 0.05, 0.45, 5000.0, 4, 0.0, 808),
    ]

    cases = []
    for name, p, q, m, n, noise_rel, seed in specs:
        adoptions = make_synthetic_series(p, q, m, n, noise_rel, seed)
        ref = fit_scipy_reference(adoptions)
        cases.append(
            {
                "name": name,
                "true_params": {"p": p, "q": q, "m": m},
                "noise_rel": noise_rel,
                "seed": seed,
                "adoptions": adoptions,
                "reference": ref,
            }
        )

    # Synthetic series whose OLS quadratic yields c > 0 (so initialization falls back to grid).
    ols_fallback_series = [120.0, 165.0, 290.0, 440.0, 520.0, 480.0, 390.0, 280.0, 190.0, 130.0]
    cases.append(
        {
            "name": "synthetic_ols_fallback_noisy",
            "true_params": None,
            "noise_rel": None,
            "seed": None,
            "adoptions": ols_fallback_series,
            "reference": fit_scipy_reference(ols_fallback_series),
        }
    )
    return cases


def build_intent_cases() -> list[dict]:
    specs = [
        ("typical_durable", 500000.0, 0.15, 0.30, 0.80, 0.20),
        ("conservative_weights", 250000.0, 0.20, 0.35, 0.65, 0.25),
        ("top_box_only", 100000.0, 0.12, 0.40, 0.75, 0.0),
        ("boundary_sum_one", 10000.0, 0.40, 0.60, 0.90, 0.30),
        ("boundary_unit_weights", 1000.0, 0.30, 0.70, 1.0, 1.0),
        ("zero_intent", 75000.0, 0.0, 0.0, 0.80, 0.20),
    ]
    cases = []
    for name, market_size, p_def, p_prob, w_def, w_prob in specs:
        p_adj = dec(w_def) * dec(p_def) + dec(w_prob) * dec(p_prob)
        potential = dec(market_size) * p_adj
        cases.append(
            {
                "name": name,
                "market_size": market_size,
                "p_definitely": p_def,
                "p_probably": p_prob,
                "weight_definitely": w_def,
                "weight_probably": w_prob,
                "expected_probability": float(p_adj),
                "expected_potential": float(potential),
            }
        )
    return cases


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    out_path = repo_root / "tests" / "fixtures" / "bass_keys.json"
    payload = {
        "generator": "tools/reference/bass/generate_keys.py",
        "sources": [
            "Bass (1969), Management Science 15(5), 215-227",
            "Srinivasan and Mason (1986), Marketing Science 5(2), 169-178",
            "Jamieson and Bass (1989), Journal of Marketing Research 26(3), 336-345",
        ],
        "data_origin": "Synthetic curves and deterministic pseudo-random perturbations; no real customer data.",
        "forward_cases": build_forward_cases(),
        "fit_cases": build_fit_cases(),
        "intent_cases": build_intent_cases(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path.name}: "
        f"{len(payload['forward_cases'])} forward, "
        f"{len(payload['fit_cases'])} fit, "
        f"{len(payload['intent_cases'])} intent cases."
    )


if __name__ == "__main__":
    main()
