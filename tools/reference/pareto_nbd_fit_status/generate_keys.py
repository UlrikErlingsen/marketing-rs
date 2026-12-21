#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer-key generator in pure Python for the rewritten Pareto/NBD fitter.

Computes:
1. Per-history log-likelihood, finite-horizon prediction (`probability_active`,
   `expected_if_active`, `expected_purchases`), and continuous-time discounted expected
   transactions (DET) for all five continuous-time limit models:
   - `NoDropout(r, alpha)`
   - `CommonPurchaseRate(lambda, s, beta)`
   - `CommonDropout(r, alpha, mu)`
   - `CommonPurchaseAndNoDropout(lambda)`
   - `CommonPurchaseAndCommonDropout(lambda, mu)`
   by two routes, which agree within 1e-7 * (1 + |value|) on each case:
   - Route A: the limit model's closed forms, with a 16-point Gauss-Legendre rule
     for the log-likelihood's dropout integral and an exp-sinh rule for the DET of
     `CommonPurchaseRate`.
   - Route B: the full Pareto/NBD log-likelihood (one Gauss-Legendre integral),
     its closed-form predictions and its exp-sinh DET, evaluated along a parameter
     path toward the limit and extrapolated by Richardson. For
     `CommonPurchaseRate` both routes use the same exp-sinh integral for the
     discounted time.
   The keys record Route A.
2. Score and Hessian of the Pareto/NBD log-likelihood in log-parameter coordinates
   `z = (ln r, ln alpha, ln s, ln beta)`, by fourth-order central finite differences
   (and Richardson on the mixed partials) of the Route B log-likelihood. This is
   the only route.
3. MLEs and log-likelihoods for synthetic datasets targeting each limit regime, from
   a pattern search on the Route A log-likelihood (the Poisson rate is the closed
   form), with no second route; and the rows of a minutes-apart short-session base
   for the widened `[-16, 8.5]` box, with no expected values.

Pure Python standard library only. Deterministic and reproducible.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Callable


# ---------------------------------------------------------------------------
# 16-point Gauss-Legendre nodes and weights on [-1, 1] (computed to 17 digits)
# ---------------------------------------------------------------------------
GL16_POS = [
    (0.09501250983763744, 0.18945061045506850),
    (0.28160355077925891, 0.18260341504492359),
    (0.45801677765722739, 0.16915651939500254),
    (0.61787624440264375, 0.14959598881657673),
    (0.75540440835500303, 0.12462897125553387),
    (0.86563120238783174, 0.09515851168249278),
    (0.94457502307323258, 0.06225352393864789),
    (0.98940093499164993, 0.02715245941175409),
]


def gl16(f: Callable[[float], float], lo: float, hi: float, panels: int = 8) -> float:
    """Composite 16-point Gauss-Legendre quadrature on [lo, hi]."""
    if hi <= lo:
        return 0.0
    total = 0.0
    step = (hi - lo) / panels
    for p in range(panels):
        a = lo + p * step
        b = a + step
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        s = 0.0
        for x, w in GL16_POS:
            s += w * (f(mid - half * x) + f(mid + half * x))
        total += half * s
    return total


def log_sum_exp(a: float, b: float) -> float:
    hi = max(a, b)
    lo = min(a, b)
    if lo - hi < -745.0:
        return hi
    return hi + math.log1p(math.exp(lo - hi))


def rising_log_gamma(r: float, x: int) -> float:
    return sum(math.log(r + i) for i in range(x))


# ---------------------------------------------------------------------------
# Full Pareto/NBD positive-integral evaluator (used for Route B limit checks
# and finite-difference derivative checks)
# ---------------------------------------------------------------------------
def pareto_log_likelihood_integral(
    r: float, a: float, s: float, b: float, x: int, tx: float, T: float
) -> float:
    common = rising_log_gamma(r, x)

    def kv(u: float, dead: bool) -> float:
        la = math.log1p(u / a)
        lb = math.log1p(u / b)
        val = -r * la - x * math.log(a + u) - s * lb
        if dead:
            val += math.log(s) - math.log(b + u)
        return val

    alive = kv(T, False)
    if T == tx:
        return common + alive
    anchor = kv(tx, True)
    at = a + tx
    bt = b + tx
    scale = min(at / max(r + x, 1.0), bt / (s + 1.0))
    end = math.log1p((T - tx) / scale)

    def integrand(w: float) -> float:
        du = scale * math.expm1(w)
        arg = w - (r + x) * math.log1p(du / at) - (s + 1.0) * math.log1p(du / bt)
        return 0.0 if arg < -745.0 else math.exp(arg)

    panels = max(8, min(128, int(math.ceil(end * 4.0))))
    raw = gl16(integrand, 0.0, end, panels=panels)
    dead = anchor + math.log(scale) + math.log(raw)
    return common + log_sum_exp(alive, dead)


def pareto_predict_integral(
    r: float, a: float, s: float, b: float, x: int, tx: float, T: float, t: float
) -> tuple[float, float, float]:
    ll = pareto_log_likelihood_integral(r, a, s, b, x, tx, T)
    alive_ll = (
        rising_log_gamma(r, x)
        - r * math.log1p(T / a)
        - x * math.log(a + T)
        - s * math.log1p(T / b)
    )
    p_active = math.exp(alive_ll - ll)
    rate = (r + x) / (a + T)
    bt = b + T
    if t == 0.0:
        exp_if_active = 0.0
    elif abs(s - 1.0) < 1e-6:
        # Smooth analytic continuation around s = 1: integral_0^t (bt/(bt+u))^s du
        y = math.log1p(t / bt)
        e1 = 1.0 - s
        if abs(e1 * y) < 1e-4:
            z = e1 * y
            factor = 1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)))
            integral = bt * y * factor
        else:
            integral = bt * math.expm1(e1 * y) / e1
        exp_if_active = rate * integral
    else:
        integral = (bt / (s - 1.0)) * (1.0 - (bt / (bt + t)) ** (s - 1.0))
        exp_if_active = rate * integral
    return p_active, exp_if_active, p_active * exp_if_active


def exp_sinh_integral(f: Callable[[float], float], h: float = 0.0625, n: int = 96) -> float:
    """Exp-sinh quadrature on [0, infinity) for smooth decaying integrands."""
    half_pi = 0.5 * math.pi
    total = 0.0
    for k in range(-n, n + 1):
        t = k * h
        sh = math.sinh(t)
        u = half_pi * sh
        if u > 350.0:
            break
        if u < -350.0:
            continue
        x = math.exp(u)
        w = half_pi * math.cosh(t) * x
        val = f(x)
        if math.isfinite(val) and val != 0.0:
            total += w * val
    return h * total


def pareto_det_integral(
    r: float, a: float, s: float, b: float, x: int, tx: float, T: float, delta: float
) -> float:
    p_active, _, _ = pareto_predict_integral(r, a, s, b, x, tx, T, 0.0)
    rate = (r + x) / (a + T)
    bt = b + T
    # E[integral_0^inf exp(-delta*u) * (bt/(bt+u))^s du]
    # Substitute u = v / delta -> (1/delta) * integral_0^inf exp(-v) * (bt/(bt + v/delta))^s dv
    disc_time = exp_sinh_integral(
        lambda v: math.exp(-v - s * math.log1p(v / (delta * bt))) / delta
    )
    return p_active * rate * disc_time


# ---------------------------------------------------------------------------
# Route A: Direct limit-model evaluators for all 5 LimitModels
# ---------------------------------------------------------------------------
def limit_ll_route_a(kind: str, params: dict[str, float], x: int, tx: float, T: float) -> float:
    if kind == "CommonPurchaseAndNoDropout":
        lam = params["purchase_rate"]
        return x * math.log(lam) - lam * T
    if kind == "NoDropout":
        r, a = params["r"], params["alpha"]
        return rising_log_gamma(r, x) - r * math.log1p(T / a) - x * math.log(a + T)
    if kind == "CommonPurchaseAndCommonDropout":
        lam, mu = params["purchase_rate"], params["dropout_rate"]
        rate = lam + mu
        common = x * math.log(lam) - math.log(rate)
        return common + log_sum_exp(
            math.log(lam) - rate * T,
            math.log(mu) - rate * tx,
        )
    if kind == "CommonPurchaseRate":
        lam, s, b = params["purchase_rate"], params["s"], params["beta"]
        common = x * math.log(lam)
        alive = -lam * T - s * math.log1p(T / b)
        if T == tx:
            return common + alive
        anchor = -lam * tx - s * math.log1p(tx / b) + math.log(s) - math.log(b + tx)
        bt = b + tx
        scale = min(1.0 / lam, bt / (s + 1.0))
        end = math.log1p((T - tx) / scale)

        def integrand(w: float) -> float:
            du = scale * math.expm1(w)
            arg = w - lam * du - (s + 1.0) * math.log1p(du / bt)
            return 0.0 if arg < -745.0 else math.exp(arg)

        panels = max(8, min(128, int(math.ceil(end * 4.0))))
        raw = gl16(integrand, 0.0, end, panels=panels)
        dead = anchor + math.log(scale) + math.log(raw)
        return common + log_sum_exp(alive, dead)
    if kind == "CommonDropout":
        r, a, mu = params["r"], params["alpha"], params["dropout_rate"]
        common = rising_log_gamma(r, x)
        alive = -r * math.log1p(T / a) - x * math.log(a + T) - mu * T
        if T == tx:
            return common + alive
        anchor = -r * math.log1p(tx / a) - x * math.log(a + tx) - mu * tx + math.log(mu)
        at = a + tx
        scale = min(at / max(r + x, 1.0), 1.0 / mu)
        end = math.log1p((T - tx) / scale)

        def integrand(w: float) -> float:
            du = scale * math.expm1(w)
            arg = w - (r + x) * math.log1p(du / at) - mu * du
            return 0.0 if arg < -745.0 else math.exp(arg)

        panels = max(8, min(128, int(math.ceil(end * 4.0))))
        raw = gl16(integrand, 0.0, end, panels=panels)
        dead = anchor + math.log(scale) + math.log(raw)
        return common + log_sum_exp(alive, dead)
    raise ValueError(kind)


def limit_predict_route_a(
    kind: str, params: dict[str, float], x: int, tx: float, T: float, t: float
) -> tuple[float, float, float]:
    if kind == "CommonPurchaseAndNoDropout":
        lam = params["purchase_rate"]
        return 1.0, lam * t, lam * t
    if kind == "NoDropout":
        r, a = params["r"], params["alpha"]
        eia = (r + x) / (a + T) * t
        return 1.0, eia, eia
    if kind == "CommonPurchaseAndCommonDropout":
        lam, mu = params["purchase_rate"], params["dropout_rate"]
        ll = limit_ll_route_a(kind, params, x, tx, T)
        alive = x * math.log(lam) - (lam + mu) * T
        p_active = math.exp(alive - ll)
        eia = (lam / mu) * (-math.expm1(-mu * t)) if t > 0.0 else 0.0
        return p_active, eia, p_active * eia
    if kind == "CommonPurchaseRate":
        lam, s, b = params["purchase_rate"], params["s"], params["beta"]
        ll = limit_ll_route_a(kind, params, x, tx, T)
        alive = x * math.log(lam) - lam * T - s * math.log1p(T / b)
        p_active = math.exp(alive - ll)
        bt = b + T
        if t == 0.0:
            eia = 0.0
        elif abs(s - 1.0) < 1e-6:
            y = math.log1p(t / bt)
            e1 = 1.0 - s
            if abs(e1 * y) < 1e-4:
                z = e1 * y
                factor = 1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)))
                eia = lam * bt * y * factor
            else:
                eia = lam * bt * math.expm1(e1 * y) / e1
        else:
            eia = lam * (bt / (s - 1.0)) * (1.0 - (bt / (bt + t)) ** (s - 1.0))
        return p_active, eia, p_active * eia
    if kind == "CommonDropout":
        r, a, mu = params["r"], params["alpha"], params["dropout_rate"]
        ll = limit_ll_route_a(kind, params, x, tx, T)
        alive = rising_log_gamma(r, x) - r * math.log1p(T / a) - x * math.log(a + T) - mu * T
        p_active = math.exp(alive - ll)
        rate = (r + x) / (a + T)
        eia = (rate / mu) * (-math.expm1(-mu * t)) if t > 0.0 else 0.0
        return p_active, eia, p_active * eia
    raise ValueError(kind)


def limit_det_route_a(
    kind: str, params: dict[str, float], x: int, tx: float, T: float, delta: float
) -> float:
    if kind == "CommonPurchaseAndNoDropout":
        return params["purchase_rate"] / delta
    if kind == "NoDropout":
        r, a = params["r"], params["alpha"]
        return (r + x) / ((a + T) * delta)
    if kind == "CommonPurchaseAndCommonDropout":
        lam, mu = params["purchase_rate"], params["dropout_rate"]
        p_active, _, _ = limit_predict_route_a(kind, params, x, tx, T, 0.0)
        return p_active * lam / (mu + delta)
    if kind == "CommonDropout":
        r, a, mu = params["r"], params["alpha"], params["dropout_rate"]
        p_active, _, _ = limit_predict_route_a(kind, params, x, tx, T, 0.0)
        return p_active * ((r + x) / (a + T)) / (mu + delta)
    if kind == "CommonPurchaseRate":
        lam, s, b = params["purchase_rate"], params["s"], params["beta"]
        p_active, _, _ = limit_predict_route_a(kind, params, x, tx, T, 0.0)
        bt = b + T
        disc_time = exp_sinh_integral(
            lambda v: math.exp(-v - s * math.log1p(v / (delta * bt))) / delta
        )
        return p_active * lam * disc_time
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Route B: Asymptotic path from full Pareto/NBD (with Richardson extrapolation)
# ---------------------------------------------------------------------------
def pareto_limit_path_params(kind: str, params: dict[str, float], k: float) -> tuple[float, float, float, float]:
    """Return full Pareto/NBD (r, alpha, s, beta) approaching the limit as k -> infinity."""
    if kind == "NoDropout":
        # s = 1, beta = k -> s / beta = 1/k -> 0
        return params["r"], params["alpha"], 1.0, k
    if kind == "CommonPurchaseRate":
        lam = params["purchase_rate"]
        return k, k / lam, params["s"], params["beta"]
    if kind == "CommonDropout":
        mu = params["dropout_rate"]
        return params["r"], params["alpha"], k, k / mu
    if kind == "CommonPurchaseAndNoDropout":
        lam = params["purchase_rate"]
        return k, k / lam, 1.0, k * 10.0
    if kind == "CommonPurchaseAndCommonDropout":
        lam, mu = params["purchase_rate"], params["dropout_rate"]
        return k, k / lam, k, k / mu
    raise ValueError(kind)


def richardson_limit(fn: Callable[[float], float], k1: float = 1e4, k2: float = 2e4) -> float:
    """Second-order Richardson extrapolation cancelling O(1/k) and O(1/k^2) terms."""
    f1 = fn(k1)
    f2 = fn(k2)
    f4 = fn(2.0 * k2)
    r1 = 2.0 * f2 - f1
    r2 = 2.0 * f4 - f2
    return (4.0 * r2 - r1) / 3.0


# ---------------------------------------------------------------------------
# Score & Hessian by 4th-order central finite differences
# ---------------------------------------------------------------------------
def pareto_ll_z(z: list[float], x: int, tx: float, T: float) -> float:
    r, a, s, b = (math.exp(v) for v in z)
    return pareto_log_likelihood_integral(r, a, s, b, x, tx, T)


def richardson_score_and_hessian(
    z: list[float], x: int, tx: float, T: float
) -> tuple[float, list[float], list[list[float]]]:
    f0 = pareto_ll_z(z, x, tx, T)
    h = 2e-4
    score = [0.0] * 4
    hess = [[0.0] * 4 for _ in range(4)]

    for i in range(4):
        zp1 = list(z)
        zm1 = list(z)
        zp2 = list(z)
        zm2 = list(z)
        zp1[i] += h
        zm1[i] -= h
        zp2[i] += 2.0 * h
        zm2[i] -= 2.0 * h
        fp1 = pareto_ll_z(zp1, x, tx, T)
        fm1 = pareto_ll_z(zm1, x, tx, T)
        fp2 = pareto_ll_z(zp2, x, tx, T)
        fm2 = pareto_ll_z(zm2, x, tx, T)
        score[i] = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
        hess[i][i] = (-fm2 + 16.0 * fm1 - 30.0 * f0 + 16.0 * fp1 - fp2) / (12.0 * h * h)

    h2 = 1e-3
    for i in range(4):
        for j in range(i + 1, 4):
            def eval_ij(di: float, dj: float) -> float:
                pt = list(z)
                pt[i] += di
                pt[j] += dj
                return pareto_ll_z(pt, x, tx, T)

            # 2-step Richardson on mixed partial: D(h) = (f++ - f+- - f-+ + f--) / (4 h^2)
            d1 = (
                eval_ij(h2, h2) - eval_ij(h2, -h2) - eval_ij(-h2, h2) + eval_ij(-h2, -h2)
            ) / (4.0 * h2 * h2)
            hh = 0.5 * h2
            d2 = (
                eval_ij(hh, hh) - eval_ij(hh, -hh) - eval_ij(-hh, hh) + eval_ij(-hh, -hh)
            ) / (4.0 * hh * hh)
            val = (4.0 * d2 - d1) / 3.0
            hess[i][j] = val
            hess[j][i] = val

    return f0, score, hess


# ---------------------------------------------------------------------------
# Simple coordinate / Nelder-Mead-free independent optimizer for limit MLE keys
# ---------------------------------------------------------------------------
def optimize_nd_python(
    obj: Callable[[list[float]], float],
    starts: list[list[float]],
    lo: float = -16.0,
    hi: float = 12.0,
) -> tuple[list[float], float]:
    """Independent pattern-search + coordinate refinement maximizer in pure Python."""
    best_x: list[float] | None = None
    best_v = -float("inf")
    for s in starts:
        x = [max(lo, min(hi, v)) for v in s]
        v = obj(x)
        step = 0.5
        while step >= 1e-11:
            improved = True
            while improved:
                improved = False
                for i in range(len(x)):
                    for sign in (1.0, -1.0):
                        cand = list(x)
                        cand[i] = max(lo, min(hi, x[i] + sign * step))
                        if cand[i] == x[i]:
                            continue
                        cv = obj(cand)
                        if cv > v:
                            x = cand
                            v = cv
                            improved = True
            # Diagonal pattern step for correlated coordinates (e.g. ln r + ln alpha)
            if len(x) >= 2:
                for i in range(len(x)):
                    for j in range(i + 1, len(x)):
                        for si, sj in ((1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)):
                            cand = list(x)
                            cand[i] = max(lo, min(hi, x[i] + si * step))
                            cand[j] = max(lo, min(hi, x[j] + sj * step))
                            cv = obj(cand)
                            if cv > v:
                                x = cand
                                v = cv
            step *= 0.5
        if v > best_v:
            best_v = v
            best_x = x
    assert best_x is not None
    return best_x, best_v


def build_keys() -> dict:
    # 1. All 5 limit models: LL, predict, and DET cross-checked against asymptotic Pareto/NBD paths
    limit_cases_spec = [
        (
            "no_dropout_active_repeat",
            "NoDropout",
            {"r": 0.85, "alpha": 3.4},
            3,
            18.5,
            24.0,
            12.0,
            0.05,
        ),
        (
            "no_dropout_zero_repeat",
            "NoDropout",
            {"r": 1.6, "alpha": 7.5},
            0,
            0.0,
            30.0,
            15.0,
            0.02,
        ),
        (
            "common_purchase_s_below_1",
            "CommonPurchaseRate",
            {"purchase_rate": 0.25, "s": 0.65, "beta": 6.0},
            4,
            14.0,
            26.0,
            10.0,
            0.05,
        ),
        (
            "common_purchase_s_eq_1",
            "CommonPurchaseRate",
            {"purchase_rate": 0.18, "s": 1.0, "beta": 8.0},
            2,
            10.0,
            22.0,
            15.0,
            0.08,
        ),
        (
            "common_purchase_s_above_1",
            "CommonPurchaseRate",
            {"purchase_rate": 0.30, "s": 2.3, "beta": 12.0},
            5,
            20.0,
            20.0,
            8.0,
            0.04,
        ),
        (
            "common_dropout_mid_recency",
            "CommonDropout",
            {"r": 0.9, "alpha": 4.2, "dropout_rate": 0.06},
            3,
            11.0,
            25.0,
            12.0,
            0.05,
        ),
        (
            "common_dropout_zero_repeat",
            "CommonDropout",
            {"r": 1.4, "alpha": 6.5, "dropout_rate": 0.03},
            0,
            0.0,
            20.0,
            10.0,
            0.10,
        ),
        (
            "common_purchase_and_no_dropout",
            "CommonPurchaseAndNoDropout",
            {"purchase_rate": 0.22},
            4,
            12.5,
            25.0,
            10.0,
            0.05,
        ),
        (
            "common_purchase_and_common_dropout_gap",
            "CommonPurchaseAndCommonDropout",
            {"purchase_rate": 0.28, "dropout_rate": 0.07},
            3,
            9.0,
            24.0,
            12.0,
            0.05,
        ),
        (
            "common_purchase_and_common_dropout_zero",
            "CommonPurchaseAndCommonDropout",
            {"purchase_rate": 0.15, "dropout_rate": 0.04},
            0,
            0.0,
            18.0,
            10.0,
            0.03,
        ),
        (
            "common_purchase_small_delta_daily",
            "CommonPurchaseRate",
            {"purchase_rate": 0.96, "s": 0.35, "beta": 0.5},
            2,
            1.0,
            1.5,
            5.0,
            0.05 / 365.0,
        ),
        (
            "common_purchase_small_delta_s_half",
            "CommonPurchaseRate",
            {"purchase_rate": 1.2, "s": 0.5, "beta": 0.25},
            1,
            0.1,
            0.25,
            2.0,
            1e-4,
        ),
    ]

    limit_cases = []
    for name, kind, params, x, tx, T, horizon, delta in limit_cases_spec:
        ll_a = limit_ll_route_a(kind, params, x, tx, T)
        pa_a, eia_a, ep_a = limit_predict_route_a(kind, params, x, tx, T, horizon)
        det_a = limit_det_route_a(kind, params, x, tx, T, delta)

        # Route B: full Pareto/NBD evaluated along path to the limit with Richardson extrapolation
        ll_b = richardson_limit(
            lambda k: pareto_log_likelihood_integral(
                *pareto_limit_path_params(kind, params, k), x, tx, T
            ),
            k1=1e5,
            k2=2e5,
        )
        pa_b = richardson_limit(
            lambda k: pareto_predict_integral(
                *pareto_limit_path_params(kind, params, k), x, tx, T, horizon
            )[0],
            k1=1e5,
            k2=2e5,
        )
        eia_b = richardson_limit(
            lambda k: pareto_predict_integral(
                *pareto_limit_path_params(kind, params, k), x, tx, T, horizon
            )[1],
            k1=1e5,
            k2=2e5,
        )
        ep_b = richardson_limit(
            lambda k: pareto_predict_integral(
                *pareto_limit_path_params(kind, params, k), x, tx, T, horizon
            )[2],
            k1=1e5,
            k2=2e5,
        )
        det_b = richardson_limit(
            lambda k: pareto_det_integral(
                *pareto_limit_path_params(kind, params, k), x, tx, T, delta
            ),
            k1=1e5,
            k2=2e5,
        )

        # Assert Route A vs Route B agreement within 1e-7 * (1 + |value|)
        assert abs(ll_a - ll_b) <= 1e-7 * (1.0 + abs(ll_a)), (name, "ll", ll_a, ll_b)
        assert abs(pa_a - pa_b) <= 1e-7 * (1.0 + abs(pa_a)), (name, "pa", pa_a, pa_b)
        assert abs(eia_a - eia_b) <= 1e-7 * (1.0 + abs(eia_a)), (name, "eia", eia_a, eia_b)
        assert abs(ep_a - ep_b) <= 1e-7 * (1.0 + abs(ep_a)), (name, "ep", ep_a, ep_b)
        assert abs(det_a - det_b) <= 1e-7 * (1.0 + abs(det_a)), (name, "det", det_a, det_b)

        limit_cases.append(
            {
                "name": name,
                "kind": kind,
                "params": params,
                "history": {"x": x, "tx": tx, "T": T},
                "horizon": horizon,
                "delta": delta,
                "log_likelihood": ll_a,
                "probability_active": pa_a,
                "expected_if_active": eia_a,
                "expected_purchases": ep_a,
                "det": det_a,
                "route_b_max_rel_diff": max(
                    abs(ll_a - ll_b) / (1.0 + abs(ll_a)),
                    abs(pa_a - pa_b) / (1.0 + abs(pa_a)),
                    abs(eia_a - eia_b) / (1.0 + abs(eia_a)),
                    abs(ep_a - ep_b) / (1.0 + abs(ep_a)),
                    abs(det_a - det_b) / (1.0 + abs(det_a)),
                ),
            }
        )

    # 2. Score & Hessian by finite differences on full Pareto/NBD histories
    derivative_cases_spec = [
        ("moderate_interior_gap", [0.65, 5.2, 0.85, 8.4], 3, 12.0, 28.0),
        ("zero_repeat_history", [0.9, 3.5, 1.3, 9.0], 0, 0.0, 20.0),
        ("equal_recency_tx_eq_T", [1.2, 4.0, 0.7, 6.0], 5, 15.0, 15.0),
        ("short_session_tiny_alpha", [0.45, 5e-5, 0.9, 0.02], 4, 2e-4, 1.0),
        ("large_shapes_above_10000", [6000.0, 12000.0, 5000.0, 25000.0], 2, 0.4, 1.0),
    ]
    derivative_cases = []
    for name, params_list, x, tx, T in derivative_cases_spec:
        z = [math.log(v) for v in params_list]
        ll, score, hess = richardson_score_and_hessian(z, x, tx, T)
        derivative_cases.append(
            {
                "name": name,
                "parameters": {
                    "r": params_list[0],
                    "alpha": params_list[1],
                    "s": params_list[2],
                    "beta": params_list[3],
                },
                "history": {"x": x, "tx": tx, "T": T},
                "log_likelihood": ll,
                "score": score,
                "hessian": hess,
            }
        )

    # 3. Synthetic dataset MLE keys for limit-model selection & minutes-apart box widening
    # 3a. Pure NoDropout (every customer buys at T, overdispersed counts -> NBD NoDropout)
    no_dropout_rows = [
        (0, 0.0, 10.0, 25.0),
        (1, 10.0, 10.0, 18.0),
        (2, 10.0, 10.0, 14.0),
        (4, 10.0, 10.0, 12.0),
        (8, 10.0, 10.0, 8.0),
        (15, 10.0, 10.0, 5.0),
    ]

    def nd_total_ll(z: list[float]) -> float:
        r, a = math.exp(z[0]), math.exp(z[1])
        return sum(
            w * limit_ll_route_a("NoDropout", {"r": r, "alpha": a}, x, tx, T)
            for x, tx, T, w in no_dropout_rows
        )

    nd_z, nd_ll = optimize_nd_python(nd_total_ll, [[0.0, 1.0], [-0.5, 0.5]])
    nd_r, nd_a = math.exp(nd_z[0]), math.exp(nd_z[1])

    # 3b. Pure Poisson (underdispersed counts, all active to T -> CommonPurchaseAndNoDropout)
    poisson_rows = [
        (2, 10.0, 10.0, 30.0),
        (3, 10.0, 10.0, 30.0),
    ]
    pois_lam = sum(w * x for x, _, _, w in poisson_rows) / sum(
        w * T for _, _, T, w in poisson_rows
    )
    pois_ll = sum(
        w * limit_ll_route_a("CommonPurchaseAndNoDropout", {"purchase_rate": pois_lam}, x, tx, T)
        for x, tx, T, w in poisson_rows
    )

    # 3c. Homogeneous Poisson + homogeneous exponential dropout (CommonPurchaseAndCommonDropout)
    # Constructed with identical repeat rate while active and steep early cutoff
    pe_rows = [
        (0, 0.0, 10.0, 40.0),
        (1, 1.0, 10.0, 15.0),
        (2, 2.0, 10.0, 10.0),
        (3, 3.0, 10.0, 6.0),
        (4, 4.0, 10.0, 4.0),
        (5, 5.0, 10.0, 2.0),
        (10, 10.0, 10.0, 1.0),
    ]

    def pe_total_ll(z: list[float]) -> float:
        lam, mu = math.exp(z[0]), math.exp(z[1])
        return sum(
            w
            * limit_ll_route_a(
                "CommonPurchaseAndCommonDropout",
                {"purchase_rate": lam, "dropout_rate": mu},
                x,
                tx,
                T,
            )
            for x, tx, T, w in pe_rows
        )

    pe_z, pe_ll = optimize_nd_python(pe_total_ll, [[0.0, -1.0], [0.5, -0.5]])
    pe_lam, pe_mu = math.exp(pe_z[0]), math.exp(pe_z[1])

    # 3d. CommonPurchaseRate (uniform repeat rate ~1 while active, heavy-tailed dropout)
    cp_rows = [
        (0, 0.0, 20.0, 45.0),
        (1, 0.8, 20.0, 22.0),
        (2, 1.9, 20.0, 14.0),
        (4, 3.8, 20.0, 10.0),
        (8, 7.9, 20.0, 9.0),
        (14, 14.0, 20.0, 8.0),
        (20, 20.0, 20.0, 25.0),
        (21, 20.0, 20.0, 20.0),
    ]

    def cp_total_ll(z: list[float]) -> float:
        lam, s, beta = math.exp(z[0]), math.exp(z[1]), math.exp(z[2])
        return sum(
            w
            * limit_ll_route_a(
                "CommonPurchaseRate",
                {"purchase_rate": lam, "s": s, "beta": beta},
                x,
                tx,
                T,
            )
            for x, tx, T, w in cp_rows
        )

    cp_z, cp_ll = optimize_nd_python(cp_total_ll, [[0.0, -0.5, 0.5], [0.0, -1.0, -0.5]])
    cp_lam, cp_s, cp_beta = math.exp(cp_z[0]), math.exp(cp_z[1]), math.exp(cp_z[2])

    # 3e. CommonDropout (heterogeneous purchase rates, common exponential dropout hazard)
    cd_rows = [
        (0, 0.0, 10.0, 40.0),
        (1, 2.0, 10.0, 10.0),
        (1, 5.0, 10.0, 8.0),
        (1, 9.5, 10.0, 6.0),
        (3, 3.0, 10.0, 8.0),
        (3, 8.5, 10.0, 5.0),
        (8, 2.5, 10.0, 7.0),
        (8, 6.0, 10.0, 5.0),
        (12, 9.5, 10.0, 3.0),
        (18, 4.0, 10.0, 4.0),
        (25, 9.0, 10.0, 2.0),
    ]

    def cd_total_ll(z: list[float]) -> float:
        r, alpha, mu = math.exp(z[0]), math.exp(z[1]), math.exp(z[2])
        return sum(
            w
            * limit_ll_route_a(
                "CommonDropout",
                {"r": r, "alpha": alpha, "dropout_rate": mu},
                x,
                tx,
                T,
            )
            for x, tx, T, w in cd_rows
        )

    cd_z, cd_ll = optimize_nd_python(cd_total_ll, [[-0.5, 0.5, -2.0], [-1.0, -0.5, -2.0]])
    cd_r, cd_alpha, cd_mu = math.exp(cd_z[0]), math.exp(cd_z[1]), math.exp(cd_z[2])

    # 3f. Minutes-apart short-session base (alpha/max_T ~ 1e-5, which previously hit exp(-9) = 1.23e-4)
    # Drawn from exact Pareto/NBD density regime with alpha = 1e-5 * T, beta = 1e-4 * T
    minutes_rows = [
        (0, 0.0, 100.0, 120.0),
        (1, 0.0002, 100.0, 40.0),
        (2, 0.0008, 100.0, 35.0),
        (3, 0.0020, 100.0, 30.0),
        (5, 0.0040, 100.0, 25.0),
        (8, 0.0100, 100.0, 20.0),
        (12, 0.0300, 100.0, 15.0),
        (2, 0.0500, 100.0, 15.0),
        (4, 0.2000, 100.0, 10.0),
        (1, 1.5000, 100.0, 10.0),
    ]

    payload = {
        "schema_version": 1,
        "generator": "tools/reference/pareto_nbd_fit_status/generate_keys.py",
        "limit_cases": limit_cases,
        "derivative_cases": derivative_cases,
        "fit_regime_cases": {
            "no_dropout": {
                "rows": [
                    {"x": x, "tx": tx, "T": T, "weight": w}
                    for x, tx, T, w in no_dropout_rows
                ],
                "expected_limit_kind": "NoDropout",
                "r": nd_r,
                "alpha": nd_a,
                "log_likelihood": nd_ll,
            },
            "common_purchase_and_no_dropout": {
                "rows": [
                    {"x": x, "tx": tx, "T": T, "weight": w}
                    for x, tx, T, w in poisson_rows
                ],
                "expected_limit_kind": "CommonPurchaseAndNoDropout",
                "purchase_rate": pois_lam,
                "log_likelihood": pois_ll,
            },
            "common_purchase_and_common_dropout": {
                "rows": [
                    {"x": x, "tx": tx, "T": T, "weight": w} for x, tx, T, w in pe_rows
                ],
                "expected_limit_kind": "CommonPurchaseAndCommonDropout",
                "purchase_rate": pe_lam,
                "dropout_rate": pe_mu,
                "log_likelihood": pe_ll,
            },
            "common_purchase_rate": {
                "rows": [
                    {"x": x, "tx": tx, "T": T, "weight": w} for x, tx, T, w in cp_rows
                ],
                "expected_limit_kind": "CommonPurchaseRate",
                "purchase_rate": cp_lam,
                "s": cp_s,
                "beta": cp_beta,
                "log_likelihood": cp_ll,
            },
            "common_dropout": {
                "rows": [
                    {"x": x, "tx": tx, "T": T, "weight": w} for x, tx, T, w in cd_rows
                ],
                "expected_limit_kind": "CommonDropout",
                "r": cd_r,
                "alpha": cd_alpha,
                "dropout_rate": cd_mu,
                "log_likelihood": cd_ll,
            },
            "minutes_apart_short_session": {
                "rows": [
                    {"x": x, "tx": tx, "T": T, "weight": w}
                    for x, tx, T, w in minutes_rows
                ],
            },
        },
    }
    return payload


def main() -> None:
    payload = build_keys()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["sha256"] = hashlib.sha256(canonical).hexdigest()

    out_path = Path("tests/fixtures/pareto_nbd_fit_status_keys.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(payload['limit_cases'])} limit cases, "
          f"{len(payload['derivative_cases'])} derivative cases, sha256={payload['sha256'][:16]}...)")


if __name__ == "__main__":
    main()
