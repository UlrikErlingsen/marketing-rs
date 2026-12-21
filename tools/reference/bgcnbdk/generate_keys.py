#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent 60-digit answer-key generator for the BG/CNBD-k model.

Computes at 60 digits customer log-likelihoods, cohort log-likelihoods, posterior
activity probabilities P(alive | x, tx, T), conditional expected purchases
given activity, and unconditional expected purchases E[Y(horizon) | x, tx, T]
for the Beta-Geometric / Condensed Negative Binomial Distribution with
Erlang-k inter-purchase timing.

Primary sources:
  - T. Reutterer, M. Platzer, and N. Schröder (2021), "Leveraging Purchase
    Regularity for Predicting Customer Behavior the Easy Way", International
    Journal of Research in Marketing 38(1), 194-215.
    https://doi.org/10.1016/j.ijresmar.2020.09.002
  - M. Platzer and T. Reutterer (2016, not opened), "Ticking Away the Moments: Timing
    Regularity Helps to Better Predict Customer Activity", Marketing Science
    35(5), 779-799. https://doi.org/10.1287/mksc.2015.0963
  - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "'Counting Your
    Customers' the Easy Way: An Alternative to the Pareto/NBD Model",
    Marketing Science 24(2), 275-284.
    https://doi.org/10.1287/mksc.1040.0098

For every case with a positive horizon, the expected purchases given activity
(each Erlang phase and their weighted total) are computed by two 60-digit
routes that must agree to 1e-35 relative:
  Route 1: Direct positive Negative-Binomial mixture series while the mean
           s * u is at most 2000. Above that, the Gauss hypergeometric
           closed form for k = 1 and a != 1, or otherwise a quadrature in log-odds
           coordinates of the same phase function that Route 2 integrates
           (with regularized incomplete beta sums near q = 0), so for long
           horizons with k > 1 the routes differ only in the integration.
  Route 2: Pole-free 1D Beta integral over dropout probability p, by
           numerical quadrature (mpmath quad), via the k-th roots of unity
           filter on the Erlang-k renewal phases.
At a zero horizon the key records zero expected purchases without running
either route. Log-likelihoods and P(alive) come from one 60-digit formula each.

Usage:
    python3 tools/reference/bgcnbdk/generate_keys.py

Writes tests/fixtures/bgcnbdk_keys.json with no machine-local paths or
identifiers.
"""

from __future__ import annotations

import json
from pathlib import Path

import mpmath as mp

mp.mp.dps = 60


def exact(value: float | int) -> mp.mpf:
    """Convert an IEEE binary64 float or int to its exact rational value in mpmath."""
    if isinstance(value, int):
        return mp.mpf(value)
    num, den = float(value).as_integer_ratio()
    return mp.mpf(num) / mp.mpf(den)


def to_f64_rounded(val: mp.mpf) -> float:
    """Round a high-precision mpf cleanly via decimal string to IEEE binary64."""
    return float(mp.nstr(val, 25))


def erlang_survival_terms(k: int, shape: mp.mpf, u: mp.mpf) -> tuple[mp.mpf, list[mp.mpf]]:
    """Return S_k(shape, u) = sum_{j=0}^{k-1} (shape)_j / j! * u^j and normalized phase weights."""
    terms = [mp.mpf(1)]
    for j in range(1, k):
        terms.append(terms[-1] * (shape + (j - 1)) / mp.mpf(j) * u)
    total = mp.fsum(terms)
    weights = [t / total for t in terms]
    return total, weights


def log_likelihood_customer_mp(
    k: int, r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, tx: mp.mpf, t: mp.mpf
) -> mp.mpf:
    """Individual BG/CNBD-k log-likelihood at 60 digits (normalized so k = 1 matches BG/NBD)."""
    if x == 0:
        u = t / (alpha + t)
        sk, _ = erlang_survival_terms(k, r, u)
        return r * (mp.log(alpha) - mp.log(alpha + t)) + mp.log(sk)

    kx = k * x
    # Data-only k-normalization: ((k - 1) * x) * ln(tx) + ln((x - 1)!) - ln((kx - 1)!)
    # Equals 0 identically at k = 1, and preserves exact CBS marginal density ratios across k.
    pref = mp.mpf(0)
    if k > 1:
        pref = mp.mpf((k - 1) * x) * mp.log(tx) + mp.loggamma(x) - mp.loggamma(kx)

    a1 = mp.loggamma(r + kx) - mp.loggamma(r) + r * mp.log(alpha)
    a2 = (
        mp.loggamma(a + b)
        + mp.loggamma(b + x)
        - mp.loggamma(b)
        - mp.loggamma(a + b + x)
    )
    u = (t - tx) / (alpha + t)
    sk, _ = erlang_survival_terms(k, r + kx, u)
    t_alive = -(r + kx) * mp.log(alpha + t) + mp.log(sk)
    t_dead = mp.log(a) - mp.log(b + (x - 1)) - (r + kx) * mp.log(alpha + tx)
    hi = max(t_alive, t_dead)
    lo = min(t_alive, t_dead)
    return pref + a1 + a2 + hi + mp.log1p(mp.exp(lo - hi))


def p_alive_mp(
    k: int, r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, tx: mp.mpf, t: mp.mpf
) -> mp.mpf:
    """Posterior probability P(alive | x, tx, T) at 60 digits."""
    if x == 0:
        return mp.mpf(1)
    kx = k * x
    u = (t - tx) / (alpha + t)
    sk, _ = erlang_survival_terms(k, r + kx, u)
    delta = (
        mp.log(a)
        - mp.log(b + (x - 1))
        + (r + kx) * mp.log1p((t - tx) / (alpha + tx))
        - mp.log(sk)
    )
    if delta > 0:
        e = mp.exp(-delta)
        return e / (1 + e)
    return mp.mpf(1) / (1 + mp.exp(delta))


def expected_if_active_phase_route1(
    k: int, j: int, r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, t: mp.mpf, horizon: mp.mpf
) -> mp.mpf:
    """Route 1 for phase j: direct Negative-Binomial series, or for a mean above 2000 a closed form or quadrature."""
    if horizon == 0:
        return mp.mpf(0)
    s = r + k * x + j
    u = horizon / (alpha + t)
    z = horizon / (alpha + t + horizon)
    mean = s * u
    # For moderate mean, sum directly over m = 0, 1, ...
    if mean <= 2000:
        pmf = (1 - z) ** s
        w_sum = mp.mpf(0)
        beta_term = mp.mpf(1)
        n_cur = 0
        total = mp.mpf(0)
        m = 0
        while True:
            n_target = (m + j) // k
            while n_cur < n_target:
                w_sum += beta_term
                beta_term *= (b + x + n_cur) / (a + b + x + n_cur)
                n_cur += 1
            contrib = pmf * w_sum
            total += contrib
            ratio = (s + m) / (m + 1) * z
            if m > mean + 40:
                q_tail = max(ratio, z)
                if q_tail < 1:
                    omq = 1 - q_tail
                    w_upper = w_sum + beta_term * mp.mpf(k - 1) / mp.mpf(k)
                    tail_bound = pmf * (
                        w_upper * (q_tail / omq) + (beta_term / k) * (q_tail / (omq * omq))
                    )
                    if tail_bound < mp.mpf("1e-50") * max(total, mp.mpf("1e-300")):
                        break
            pmf *= ratio
            m += 1
        return total

    bx = b + x
    # For k = 1 with a != 1, use the exact Gauss hypergeometric closed form (Fader et al., 2005, eq. 10).
    if k == 1 and abs(a - 1) > mp.mpf("1e-12"):
        return (
            (a + bx - 1)
            / (a - 1)
            * (1 - (1 - z) ** s * mp.hyp2f1(s, bx, a + bx - 1, z))
        )

    # Otherwise integrate over the log-odds coordinate y = ln(p / (1 - p)) on (-inf, inf).
    log_norm = mp.loggamma(a) + mp.loggamma(bx) - mp.loggamma(a + bx)

    def f_j_mp(p: mp.mpf, q: mp.mpf) -> mp.mpf:
        if k == 1:
            if p == 0:
                return s * u
            return -mp.expm1(-s * mp.log1p(u * p)) / p
        if p == 0:
            acc = mp.mpc(s * u / k)
            for ell in range(1, k):
                w = mp.exp(2j * mp.pi * ell / k)
                omw = 1 - w
                acc += (w ** (j + 1) / (k * omw)) * (1 - (1 + u * omw) ** (-s))
            return mp.re(acc)
        if q == 0:
            return mp.betainc(k - j, s, 0, z, regularized=True)
        if q < mp.mpf("1e-3"):
            acc = mp.mpf(0)
            q_pow = mp.mpf(1)
            n = 1
            while True:
                term = q_pow * mp.betainc(n * k - j, s, 0, z, regularized=True)
                acc += term
                if term < mp.mpf("1e-58") * max(acc, mp.mpf("1e-300")):
                    break
                q_pow *= q
                n += 1
            return acc
        log_q = mp.log1p(-p) if p < mp.mpf("0.5") else mp.log(q)
        zeta = mp.exp(log_q / k)
        dz = -mp.expm1(log_q / k)
        term0 = (zeta ** (j + 1) / (k * q)) * (-mp.expm1(-s * mp.log1p(u * dz))) / dz
        acc = mp.mpc(term0)
        for ell in range(1, k):
            w = mp.exp(2j * mp.pi * ell / k)
            zw = zeta * w
            omzw = 1 - zw
            acc += (zw ** (j + 1) / (k * q * omzw)) * (1 - (1 + u * omzw) ** (-s))
        return mp.re(acc)

    def integrand_logit(y: mp.mpf) -> mp.mpf:
        # p = 1 / (1 + exp(-y)), q = 1 / (1 + exp(y)), dp = p * q dy
        if y >= 0:
            ey = mp.exp(-y)
            log_p = -mp.log1p(ey)
            log_q = -y - mp.log1p(ey)
        else:
            ey = mp.exp(y)
            log_p = y - mp.log1p(ey)
            log_q = -mp.log1p(ey)
        p = mp.exp(log_p)
        q = mp.exp(log_q)
        wl = a * log_p + bx * log_q - log_norm
        return f_j_mp(p, q) * mp.exp(wl)

    y_mean = mp.log(a / bx)
    pf = mp.mpf(k) / max(s * u, mp.mpf(1))
    y_nodes = [y_mean]
    if mp.mpf("1e-250") < pf < 1 - mp.mpf("1e-250"):
        y_nodes.append(mp.log(pf / (1 - pf)))
    # Add spread around y_mean
    spread = max(mp.mpf(4), mp.mpf(12) / mp.sqrt(min(a, bx)))
    y_nodes.extend([y_mean - spread, y_mean + spread])
    y_nodes = sorted(set(y_nodes))
    return mp.quad(integrand_logit, [-mp.inf, *y_nodes, mp.inf])


def expected_if_active_phase_route2(
    k: int, j: int, r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, t: mp.mpf, horizon: mp.mpf
) -> mp.mpf:
    """Route 2: pole-free 1D Beta integral over dropout probability p, by numerical quadrature."""
    if horizon == 0:
        return mp.mpf(0)
    s = r + k * x + j
    u = horizon / (alpha + t)
    z = u / (1 + u)
    bx = b + x
    log_norm = mp.loggamma(a) + mp.loggamma(bx) - mp.loggamma(a + bx)

    def f_j(p: mp.mpf, q: mp.mpf) -> mp.mpf:
        if k == 1:
            if p == 0:
                return s * u
            return -mp.expm1(-s * mp.log1p(u * p)) / p
        if p == 0:
            acc = mp.mpc(s * u / k)
            for ell in range(1, k):
                w = mp.exp(2j * mp.pi * ell / k)
                omw = 1 - w
                acc += (w ** (j + 1) / (k * omw)) * (1 - (1 + u * omw) ** (-s))
            return mp.re(acc)
        if q == 0:
            return mp.betainc(k - j, s, 0, z, regularized=True)
        if q < mp.mpf("1e-3"):
            acc = mp.mpf(0)
            q_pow = mp.mpf(1)
            n = 1
            while True:
                term = q_pow * mp.betainc(n * k - j, s, 0, z, regularized=True)
                acc += term
                if term < mp.mpf("1e-58") * max(acc, mp.mpf("1e-300")):
                    break
                q_pow *= q
                n += 1
            return acc
        log_q = mp.log1p(-p) if p < mp.mpf("0.5") else mp.log(q)
        zeta = mp.exp(log_q / k)
        dz = -mp.expm1(log_q / k)
        term0 = (zeta ** (j + 1) / (k * q)) * (-mp.expm1(-s * mp.log1p(u * dz))) / dz
        acc = mp.mpc(term0)
        for ell in range(1, k):
            w = mp.exp(2j * mp.pi * ell / k)
            zw = zeta * w
            omzw = 1 - zw
            acc += (zw ** (j + 1) / (k * q * omzw)) * (1 - (1 + u * omzw) ** (-s))
        return mp.re(acc)

    mu = a / (a + bx)
    sd = mp.sqrt(mu * (1 - mu) / (a + bx + 1))
    pf = mp.mpf(k) / max(s * u, mp.mpf(1))

    pts = [mp.mpf("0.5")]
    if mp.mpf("1e-250") < pf < 1 - mp.mpf("1e-250"):
        pts.append(pf)
    if a <= 2:
        for mult in (mp.mpf(1), mp.mpf(20)):
            v = mult / bx
            if mp.mpf("1e-250") < v < mp.mpf("0.5"):
                pts.append(v)
    if bx <= 2:
        for mult in (mp.mpf(1), mp.mpf(20)):
            q_pt = mult / a
            if mp.mpf("1e-250") < q_pt < mp.mpf("0.5"):
                pts.append(1 - q_pt)
    if a > 1 and bx > 1:
        for c in (-12, -4, 0, 4, 12):
            v = mu + c * sd
            if mp.mpf("1e-250") < v < 1 - mp.mpf("1e-250"):
                pts.append(v)
    pts = sorted(set(pts))

    x1 = pts[0]
    if a < 1:
        def int_first(v: mp.mpf) -> mp.mpf:
            if v == 0:
                return f_j(mp.mpf(0), mp.mpf(1)) * mp.exp(a * mp.log(x1) - mp.log(a) - log_norm)
            p = x1 * v ** (mp.mpf(1) / a)
            return f_j(p, 1 - p) * mp.exp(
                a * mp.log(x1) - mp.log(a) + (bx - 1) * mp.log1p(-p) - log_norm
            )
    else:
        def int_first(v: mp.mpf) -> mp.mpf:
            p = x1 * v
            if p == 0:
                return mp.mpf(0)
            return f_j(p, 1 - p) * mp.exp(
                (a - 1) * mp.log(p) + (bx - 1) * mp.log1p(-p) - log_norm
            ) * x1

    total = mp.quad(int_first, [0, 1])

    for left_pt, right_pt in zip(pts[:-1], pts[1:]):
        if right_pt / left_pt > 4:
            ln_ratio = mp.log(right_pt / left_pt)

            def int_log(v: mp.mpf, lp: mp.mpf = left_pt, lr: mp.mpf = ln_ratio) -> mp.mpf:
                p = lp * mp.exp(v * lr)
                q = 1 - p
                return f_j(p, q) * mp.exp(a * mp.log(p) + (bx - 1) * mp.log(q) - log_norm) * lr

            total += mp.quad(int_log, [0, 1])
        else:
            def int_lin(v: mp.mpf, lp: mp.mpf = left_pt, rp: mp.mpf = right_pt) -> mp.mpf:
                p = lp + (rp - lp) * v
                q = (1 - rp) + (rp - lp) * (1 - v)
                return (
                    f_j(p, q)
                    * mp.exp((a - 1) * mp.log(p) + (bx - 1) * mp.log(q) - log_norm)
                    * (rp - lp)
                )

            total += mp.quad(int_lin, [0, 1])

    qm = 1 - pts[-1]
    if bx < 1:
        def int_last(v: mp.mpf) -> mp.mpf:
            if v == 0:
                return f_j(mp.mpf(1), mp.mpf(0)) * mp.exp(bx * mp.log(qm) - mp.log(bx) - log_norm)
            q = qm * v ** (mp.mpf(1) / bx)
            p = 1 - q
            return f_j(p, q) * mp.exp(
                bx * mp.log(qm) - mp.log(bx) + (a - 1) * mp.log(p) - log_norm
            )
    else:
        def int_last(v: mp.mpf) -> mp.mpf:
            q = qm * v
            if q == 0:
                return mp.mpf(0)
            return f_j(1 - q, q) * mp.exp(
                (bx - 1) * mp.log(q) + (a - 1) * mp.log1p(-q) - log_norm
            ) * qm

    total += mp.quad(int_last, [0, 1])
    return total


def expected_purchases_both_routes(
    k: int, r: mp.mpf, alpha: mp.mpf, a: mp.mpf, b: mp.mpf, x: int, tx: mp.mpf, t: mp.mpf, horizon: mp.mpf
) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """Return (p_alive, expected_if_active, expected_purchases), verifying Route 1 == Route 2."""
    pa = p_alive_mp(k, r, alpha, a, b, x, tx, t)
    if horizon == 0:
        return pa, mp.mpf(0), mp.mpf(0)

    u = (t - tx) / (alpha + t)
    _, weights = erlang_survival_terms(k, r + k * x, u)

    e_active_r1 = mp.mpf(0)
    e_active_r2 = mp.mpf(0)
    for j, wj in enumerate(weights):
        if wj == 0:
            continue
        v1 = expected_if_active_phase_route1(k, j, r, alpha, a, b, x, t, horizon)
        v2 = expected_if_active_phase_route2(k, j, r, alpha, a, b, x, t, horizon)
        rel = abs(v1 - v2) / max(abs(v1), mp.mpf("1e-300"))
        assert rel < mp.mpf("1e-35"), (
            f"Route mismatch for k={k}, j={j}, r={r}, alpha={alpha}, a={a}, b={b}, "
            f"x={x}, tx={tx}, t={t}, h={horizon}: rel={mp.nstr(rel, 6)}"
        )
        e_active_r1 += wj * v1
        e_active_r2 += wj * v2

    rel_tot = abs(e_active_r1 - e_active_r2) / max(abs(e_active_r1), mp.mpf("1e-300"))
    assert rel_tot < mp.mpf("1e-35"), f"Total active mismatch: {mp.nstr(rel_tot, 6)}"
    return pa, e_active_r1, pa * e_active_r1


def build_formula_cases() -> list[dict]:
    specs = [
        # k = 1 (exact BG/NBD special case across regimes)
        ("k1_synthetic_x0", 1, 0.35, 4.2, 0.75, 2.4, 0, 0.0, 39.0, 39.0),
        ("k1_synthetic_x2_mid", 1, 0.35, 4.2, 0.75, 2.4, 2, 20.0, 39.0, 39.0),
        ("k1_synthetic_x5_recent", 1, 0.35, 4.2, 0.75, 2.4, 5, 39.0, 39.0, 52.0),
        ("k1_a_equals_one", 1, 0.8, 4.5, 1.0, 2.4, 2, 8.0, 12.0, 15.0),
        ("k1_a_above_one", 1, 1.2, 6.0, 2.3, 3.1, 4, 10.5, 14.0, 26.0),
        ("k1_small_b_x1", 1, 0.35, 4.2, 0.75, 1e-6, 1, 20.0, 39.0, 13.0),
        ("k1_zero_horizon", 1, 0.8, 4.5, 1.4, 3.2, 3, 8.0, 12.0, 0.0),
        # k = 2
        ("k2_x0_standard", 2, 0.5, 3.5, 0.8, 2.5, 0, 0.0, 20.0, 20.0),
        ("k2_x1_at_t", 2, 0.5, 3.5, 0.8, 2.5, 1, 20.0, 20.0, 10.0),
        ("k2_x3_overdue", 2, 1.2, 4.0, 0.6, 2.2, 3, 6.0, 20.0, 15.0),
        ("k2_a_equals_one", 2, 0.9, 5.0, 1.0, 2.8, 4, 15.0, 20.0, 30.0),
        ("k2_a_near_one", 2, 0.9, 5.0, 1.00001, 2.8, 2, 10.0, 20.0, 25.0),
        ("k2_long_horizon", 2, 0.8, 4.5, 2.3, 2.4, 2, 8.0, 12.0, 2500.0),
        # k = 3
        ("k3_x0_standard", 3, 1.5, 3.0, 0.8, 3.0, 0, 0.0, 10.0, 10.0),
        ("k3_x1_small_b", 3, 1.5, 3.0, 0.8, 1e-6, 1, 4.0, 10.0, 8.0),
        ("k3_x2_not_overdue", 3, 1.5, 3.0, 0.8, 3.0, 2, 8.5, 10.0, 10.0),
        ("k3_x2_overdue", 3, 1.5, 3.0, 0.8, 3.0, 2, 3.0, 10.0, 10.0),
        ("k3_x5_tiny_horizon", 3, 1.5, 3.0, 1.0, 2.5, 5, 9.0, 10.0, 1e-4),
        ("k3_a_above_one_long", 3, 1.5, 3.0, 2.5, 3.0, 4, 7.5, 10.0, 1500.0),
        # k = 4
        ("k4_x0", 4, 1.1, 2.2, 0.7, 2.1, 0, 0.0, 12.0, 12.0),
        ("k4_x3_mid", 4, 1.1, 2.2, 0.7, 2.1, 3, 8.0, 12.0, 12.0),
        ("k4_x6_at_t", 4, 2.0, 4.0, 1.8, 4.2, 6, 15.0, 15.0, 20.0),
        ("k4_a_equals_one", 4, 0.6, 1.8, 1.0, 1.5, 2, 5.0, 12.0, 18.0),
        # k = 5
        ("k5_x0_small_b", 5, 0.25, 2.0, 0.8, 0.2, 0, 0.0, 10.0, 50.0),
        ("k5_x2_regular", 5, 2.0, 3.0, 0.5, 3.5, 2, 8.0, 10.0, 15.0),
        ("k5_x8_high_freq", 5, 2.0, 3.0, 1.5, 3.5, 8, 18.0, 20.0, 25.0),
        ("k5_large_alpha", 5, 1.0, 500.0, 1.2, 3.0, 3, 9.5, 10.0, 20.0),
        # Higher k up to MAX_K = 20
        ("k10_moderate", 10, 1.8, 2.5, 1.4, 3.0, 3, 14.0, 16.0, 20.0),
        ("k20_max_k", 20, 0.9, 1.5, 2.2, 2.8, 2, 12.0, 15.0, 25.0),
        # Route 2 extreme regimes: small b at x = 0, concentrated Beta, low-dropout corner, huge horizon
        ("r2_k1_small_b_6e6", 1, 200.0, 10.0, 0.8, 6.15e-6, 0, 0.0, 10.0, 250.0),
        ("r2_k3_small_b_1e6", 3, 1.5, 3.0, 0.8, 1e-6, 0, 0.0, 10.0, 20000.0),
        ("r2_k2_small_b_1e4", 2, 1.5, 3.0, 0.8, 1e-4, 0, 0.0, 10.0, 10000.0),
        ("r2_k2_small_b_1e2", 2, 1.5, 3.0, 0.8, 1e-2, 0, 0.0, 10.0, 10000.0),
        ("r2_k1_conc_40", 1, 1.0, 1.0, 40.0, 40.0, 0, 0.0, 1.0, 5000.0),
        ("r2_k3_conc_50", 3, 1.5, 3.0, 50.0, 50.0, 0, 0.0, 10.0, 20000.0),
        ("r2_k1_conc_300", 1, 1.0, 1.0, 300.0, 300.0, 0, 0.0, 1.0, 5000.0),
        ("r2_k2_conc_300", 2, 1.5, 3.0, 300.0, 300.0, 0, 0.0, 10.0, 20000.0),
        ("r2_low_dropout_corner", 3, 1.5, 3.0, 6.15e-6, 8.8e6, 2, 8.0, 10.0, 5000.0),
        ("r2_k1_horizon_1e12", 1, 1.0, 1.0, 2.0, 3.0, 0, 0.0, 1.0, 1e12),
        ("r2_k3_horizon_1e12", 3, 1.5, 3.0, 0.8, 2.5, 2, 8.0, 10.0, 1e12),
    ]

    cases = []
    for name, k, r, alpha, a, b, x, tx, t, horizon in specs:
        r_m, alpha_m, a_m, b_m = exact(r), exact(alpha), exact(a), exact(b)
        tx_m, t_m, h_m = exact(tx), exact(t), exact(horizon)
        ll = log_likelihood_customer_mp(k, r_m, alpha_m, a_m, b_m, x, tx_m, t_m)
        pa, e_act, e_tot = expected_purchases_both_routes(
            k, r_m, alpha_m, a_m, b_m, x, tx_m, t_m, h_m
        )
        cases.append(
            {
                "name": name,
                "k": k,
                "r": r,
                "alpha": alpha,
                "a": a,
                "b": b,
                "x": x,
                "tx": tx,
                "t": t,
                "horizon": horizon,
                "log_likelihood": to_f64_rounded(ll),
                "p_alive": to_f64_rounded(pa),
                "expected_if_active": to_f64_rounded(e_act),
                "expected_purchases": to_f64_rounded(e_tot),
            }
        )
    return cases


def build_cohort_cases() -> list[dict]:
    customers = [
        {"x": 0, "tx": 0.0, "t": 12.0},
        {"x": 1, "tx": 4.5, "t": 12.0},
        {"x": 1, "tx": 12.0, "t": 12.0},
        {"x": 2, "tx": 7.25, "t": 12.0},
        {"x": 3, "tx": 9.5, "t": 12.0},
        {"x": 5, "tx": 11.0, "t": 12.0},
        {"x": 0, "tx": 0.0, "t": 8.0},
        {"x": 4, "tx": 6.75, "t": 8.0},
    ]
    param_sets = [
        ("cohort_k1", 1, 0.8, 4.5, 0.7, 2.4),
        ("cohort_k2", 2, 1.1, 3.2, 0.9, 2.8),
        ("cohort_k3", 3, 1.5, 2.5, 1.0, 3.0),
        ("cohort_k4", 4, 1.8, 2.1, 1.4, 3.5),
        ("cohort_k5", 5, 2.2, 1.9, 0.6, 2.0),
    ]
    out = []
    for name, k, r, alpha, a, b in param_sets:
        r_m, alpha_m, a_m, b_m = exact(r), exact(alpha), exact(a), exact(b)
        total_ll = mp.fsum(
            log_likelihood_customer_mp(
                k, r_m, alpha_m, a_m, b_m, c["x"], exact(c["tx"]), exact(c["t"])
            )
            for c in customers
        )
        out.append(
            {
                "name": name,
                "k": k,
                "r": r,
                "alpha": alpha,
                "a": a,
                "b": b,
                "customers": customers,
                "cohort_log_likelihood": to_f64_rounded(total_ll),
            }
        )
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    out_path = repo_root / "tests" / "fixtures" / "bgcnbdk_keys.json"
    payload = {
        "description": (
            "Independent 60-digit answer keys for the BG/CNBD-k customer lifetime model "
            "(Reutterer, Platzer, and Schröder, 2021; Platzer and Reutterer, 2016, not opened; "
            "Fader, Hardie, and Lee, 2005)."
        ),
        "precision_digits": 60,
        "formula_cases": build_formula_cases(),
        "cohort_cases": build_cohort_cases(),
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path.name}: {len(payload['formula_cases'])} formula cases, "
        f"{len(payload['cohort_cases'])} cohort cases."
    )


if __name__ == "__main__":
    main()
