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
"""Independent two-route Python answer-key generator for src/bgnbd_complaints.rs.

Covers:
1. Van Oest & Knox (2011) 10-parameter BG/NBD with same-day and lagged complaints
   (IJRM 28(1), 30-37; Erratum IJRM 28(3), 280).
2. The 4-parameter MBG/NBD as this crate defines it (Batislam, Denizel & Filiztekin 2007 and
   Wagner & Hoppe 2008 are cited as bibliographic references only; neither was opened).

Two routes, both in binary64 with Python's `math` module, are compared before emitting the
fixture JSON:

- Route A: Closed-form BG/NBD-with-complaints & MBG/NBD expressions evaluated with composite
  Gauss-Legendre quadrature (Legendre roots computed from scratch in Python, a different rule
  from Rust's Gauss-Jacobi and exp-sinh quadrature).
- Route B: Direct numerical integration over the individual-level latent stochastic
  process parameters (lambda_p ~ Gamma(r, alpha), lambda_c ~ Gamma(s, beta),
  mu ~ Beta(a, b), q_p ~ Beta(u_p, v_p), q_c ~ Beta(u_c, v_c)) using the raw
  individual Poisson-Bernoulli-Geometric path likelihood and expected future
  discounted/undiscounted purchases, without invoking the closed-form expressions.

What is compared: on every Van Oest & Knox case the log likelihood and P(alive), within
1e-10 absolute; on two of those cases also the expected purchases and DERT, within 2e-5
absolute. On the MBG/NBD cases the log likelihood and P(alive) within 1e-10, the survival
while active within 1e-9, and DERT within 1e-9 relative. The other expected purchases come from
route A alone. The keys record route A.

All inputs are 100% synthetic. Output carries a SHA-256 payload digest.

Usage:
    python3 tools/reference/bgnbd_complaints/generate_keys.py
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / "tests" / "fixtures" / "bgnbd_complaints_keys.json"


def gauss_legendre(n: int) -> tuple[list[float], list[float]]:
    """Compute n-point Gauss-Legendre nodes and weights on [-1, 1] from scratch."""
    nodes = [0.0] * n
    weights = [0.0] * n
    m = (n + 1) // 2
    for i in range(m):
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(40):
            p0 = 1.0
            p1 = x
            for k in range(2, n + 1):
                p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k
                p0, p1 = p1, p2
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = -p1 / dp
            x += dx
            if abs(dx) < 1e-16:
                break
        w = 2.0 / ((1.0 - x * x) * dp * dp)
        nodes[i] = -x
        nodes[n - 1 - i] = x
        weights[i] = w
        weights[n - 1 - i] = w
    return nodes, weights


GL48_X, GL48_W = gauss_legendre(48)
GL64_X, GL64_W = gauss_legendre(64)


def integrate_01(func, panels: int = 8, gl_x=GL48_X, gl_w=GL48_W) -> float:
    """Smooth logit-mapped integration on (0, 1): u = 1/(1 + exp(-y)), du = u*(1-u) dy."""
    # Covers u in [exp(-34), 1 - exp(-34)] smoothly with zero fractional-power endpoint singularity
    y_lo, y_hi = -34.0, 34.0
    n_pts = max(260, panels * 48)
    h = (y_hi - y_lo) / (n_pts - 1)
    total = 0.0
    for i in range(n_pts):
        y = y_lo + i * h
        w = h * (0.5 if (i == 0 or i == n_pts - 1) else 1.0)
        if y >= 0.0:
            ey = math.exp(-y)
            u = 1.0 / (1.0 + ey)
            jac = u * (ey / (1.0 + ey))
        else:
            ey = math.exp(y)
            u = ey / (1.0 + ey)
            jac = u * (1.0 / (1.0 + ey))
        if jac > 0.0 and 0.0 < u < 1.0:
            val = func(u)
            if math.isfinite(val):
                total += w * val * jac
    return total


def integrate_0_inf(func, scale: float = 1.0, panels: int = 10) -> float:
    """Smooth log-mapped integration on (0, inf): t = scale * exp(y), dt = t dy."""
    # Eliminates fractional-power singularity t^(r-1) at t = 0 for all Gamma(r, alpha) with r > 0
    y_lo, y_hi = -32.0, 12.0
    n_pts = max(260, panels * 48)
    h = (y_hi - y_lo) / (n_pts - 1)
    total = 0.0
    for i in range(n_pts):
        y = y_lo + i * h
        w = h * (0.5 if (i == 0 or i == n_pts - 1) else 1.0)
        t = scale * math.exp(y)
        if t > 0.0 and math.isfinite(t):
            val = func(t)
            if math.isfinite(val):
                total += w * val * t
    return total


def log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def log_gamma_pdf(x: float, shape: float, rate: float) -> float:
    return shape * math.log(rate) - math.lgamma(shape) + (shape - 1.0) * math.log(x) - rate * x


def log_beta_pdf(u: float, a: float, b: float) -> float:
    return (a - 1.0) * math.log(u) + (b - 1.0) * math.log(1.0 - u) - log_beta(a, b)


# =============================================================================
# Route A: Closed-form BG/NBD-with-complaints and MBG/NBD via composite Gauss-Legendre
# =============================================================================

def route_a_vk(params: dict, h: dict, horizon: float, delta: float) -> dict:
    r, alpha = params["r"], params["alpha"]
    u_p, v_p = params["u_p"], params["v_p"]
    a, b = params["a"], params["b"]
    s, beta = params["s"], params["beta"]
    u_c, v_c = params["u_c"], params["v_c"]

    xp = h["repeat_purchases"]
    xcp = h["same_day_complaints"]
    xc = h["lagged_complaints"]
    zc = 1 if h["last_event_had_complaint"] else 0
    tx = h["last_event_age"]
    T = h["observed_age"]

    # Number of complaint-free purchases and complaint events before the final event
    # Total purchases including acquisition = xp + 1; complaint-free purchases = xp + 1 - xcp
    # Total complaint events = xcp + xc
    n_p_total = xp + 1 - xcp
    n_c_total = xcp + xc
    # Before the final event, the customer survived all prior events:
    n_p_surv = n_p_total - (1 - zc)
    n_c_surv = n_c_total - zc

    # Van Oest & Knox (2011) likelihood:
    # Likelihood = L_common * (term_alive + term_dead)
    # where:
    #   log_mu_part = log B(a + xcp, b + xp + 1 - xcp) - log B(a, b)
    #   log_lam_p_common = r*ln(alpha) + lgamma(r + xp) - lgamma(r)
    #   log_lam_c_common = s*ln(beta) + lgamma(s + xc) - lgamma(s)
    #   Active through T: survives all n_p_total complaint-free purchases and n_c_total complaints,
    #     and has zero events in (tx, T] -> (alpha + T)^{-(r+xp)} * (beta + T)^{-(s+xc)}
    #   Dead at tx: survived n_p_surv and n_c_surv, died at final event (with q_c if zc else q_p),
    #     and has (alpha + tx)^{-(r+xp)} * (beta + tx)^{-(s+xc)}
    log_mu = log_beta(a + xcp, b + xp + 1 - xcp) - log_beta(a, b)
    log_gamma_pref = (
        r * math.log(alpha)
        + math.lgamma(r + xp)
        - math.lgamma(r)
        + s * math.log(beta)
        + math.lgamma(s + xc)
        - math.lgamma(s)
    )

    log_qp_alive = log_beta(u_p, v_p + n_p_total) - log_beta(u_p, v_p)
    log_qc_alive = log_beta(u_c, v_c + n_c_total) - log_beta(u_c, v_c)
    log_alive = (
        log_mu
        + log_gamma_pref
        + log_qp_alive
        + log_qc_alive
        - (r + xp) * math.log(alpha + T)
        - (s + xc) * math.log(beta + T)
    )

    if zc == 1:
        log_qp_dead = log_beta(u_p, v_p + n_p_surv) - log_beta(u_p, v_p)
        log_qc_dead = log_beta(u_c + 1.0, v_c + n_c_surv) - log_beta(u_c, v_c)
    else:
        log_qp_dead = log_beta(u_p + 1.0, v_p + n_p_surv) - log_beta(u_p, v_p)
        log_qc_dead = log_beta(u_c, v_c + n_c_surv) - log_beta(u_c, v_c)

    log_dead = (
        log_mu
        + log_gamma_pref
        + log_qp_dead
        + log_qc_dead
        - (r + xp) * math.log(alpha + tx)
        - (s + xc) * math.log(beta + tx)
    )

    m_max = max(log_alive, log_dead)
    ll = m_max + math.log(math.exp(log_alive - m_max) + math.exp(log_dead - m_max))
    p_alive = math.exp(log_alive - ll)

    # Conditional expected future purchases on (T, T + horizon] and discounted DERT(delta):
    # Given active at T, posterior distributions are independent:
    #   lambda_p ~ Gamma(r + xp, alpha + T)
    #   lambda_c ~ Gamma(s + xc, beta + T)
    #   mu       ~ Beta(a + xcp, b + xp + 1 - xcp)
    #   q_p      ~ Beta(u_p, v_p + n_p_total)
    #   q_c      ~ Beta(u_c, v_c + n_c_total)
    # While active after T, effective hazard of dying is:
    #   eta = lambda_p * [(1 - mu)*q_p + mu*q_c] + lambda_c * q_c
    # For a given (lambda_p, lambda_c, mu, q_p, q_c), expected purchases in (T, T+t]
    # while active is:
    #   E[X(t) | active, params] = integral_0^t lambda_p * exp(-eta * tau) dtau
    #   DERT(delta | active, params) = integral_0^inf lambda_p * exp(-(eta + delta) * tau) dtau
    #                                = lambda_p / (eta + delta)
    # Taking expectation over lambda_p and lambda_c analytically for fixed (mu, q_p, q_c),
    # and then over (mu, q_p, q_c):
    #   E[lambda_p * exp(-eta * tau)] =
    #     (r + xp) * (alpha + T)^(r + xp) / (alpha + T + [(1-mu)*q_p + mu*q_c] * tau)^(r + xp + 1)
    #     * ((beta + T) / (beta + T + q_c * tau))^(s + xc)
    # Evaluate expected future purchases (for horizon) and DERT (for delta) using composite Gauss-Legendre
    # over tau, and over each of mu, q_p and q_c with the two-panel 32-point Gauss-Legendre rule in logit
    # space below, whose weights must sum to 1 within 1e-11.
    a_post = a + xcp
    b_post = b + xp + 1 - xcp
    up_post = u_p
    vp_post = v_p + n_p_total
    uc_post = u_c
    vc_post = v_c + n_c_total
    r_post = r + xp
    al_post = alpha + T
    s_post = s + xc
    be_post = beta + T

    gl32_x_b, gl32_w_b = gauss_legendre(32)

    def beta_logit_rule(alpha_b: float, beta_b: float) -> tuple[list[float], list[float]]:
        """Two-panel Gauss-Legendre logit-space quadrature split at the Beta mode."""
        center = math.log(alpha_b / beta_b)
        # Span enough e-foldings on both sides so tails are < 1e-14
        left_span = max(7.0, 32.0 / alpha_b)
        right_span = max(7.0, 32.0 / beta_b)
        y_lo = center - min(left_span, 34.0)
        y_hi = center + min(right_span, 34.0)
        lg_b = log_beta(alpha_b, beta_b)
        pts = []
        wts = []
        for pa, pb in ((y_lo, center), (center, y_hi)):
            mid = 0.5 * (pa + pb)
            half = 0.5 * (pb - pa)
            for gx, gw in zip(gl32_x_b, gl32_w_b):
                y = mid + half * gx
                w_y = half * gw
                if y >= 0.0:
                    ey = math.exp(-y)
                    u = 1.0 / (1.0 + ey)
                    log_u = -math.log1p(ey)
                    log_om = -y - math.log1p(ey)
                else:
                    ey = math.exp(y)
                    u = ey / (1.0 + ey)
                    log_u = y - math.log1p(ey)
                    log_om = -math.log1p(ey)
                wt = w_y * math.exp(alpha_b * log_u + beta_b * log_om - lg_b)
                if wt > 1e-12:
                    pts.append(u)
                    wts.append(wt)
        assert abs(sum(wts) - 1.0) < 1e-11, f"Beta({alpha_b},{beta_b}) norm={sum(wts)}"
        return pts, wts

    mu_pts, mu_w = beta_logit_rule(a_post, b_post)
    qp_pts, qp_w = beta_logit_rule(up_post, vp_post)
    qc_pts, qc_w = beta_logit_rule(uc_post, vc_post)

    # Integrate tau over [0, horizon] using 32-pt GL for expected_purchases
    gl32_x, gl32_w = gauss_legendre(32)
    tau_pts = [0.5 * horizon * (x + 1.0) for x in gl32_x]
    tau_wts = [0.5 * horizon * w for w in gl32_w]

    # Integrate tau over (0, inf) via tau = exp(s) on [s_lo, s_hi] with 6 panels x 16-pt GL
    # (remains accurate to < 1e-12 even when 1/delta >> alpha/r, with [0, exp(s_lo)] tail < 1e-12).
    gl16_x, gl16_w = gauss_legendre(16)
    s_lo = math.log(min(1.0 / delta, al_post / r_post)) - 28.0
    s_hi = math.log(42.0 / delta)
    n_tau_panels = 6
    dtau_pts = []
    dtau_wts = []
    for pan in range(n_tau_panels):
        pa = s_lo + (s_hi - s_lo) * pan / n_tau_panels
        pb = s_lo + (s_hi - s_lo) * (pan + 1) / n_tau_panels
        mid = 0.5 * (pa + pb)
        half = 0.5 * (pb - pa)
        for x, w in zip(gl16_x, gl16_w):
            s_val = mid + half * x
            tau = math.exp(s_val)
            dt = delta * tau
            if dt < 700.0:
                dtau_pts.append(tau)
                dtau_wts.append(half * w * tau * math.exp(-dt))

    # Precompute E_mu,qp[ (al_post / (al_post + tau * ((1-mu)*qp + mu*qc)))^(r_post+1) ] for each (tau, qc)
    exp_purch_active = 0.0
    for tau, tw in zip(tau_pts, tau_wts):
        # Inner sum over qc, then (mu, qp)
        val_tau = 0.0
        for qc, wqc in zip(qc_pts, qc_w):
            fac_c = (be_post / (be_post + qc * tau)) ** s_post
            inner = 0.0
            for mu, wmu in zip(mu_pts, mu_w):
                om_mu = 1.0 - mu
                mu_qc = mu * qc
                s_qp = 0.0
                for qp, wqp in zip(qp_pts, qp_w):
                    q_eff = om_mu * qp + mu_qc
                    s_qp += wqp * ((al_post / (al_post + q_eff * tau)) ** (r_post + 1.0))
                inner += wmu * s_qp
            val_tau += wqc * fac_c * inner
        exp_purch_active += tw * (r_post / al_post) * val_tau

    dert_active = 0.0
    for tau, tw in zip(dtau_pts, dtau_wts):
        val_tau = 0.0
        for qc, wqc in zip(qc_pts, qc_w):
            fac_c = (be_post / (be_post + qc * tau)) ** s_post
            inner = 0.0
            for mu, wmu in zip(mu_pts, mu_w):
                om_mu = 1.0 - mu
                mu_qc = mu * qc
                s_qp = 0.0
                for qp, wqp in zip(qp_pts, qp_w):
                    q_eff = om_mu * qp + mu_qc
                    s_qp += wqp * ((al_post / (al_post + q_eff * tau)) ** (r_post + 1.0))
                inner += wmu * s_qp
            val_tau += wqc * fac_c * inner
        dert_active += tw * (r_post / al_post) * val_tau

    return {
        "log_likelihood": ll,
        "p_alive": p_alive,
        "expected_purchases": p_alive * exp_purch_active,
        "dert": p_alive * dert_active,
    }


# =============================================================================
# Route B: Direct integration over individual latent variables (no closed-form likelihood/forecast formulas)
# =============================================================================

def route_b_vk_latent(params: dict, h: dict, horizon: float, delta: float) -> dict:
    """Integrate the raw individual-level conditional likelihood and conditional expectation
    directly over the 5 independent latent mixing distributions (lambda_p, lambda_c, mu, q_p, q_c).
    Uses NO Beta-function closed forms for survival or Gamma-integral closed forms!
    """
    r, alpha = params["r"], params["alpha"]
    u_p, v_p = params["u_p"], params["v_p"]
    a, b = params["a"], params["b"]
    s, beta = params["s"], params["beta"]
    u_c, v_c = params["u_c"], params["v_c"]

    xp = h["repeat_purchases"]
    xcp = h["same_day_complaints"]
    xc = h["lagged_complaints"]
    zc = 1 if h["last_event_had_complaint"] else 0
    tx = h["last_event_age"]
    T = h["observed_age"]

    n_p_total = xp + 1 - xcp
    n_c_total = xcp + xc
    n_p_surv = n_p_total - (1 - zc)
    n_c_surv = n_c_total - zc

    # Factorized 1D numerical integrals of each independent latent prior:
    # 1. E_mu[ mu^xcp * (1-mu)^(xp+1-xcp) ]
    i_mu = integrate_01(
        lambda u: math.exp(log_beta_pdf(u, a, b)) * (u**xcp) * ((1.0 - u) ** (xp + 1 - xcp)),
        panels=4,
    )
    # 2. E_qp[ (1-qp)^n_p_total ] and E_qp[ qp * (1-qp)^n_p_surv ]
    i_qp_alive = integrate_01(
        lambda u: math.exp(log_beta_pdf(u, u_p, v_p)) * ((1.0 - u) ** n_p_total),
        panels=4,
    )
    i_qp_dead = integrate_01(
        lambda u: math.exp(log_beta_pdf(u, u_p, v_p))
        * ((u if zc == 0 else 1.0) * ((1.0 - u) ** n_p_surv)),
        panels=4,
    )
    # 3. E_qc[ (1-qc)^n_c_total ] and E_qc[ qc * (1-qc)^n_c_surv ]
    i_qc_alive = integrate_01(
        lambda u: math.exp(log_beta_pdf(u, u_c, v_c)) * ((1.0 - u) ** n_c_total),
        panels=4,
    )
    i_qc_dead = integrate_01(
        lambda u: math.exp(log_beta_pdf(u, u_c, v_c))
        * ((u if zc == 1 else 1.0) * ((1.0 - u) ** n_c_surv)),
        panels=4,
    )
    # 4. E_lamp[ lamp^xp * exp(-lamp * T) ] and E_lamp[ lamp^xp * exp(-lamp * tx) ]
    sc_p = max(0.5, (r + xp) / (alpha + T))
    i_lp_alive = integrate_0_inf(
        lambda lp: math.exp(log_gamma_pdf(lp, r, alpha) + xp * math.log(lp) - lp * T),
        scale=sc_p,
        panels=6,
    )
    i_lp_dead = integrate_0_inf(
        lambda lp: math.exp(log_gamma_pdf(lp, r, alpha) + xp * math.log(lp) - lp * tx),
        scale=max(0.5, (r + xp) / (alpha + tx)),
        panels=6,
    )
    # 5. E_lamc[ lamc^xc * exp(-lamc * T) ] and E_lamc[ lamc^xc * exp(-lamc * tx) ]
    sc_c = max(0.5, (s + xc) / (beta + T))
    i_lc_alive = integrate_0_inf(
        lambda lc: math.exp(log_gamma_pdf(lc, s, beta) + xc * math.log(lc) - lc * T),
        scale=sc_c,
        panels=6,
    )
    i_lc_dead = integrate_0_inf(
        lambda lc: math.exp(log_gamma_pdf(lc, s, beta) + xc * math.log(lc) - lc * tx),
        scale=max(0.5, (s + xc) / (beta + tx)),
        panels=6,
    )

    lik_alive = i_mu * i_qp_alive * i_qc_alive * i_lp_alive * i_lc_alive
    lik_dead = i_mu * i_qp_dead * i_qc_dead * i_lp_dead * i_lc_dead
    lik_tot = lik_alive + lik_dead
    ll = math.log(lik_tot)
    p_alive = lik_alive / lik_tot

    # This route returns the log likelihood and P(alive) only. Expected purchases and DERT are checked on two
    # cases by route_b_vk_direct_dert_and_exp below, within 2e-5 absolute.
    return {
        "log_likelihood": ll,
        "p_alive": p_alive,
    }


def route_b_vk_direct_dert_and_exp(params: dict, h: dict, horizon: float, delta: float) -> tuple[float, float]:
    """Direct 5-variable expectation of E[X(t) | lp, lc, mu, qp, qc] = lp * (1 - exp(-eta*t)) / eta
    and DERT | (lp, lc, mu, qp, qc) = lp / (eta + delta) using centered logit-space Beta and
    log-space Gamma quadrature on the 5 posterior distributions. No tau-integration or closed-form forecast used!
    """
    r_post = params["r"] + h["repeat_purchases"]
    al_post = params["alpha"] + h["observed_age"]
    s_post = params["s"] + h["lagged_complaints"]
    be_post = params["beta"] + h["observed_age"]
    a_post = params["a"] + h["same_day_complaints"]
    b_post = params["b"] + h["repeat_purchases"] + 1 - h["same_day_complaints"]
    n_p_tot = h["repeat_purchases"] + 1 - h["same_day_complaints"]
    n_c_tot = h["same_day_complaints"] + h["lagged_complaints"]
    up_post, vp_post = params["u_p"], params["v_p"] + n_p_tot
    uc_post, vc_post = params["u_c"], params["v_c"] + n_c_tot

    def beta_rule(ab: float, bb: float, n: int = 24) -> tuple[list[float], list[float]]:
        c = math.log(ab / bb)
        ylo = c - min(max(6.0, 20.0 / ab), 26.0)
        yhi = c + min(max(6.0, 20.0 / bb), 26.0)
        h_s = (yhi - ylo) / (n - 1)
        lgb = log_beta(ab, bb)
        ps, ws = [], []
        for i in range(n):
            y = ylo + i * h_s
            wt_t = h_s * (0.5 if (i == 0 or i == n - 1) else 1.0)
            if y >= 0.0:
                ey = math.exp(-y)
                u = 1.0 / (1.0 + ey)
                lu = -math.log1p(ey)
                lom = -y - math.log1p(ey)
            else:
                ey = math.exp(y)
                u = ey / (1.0 + ey)
                lu = y - math.log1p(ey)
                lom = -math.log1p(ey)
            w = wt_t * math.exp(ab * lu + bb * lom - lgb)
            if w > 1e-13:
                ps.append(u)
                ws.append(w)
        return ps, ws

    def gamma_rule(sh: float, rt: float, n: int = 28) -> tuple[list[float], list[float]]:
        c = math.log(sh / rt)
        ylo = c - min(max(6.0, 20.0 / sh), 24.0)
        yhi = c + 4.5
        h_s = (yhi - ylo) / (n - 1)
        ps, ws = [], []
        for i in range(n):
            y = ylo + i * h_s
            wt_t = h_s * (0.5 if (i == 0 or i == n - 1) else 1.0)
            lam = math.exp(y)
            w = wt_t * lam * math.exp(log_gamma_pdf(lam, sh, rt))
            if w > 1e-13:
                ps.append(lam)
                ws.append(w)
        return ps, ws

    mu_p, mu_w = beta_rule(a_post, b_post, 34)
    qp_p, qp_w = beta_rule(up_post, vp_post, 34)
    qc_p, qc_w = beta_rule(uc_post, vc_post, 34)
    lp_pts, lp_wts = gamma_rule(r_post, al_post, 40)
    lc_pts, lc_wts = gamma_rule(s_post, be_post, 40)

    q_pairs = []
    for qc, wqc in zip(qc_p, qc_w):
        for mu, wmu in zip(mu_p, mu_w):
            om_mu = 1.0 - mu
            mu_qc = mu * qc
            for qp, wqp in zip(qp_p, qp_w):
                w = wqc * wmu * wqp
                if w > 1e-11:
                    q_pairs.append((om_mu * qp + mu_qc, qc, w))

    exp_sum = 0.0
    dert_sum = 0.0
    for lp, wlp in zip(lp_pts, lp_wts):
        for lc, wlc in zip(lc_pts, lc_wts):
            w_lam = wlp * wlc
            if w_lam < 1e-15:
                continue
            s_exp = 0.0
            s_dert = 0.0
            for q_eff, qc, wq in q_pairs:
                eta = lp * q_eff + lc * qc
                s_exp += wq * (-math.expm1(-eta * horizon) / eta)
                s_dert += wq / (eta + delta)
            exp_sum += w_lam * lp * s_exp
            dert_sum += w_lam * lp * s_dert
    return exp_sum, dert_sum


# =============================================================================
# MBG/NBD (this crate's definition) Route A & Route B
# =============================================================================

def route_a_mbgnbd(params: dict, h: dict, horizon: float, delta: float) -> dict:
    r, alpha, u_p, v_p = params["r"], params["alpha"], params["u_p"], params["v_p"]
    x = h["repeat_purchases"]
    tx = h["last_repeat_age"]
    T = h["observed_age"]

    log_gamma_pref = r * math.log(alpha) + math.lgamma(r + x) - math.lgamma(r)
    log_alive = (
        log_gamma_pref
        + log_beta(u_p, v_p + x + 1)
        - log_beta(u_p, v_p)
        - (r + x) * math.log(alpha + T)
    )
    log_dead = (
        log_gamma_pref
        + log_beta(u_p + 1, v_p + x)
        - log_beta(u_p, v_p)
        - (r + x) * math.log(alpha + tx)
    )
    m_max = max(log_alive, log_dead)
    ll = m_max + math.log(math.exp(log_alive - m_max) + math.exp(log_dead - m_max))
    p_alive = math.exp(log_alive - ll)

    # Conditional on active at T: lambda ~ Gamma(r+x, alpha+T), p ~ Beta(u_p, v_p+x+1)
    # E[X(t) | active] = E_{lambda, p}[ lambda * (1 - exp(-lambda*p*t)) / (lambda*p) ]
    #                  = E_p[ (1/p) * (1 - ((alpha+T)/(alpha+T+p*t))^(r+x)) ]
    r_post = r + x
    al_post = alpha + T
    vp_post = v_p + x + 1

    # Smooth substitution p = t^(1/u_p) eliminates the p^(u_p - 1) singularity when u_p < 1:
    #   Beta(u_p, v) density dp = (1 / (u_p * B(u_p, v))) * (1 - t^(1/u_p))^(v - 1) dt
    inv_up = 1.0 / u_p
    log_c_post = -math.log(u_p) - log_beta(u_p, vp_post)
    log_c_prior = -math.log(u_p) - log_beta(u_p, v_p)

    def exp_integrand_t(t: float) -> float:
        p = t ** inv_up
        w = math.exp(log_c_post + (vp_post - 1.0) * math.log1p(-p))
        if p == 0.0:
            return w * (r_post * horizon / al_post)
        x_rat = p * horizon / al_post
        if x_rat < 1e-12:
            return w * (r_post * horizon / al_post) * (1.0 - 0.5 * (r_post + 1.0) * x_rat)
        return w * (-math.expm1(-r_post * math.log1p(x_rat))) / p

    exp_active = integrate_01(exp_integrand_t, panels=8, gl_x=GL64_X, gl_w=GL64_W)

    # Conditional survival to T + horizon given active at T:
    #   S(horizon | active) = E_{p ~ Beta(u_p, vp_post)}[ (al_post / (al_post + p * horizon))^r_post ]
    def surv_integrand_t(t: float) -> float:
        p = t ** inv_up
        w = math.exp(log_c_post + (vp_post - 1.0) * math.log1p(-p))
        return w * ((al_post / (al_post + p * horizon)) ** r_post)

    surv_active = integrate_01(surv_integrand_t, panels=8, gl_x=GL64_X, gl_w=GL64_W)

    # DERT(delta | active) = E_{lambda, p}[ lambda / (lambda*p + delta) ]
    # = integral_0^inf exp(-delta*tau) * E_p[ (r+x)/(alpha+T) * ((alpha+T)/(alpha+T+p*tau))^(r+x+1) ] dtau
    def dert_integrand_tau(tau: float) -> float:
        def inner_t(t: float) -> float:
            p = t ** inv_up
            w = math.exp(log_c_post + (vp_post - 1.0) * math.log1p(-p))
            return w * ((al_post / (al_post + p * tau)) ** (r_post + 1.0))
        return math.exp(-delta * tau) * (r_post / al_post) * integrate_01(inner_t, panels=4, gl_x=GL48_X, gl_w=GL48_W)

    dert_active = integrate_0_inf(dert_integrand_tau, scale=1.0 / delta, panels=8)

    # Route B: direct latent integral over (lambda, p) for LL, p_alive, surv_active, and DERT!
    sc_l = max(0.5, (r + x) / (alpha + T))
    i_p_alive = integrate_01(
        lambda t: math.exp(log_c_prior + (v_p + x) * math.log1p(-(t ** inv_up))),
        panels=4,
    )
    i_p_dead = integrate_01(
        lambda t: math.exp(log_c_prior + (v_p + x - 1.0) * math.log1p(-(t ** inv_up))) * (t ** inv_up),
        panels=4,
    )
    i_l_alive = integrate_0_inf(
        lambda lam: math.exp(log_gamma_pdf(lam, r, alpha) + x * math.log(lam) - lam * T),
        scale=sc_l,
        panels=6,
    )
    i_l_dead = integrate_0_inf(
        lambda lam: math.exp(log_gamma_pdf(lam, r, alpha) + x * math.log(lam) - lam * tx),
        scale=max(0.5, (r + x) / (alpha + tx)),
        panels=6,
    )
    ll_b = math.log(i_p_alive * i_l_alive + i_p_dead * i_l_dead)
    p_alive_b = (i_p_alive * i_l_alive) / (i_p_alive * i_l_alive + i_p_dead * i_l_dead)
    assert abs(ll - ll_b) < 1e-10, f"MBG/NBD LL mismatch: {ll} vs {ll_b}"
    assert abs(p_alive - p_alive_b) < 1e-10, f"MBG/NBD p_alive mismatch: {p_alive} vs {p_alive_b}"

    # Direct 2D (lambda, p) integral for S(horizon | active) = E[exp(-lam * p * horizon)]
    surv_b = integrate_01(
        lambda t: math.exp(log_c_post + (vp_post - 1.0) * math.log1p(-(t ** inv_up)))
        * integrate_0_inf(
            lambda lam: math.exp(log_gamma_pdf(lam, r_post, al_post) - lam * (t ** inv_up) * horizon),
            scale=r_post / al_post,
            panels=6,
        ),
        panels=6,
        gl_x=GL48_X,
        gl_w=GL48_W,
    )
    assert abs(surv_active - surv_b) < 1e-9, f"MBG/NBD surv_active mismatch: {surv_active} vs {surv_b}"

    # Direct 2D (lambda, p) integral for DERT = E[lam / (lam*p + delta)]
    dert_b = integrate_01(
        lambda t: math.exp(log_c_post + (vp_post - 1.0) * math.log1p(-(t ** inv_up)))
        * integrate_0_inf(
            lambda lam: math.exp(log_gamma_pdf(lam, r_post, al_post))
            * (lam / (lam * (t ** inv_up) + delta)),
            scale=r_post / al_post,
            panels=6,
        ),
        panels=6,
        gl_x=GL48_X,
        gl_w=GL48_W,
    )
    assert abs(dert_active - dert_b) < 1e-9 * max(1.0, abs(dert_active)), (
        f"MBG/NBD DERT mismatch: {dert_active} vs {dert_b}"
    )

    return {
        "log_likelihood": ll,
        "p_alive": p_alive,
        "p_alive_at_horizon": p_alive * surv_active,
        "expected_purchases": p_alive * exp_active,
        "dert": p_alive * dert_active,
    }


def main() -> None:
    vk_params_list = [
        {
            "name": "moderate_complaints_regime",
            "r": 1.2,
            "alpha": 4.0,
            "u_p": 1.5,
            "v_p": 6.0,
            "a": 1.2,
            "b": 8.0,
            "s": 1.4,
            "beta": 10.0,
            "u_c": 3.0,
            "v_c": 2.5,
        },
        {
            "name": "high_complaint_hazard_regime",
            "r": 2.0,
            "alpha": 5.5,
            "u_p": 1.2,
            "v_p": 9.0,
            "a": 1.8,
            "b": 6.0,
            "s": 1.6,
            "beta": 8.0,
            "u_c": 4.5,
            "v_c": 1.5,
        },
    ]

    vk_histories = [
        {"name": "zero_repeat_no_complaint", "repeat_purchases": 0, "same_day_complaints": 0, "lagged_complaints": 0, "last_event_had_complaint": False, "last_event_age": 0.0, "observed_age": 12.0},
        {"name": "zero_repeat_initial_complaint", "repeat_purchases": 0, "same_day_complaints": 1, "lagged_complaints": 0, "last_event_had_complaint": True, "last_event_age": 0.0, "observed_age": 12.0},
        {"name": "repeat_buyer_no_complaints", "repeat_purchases": 4, "same_day_complaints": 0, "lagged_complaints": 0, "last_event_had_complaint": False, "last_event_age": 10.5, "observed_age": 12.0},
        {"name": "repeat_buyer_same_day_and_lagged_last_complaint", "repeat_purchases": 3, "same_day_complaints": 1, "lagged_complaints": 2, "last_event_had_complaint": True, "last_event_age": 9.0, "observed_age": 12.0},
        {"name": "repeat_buyer_early_complaint_recent_clean_purchase", "repeat_purchases": 5, "same_day_complaints": 1, "lagged_complaints": 1, "last_event_had_complaint": False, "last_event_age": 11.2, "observed_age": 12.0},
    ]

    vk_cases = []
    for pi, p in enumerate(vk_params_list):
        for hi, h in enumerate(vk_histories):
            horizon = 8.0 if hi % 2 == 0 else 13.0
            delta = 0.02 if pi == 0 else 0.05
            res_a = route_a_vk(p, h, horizon, delta)
            res_b = route_b_vk_latent(p, h, horizon, delta)
            assert abs(res_a["log_likelihood"] - res_b["log_likelihood"]) < 1e-10, (
                f"VK LL Route A/B mismatch on {p['name']}/{h['name']}: {res_a['log_likelihood']} vs {res_b['log_likelihood']}"
            )
            assert abs(res_a["p_alive"] - res_b["p_alive"]) < 1e-10, (
                f"VK p_alive Route A/B mismatch on {p['name']}/{h['name']}: {res_a['p_alive']} vs {res_b['p_alive']}"
            )
            # Also verify Route B 5D direct expectation across both regimes (clean & multi-complaint)
            if (pi == 0 and hi == 0) or (pi == 1 and hi == 3):
                exp_act_b, dert_act_b = route_b_vk_direct_dert_and_exp(p, h, horizon, delta)
                exp_b = res_b["p_alive"] * exp_act_b
                dert_b = res_b["p_alive"] * dert_act_b
                assert abs(res_a["expected_purchases"] - exp_b) < 2e-5, (
                    f"VK E[X] Route A/B mismatch on {p['name']}/{h['name']}: {res_a['expected_purchases']} vs {exp_b}"
                )
                assert abs(res_a["dert"] - dert_b) < 2e-5, (
                    f"VK DERT Route A/B mismatch on {p['name']}/{h['name']}: {res_a['dert']} vs {dert_b}"
                )
            vk_cases.append({
                "name": f"{p['name']}__{h['name']}",
                "params": {k: v for k, v in p.items() if k != "name"},
                "history": {k: v for k, v in h.items() if k != "name"},
                "horizon": horizon,
                "discount_rate": delta,
                "expected": res_a,
            })

    # Low-discount high-retention frequent-buyer Van Oest & Knox regime (sensitive to exp-sinh step size)
    vk_low_disc_p = {
        "name": "low_discount_high_retention_regime",
        "r": 8.0,
        "alpha": 1.0,
        "u_p": 1.0,
        "v_p": 80.0,
        "a": 1.2,
        "b": 12.0,
        "s": 1.0,
        "beta": 20.0,
        "u_c": 1.0,
        "v_c": 80.0,
    }
    vk_low_disc_h = {
        "name": "frequent_clean_buyer_short_obs",
        "repeat_purchases": 2,
        "same_day_complaints": 0,
        "lagged_complaints": 0,
        "last_event_had_complaint": False,
        "last_event_age": 0.4,
        "observed_age": 0.5,
    }
    res_ld_a = route_a_vk(vk_low_disc_p, vk_low_disc_h, 10.0, 0.0001)
    res_ld_b = route_b_vk_latent(vk_low_disc_p, vk_low_disc_h, 10.0, 0.0001)
    assert abs(res_ld_a["log_likelihood"] - res_ld_b["log_likelihood"]) < 1e-10
    assert abs(res_ld_a["p_alive"] - res_ld_b["p_alive"]) < 1e-10
    vk_cases.append({
        "name": f"{vk_low_disc_p['name']}__{vk_low_disc_h['name']}",
        "params": {k: v for k, v in vk_low_disc_p.items() if k != "name"},
        "history": {k: v for k, v in vk_low_disc_h.items() if k != "name"},
        "horizon": 10.0,
        "discount_rate": 0.0001,
        "expected": res_ld_a,
    })

    mbg_cases = []
    for p_name, mp in [
        ("standard_mbgnbd", {"r": 1.25, "alpha": 4.5, "u_p": 1.4, "v_p": 5.5}),
        ("high_retention_mbgnbd", {"r": 2.2, "alpha": 6.0, "u_p": 1.1, "v_p": 12.0}),
    ]:
        for h_name, x, tx, T, hor, del_ in [
            ("zero_repeat", 0, 0.0, 10.0, 6.0, 0.03),
            ("active_recent", 4, 9.2, 10.0, 12.0, 0.02),
            ("lapsed_buyer", 3, 2.5, 10.0, 12.0, 0.04),
            ("frequent_buyer", 8, 9.8, 10.0, 8.0, 0.05),
        ]:
            mh = {"repeat_purchases": x, "last_repeat_age": tx, "observed_age": T}
            res = route_a_mbgnbd(mp, mh, hor, del_)
            mbg_cases.append({
                "name": f"{p_name}__{h_name}",
                "params": mp,
                "history": mh,
                "horizon": hor,
                "discount_rate": del_,
                "expected": res,
            })

    # Small-shape high-retention MBG/NBD case (u_p = 0.1 < 0.8, long horizon z = 10 > 4)
    small_up_p = {"r": 1.0, "alpha": 2.0, "u_p": 0.1, "v_p": 1.5}
    small_up_h = {"repeat_purchases": 0, "last_repeat_age": 0.0, "observed_age": 3.0}
    mbg_cases.append({
        "name": "small_up_high_retention__long_horizon",
        "params": small_up_p,
        "history": small_up_h,
        "horizon": 50.0,
        "discount_rate": 0.02,
        "expected": route_a_mbgnbd(small_up_p, small_up_h, 50.0, 0.02),
    })

    body = {
        "schema_version": 1,
        "generator": "tools/reference/bgnbd_complaints/generate_keys.py",
        "method": "Two-route verification: composite Gauss-Legendre on closed-form BG/NBD-with-complaints & MBG/NBD expressions vs direct latent Gamma-Beta-Beta mixture integrals",
        "van_oest_knox_cases": vk_cases,
        "mbgnbd_cases": mbg_cases,
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {"payload_sha256": digest, **body}
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} (sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
