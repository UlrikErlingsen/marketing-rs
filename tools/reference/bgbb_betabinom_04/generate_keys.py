#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent 80-digit reference key generator for BG/BB and Beta-Binomial 0.4.0 upgrades.

Computes reference fixtures for:
  1. Small-discount BG/BB discounted expected residual transactions (DERT),
     Fader, Hardie and Shang (2010), "Customer-Base Analysis in a Discrete-Time
     Noncontractual Setting", Marketing Science 29(6), 1086-1108,
     DOI 10.1287/mksc.1100.0580, eq. (14) and Appendix A.7, eqs. (A12)-(A13),
     evaluated via Euler's Beta integral (NIST DLMF 15.6.1, 15.2.1, and 15.2.2)
     across small discounts from 1e-4 down to 1e-15, daily
     and hourly discount rates, integer and near-integer gamma, extreme shapes,
     and Beta-dropout limit models.
  2. BG/BB weighted cohorts for multi-start fits outside the narrow
     [0.02, 50]^4 box: every history (n, tx, x) weighted by its BG/BB
     probability at chosen parameters, and the weighted log likelihood at
     those parameters. The generator does not fit, and checks no gradient.
  3. Widened Beta-Binomial predictive log_pmf and pmf (Skellam 1948, not opened;
     Gelman et al. 2013) for concentrated posteriors such as
     Prior(1, 1) updated with 500 of 100,000 trials -> Posterior(501, 99501)
     across future trial counts 128, 129, 250, 500, 1000, 10000, and 100000.

Python's standard library only (`decimal.Decimal` at 160 working digits), with
80-digit keys written to `tests/fixtures/bgbb_betabinom_04_keys.json`. The two
routes below must agree to 1e-40, relative to the larger value or to 1 when
both are below 1:
  - Small-discount BG/BB DERT and its limit model:
      Route 1: 160-digit Stirling-Bernoulli ln Gamma, and for the integral the
               NIST DLMF 15.8.4 transformation to 1 - z for non-integer gamma
               with b*(1 - z) < 0.25, a closed form with a logarithm for gamma
               in {1, 2} and integer b, or 160-digit tanh-sinh quadrature
               otherwise.
      Route 2: 160-digit Spouge ln Gamma (a = 65) + 160-digit adaptive
               composite Gauss-Legendre quadrature in log-odds / log-u
               coordinates (with a 16-term series for the left tail).
  - BG/BB weighted cohorts: each history's log likelihood, and the weighted
    total, by Stirling-Bernoulli ln Beta and by Spouge ln Beta; the history
    probabilities must also sum to 1 within 1e-40. The weights are the route-1
    probabilities times a scale, rounded to binary64, so the chosen parameters
    are the maximum of the unrounded population and not exactly of the
    rounded weights.
  - Beta-Binomial predictive log_pmf: Route 1 by 160-digit Stirling-Bernoulli
    ln Gamma; Route 2 by exact integer products (`math.comb` and rising
    products) and a 160-digit logarithm for integer shapes, or 160-digit Spouge
    ln Gamma (a = 65) for other shapes. The pmf is the exponential of route 1.

Usage:
    python3 tools/reference/bgbb_betabinom_04/generate_keys.py
"""

from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_PATH = ROOT / "tests" / "fixtures" / "bgbb_betabinom_04_keys.json"

WORK_PREC = 160
OUT_DIGITS = 80
CROSS_TOL = Decimal("1e-40")


def dec_pi():
    """Machin formula for pi at the active Decimal precision."""
    def atan_inv(n):
        inv_n = Decimal(1) / Decimal(n)
        inv_n2 = inv_n * inv_n
        term = inv_n
        total = term
        k = 1
        while True:
            term = -term * inv_n2
            add = term / Decimal(2 * k + 1)
            if total + add == total:
                break
            total += add
            k += 1
        return total

    return Decimal(4) * (Decimal(4) * atan_inv(5) - atan_inv(239))


def dec_sin(x, pi_val):
    """High-precision sin(x) via range reduction and Taylor series."""
    two_pi = Decimal(2) * pi_val
    q = (x / two_pi).to_integral_value()
    y = x - q * two_pi
    term = y
    total = y
    y2 = y * y
    k = 1
    while True:
        term = -term * y2 / Decimal((2 * k) * (2 * k + 1))
        if total + term == total:
            break
        total += term
        k += 1
    return total


def bernoulli_even_rationals(max_k):
    """Exact even Bernoulli numbers B_{2k} as Fractions for k = 1..max_k."""
    n_max = 2 * max_k
    a = [Fraction(0)] * (n_max + 1)
    out = {}
    for m in range(n_max + 1):
        a[m] = Fraction(1, m + 1)
        for j in range(m, 0, -1):
            a[j - 1] = j * (a[j - 1] - a[j])
        if m >= 2 and m % 2 == 0:
            out[m // 2] = a[0]
    return out


BERNOULLI_2K = bernoulli_even_rationals(32)
STIRLING_FRACS = [
    BERNOULLI_2K[k] / Fraction(2 * k * (2 * k - 1)) for k in range(1, 33)
]


def ln_gamma_stirling(z, pi_val):
    """Route 1: 160-digit ln Gamma(z) via shift to z >= 60 + Stirling-Bernoulli."""
    shift = Decimal(0)
    x = z
    while x < Decimal(60):
        shift += x.ln()
        x += Decimal(1)
    inv_x = Decimal(1) / x
    inv_x2 = inv_x * inv_x
    p = inv_x
    rem = Decimal(0)
    for frac in STIRLING_FRACS:
        rem += (Decimal(frac.numerator) / Decimal(frac.denominator)) * p
        p *= inv_x2
    half = Decimal("0.5")
    ln_2pi = (Decimal(2) * pi_val).ln()
    return (x - half) * x.ln() - x + half * ln_2pi + rem - shift


def build_spouge_coeffs(a_int, pi_val):
    """Spouge coefficients c_0 .. c_{a-1} for Gamma(z + 1)."""
    a = Decimal(a_int)
    c = [(Decimal(2) * pi_val).sqrt()]
    fact = Decimal(1)
    sign = Decimal(1)
    for k in range(1, a_int):
        if k > 1:
            fact *= Decimal(k - 1)
        amk = a - Decimal(k)
        # amk^(k - 1/2) * exp(amk) / (k - 1)!
        power = amk.ln() * (Decimal(k) - Decimal("0.5")) + amk
        c.append(sign * power.exp() / fact)
        sign = -sign
    return c


def ln_gamma_spouge(z, a_int, coeffs):
    """Route 2: 160-digit ln Gamma(z) via Spouge's approximation (shift z >= 1)."""
    shift = Decimal(0)
    x = z
    while x < Decimal(1):
        shift += x.ln()
        x += Decimal(1)
    # Compute ln Gamma(x) = ln Gamma((x - 1) + 1)
    w = x - Decimal(1)
    a = Decimal(a_int)
    s = coeffs[0]
    for k in range(1, a_int):
        s += coeffs[k] / (w + Decimal(k))
    wa = w + a
    return (w + Decimal("0.5")) * wa.ln() - wa + s.ln() - shift


def ln_beta_stirling(a, b, pi_val):
    return ln_gamma_stirling(a, pi_val) + ln_gamma_stirling(b, pi_val) - ln_gamma_stirling(a + b, pi_val)


def ln_beta_spouge(a, b, a_int, coeffs):
    return (
        ln_gamma_spouge(a, a_int, coeffs)
        + ln_gamma_spouge(b, a_int, coeffs)
        - ln_gamma_spouge(a + b, a_int, coeffs)
    )


def dec_logadd(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a < b:
        a, b = b, a
    diff = b - a
    if diff < Decimal(-400):
        return a
    return a + (Decimal(1) + diff.exp()).ln()


def assert_close(label, r1, r2, tol=CROSS_TOL):
    scale = max(abs(r1), abs(r2), Decimal(1))
    diff = abs(r1 - r2)
    rel = diff / scale
    if rel > tol:
        raise AssertionError(
            f"Route mismatch for {label}: rel={rel:.3e}\n  r1={r1}\n  r2={r2}"
        )


def fmt80(val):
    """Format Decimal to 80 significant digits."""
    with localcontext() as ctx:
        ctx.prec = OUT_DIGITS
        return str(+val)


# ---------------------------------------------------------------------------
# High-precision 16-point Gauss-Legendre nodes/weights on [-1, 1] (computed at
# active Decimal precision via Newton-Raphson on P_16(x)).
# ---------------------------------------------------------------------------
def build_gauss_legendre(n_pts, pi_val):
    """Compute n_pts Gauss-Legendre nodes and weights on [-1, 1] at active precision."""
    nodes = []
    weights = []
    half_n = (n_pts + 1) // 2
    for i in range(1, half_n + 1):
        # Asymptotic initial guess cos(pi * (i - 1/4) / (n + 1/2))
        theta = float(pi_val) * (i - 0.25) / (n_pts + 0.5)
        x = Decimal(repr(math.cos(theta)))
        for _ in range(30):
            p0 = Decimal(1)
            p1 = x
            for k in range(2, n_pts + 1):
                pk = (Decimal(2 * k - 1) * x * p1 - Decimal(k - 1) * p0) / Decimal(k)
                p0, p1 = p1, pk
            dp = Decimal(n_pts) * (x * p1 - p0) / (x * x - Decimal(1))
            dx = p1 / dp
            x -= dx
            if abs(dx) < Decimal("1e-150"):
                break
        w = Decimal(2) / ((Decimal(1) - x * x) * dp * dp)
        nodes.append(x)
        weights.append(w)
        if i != n_pts + 1 - i:
            nodes.append(-x)
            weights.append(w)
    return list(zip(nodes, weights))


# ---------------------------------------------------------------------------
# Section 1: Small-discount BG/BB DERT (two independent 160-digit routes)
# ---------------------------------------------------------------------------
def dert_integral_route_dlmf1584(gamma, b, d, pi_val):
    """Route 1A: NIST DLMF 15.8.4 linear transformation z -> 1 - z = d / (1 + d).

    Used for non-integer gamma and b * (1 - z) < 0.25:
      z * 2F1(1, b; b + gamma; z)
        = (b + gamma - 1) / (gamma - 1) * z * 2F1(1, b; 2 - gamma; 1 - z)
        + (pi / (sin(pi * gamma) * B(gamma, b))) * d^(gamma - 1) * (1 + d)^(b - 1)
    """
    one = Decimal(1)
    z = one / (one + d)
    omz = d / (one + d)
    # Series 2F1(1, b; 2 - gamma; 1 - z)
    term = one
    total = one
    k = 0
    while True:
        term = term * (b + Decimal(k)) / (Decimal(2) - gamma + Decimal(k)) * omz
        if total + term == total and abs(term) < Decimal("1e-150") * abs(total):
            break
        total += term
        k += 1
        if k > 2000:
            raise RuntimeError("DLMF 15.8.4 series did not converge")
    part1 = ((b + gamma - one) / (gamma - one)) * z * total
    ln_b = ln_beta_stirling(gamma, b, pi_val)
    sin_pg = dec_sin(pi_val * gamma, pi_val)
    # d^(gamma - 1) * (1 + d)^(b - 1) / B(gamma, b)
    ln_mag = (gamma - one) * d.ln() + (b - one) * (one + d).ln() - ln_b
    part2 = (pi_val / sin_pg) * ln_mag.exp()
    return part1 + part2


def dert_integral_route_exact_integer_gamma(gamma_int, b_int, d):
    """Route 1B: closed form for integer gamma in {1, 2} and integer b >= 2, at 160 digits.

    For gamma = 1:
      (1 / B(1, b)) * int_0^1 (1 - u)^(b - 1) / (d + u) du
        = b * ( (1 + d)^(b - 1) * ln((1 + d) / d) - sum_{j=0}^{b-2} (1 + d)^(b - 2 - j) / (j + 1) )
    For gamma = 2:
      u / (d + u) = 1 - d / (d + u), so
      (1 / B(2, b)) * int_0^1 u (1 - u)^(b - 1) / (d + u) du
        = b * (b + 1) * ( 1 / b - d * (int_0^1 (1 - u)^(b - 1) / (d + u) du) )
        = (b + 1) * (1 - d * J(1, b, d))
    """
    one = Decimal(1)
    w = one + d
    # Compute I1 = int_0^1 (1 - u)^(b - 1) / (d + u) du
    s = Decimal(0)
    w_pow = one
    # sum_{j=0}^{b-2} w^(b-2-j) / (j + 1) from j = b-2 down to 0
    for j in range(b_int - 2, -1, -1):
        s += w_pow / Decimal(j + 1)
        w_pow *= w
    i1 = w_pow * (w / d).ln() - s
    j1 = Decimal(b_int) * i1
    if gamma_int == 1:
        return j1
    if gamma_int == 2:
        return Decimal(b_int + 1) * (one - d * j1)
    raise ValueError(f"Unsupported integer gamma {gamma_int}")


def dert_integral_route_tanh_sinh(gamma, b, d, pi_val):
    """Route 1C: 160-digit double-exponential (tanh-sinh) quadrature on u in (0, 1)
    with log-substitution u = exp(-t) for tiny gamma or large b.
    """
    # Use substitution u = 1 / (1 + exp(-s)) integrated via trapezoidal rule in tau
    # with s = s_star + sinh(tau) (a different rule from Route 2's Gauss-Legendre).
    one = Decimal(1)
    tot = gamma + b
    qa = tot - one
    qb = one - gamma + tot * d
    qc = gamma * d
    disc = (qb * qb + Decimal(4) * qa * qc).sqrt()
    u_star = (Decimal(2) * qc / (qb + disc)) if qb >= 0 else ((-qb + disc) / (Decimal(2) * qa))
    s_star = (u_star / (one - u_star)).ln()
    ln_b = ln_beta_stirling(gamma, b, pi_val)
    ln_d = d.ln()

    # Left tail on [0, u0] with u0 = min(u_star/2, 1e-12 * min(d, 1/(b+1), 1))
    u_scale = min(d, one / (b + one), one)
    u0 = min(u_star / Decimal(2), Decimal("1e-12") * u_scale)
    s0 = (u0 / (one - u0)).ln()

    # 16-term Taylor expansion on [0, u0] -> error < (1e-12)^16 = 1e-192
    a_coef = [one]
    for k in range(1, 16):
        a_coef.append(a_coef[-1] * (-(b - one - Decimal(k - 1)) / Decimal(k)))
    tail_val = Decimal(0)
    u0_pow = one
    for m in range(16):
        cm = Decimal(0)
        inv_d_pow = one
        for j in range(m + 1):
            sign = one if j % 2 == 0 else -one
            cm += a_coef[m - j] * sign * inv_d_pow
            inv_d_pow /= d
        tail_val += cm * u0_pow / (gamma + Decimal(m))
        u0_pow *= u0
    tail_int = (gamma * u0.ln() - ln_d - ln_b).exp() * tail_val

    def eval_s(s):
        if s >= 0:
            em = (-s).exp()
            ln_u = -(one + em).ln()
            ln_1mu = -s - (one + em).ln()
        else:
            ep = s.exp()
            ln_u = s - (one + ep).ln()
            ln_1mu = -(one + ep).ln()
        ln_den = dec_logadd(ln_d, ln_u)
        lv = gamma * ln_u + b * ln_1mu - ln_den - ln_b
        if lv < Decimal(-360):
            return Decimal(0)
        return lv.exp()

    # Right bound where eval_s(s_hi) < 1e-145 * eval_s(s_star)
    peak = eval_s(s_star)
    step = one
    s_hi = s_star + step
    while eval_s(s_hi) > peak * Decimal("1e-145"):
        step *= Decimal(2)
        s_hi = s_star + step
    # Tanh-sinh on [s0, s_hi]: map [-1, 1] -> [s0, s_hi]
    # Split at s_star (and s_d if inside)
    pts = [s0, s_hi]
    if s0 < s_star < s_hi:
        pts.append(s_star)
    if d < one:
        s_d = (d / (one - d)).ln()
        if s0 < s_d < s_hi:
            pts.append(s_d)
    pts.sort()

    def ts_panel(a, b_end):
        mid = (a + b_end) / Decimal(2)
        half = (b_end - a) / Decimal(2)
        half_pi = pi_val / Decimal(2)
        # Adaptive halving of step h until consecutive refinements agree to 1e-70
        prev = None
        h = Decimal("0.25")
        for _ in range(7):
            s_acc = Decimal(0)
            # k = 0
            w0 = half_pi
            s_acc += w0 * eval_s(mid)
            k = 1
            while True:
                t = Decimal(k) * h
                et = t.exp()
                emt = one / et
                sh = (et - emt) / Decimal(2)
                ch = (et + emt) / Decimal(2)
                arg = half_pi * sh
                if arg > Decimal(360):
                    break
                ea = arg.exp()
                ema = one / ea
                # 1 - tanh(arg) = 2 / (ea^2 + 1)
                c_arg = (ea + ema) / Decimal(2)
                t_arg = (ea - ema) / (ea + ema)
                wt = half_pi * ch / (c_arg * c_arg)
                if wt < Decimal("1e-155"):
                    break
                # Avoid losing digits near +/-1: use 1 - |t_arg| = 2*ema / (ea + ema)
                om = Decimal(2) * ema / (ea + ema)
                x_hi = b_end - half * om
                x_lo = a + half * om
                v = wt * (eval_s(x_hi) + eval_s(x_lo))
                s_acc += v
                if v < s_acc * Decimal("1e-150") and k > 10:
                    break
                k += 1
            cur = half * h * s_acc
            if prev is not None and abs(cur - prev) <= Decimal("1e-65") * max(abs(cur), Decimal("1e-150")):
                return cur
            prev = cur
            h /= Decimal(2)
        return prev

    total = tail_int
    for i in range(len(pts) - 1):
        if pts[i + 1] > pts[i]:
            total += ts_panel(pts[i], pts[i + 1])
    return total


def dert_integral_route2_gl(gamma, b, d, gl_rule, spouge_a, spouge_coeffs):
    """Route 2: 160-digit Spouge ln Beta + composite 16-point Gauss-Legendre in s = logit(u)."""
    one = Decimal(1)
    tot = gamma + b
    qa = tot - one
    qb = one - gamma + tot * d
    qc = gamma * d
    disc = (qb * qb + Decimal(4) * qa * qc).sqrt()
    u_star = (Decimal(2) * qc / (qb + disc)) if qb >= 0 else ((-qb + disc) / (Decimal(2) * qa))
    s_star = (u_star / (one - u_star)).ln()
    ln_b = ln_beta_spouge(gamma, b, spouge_a, spouge_coeffs)
    ln_d = d.ln()

    u_scale = min(d, one / (b + one), one)
    u0 = min(u_star / Decimal(2), Decimal("1e-10") * u_scale)
    s0 = (u0 / (one - u0)).ln()

    # 16-term analytic left tail
    a_coef = [one]
    for k in range(1, 16):
        a_coef.append(a_coef[-1] * (-(b - one - Decimal(k - 1)) / Decimal(k)))
    tail_val = Decimal(0)
    u0_pow = one
    for m in range(16):
        cm = Decimal(0)
        inv_d_pow = one
        for j in range(m + 1):
            sign = one if j % 2 == 0 else -one
            cm += a_coef[m - j] * sign * inv_d_pow
            inv_d_pow /= d
        tail_val += cm * u0_pow / (gamma + Decimal(m))
        u0_pow *= u0
    tail_int = (gamma * u0.ln() - ln_d - ln_b).exp() * tail_val

    def eval_s(s):
        if s >= 0:
            em = (-s).exp()
            ln_u = -(one + em).ln()
            ln_1mu = -s - (one + em).ln()
        else:
            ep = s.exp()
            ln_u = s - (one + ep).ln()
            ln_1mu = -(one + ep).ln()
        ln_den = dec_logadd(ln_d, ln_u)
        lv = gamma * ln_u + b * ln_1mu - ln_den - ln_b
        if lv < Decimal(-360):
            return Decimal(0)
        return lv.exp()

    peak = eval_s(s_star)
    sigma = one / max(tot * u_star * (one - u_star), one).sqrt()
    step = max(sigma, Decimal("1e-4"))
    s_hi = s_star + step
    while eval_s(s_hi) > peak * Decimal("1e-145"):
        step *= Decimal(2)
        s_hi = s_star + step

    s_lo = s0
    if eval_s(s0) < peak * Decimal("1e-145") and tail_int < peak * sigma * Decimal("1e-145"):
        lo, hi = s0, s_star
        for _ in range(80):
            mid = (lo + hi) / Decimal(2)
            if eval_s(mid) < peak * Decimal("1e-145"):
                lo = mid
            else:
                hi = mid
        s_lo = lo
        tail_int = Decimal(0)

    def gl_panel(a, b_end):
        mid = (a + b_end) / Decimal(2)
        half = (b_end - a) / Decimal(2)
        acc = Decimal(0)
        for node, weight in gl_rule:
            acc += weight * eval_s(mid + half * node)
        return half * acc

    def adaptive_gl(a, b_end, whole, tol, depth):
        mid = (a + b_end) / Decimal(2)
        left = gl_panel(a, mid)
        right = gl_panel(mid, b_end)
        if abs((left + right) - whole) <= tol or depth <= 0:
            return left + right
        return adaptive_gl(a, mid, left, tol / Decimal(2), depth - 1) + adaptive_gl(
            mid, b_end, right, tol / Decimal(2), depth - 1
        )

    pts = [s_lo, s_hi]
    if s_lo < s_star < s_hi:
        pts.append(s_star)
    if d < one:
        s_d = (d / (one - d)).ln()
        if s_lo < s_d < s_hi:
            pts.append(s_d)
    pts.sort()

    # Estimate scale for tolerance
    est = tail_int
    panels = []
    for i in range(len(pts) - 1):
        if pts[i + 1] > pts[i]:
            v = gl_panel(pts[i], pts[i + 1])
            est += v
            panels.append((pts[i], pts[i + 1], v))
    tol = max(est, Decimal("1e-100")) * Decimal("1e-65")
    total = tail_int
    for a, b_end, v in panels:
        total += adaptive_gl(a, b_end, v, tol / Decimal(len(panels)), 16)
    return total


def bgbb_log_likelihood_dec(alpha, beta, gamma, delta, n, tx, x, ln_beta_fn):
    """160-digit BG/BB single-history log likelihood L(x, tx, n)."""
    base = ln_beta_fn(alpha, beta) + ln_beta_fn(gamma, delta)
    dn = Decimal(n)
    dx = Decimal(x)
    total = ln_beta_fn(alpha + dx, beta + Decimal(n - x)) + ln_beta_fn(gamma, delta + dn) - base
    for j in range(tx, n):
        dj = Decimal(j)
        term = (
            ln_beta_fn(alpha + dx, beta + Decimal(j - x))
            + ln_beta_fn(gamma + Decimal(1), delta + dj)
            - base
        )
        total = dec_logadd(total, term)
    return total


def bgbb_dert_both_routes(alpha, beta, gamma, delta, n, tx, x, d, pi_val, gl_rule, spouge_a, spouge_coeffs):
    """Compute BG/BB DERT by two independent 160-digit routes and cross-check."""
    b = delta + Decimal(n + 1)

    # Route 1: Stirling-Bernoulli ln Beta + DLMF 15.8.4 / integer closed form / tanh-sinh
    l1 = bgbb_log_likelihood_dec(
        alpha, beta, gamma, delta, n, tx, x, lambda u, v: ln_beta_stirling(u, v, pi_val)
    )
    log_lead1 = (
        ln_beta_stirling(alpha + Decimal(x + 1), beta + Decimal(n - x), pi_val)
        - ln_beta_stirling(alpha, beta, pi_val)
        + ln_beta_stirling(gamma, b, pi_val)
        - ln_beta_stirling(gamma, delta, pi_val)
        - l1
    )
    # Pick the Route 1 method for z * 2F1(1, b; b + gamma; z)
    gamma_is_int = gamma == gamma.to_integral_value() and gamma in (Decimal(1), Decimal(2))
    b_is_int = b == b.to_integral_value()
    if gamma_is_int and b_is_int and int(b) <= 500:
        j1 = dert_integral_route_exact_integer_gamma(int(gamma), int(b), d)
        route1_kind = "exact_integer_closed_form"
    elif not gamma_is_int and b * (d / (Decimal(1) + d)) < Decimal("0.25") and abs(gamma - gamma.to_integral_value()) > Decimal("1e-12"):
        j1 = dert_integral_route_dlmf1584(gamma, b, d, pi_val)
        route1_kind = "dlmf_15_8_4_linear_transform"
    else:
        j1 = dert_integral_route_tanh_sinh(gamma, b, d, pi_val)
        route1_kind = "tanh_sinh_double_exponential"
    dert1 = log_lead1.exp() * j1

    # Route 2: Spouge ln Beta + adaptive composite 16-pt Gauss-Legendre in log-odds
    l2 = bgbb_log_likelihood_dec(
        alpha, beta, gamma, delta, n, tx, x, lambda u, v: ln_beta_spouge(u, v, spouge_a, spouge_coeffs)
    )
    log_lead2 = (
        ln_beta_spouge(alpha + Decimal(x + 1), beta + Decimal(n - x), spouge_a, spouge_coeffs)
        - ln_beta_spouge(alpha, beta, spouge_a, spouge_coeffs)
        + ln_beta_spouge(gamma, b, spouge_a, spouge_coeffs)
        - ln_beta_spouge(gamma, delta, spouge_a, spouge_coeffs)
        - l2
    )
    j2 = dert_integral_route2_gl(gamma, b, d, gl_rule, spouge_a, spouge_coeffs)
    dert2 = log_lead2.exp() * j2

    return dert1, dert2, route1_kind


def limit_common_beta_dert_both_routes(p_common, gamma, delta, n, tx, x, d, pi_val, gl_rule, spouge_a, spouge_coeffs):
    """Compute DERT for LimitModel(Purchase::Common(p), Dropout::Beta(gamma, delta)) by two routes."""
    one = Decimal(1)
    b = delta + Decimal(n + 1)

    def eval_alive(ln_beta_fn):
        lp_stay = Decimal(x) * p_common.ln() + Decimal(n - x) * (one - p_common).ln()
        base = ln_beta_fn(gamma, delta)
        ln_stay_n = lp_stay + ln_beta_fn(gamma, delta + Decimal(n)) - base
        tot_ll = ln_stay_n
        for j in range(tx, n):
            lp_j = Decimal(x) * p_common.ln() + Decimal(j - x) * (one - p_common).ln()
            term = lp_j + ln_beta_fn(gamma + one, delta + Decimal(j)) - base
            tot_ll = dec_logadd(tot_ll, term)
        ln_step = (delta + Decimal(n)).ln() - (gamma + delta + Decimal(n)).ln()
        return (ln_stay_n + ln_step - tot_ll).exp()

    alive1 = eval_alive(lambda u, v: ln_beta_stirling(u, v, pi_val))
    alive2 = eval_alive(lambda u, v: ln_beta_spouge(u, v, spouge_a, spouge_coeffs))
    j1 = dert_integral_route_dlmf1584(gamma, b, d, pi_val)
    j2 = dert_integral_route2_gl(gamma, b, d, gl_rule, spouge_a, spouge_coeffs)
    return alive1 * p_common * j1, alive2 * p_common * j2


# ---------------------------------------------------------------------------
# Section 2: Multi-start BG/BB population-weighted cohorts
# ---------------------------------------------------------------------------
def build_exact_population_cohort(alpha, beta, gamma, delta, n, scale_weight, pi_val, spouge_a, spouge_coeffs):
    """Construct BG/BB population weights for all (n, tx, x) histories.

    By Gibbs' inequality (D_KL >= 0), (alpha, beta, gamma, delta) is the global
    MLE of the population with unrounded weights. The stored weights are
    rounded to binary64, which moves the maximum slightly; no gradient is checked.
    """
    rows = []
    total_ll_r1 = Decimal(0)
    total_ll_r2 = Decimal(0)
    prob_sum = Decimal(0)
    pairs = [(0, 0)] + [(tx, x) for tx in range(1, n + 1) for x in range(1, tx + 1)]
    for tx, x in pairs:
        comb = Decimal(math.comb(tx - 1, x - 1)) if x > 0 else Decimal(1)
        ll1 = bgbb_log_likelihood_dec(
            alpha, beta, gamma, delta, n, tx, x, lambda u, v: ln_beta_stirling(u, v, pi_val)
        )
        ll2 = bgbb_log_likelihood_dec(
            alpha, beta, gamma, delta, n, tx, x, lambda u, v: ln_beta_spouge(u, v, spouge_a, spouge_coeffs)
        )
        assert_close(f"cohort_ll_{n}_{tx}_{x}", ll1, ll2)
        p1 = comb * ll1.exp()
        prob_sum += p1
        # Store the binary64 weight that Rust reads; the Python total uses its shortest decimal spelling
        w_f64 = float(scale_weight * p1)
        w_dec = Decimal(repr(w_f64))
        total_ll_r1 += w_dec * ll1
        total_ll_r2 += w_dec * ll2
        rows.append({"n": n, "tx": tx, "x": x, "weight": w_f64})
    assert_close("cohort_prob_sum", prob_sum, Decimal(1))
    assert_close("cohort_total_ll", total_ll_r1, total_ll_r2)
    return rows, total_ll_r1


# ---------------------------------------------------------------------------
# Section 3: Beta-Binomial widened predictive log_pmf / pmf (two routes)
# ---------------------------------------------------------------------------
def beta_binomial_log_pmf_route1(a, b, n, k, pi_val):
    """Route 1: 160-digit Stirling-Bernoulli ln Gamma."""
    m = n - k
    return (
        ln_gamma_stirling(Decimal(n + 1), pi_val)
        - ln_gamma_stirling(Decimal(k + 1), pi_val)
        - ln_gamma_stirling(Decimal(m + 1), pi_val)
        + ln_gamma_stirling(a + Decimal(k), pi_val)
        + ln_gamma_stirling(b + Decimal(m), pi_val)
        - ln_gamma_stirling(a + b + Decimal(n), pi_val)
        - ln_gamma_stirling(a, pi_val)
        - ln_gamma_stirling(b, pi_val)
        + ln_gamma_stirling(a + b, pi_val)
    )


def beta_binomial_log_pmf_route2_rational(a_int, b_int, n, k):
    """Route 2A: exact integer products for integer Beta shapes, then a 160-digit logarithm."""
    m = n - k
    # P(X = k) = C(n, k) * [prod_{j=0}^{k-1} (a + j)] * [prod_{j=0}^{m-1} (b + j)]
    #            / [prod_{j=0}^{n-1} (a + b + j)]
    # Evaluate via exact integer factorials / rising products using math.prod in log-free integers
    # Wait: for large n (e.g. 100,000) build numerator/denominator via binary-splitting product!
    def range_prod(lo, hi):
        if lo > hi:
            return 1
        if lo == hi:
            return lo
        mid = (lo + hi) // 2
        return range_prod(lo, mid) * range_prod(mid + 1, hi)

    num = math.comb(n, k) * range_prod(a_int, a_int + k - 1) * range_prod(b_int, b_int + m - 1)
    den = range_prod(a_int + b_int, a_int + b_int + n - 1)
    # Convert exact integer ratio num / den to 160-digit Decimal without losing precision
    # using ln(num) - ln(den) via Decimal scaling by 2^shift!
    def exact_int_ln(val):
        bl = val.bit_length()
        if bl <= 400:
            return Decimal(val).ln()
        # Scale val into [2^399, 2^400) -> exact bit shift + exact Decimal
        shift = bl - 400
        # val = (val / 2^shift) * 2^shift; keep 400 top bits + fractional remainder in 160 digits
        # To preserve 160 decimal digits (~532 bits), keep 600 top bits!
        keep = 600
        if bl <= keep:
            return Decimal(val).ln()
        sh = bl - keep
        # Exact rational top = val / 2^sh with >180 digits precision
        top_int = val >> sh
        rem_int = val - (top_int << sh)
        # Convert rem / 2^sh at 160-digit precision
        ln2 = Decimal(2).ln()
        # Use str/Decimal for top_int (~180 digits) plus leading bits of rem
        extra = 60
        if sh >= extra:
            frac = Decimal(rem_int >> (sh - extra)) / Decimal(1 << extra)
        else:
            frac = Decimal(rem_int) / Decimal(1 << sh)
        return (Decimal(top_int) + frac).ln() + Decimal(sh) * ln2

    return exact_int_ln(num) - exact_int_ln(den)


def beta_binomial_log_pmf_route2_spouge(a, b, n, k, spouge_a, spouge_coeffs):
    """Route 2B: 160-digit Spouge ln Gamma for non-integer shapes."""
    m = n - k
    return (
        ln_gamma_spouge(Decimal(n + 1), spouge_a, spouge_coeffs)
        - ln_gamma_spouge(Decimal(k + 1), spouge_a, spouge_coeffs)
        - ln_gamma_spouge(Decimal(m + 1), spouge_a, spouge_coeffs)
        + ln_gamma_spouge(a + Decimal(k), spouge_a, spouge_coeffs)
        + ln_gamma_spouge(b + Decimal(m), spouge_a, spouge_coeffs)
        - ln_gamma_spouge(a + b + Decimal(n), spouge_a, spouge_coeffs)
        - ln_gamma_spouge(a, spouge_a, spouge_coeffs)
        - ln_gamma_spouge(b, spouge_a, spouge_coeffs)
        + ln_gamma_spouge(a + b, spouge_a, spouge_coeffs)
    )


def main():
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        pi_val = dec_pi()
        spouge_a = 65
        spouge_coeffs = build_spouge_coeffs(spouge_a, pi_val)
        gl_rule = build_gauss_legendre(16, pi_val)

        # ------------------------------------------------------------------
        # 1. Small-discount BG/BB cases
        # ------------------------------------------------------------------
        dert_specs = [
            # Use the parameters from our example in src/bgbb.rs to check discounts
            # around the former 2.4e-5 refusal threshold and down to 1e-12.
            ("readme_d_2p5e5", "1.8", "2.4", "1.2", "4.1", 8, 5, 3, "2.5e-5"),
            ("readme_d_2p4e5", "1.8", "2.4", "1.2", "4.1", 8, 5, 3, "2.4e-5"),
            ("readme_d_1e5", "1.8", "2.4", "1.2", "4.1", 8, 5, 3, "1e-5"),
            ("readme_d_1e6", "1.8", "2.4", "1.2", "4.1", 8, 5, 3, "1e-6"),
            ("readme_d_1e8", "1.8", "2.4", "1.2", "4.1", 8, 5, 3, "1e-8"),
            ("readme_d_1e12", "1.8", "2.4", "1.2", "4.1", 8, 5, 3, "1e-12"),
            # Daily 1% annual rate & hourly 10% annual rate on low-dropout 365-day history
            ("daily_1pct_low_dropout", "1.2", "4.0", "0.5", "3.0", 365, 180, 25, "2.7261552008994167e-5"),
            ("hourly_10pct_low_dropout", "1.2", "4.0", "0.5", "3.0", 365, 180, 25, "1.0880216717464587e-5"),
            ("daily_tiny_d_1e8", "1.2", "4.0", "0.5", "3.0", 365, 180, 25, "1e-8"),
            # Exact integer gamma = 1 and gamma = 2 (where DLMF 15.8.4 has poles)
            ("integer_gamma_1_d_1e6", "1.5", "2.5", "1.0", "3.0", 6, 4, 2, "1e-6"),
            ("integer_gamma_2_d_1e6", "1.5", "2.5", "2.0", "3.0", 6, 4, 2, "1e-6"),
            # Near-integer gamma = 1 + 1e-7
            ("near_integer_gamma_d_1e6", "1.5", "2.5", "1.0000001", "3.0", 6, 4, 2, "1e-6"),
            # Zero-purchase history at small discount
            ("zero_purchases_d_1e6", "1.8", "2.4", "1.2", "4.1", 10, 0, 0, "1e-6"),
            # Extreme tiny gamma & large delta (formerly refused in bgbb_discounted.rs)
            ("tiny_gamma_large_delta_d_1e7", "1.2", "0.75", "1e-6", "1e6", 6, 4, 2, "1e-7"),
            # Large concentrated gamma and delta
            ("concentrated_500_500_d_1e8", "2.0", "3.0", "500.0", "500.0", 12, 8, 4, "1e-8"),
            # Regression keys: near-subnormal log_lead with small gamma (log-space combination required)
            ("subnormal_lead_n330_g1e11_d1e4", "1000.0", "1.0", "1e-11", "10.0", 330, 0, 0, "1e-4"),
            ("subnormal_lead_n340_g1e11_d1e4", "1000.0", "1.0", "1e-11", "10.0", 340, 0, 0, "1e-4"),
            ("subnormal_lead_n350_g1e6_d1e9", "1000.0", "1.0", "1e-6", "10.0", 350, 0, 0, "1e-9"),
            # Regression keys: v_star rounding to 1.0 when u_star <= 0.5 * eps (no refusal hole)
            ("vstar_one_g0p2_d1e15", "1.8", "2.4", "0.2", "10.0", 8, 5, 3, "1e-15"),
            ("vstar_one_g0p1_d1e15", "1.8", "2.4", "0.1", "10.0", 8, 5, 3, "1e-15"),
            ("vstar_one_g0p05_d1e15", "1.8", "2.4", "0.05", "10.0", 8, 5, 3, "1e-15"),
            ("vstar_one_g1e12_d1e6", "1.8", "2.4", "1e-12", "10.0", 8, 5, 3, "1e-6"),
            ("vstar_one_g1e6_delta1e6_d1e12", "1.8", "2.4", "1e-6", "1e-6", 8, 5, 3, "1e-12"),
        ]
        bgbb_discounted_keys = []
        for cid, a_s, b_s, g_s, d_s, n, tx, x, disc_s in dert_specs:
            a, b, g, de, disc = Decimal(a_s), Decimal(b_s), Decimal(g_s), Decimal(d_s), Decimal(disc_s)
            r1, r2, route1_kind = bgbb_dert_both_routes(
                a, b, g, de, n, tx, x, disc, pi_val, gl_rule, spouge_a, spouge_coeffs
            )
            assert_close(cid, r1, r2)
            bgbb_discounted_keys.append({
                "id": cid,
                "parameters": {"alpha": float(a_s), "beta": float(b_s), "gamma": float(g_s), "delta": float(d_s)},
                "history": {"opportunities": n, "last_repeat_opportunity": tx, "repeat_purchases": x},
                "rate_per_period": float(disc_s),
                "value": fmt80(r1),
                "route1": route1_kind,
                "route2": "spouge_adaptive_gl16",
            })

        # Limit-model Beta-dropout small-discount keys (Purchase::Common + Dropout::Beta)
        limit_dert_specs = [
            ("limit_common_beta_d_1e5", "0.4", "1.2", "4.1", 8, 5, 3, "1e-5"),
            ("limit_common_beta_d_1e8", "0.4", "1.2", "4.1", 8, 5, 3, "1e-8"),
            ("limit_common_beta_subnormal_lead", "0.8", "1e-11", "10.0", 450, 0, 0, "1e-4"),
            ("limit_common_beta_vstar_one", "0.4", "0.2", "10.0", 8, 5, 3, "1e-15"),
        ]
        bgbb_limit_discounted_keys = []
        for cid, p_s, g_s, d_s, n, tx, x, disc_s in limit_dert_specs:
            r1, r2 = limit_common_beta_dert_both_routes(
                Decimal(p_s), Decimal(g_s), Decimal(d_s), n, tx, x, Decimal(disc_s),
                pi_val, gl_rule, spouge_a, spouge_coeffs,
            )
            assert_close(cid, r1, r2)
            bgbb_limit_discounted_keys.append({
                "id": cid,
                "purchase_common_p": float(p_s),
                "dropout_beta": {"gamma": float(g_s), "delta": float(d_s)},
                "history": {"opportunities": n, "last_repeat_opportunity": tx, "repeat_purchases": x},
                "rate_per_period": float(disc_s),
                "value": fmt80(r1),
            })

        # ------------------------------------------------------------------
        # 2. Multi-start BG/BB population-weighted cohorts
        # ------------------------------------------------------------------
        cohort_specs = [
            # All 4 shapes below 0.05 (outside [0.02, 50]^4)
            ("small_shapes_outside_narrow_box", "0.015", "0.03", "0.012", "0.04", 8, Decimal(10000)),
            # All 4 shapes above 40 (outside [0.02, 50]^4)
            ("large_shapes_outside_narrow_box", "60.0", "120.0", "45.0", "180.0", 8, Decimal(10000)),
            # Asymmetric extreme heterogeneity (tiny purchase alpha, large beta, small dropout)
            ("asymmetric_extreme_shapes", "0.04", "40.0", "0.03", "60.0", 8, Decimal(10000)),
            # Interior well-identified benchmark
            ("interior_benchmark_n10", "1.35", "2.15", "0.85", "3.40", 10, Decimal(5000)),
        ]
        bgbb_multistart_keys = []
        for cid, a_s, b_s, g_s, d_s, n, scale_w in cohort_specs:
            a, b, g, de = Decimal(a_s), Decimal(b_s), Decimal(g_s), Decimal(d_s)
            rows, total_ll = build_exact_population_cohort(
                a, b, g, de, n, scale_w, pi_val, spouge_a, spouge_coeffs
            )
            bgbb_multistart_keys.append({
                "id": cid,
                "true_parameters": {"alpha": float(a_s), "beta": float(b_s), "gamma": float(g_s), "delta": float(d_s)},
                "total_log_likelihood": fmt80(total_ll),
                "histories": rows,
            })

        # ------------------------------------------------------------------
        # 3. Widened Beta-Binomial predictive log_pmf / pmf keys
        # ------------------------------------------------------------------
        bb_specs = [
            # Prior(1, 1) updated with 500 of 100,000 -> Posterior(501, 99501)
            ("post_501_99501_n128_k0", "1", "1", 500, 100_000, 128, 0),
            ("post_501_99501_n129_k0", "1", "1", 500, 100_000, 129, 0),
            ("post_501_99501_n129_k1", "1", "1", 500, 100_000, 129, 1),
            ("post_501_99501_n129_k5", "1", "1", 500, 100_000, 129, 5),
            ("post_501_99501_n129_k129", "1", "1", 500, 100_000, 129, 129),
            ("post_501_99501_n250_k0", "1", "1", 500, 100_000, 250, 0),
            ("post_501_99501_n250_k1", "1", "1", 500, 100_000, 250, 1),
            ("post_501_99501_n500_k2", "1", "1", 500, 100_000, 500, 2),
            ("post_501_99501_n500_k10", "1", "1", 500, 100_000, 500, 10),
            ("post_501_99501_n1000_k0", "1", "1", 500, 100_000, 1_000, 0),
            ("post_501_99501_n1000_k5", "1", "1", 500, 100_000, 1_000, 5),
            ("post_501_99501_n1000_k25", "1", "1", 500, 100_000, 1_000, 25),
            ("post_501_99501_n10000_k50", "1", "1", 500, 100_000, 10_000, 50),
            ("post_501_99501_n100000_k500", "1", "1", 500, 100_000, 100_000, 500),
            # Symmetric concentrated posterior (2000, 2000)
            ("sym_2000_2000_n500_k250", "2000", "2000", 0, 0, 500, 250),
            ("sym_2000_2000_n1000_k500", "2000", "2000", 0, 0, 1_000, 500),
            # Non-integer concentrated posterior (10.5, 50000.5)
            ("nonint_10p5_50000p5_n200_k0", "0.5", "0.5", 10, 50_010, 200, 0),
            ("nonint_10p5_50000p5_n1000_k1", "0.5", "0.5", 10, 50_010, 1_000, 1),
            # Small-shape huge-n check (ensures count-paired path remains intact)
            ("small_shape_large_n", "0.5", "2.5", 0, 0, 1_000_000, 250_000),
        ]
        bb_keys = []
        for cid, pa_s, pb_s, obs_s, obs_n, fut_n, fut_k in bb_specs:
            a = Decimal(pa_s) + Decimal(obs_s)
            b = Decimal(pb_s) + Decimal(obs_n - obs_s)
            lp1 = beta_binomial_log_pmf_route1(a, b, fut_n, fut_k, pi_val)
            if a == a.to_integral_value() and b == b.to_integral_value() and fut_n <= 100_000:
                lp2 = beta_binomial_log_pmf_route2_rational(int(a), int(b), fut_n, fut_k)
                r2_kind = "exact_integer_rational"
            else:
                lp2 = beta_binomial_log_pmf_route2_spouge(a, b, fut_n, fut_k, spouge_a, spouge_coeffs)
                r2_kind = "spouge_ln_gamma"
            assert_close(cid, lp1, lp2)
            pmf_val = lp1.exp()
            bb_keys.append({
                "id": cid,
                "prior_alpha": float(pa_s),
                "prior_beta": float(pb_s),
                "observed_successes": obs_s,
                "observed_trials": obs_n,
                "future_trials": fut_n,
                "future_successes": fut_k,
                "log_pmf": fmt80(lp1),
                "pmf": fmt80(pmf_val),
                "route1": "stirling_bernoulli",
                "route2": r2_kind,
            })

    payload = {
        "schema_version": 1,
        "working_digits": WORK_PREC,
        "output_digits": OUT_DIGITS,
        "cross_check_tolerance": str(CROSS_TOL),
        "bgbb_discounted_small": bgbb_discounted_keys,
        "bgbb_limit_discounted_small": bgbb_limit_discounted_keys,
        "bgbb_multistart_cohorts": bgbb_multistart_keys,
        "beta_binomial_widened": bb_keys,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUTPUT_PATH} ("
        f"{len(bgbb_discounted_keys)} BG/BB small-discount, "
        f"{len(bgbb_limit_discounted_keys)} BG/BB limit-discount, "
        f"{len(bgbb_multistart_keys)} BG/BB multi-start cohorts, "
        f"{len(bb_keys)} Beta-Binomial widened keys; all dual-route cross-checks < 1e-40)."
    )


if __name__ == "__main__":
    main()
