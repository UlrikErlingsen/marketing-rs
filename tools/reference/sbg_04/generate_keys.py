#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent 80-digit reference key generator for sBG 0.4.0 upgrades.

Computes reference fixtures for:
  1. Long-horizon O(1) survival S(t) = B(alpha, beta + t) / B(alpha, beta) and
     duration probability P(T = t) = S(t - 1) * alpha / (alpha + beta + t - 1)
     from Fader and Hardie (2007), "How to Project Customer Retention",
     Journal of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074,
     and Fader and Hardie (2010), evaluated on synthetic parameter pairs
     for t up to u32::MAX (4,294,967,295).
  2. Boundary likelihood-ratio test p-values under the 50:50 mixture
     0.5 * chi^2(0) + 0.5 * chi^2(1) (Self & Liang 1987, Case 5, p. 608).
  3. Mean-and-polarization parameterization (mean_churn, polarization)
     conversions, log-likelihoods, and boundary-capable maximum-likelihood fits
     (including constant-churn cohorts at polarization == 0 and mild-heterogeneity
     cohorts whose beta shapes exceed exp(12)).

Python's standard-library `decimal.Decimal` at 160 working digits and
`fractions.Fraction`. The routes below must agree to 1e-40, relative to the
larger value (and to at least 1 for the boundary log likelihoods), before
writing `tests/fixtures/sbg_04_keys.json`:
  - Survival S(t) and ln S(t):
      Route 1: 160-digit Stirling-Bernoulli ln Gamma (shift threshold 60, B_2..B_64).
      Route 2: Exact rational product for t <= 2000; 160-digit Spouge ln Gamma
               (parameter a = 65) for t > 2000.
    The duration probability is the route-1 S(t - 1), itself checked against
    route 2, times alpha / (alpha + beta + t - 1): one multiplication.
  - Boundary LRT p-value (0.5 * erfc(sqrt(stat / 2))):
      Route 1: 160-digit alternating power series for erf(z) (z < 10) and
               Poincare asymptotic expansion (z >= 10).
      Route 2: 160-digit positive-term exp(-z^2) series (z < 1.5) and Laplace
               continued fraction (z >= 1.5).
    At a statistic of zero both are set to 1 without either series.
  - Cohort fits:
      Interior cohorts: 160-digit 2D Newton-Raphson directly in
      (mean_churn, polarization) against 160-digit 2D Newton-Raphson in
      (ln alpha, ln beta), mapped to (mean_churn, polarization); alpha and beta
      are recorded from the second. Two-period cohorts: two exact rational
      closed forms. Constant-churn boundary cohorts: the geometric log
      likelihood in closed form against the general log likelihood at
      polarization 0; the mean churn is one ratio.
    The fitted log likelihood, the geometric log likelihood and the LRT
    statistic of the interior and two-period cohorts are computed once.

Usage:
    python3 tools/reference/sbg_04/generate_keys.py
"""

from decimal import Decimal, localcontext
from fractions import Fraction
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_PATH = ROOT / "tests" / "fixtures" / "sbg_04_keys.json"

WORK_PREC = 160
OUT_DIGITS = 80
CROSS_TOL = Decimal("1e-40")


def dec_pi():
    """Chudnovsky-like Machin formula for pi to current Decimal precision."""
    # pi / 4 = 4 * atan(1/5) - atan(1/239)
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


def bernoulli_even_rationals(max_k):
    """Exact Bernoulli numbers B_{2k} as Fractions for k = 1..max_k."""
    # Akiyama-Tanigawa algorithm for B_n (n = 0..2*max_k)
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


# Precompute Bernoulli ratios B_{2k} / (2k * (2k - 1)) as exact Fractions
BERNOULLI_2K = bernoulli_even_rationals(32)
STIRLING_FRACS = [
    BERNOULLI_2K[k] / Fraction(2 * k * (2 * k - 1)) for k in range(1, 33)
]


def ln_gamma_stirling(z, pi_val):
    """Route 1: 160-digit ln Gamma(z) via recurrence shift to z >= 60 + Stirling."""
    shift = Decimal(0)
    x = z
    while x < Decimal(60):
        shift += x.ln()
        x += Decimal(1)
    # Stirling series: (x - 1/2) ln(x) - x + 1/2 ln(2 pi) + sum c_k / x^{2k - 1}
    inv_x = Decimal(1) / x
    inv_x2 = inv_x * inv_x
    p = inv_x
    rem = Decimal(0)
    for frac in STIRLING_FRACS:
        term = (Decimal(frac.numerator) / Decimal(frac.denominator)) * p
        rem += term
        p *= inv_x2
    half = Decimal("0.5")
    ln_2pi = (Decimal(2) * pi_val).ln()
    return (x - half) * x.ln() - x + half * ln_2pi + rem - shift


def build_spouge_coeffs(a_int, pi_val):
    """Spouge coefficients c_0 .. c_{a-1} for Gamma(z + 1)."""
    c = [(Decimal(2) * pi_val).sqrt()]
    fact = Decimal(1)
    for k in range(1, a_int):
        # c_k = (-1)^{k-1} / (k-1)! * (a - k)^{k - 1/2} * exp(a - k)
        if k > 1:
            fact *= Decimal(k - 1)
        base = Decimal(a_int - k)
        val = (base ** (k - 1)) * base.sqrt() * base.exp() / fact
        if (k - 1) % 2 == 1:
            val = -val
        c.append(val)
    return c


def ln_gamma_spouge(z, a_int, spouge_c):
    """Route 2: 160-digit ln Gamma(z) via Spouge's formula (independent of Bernoulli)."""
    # Gamma(z) = Gamma(z + 1) / z
    # Shift z up if very small so z + k never loses precision
    shift = Decimal(0)
    x = z
    while x < Decimal(5):
        shift += x.ln()
        x += Decimal(1)
    # Gamma(x) = (x - 1 + a)^(x - 1/2) * exp(-(x - 1 + a)) * (c_0 + sum_{k=1}^{a-1} c_k / (x - 1 + k))
    xm1 = x - Decimal(1)
    s = spouge_c[0]
    for k in range(1, a_int):
        s += spouge_c[k] / (xm1 + Decimal(k))
    base = xm1 + Decimal(a_int)
    return (x - Decimal("0.5")) * base.ln() - base + s.ln() - shift


def exact_survival_rational(alpha_f, beta_f, period):
    """Exact Fraction product S(period) = prod_{k=0}^{period-1} (beta + k)/(alpha + beta + k)."""
    a = Fraction(alpha_f)
    b = Fraction(beta_f)
    ab = a + b
    prod = Fraction(1, 1)
    for k in range(period):
        prod *= (b + k) / (ab + k)
    return Decimal(prod.numerator) / Decimal(prod.denominator)


def survival_route1(alpha_d, beta_d, period, pi_val):
    t = Decimal(period)
    lns = (
        ln_gamma_stirling(beta_d + t, pi_val)
        + ln_gamma_stirling(alpha_d + beta_d, pi_val)
        - ln_gamma_stirling(beta_d, pi_val)
        - ln_gamma_stirling(alpha_d + beta_d + t, pi_val)
    )
    return lns.exp(), lns


def survival_route2(alpha_f, beta_f, period, a_int, spouge_c):
    if period <= 2000:
        s_val = exact_survival_rational(alpha_f, beta_f, period)
        return s_val, s_val.ln()
    alpha_d = Decimal(Fraction(alpha_f).numerator) / Decimal(Fraction(alpha_f).denominator)
    beta_d = Decimal(Fraction(beta_f).numerator) / Decimal(Fraction(beta_f).denominator)
    t = Decimal(period)
    lns = (
        ln_gamma_spouge(beta_d + t, a_int, spouge_c)
        + ln_gamma_spouge(alpha_d + beta_d, a_int, spouge_c)
        - ln_gamma_spouge(beta_d, a_int, spouge_c)
        - ln_gamma_spouge(alpha_d + beta_d + t, a_int, spouge_c)
    )
    return lns.exp(), lns


def erfc_route1(z, pi_val):
    """Route 1: 160-digit erfc(z) via alternating Maclaurin series (z < 10)
    or Poincare asymptotic expansion (z >= 10)."""
    if z == 0:
        return Decimal(1)
    z2 = z * z
    if z >= Decimal(10):
        # Asymptotic series stopped at smallest term: relative error ~ exp(-z^2) < 1e-43.
        two_z2 = Decimal(2) * z2
        term = Decimal(1)
        total = term
        k = 1
        while Decimal(2 * k - 1) < two_z2:
            next_term = -term * Decimal(2 * k - 1) / two_z2
            if abs(next_term) > abs(term):
                break
            term = next_term
            if total + term == total:
                break
            total += term
            k += 1
        return (-z2).exp() * total / (z * pi_val.sqrt())
    term = z
    total = term
    k = 1
    while True:
        term = -term * z2 / Decimal(k)
        add = term / Decimal(2 * k + 1)
        if total + add == total:
            break
        total += add
        k += 1
    erf_z = (Decimal(2) / pi_val.sqrt()) * total
    return Decimal(1) - erf_z


def erfc_route2(z, pi_val):
    """Route 2: positive-term exp(-z^2) series (z < 1.5) or Laplace CF (z >= 1.5)."""
    if z == 0:
        return Decimal(1)
    if z < Decimal("1.5"):
        z2 = z * z
        two_z2 = Decimal(2) * z2
        term = z
        total = z
        n = 1
        while True:
            term = term * two_z2 / Decimal(2 * n + 1)
            if total + term == total:
                break
            total += term
            n += 1
        erf_z = (Decimal(2) / pi_val.sqrt()) * (-z2).exp() * total
        return Decimal(1) - erf_z
    else:
        # Modified Lentz on Laplace continued fraction
        tiny = Decimal("1e-120")
        f = z
        c = z
        d = Decimal(0)
        half = Decimal("0.5")
        for n in range(1, 2000):
            an = half * Decimal(n)
            d = z + an * d
            if abs(d) < tiny:
                d = tiny
            c = z + an / c
            if abs(c) < tiny:
                c = tiny
            d = Decimal(1) / d
            delta = c * d
            f *= delta
            if abs(delta - Decimal(1)) < Decimal("1e-115"):
                break
        return (-(z * z)).exp() / (pi_val.sqrt() * f)


def fmt_dec(val, digits=OUT_DIGITS):
    """Format Decimal to fixed significant digits in scientific notation."""
    if val == 0:
        return "0"
    with localcontext() as ctx:
        ctx.prec = digits
        return format(+val, "e")


def exact_float_to_dec(x):
    """Convert Python binary64 float to its exact Decimal value."""
    f = Fraction(x)
    return Decimal(f.numerator) / Decimal(f.denominator)


def ll_mp_dec(m, p, s):
    q = Decimal(1) - p
    tot = Decimal(0)
    for t in range(1, len(s)):
        if s[t - 1] == 0:
            break
        c = Decimal(s[t - 1] - s[t])
        st = Decimal(s[t])
        j = Decimal(t - 1)
        a = m * q
        b = (Decimal(1) - m) * q + j * p
        d = a + b
        if c > 0:
            tot += c * (a / d).ln()
        if st > 0:
            tot += st * (b / d).ln()
    return tot


def grad_hess_mp_dec(m, p, s):
    q = Decimal(1) - p
    gm = gp = hmm = hmp = hpp = Decimal(0)
    for t in range(1, len(s)):
        if s[t - 1] == 0:
            break
        c = Decimal(s[t - 1] - s[t])
        st = Decimal(s[t])
        j = Decimal(t - 1)
        b = (Decimal(1) - m) * q + j * p
        d = q + j * p
        gm += c / m - st * q / b
        hmm += -c / (m * m) - st * (q * q) / (b * b)
        if j > 0:
            gp += (j / d) * (st * m / b - c / q)
            hmp += st * j / (b * b)
            jm1 = j - Decimal(1)
            hpp += -st * m * j * ((jm1 + m) * d + jm1 * b) / (b * b * d * d)
            hpp += c * j * ((j - Decimal(2)) * q - j * p) / (q * q * d * d)
    return gm, gp, hmm, hmp, hpp


def newton_mp_route1(m_init, p_init, s):
    """Route 1: 160-digit 2D Newton-Raphson directly in (m, p)."""
    m, p = Decimal(m_init), Decimal(p_init)
    for _ in range(100):
        gm, gp, hmm, hmp, hpp = grad_hess_mp_dec(m, p, s)
        if max(abs(gm), abs(gp)) < Decimal("1e-75"):
            break
        a00, a01, a11 = -hmm, -hmp, -hpp
        det = a00 * a11 - a01 * a01
        dm = (a11 * gm - a01 * gp) / det
        dp = (-a01 * gm + a00 * gp) / det
        step = Decimal(1)
        while not (Decimal(0) < m + step * dm < Decimal(1) and Decimal(0) < p + step * dp < Decimal(1)):
            step *= Decimal("0.5")
        m += step * dm
        p += step * dp
    gm, gp, _, _, _ = grad_hess_mp_dec(m, p, s)
    assert max(abs(gm), abs(gp)) < Decimal("1e-60"), f"Route 1 grad not converged: {gm}, {gp}"
    return m, p


def grad_hess_log_ab_dec(u, v, s):
    """Exact score & Hessian in z = (ln alpha, ln beta) at 160 digits."""
    a = u.exp()
    bt = v.exp()
    gu = gv = huu = huv = hvv = Decimal(0)
    for t in range(1, len(s)):
        if s[t - 1] == 0:
            break
        c = Decimal(s[t - 1] - s[t])
        st = Decimal(s[t])
        n = Decimal(s[t - 1])
        j = Decimal(t - 1)
        b = bt + j
        d = a + b
        p = a / d
        q = b / d
        w = bt / d
        r = bt / b
        gu += -(st * p - c * q)
        gv += -(c * w - st * p * r)
        huu += -(n * p * q)
        huv += n * p * w
        aj = a + j
        hvv += -(c * w * aj / d - st * p * r * (j * aj - bt * bt) / (b * d))
    return gu, gv, huu, huv, hvv


def newton_log_ab_route2(m_init, p_init, s):
    """Route 2: 160-digit 2D Newton-Raphson in (ln alpha, ln beta), then convert."""
    conc = (Decimal(1) - Decimal(p_init)) / Decimal(p_init)
    u = (Decimal(m_init) * conc).ln()
    v = ((Decimal(1) - Decimal(m_init)) * conc).ln()
    for _ in range(100):
        gu, gv, huu, huv, hvv = grad_hess_log_ab_dec(u, v, s)
        if max(abs(gu), abs(gv)) < Decimal("1e-75"):
            break
        a00, a01, a11 = -huu, -huv, -hvv
        det = a00 * a11 - a01 * a01
        du = (a11 * gu - a01 * gv) / det
        dv = (-a01 * gu + a00 * gv) / det
        step = Decimal(1)
        while abs(step * du) > Decimal(2) or abs(step * dv) > Decimal(2):
            step *= Decimal("0.5")
        u += step * du
        v += step * dv
    gu, gv, _, _, _ = grad_hess_log_ab_dec(u, v, s)
    assert max(abs(gu), abs(gv)) < Decimal("1e-60"), f"Route 2 grad not converged: {gu}, {gv}"
    alpha = u.exp()
    beta = v.exp()
    m = alpha / (alpha + beta)
    p = Decimal(1) / (alpha + beta + Decimal(1))
    return m, p, alpha, beta


def check_close(label, r1, r2, tol=CROSS_TOL):
    if r1 == 0 and r2 == 0:
        return
    scale = max(abs(r1), abs(r2), Decimal(1))
    err = abs(r1 - r2) / scale
    assert err <= tol, f"Route mismatch for {label}: err={err}"


def check_rel(label, r1, r2, tol=CROSS_TOL):
    if r1 == 0 and r2 == 0:
        return
    denom = max(abs(r1), abs(r2))
    err = abs(r1 - r2) / denom
    assert err <= tol, f"Route rel mismatch for {label}: err={err}"


def main():
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        pi_val = dec_pi()
        spouge_a = 65
        spouge_c = build_spouge_coeffs(spouge_a, pi_val)

        # ------------------------------------------------------------------
        # 1. Long-horizon survival & duration probability keys
        # ------------------------------------------------------------------
        param_sets = [
            ("synthetic_regular_like", 0.73, 1.24),
            ("synthetic_high_retention", 0.64, 3.65),
            ("moderate_2_7", 2.0, 7.0),
            ("heavy_tail_045_225", 0.45, 2.25),
            ("steep_55_075", 5.5, 0.75),
            ("concentrated_40_160", 40.0, 160.0),
            ("long_beta_15_40", 1.5, 40.0),
            ("tiny_alpha_1e6_1", 1e-6, 1.0),
            ("huge_beta_01_1e8", 0.1, 1e8),
            ("near_geom_1e4_1e10", 1e4, 1e10),
            ("high_alpha_100_16", 100.0, 16.0),
            ("high_alpha_35_16", 35.0, 16.0),
        ]
        periods = [1, 10, 128, 129, 1_000, 1_000_000, 1_000_000_000, 4_294_967_295]

        survival_cases = []
        for label, alpha_f, beta_f in param_sets:
            alpha_d = exact_float_to_dec(alpha_f)
            beta_d = exact_float_to_dec(beta_f)
            for period in periods:
                s1, lns1 = survival_route1(alpha_d, beta_d, period, pi_val)
                s2, lns2 = survival_route2(alpha_f, beta_f, period, spouge_a, spouge_c)
                check_rel(f"survival {label} t={period}", s1, s2)
                check_rel(f"lns {label} t={period}", lns1, lns2)

                # Duration probability P(T = period) = S(period - 1) * alpha / (alpha + beta + period - 1)
                if period == 1:
                    s_prev = Decimal(1)
                else:
                    s_prev, _ = survival_route1(alpha_d, beta_d, period - 1, pi_val)
                    s_prev2, _ = survival_route2(alpha_f, beta_f, period - 1, spouge_a, spouge_c)
                    check_rel(f"survival_prev {label} t={period}", s_prev, s_prev2)
                dur = s_prev * alpha_d / (alpha_d + beta_d + Decimal(period - 1))

                # Only include f64-resolvable values (above subnormal tolerance 1e-305)
                s_resolvable = s1 > Decimal("1e-305")
                d_resolvable = dur > Decimal("1e-305")
                survival_cases.append(
                    {
                        "id": f"{label}_t{period}",
                        "alpha": repr(alpha_f),
                        "beta": repr(beta_f),
                        "period": period,
                        "survival_resolvable": s_resolvable,
                        "expected_survival": fmt_dec(s1),
                        "expected_ln_survival": fmt_dec(lns1),
                        "duration_resolvable": d_resolvable,
                        "expected_duration_probability": fmt_dec(dur),
                    }
                )

        # ------------------------------------------------------------------
        # 2. Boundary LRT 50:50 chi2(0) + chi2(1) p-values (Self & Liang 1987)
        # ------------------------------------------------------------------
        lrt_stats = [
            0.0,
            1e-12,
            1e-6,
            0.01,
            0.1,
            0.5,
            1.0,
            2.705543454095404,
            3.841458820694124,
            5.411894431026576,
            6.634896601021215,
            10.0,
            25.0,
            50.0,
            100.0,
            200.0,
            500.0,
        ]
        lrt_cases = []
        for stat in lrt_stats:
            if stat == 0.0:
                p1 = p2 = Decimal(1)
            else:
                z = (exact_float_to_dec(stat) / Decimal(2)).sqrt()
                p1 = Decimal("0.5") * erfc_route1(z, pi_val)
                p2 = Decimal("0.5") * erfc_route2(z, pi_val)
                check_rel(f"lrt p_value stat={stat}", p1, p2)
            lrt_cases.append(
                {
                    "statistic": repr(stat),
                    "expected_p_value": fmt_dec(p2),
                }
            )

        # ------------------------------------------------------------------
        # 3. Mean-and-polarization cohort fits (boundary, exact 2-period, interior)
        # ------------------------------------------------------------------
        # 3a. Exact constant-churn boundary cohorts (polarization == 0)
        boundary_cohorts = [
            ("constant_10pct", [1000, 900, 810, 729]),
            ("constant_50pct", [4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]),
            ("constant_short", [10, 5, 0]),
            ("rising_hazard", [72000, 64847, 58434, 52648, 36811, 25735, 17989]),
        ]
        fit_cases = []
        for label, s in boundary_cohorts:
            d_int = s[0] - s[-1]
            x_int = sum(s[:-1])
            e_int = x_int - d_int
            pg = Decimal(d_int) / Decimal(x_int)
            ll_g = Decimal(d_int) * pg.ln() + Decimal(e_int) * (Decimal(1) - pg).ln()
            # Cross-check with ll_mp_dec
            ll_g2 = ll_mp_dec(pg, Decimal(0), s)
            check_close(f"boundary ll {label}", ll_g, ll_g2)
            fit_cases.append(
                {
                    "id": label,
                    "kind": "constant_churn_boundary",
                    "survivors": s,
                    "at_constant_churn_boundary": True,
                    "expected_mean_churn": fmt_dec(pg),
                    "expected_polarization": "0",
                    "expected_log_likelihood": fmt_dec(ll_g),
                    "expected_geometric_log_likelihood": fmt_dec(ll_g),
                    "expected_lrt_statistic": "0",
                    "expected_lrt_p_value": fmt_dec(Decimal(1)),
                }
            )

        # 3b. Exact 2-period interior cohorts (including ultra-mild phi = 4e-9)
        two_period_cohorts = [
            ("two_period_small", [10, 7, 5]),
            ("two_period_mild", [1_000_000, 500_000, 250_001]),
            ("two_period_extreme_mild", [1_000_000_000, 500_000_000, 250_000_001]),
        ]
        for label, s in two_period_cohorts:
            s0, s1, s2 = s
            d1, d2 = s0 - s1, s1 - s2
            # Route 1: exact rational formula
            m_frac = Fraction(d1, s0)
            p_frac = Fraction(d1 * s1 - d2 * s0, d1 * s1)
            m1 = Decimal(m_frac.numerator) / Decimal(m_frac.denominator)
            p1 = Decimal(p_frac.numerator) / Decimal(p_frac.denominator)
            # Route 2: exact alpha, beta closed form from Fader & Hardie
            delta_int = d1 * s1 - d2 * s0
            a_frac = Fraction(d1 * d2, delta_int)
            b_frac = Fraction(s1 * d2, delta_int)
            m2 = Decimal((a_frac / (a_frac + b_frac)).numerator) / Decimal((a_frac / (a_frac + b_frac)).denominator)
            p2 = Decimal((Fraction(1) / (a_frac + b_frac + 1)).numerator) / Decimal((Fraction(1) / (a_frac + b_frac + 1)).denominator)
            check_rel(f"2p m {label}", m1, m2)
            check_rel(f"2p p {label}", p1, p2)

            d_int = s0 - s2
            x_int = s0 + s1
            e_int = x_int - d_int
            pg = Decimal(d_int) / Decimal(x_int)
            ll_g = Decimal(d_int) * pg.ln() + Decimal(e_int) * (Decimal(1) - pg).ln()
            ll_s = ll_mp_dec(m1, p1, s)
            stat = Decimal(2) * (ll_s - ll_g)
            z = (stat / Decimal(2)).sqrt()
            pval = Decimal("0.5") * erfc_route1(z, pi_val)
            pval2 = Decimal("0.5") * erfc_route2(z, pi_val)
            check_rel(f"2p pval {label}", pval, pval2)
            fit_cases.append(
                {
                    "id": label,
                    "kind": "two_period_interior",
                    "survivors": s,
                    "at_constant_churn_boundary": False,
                    "expected_mean_churn": fmt_dec(m1),
                    "expected_polarization": fmt_dec(p1),
                    "expected_log_likelihood": fmt_dec(ll_s),
                    "expected_geometric_log_likelihood": fmt_dec(ll_g),
                    "expected_lrt_statistic": fmt_dec(stat),
                    "expected_lrt_p_value": fmt_dec(pval2),
                }
            )

        # Deterministic ultra-mild heterogeneity cohort:
        # alpha = 2e11, beta = 8e11 (mean_churn = 0.2, polarization = 1 / (1e12 + 1) ~ 1e-12),
        # n0 = 1e18, T = 10 periods.
        ultra_mild_n0 = 10**18
        ultra_mild_s = [ultra_mild_n0]
        a_um = Fraction(2 * 10**11)
        b_um = Fraction(8 * 10**11)
        surv_um = Fraction(1, 1)
        for k in range(10):
            surv_um *= (b_um + k) / (a_um + b_um + k)
            ultra_mild_s.append(round(ultra_mild_n0 * surv_um))

        # 3c. Multi-period interior cohorts (standard, non-monotone, and mild-heterogeneity)
        interior_cohorts = [
            ("synthetic_regular_like", [1200, 755, 570, 465, 397, 348, 312, 283], "0.371", "0.337"),
            ("synthetic_high_retention", [1500, 1276, 1122, 1008, 919, 848, 790, 741], "0.149", "0.189"),
            ("heterogeneous_4p", [1000, 500, 300, 200], "0.50", "0.20"),
            ("heterogeneous_11p", [2000, 1496, 1185, 985, 835, 732, 642, 581, 518, 472, 430], "0.25", "0.15"),
            ("nonmonotone_interior", [5, 2, 2, 2, 2, 2, 0], "0.467", "0.219"),
            (
                "mild_het_18272",
                [18272, 11413, 7164, 4496, 2796, 1735, 1089, 677, 415, 256, 163, 113],
                "0.3746",
                "5.92e-6",
            ),
            ("mild_het_63853", [63853, 56290, 49529, 43670], "0.1190", "8.7e-6"),
            ("ultra_mild_1e12", ultra_mild_s, "0.2", "1e-12"),
            (
                "beyond_ln12_wall_48010",
                [
                    48010, 47128, 46253, 45379, 44537, 43695, 42938, 42150, 41387, 40628, 39855,
                    39141, 38434, 37725, 37044, 36373, 35702, 35029, 34345, 33741, 33117, 32506,
                    31938, 31370, 30823, 30241, 29704, 29182, 28666, 28140, 27591, 27094, 26598,
                    26118, 25624, 25109, 24620, 24165, 23707, 23286, 22845, 22443, 22013, 21604,
                    21190, 20793, 20410, 20064, 19680, 19306, 18976, 18630, 18328, 17998, 17659,
                    17330, 17022, 16721, 16421, 16089, 15800, 15535, 15242, 14941, 14631, 14367,
                    14121, 13846, 13591, 13339, 13085, 12842, 12604, 12400, 12164, 11945, 11736,
                    11532, 11333, 11101, 10913, 10702, 10503, 10317, 10123, 9943, 9752,
                ],
                "0.018366",
                "2.538e-6",
            ),
        ]
        for label, s, m0, p0 in interior_cohorts:
            m1, p1 = newton_mp_route1(m0, p0, s)
            m2, p2, alpha2, beta2 = newton_log_ab_route2(m0, p0, s)
            check_rel(f"interior m {label}", m1, m2)
            check_rel(f"interior p {label}", p1, p2)

            d_int = s[0] - s[-1]
            x_int = sum(s[:-1])
            e_int = x_int - d_int
            pg = Decimal(d_int) / Decimal(x_int)
            ll_g = Decimal(d_int) * pg.ln() + Decimal(e_int) * (Decimal(1) - pg).ln()
            ll_s = ll_mp_dec(m1, p1, s)
            stat = Decimal(2) * (ll_s - ll_g)
            z = (stat / Decimal(2)).sqrt()
            pval = Decimal("0.5") * erfc_route1(z, pi_val)
            pval2 = Decimal("0.5") * erfc_route2(z, pi_val)
            check_rel(f"interior pval {label}", pval, pval2)
            fit_cases.append(
                {
                    "id": label,
                    "kind": "interior",
                    "survivors": s,
                    "at_constant_churn_boundary": False,
                    "expected_mean_churn": fmt_dec(m1),
                    "expected_polarization": fmt_dec(p1),
                    "expected_alpha": fmt_dec(alpha2),
                    "expected_beta": fmt_dec(beta2),
                    "expected_log_likelihood": fmt_dec(ll_s),
                    "expected_geometric_log_likelihood": fmt_dec(ll_g),
                    "expected_lrt_statistic": fmt_dec(stat),
                    "expected_lrt_p_value": fmt_dec(pval2),
                }
            )

    payload = {
        "schema": "sbg_04_keys_v1",
        "working_precision_digits": WORK_PREC,
        "output_digits": OUT_DIGITS,
        "references": [
            "Fader, P. S., & Hardie, B. G. S. (2007). How to Project Customer Retention. Journal of Interactive Marketing, 21(1), 76-90. https://doi.org/10.1002/dir.20074",
            "Fader, P. S., & Hardie, B. G. S. (2010). Customer-Base Valuation in a Contractual Setting: The Perils of Ignoring Heterogeneity. Marketing Science, 29(1), 85-93. https://doi.org/10.1287/mksc.1080.0482",
            "Self, S. G., & Liang, K.-Y. (1987). Asymptotic Properties of Maximum Likelihood Estimators and Likelihood Ratio Tests Under Nonstandard Conditions. Journal of the American Statistical Association, 82(398), 605-610. https://doi.org/10.1080/01621459.1987.10478472",
        ],
        "survival_and_duration": survival_cases,
        "boundary_lrt_p_values": lrt_cases,
        "mean_polarization_fits": fit_cases,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUTPUT_PATH.relative_to(ROOT)}: "
        f"{len(survival_cases)} survival/duration cases, "
        f"{len(lrt_cases)} boundary LRT cases, "
        f"{len(fit_cases)} mean-polarization fit cases."
    )


if __name__ == "__main__":
    main()
