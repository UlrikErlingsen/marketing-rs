#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent 100-digit reference key generator for the sBG discounted series.

Computes 100-digit values of the shifted beta-geometric discounted
expected lifetime (case (i), renewal = None) and discounted expected residual
lifetime (case (iii), renewal = n >= 1) from Fader and Hardie (2007),
"How to Project Customer Retention", Journal of Interactive Marketing 21(1),
76-90, DOI 10.1002/dir.20074, and Fader and Hardie (2010), "Customer-Base
Valuation in a Contractual Setting: The Perils of Ignoring Heterogeneity",
Marketing Science 29(1), 85-93, DOI 10.1287/mksc.1080.0482:

  - Case (i), renewal = None:
      2F1(1, beta; alpha + beta; z),   z = 1 / (1 + d)
  - Case (iii), renewal = n >= 1:
      ((beta + n - 1) / (alpha + beta + n - 1)) * 2F1(1, beta + n; alpha + beta + n; z)

All parameter pairs (alpha, beta) are synthetic. Every input binary64 value is
converted via Decimal.from_float so each key matches the exact binary64 inputs
passed to marketing::sbg::discounted_series.

Every value is computed at 160 working decimal digits by two independent
mathematical routes and cross-checked to relative difference < 1e-110 before
rounding to 100 significant digits:
  - Route 1: Gauss's continued fraction for 2F1(1, b; alpha + b; z) evaluated
    with the modified Lentz algorithm.
  - Route 2:
      * For integer alpha in {1, 2} and integer b: the logarithmic closed
        form for 2F1(1, b; b + 1; z) and partial-fraction reduction for
        2F1(1, b; b + 2; z).
      * Otherwise, when d >= 0.005 and b * w > 0.5 with w = d / (1 + d): the
        direct power series in z.
      * Otherwise: Euler's linear transformation from z to w = 1 - z, using
        160-digit Stirling-Bernoulli Gamma values (shift threshold 140,
        Bernoulli B_2..B_84) and the w-series 2F1(1, b; 2 - alpha; w).
The keys record Route 1.

Usage:
    python3 tools/reference/sbg_discount_speed/generate_keys.py
"""

from decimal import Decimal, localcontext
from fractions import Fraction
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_PATH = ROOT / "tests" / "fixtures" / "sbg_discount_speed_keys.json"

WORK_PREC = 160
OUT_DIGITS = 100
CROSS_TOL = Decimal("1e-110")


def dec_pi():
    """Machin formula for pi at current Decimal precision."""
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


BERNOULLI_2K = bernoulli_even_rationals(42)
STIRLING_FRACS = [
    BERNOULLI_2K[k] / Fraction(2 * k * (2 * k - 1)) for k in range(1, 43)
]


def ln_gamma_positive(z, pi_val):
    """160-digit ln Gamma(z) for z > 0 via upward shift to z >= 140 + Stirling."""
    shift = Decimal(0)
    x = z
    while x < Decimal(140):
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


def dec_sin_pi(x, pi_val):
    """160-digit sin(pi * x) with range reduction to [-0.5, 0.5]."""
    # Reduce x modulo 2 into [-1, 1], then fold into [-0.5, 0.5].
    k = int(x.to_integral_value())
    r = x - Decimal(k)
    sign = Decimal(-1) if (k % 2) != 0 else Decimal(1)
    theta = pi_val * r
    theta2 = theta * theta
    term = theta
    total = term
    n = 1
    while True:
        term = -term * theta2 / Decimal((2 * n) * (2 * n + 1))
        if total + term == total:
            break
        total += term
        n += 1
    return sign * total


def gamma_any(z, pi_val):
    """160-digit Gamma(z) for real non-integer z (positive or negative)."""
    if z > 0:
        return ln_gamma_positive(z, pi_val).exp()
    # Reflection formula: Gamma(z) = pi / (sin(pi * z) * Gamma(1 - z)).
    return pi_val / (dec_sin_pi(z, pi_val) * ln_gamma_positive(Decimal(1) - z, pi_val).exp())


def hyp2f1_route1_gauss_cf(a, b, z):
    """Route 1: Gauss continued fraction for 2F1(1, b; a + b; z)."""
    c = a + b

    def coeff(k):
        if k == 1:
            return b / c
        if k % 2 == 0:
            m = k // 2
            return Decimal(m) * (a + m - 1) / ((c + 2 * m - 2) * (c + 2 * m - 1))
        m = (k + 1) // 2
        return (b + m - 1) * (c + m - 2) / ((c + 2 * m - 3) * (c + 2 * m - 2))

    tiny = Decimal("1e-150")
    f = Decimal(1)
    c_l = f
    d_l = Decimal(0)
    for k in range(1, 200_000):
        ak = -coeff(k) * z
        d_l = Decimal(1) + ak * d_l
        if d_l == 0:
            d_l = tiny
        c_l = Decimal(1) + ak / c_l
        if c_l == 0:
            c_l = tiny
        d_l = Decimal(1) / d_l
        delta = c_l * d_l
        f *= delta
        if abs(delta - Decimal(1)) < Decimal("1e-145"):
            return Decimal(1) / f
    raise RuntimeError(f"Gauss CF failed to converge for a={a}, b={b}, z={z}")


def hyp2f1_1_int_b_a1(b_int, z):
    """Closed form of 2F1(1, b; b + 1; z) for positive integer b."""
    # sum_{k>=0} (b / (b + k)) z^k = (b / z^b) * (-ln(1 - z) - sum_{j=1}^{b-1} z^j / j)
    w = Decimal(1) - z
    harm = Decimal(0)
    zp = Decimal(1)
    for j in range(1, b_int):
        zp *= z
        harm += zp / Decimal(j)
    return (Decimal(b_int) / (z ** b_int)) * (-w.ln() - harm)


def hyp2f1_route2_analytic(a, b, d, pi_val):
    """Route 2: logarithmic closed form (integer a in {1, 2}, integer b), the
    direct z-series (d >= 0.005 and b * w > 0.5), or the Euler 1 - z linear
    transformation."""
    z = Decimal(1) / (Decimal(1) + d)
    w = d / (Decimal(1) + d)

    # Check if a is an integer in {1, 2} with integer b:
    if a == a.to_integral_value() and b == b.to_integral_value():
        a_int = int(a)
        b_int = int(b)
        if a_int == 1:
            return hyp2f1_1_int_b_a1(b_int, z)
        if a_int == 2:
            # Partial fractions: 2F1(1, b; b + 2; z) = (b + 1) 2F1(1, b; b + 1; z)
            #                                        - b 2F1(1, b + 1; b + 2; z)
            return Decimal(b_int + 1) * hyp2f1_1_int_b_a1(b_int, z) - Decimal(
                b_int
            ) * hyp2f1_1_int_b_a1(b_int + 1, z)

    # Otherwise: Euler linear transformation from z to w = 1 - z:
    # 2F1(1, b; a + b; z) = ((a + b - 1) / (a - 1)) * 2F1(1, b; 2 - a; w)
    #                     + (Gamma(a + b) * Gamma(1 - a) / Gamma(b)) * w^(a - 1) * z^(1 - a - b)
    # Notice when w * b is large (e.g. d = 0.1 and b = 500), the w-series can
    # experience temporary growth before converging; for d >= 0.005 we can also
    # use the direct positive z-series, which has zero cancellation.
    if d >= Decimal("0.005") and (b * w) > Decimal("0.5"):
        term = Decimal(1)
        total = term
        k = 0
        while True:
            term = term * (b + k) / (a + b + k) * z
            total += term
            k += 1
            if term / w < Decimal("1e-145") * total:
                return total

    # Evaluate 2F1(1, b; 2 - a; w) directly:
    c2 = Decimal(2) - a
    term = Decimal(1)
    f_w = term
    k = 0
    while True:
        term = term * (b + k) / (c2 + k) * w
        f_w += term
        k += 1
        if abs(term) < Decimal("1e-145") * abs(f_w) and k > int(a) + 5:
            break
        if k > 20_000:
            raise RuntimeError(f"Euler w-series did not converge for a={a}, b={b}, d={d}")

    part1 = ((a + b - Decimal(1)) / (a - Decimal(1))) * f_w
    gamma_ratio = (
        ln_gamma_positive(a + b, pi_val) - ln_gamma_positive(b, pi_val)
    ).exp() * gamma_any(Decimal(1) - a, pi_val)
    power_part = ((a - Decimal(1)) * w.ln() + (Decimal(1) - a - b) * z.ln()).exp()
    return part1 + gamma_ratio * power_part


def compute_case(alpha_f, beta_f, discount_f, renewal, pi_val):
    """Compute the 100-digit value at the exact binary64 inputs by two routes."""
    a = Decimal.from_float(alpha_f)
    b0 = Decimal.from_float(beta_f)
    d = Decimal.from_float(discount_f)
    z = Decimal(1) / (Decimal(1) + d)

    if renewal is None:
        prefactor = Decimal(1)
        b = b0
    else:
        n = Decimal(renewal)
        prefactor = (b0 + n - Decimal(1)) / (a + b0 + n - Decimal(1))
        b = b0 + n

    r1 = prefactor * hyp2f1_route1_gauss_cf(a, b, z)
    r2 = prefactor * hyp2f1_route2_analytic(a, b, d, pi_val)
    rel_diff = abs(r1 - r2) / abs(r1)
    if rel_diff >= CROSS_TOL:
        raise RuntimeError(
            f"Route mismatch for alpha={alpha_f}, beta={beta_f}, d={discount_f}, "
            f"renewal={renewal}: rel_diff={float(rel_diff):.3e}"
        )
    # Format to 100 significant digits
    with localcontext() as fmt_ctx:
        fmt_ctx.prec = OUT_DIGITS
        val_str = format(+r1, f".{OUT_DIGITS - 1}e")
    return val_str, float(rel_diff)


def main():
    # Purely synthetic (alpha, beta) pairs spanning sub-1 heavy tails, exact
    # alpha=1 logarithmic boundary, moderate alpha>1, fast churn, and high
    # concentration. None are taken from Fader & Hardie (2007) Table 1.
    pairs = [
        ("synth_sub1", 0.73, 1.24),
        ("synth_heavy", 0.45, 0.85),
        ("synth_unit_log", 1.0, 1.0),
        ("synth_moderate", 1.35, 3.65),
        ("synth_int_alpha2", 2.0, 5.0),
        ("synth_fast_churn", 5.25, 1.75),
        ("synth_concentrated", 18.5, 42.5),
    ]

    # Full small-discount grid including near the 1M-term cap.
    all_discounts = [0.1, 0.0123, 0.008, 0.0018, 0.001, 0.0005, 0.00005, 0.000032]
    # Renewal periods covering total (None -> periods_survived = 0) and residual
    # expectations (Some(n) -> customer just before renewal n, having renewed n-1 times).
    all_renewals = [None, 1, 5, 50, 500]

    cases = []
    max_route_diff = 0.0

    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        pi_val = dec_pi()

        # 1. Complete discount x renewal grid on the primary synthetic pair (0.73, 1.24).
        for d in all_discounts:
            for renewal in all_renewals:
                val, diff = compute_case(0.73, 1.24, d, renewal, pi_val)
                max_route_diff = max(max_route_diff, diff)
                cases.append(
                    {
                        "id": f"synth_sub1_d{d}_r{renewal if renewal is not None else 'none'}",
                        "alpha": 0.73,
                        "beta": 1.24,
                        "discount": d,
                        "renewal": renewal,
                        "periods_survived": 0 if renewal is None else renewal - 1,
                        "expected": val,
                        "route_rel_diff": f"{diff:.2e}",
                    }
                )

        # 2. All other synthetic pairs across all discounts for total (None) and
        #    representative residual renewals (1, 5, 50, 500).
        for name, alpha, beta in pairs[1:]:
            for d in all_discounts:
                renewals = [None, 1, 50] if d >= 0.0005 else [None, 1, 500]
                for renewal in renewals:
                    val, diff = compute_case(alpha, beta, d, renewal, pi_val)
                    max_route_diff = max(max_route_diff, diff)
                    cases.append(
                        {
                            "id": f"{name}_d{d}_r{renewal if renewal is not None else 'none'}",
                            "alpha": alpha,
                            "beta": beta,
                            "discount": d,
                            "renewal": renewal,
                            "periods_survived": 0 if renewal is None else renewal - 1,
                            "expected": val,
                            "route_rel_diff": f"{diff:.2e}",
                        }
                    )

    payload = {
        "schema": 1,
        "precision_digits": OUT_DIGITS,
        "working_digits": WORK_PREC,
        "max_route_rel_diff": f"{max_route_diff:.2e}",
        "cases": cases,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} keys to {OUTPUT_PATH} (max route rel diff: {max_route_diff:.2e})")


if __name__ == "__main__":
    main()
