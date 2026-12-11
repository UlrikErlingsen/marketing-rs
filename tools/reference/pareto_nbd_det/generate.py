#!/usr/bin/env python3
"""Compute the Pareto/NBD discounted-expected-transactions key from its inputs by two independent routes.

Usage: python3 -B generate.py INPUTS.json DIGITS > expected.json

The quantity is the discounted expected transactions (DET) of Fader, Hardie and Lee (2005), Journal of Marketing
Research 42(4), 415-430, equation (2) on page 418, defined by equations (A3) to (A5) on page 428.

Route 1 integrates the model's definition. With unnormalized gamma densities lambda^(r-1) e^(-alpha lambda) and
mu^(s-1) e^(-beta mu), whose constants cancel,

    DET = N / (D_alive + D_dead),
    N       = integral of lambda^(x+1) e^(-lambda T)  times  integral of e^(-mu T) / (mu + delta),
    D_alive = integral of lambda^x e^(-lambda T)       times  integral of e^(-mu T),
    D_dead  = integral over t_x < tau < T of [integral of lambda^x e^(-lambda tau)] [integral of mu e^(-mu tau)],

each rate integral taken against its gamma density. N is the posterior average of lambda / (mu + delta) over the
customers alive at T (equation A3), the denominator the likelihood of the history split by whether the customer is
alive at T or dropped out at an unobserved tau in (t_x, T). The four rate integrals of N and D_alive are evaluated by
numerical quadrature; in D_dead the quadrature runs over the dropout time tau, and the rate integrals inside it at
fixed tau are the gamma integrals Gamma(r + x) / (alpha + tau)^(r+x) and Gamma(s + 1) / (beta + tau)^(s+1). Neither the
closed form (2) nor the likelihood formula (A1) is used.

Route 2 evaluates equation (2): alpha^r beta^s delta^(s-1) Gamma(r+x+1) Psi(s, s; delta (beta + T)) / (Gamma(r)
(alpha + T)^(r+x+1) L), with L from equation (A1) through mpmath's hyp2f1, in the branch the article gives for the sign
of alpha - beta. Psi(s, s; z) = z^(1-s) F(s, z) with F(s, z) = exp(z) E_s(z) from the continued fraction
1/(z + s/(1 + 1/(z + (s+1)/(1 + ...)))), whose value lies between consecutive truncations, iterated until two
consecutive truncations agree to 10^-(DIGITS + 5); where it does not converge within 2^14 levels (small z with small
s) F comes from mpmath's hyperu. mpmath's hyperu and expint are known to fail where z is close to a large s; there the
continued fraction converges fast, so they are not used there.

Both routes run at DIGITS significant digits (the key uses 60 and 90), and the script stops unless they agree to
10^-(DIGITS - 15) in relative terms. The written answers are route 2 rounded to the nearest binary64 number. The crate
is never called.
"""

import json
import sys

import mpmath as mp

DIGITS = int(sys.argv[2]) if __name__ == "__main__" else None
if DIGITS is not None:
    mp.mp.dps = DIGITS
TOLERANCE = {"relative": 1e-9}


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


# Route 1 ------------------------------------------------------------------------------------------------------------


def mixture_integral(a, b, c=None):
    """Integral over y > 0 of y^(a-1) exp(-b y) w(y), with w = 1 or w = 1/(y + c), by tanh-sinh quadrature.

    Below y_L, a thousandth of the scale on which exp(-b y) w(y) varies, the integrand is split into w(0) y^(a-1),
    integrated as a power, and y^(a-1) (exp(-b y) w(y) - w(0)), which has no singularity. Above y_L the quadrature runs
    in u = ln y with break points around the maximum, up to a point where the integrand has fallen below
    10^-DIGITS * e^-60 of its maximum. mpmath's quadrature stops on an absolute error estimate, so every piece is
    scaled to a maximum near one.
    """
    extra = 20 + int(mp.log10(1 + a)) + int(mp.log10(1 + abs(mp.log(b)) + (abs(mp.log(c)) if c else 0)))
    with mp.workdps(mp.mp.dps + extra):
        a, b = mp.mpf(a), mp.mpf(b)
        if c is None:
            w0, scale = mp.mpf(1), 1 / b
            log_w = lambda y: 0
            rel = lambda y: mp.expm1(-b * y)
        else:
            c = mp.mpf(c)
            w0, scale = 1 / c, min(1 / b, c)
            log_w = lambda y: -mp.log(y + c)
            rel = lambda y: mp.expm1(-b * y - mp.log1p(y / c))
        y_low = scale / 1000
        head = w0 * y_low**a / a
        correction = head * a * mp.quad(lambda q: q ** (a - 1) * rel(y_low * q), [0, mp.mpf(1) / 2, 1])
        if c is None:
            peak = a / b
            curvature = b * peak
        else:
            qq = a - b * c - 1
            root = mp.sqrt(qq * qq + 4 * a * b * c)
            peak = (qq + root) / (2 * b) if qq >= 0 else 2 * a * c / (root - qq)
            curvature = b * peak + c * peak / (peak + c) ** 2
        u_low = mp.log(y_low)
        log_f = lambda u: a * u - b * mp.exp(u) + log_w(mp.exp(u))
        points = {u_low}
        if peak > y_low:
            u_peak = mp.log(peak)
            sigma = min(1 / mp.sqrt(curvature), mp.mpf(2))
            for k in [0, 0.5, 1, 2, 3, 5, 8, 12, 18, 27, 40, 60]:
                for side in (-1, 1):
                    points.add(u_peak + side * k * sigma)
        for anchor in [mp.log(scale), mp.log(1 / b)] + ([mp.log(c)] if c else []):
            for j in [-2, -1, 0, 1, 2, 3, 4, 6, 8]:
                points.add(anchor + j)
        span = max(points) - u_low
        for k in range(1, int(span / 8) + 1):
            points.add(u_low + 8 * k)
        points = sorted(p for p in points if p >= u_low)
        top = max(log_f(p) for p in points)
        drop = mp.mp.dps * mp.log(10) + 60
        end, step = points[-1], mp.mpf(1)
        while log_f(end) > top - drop or end <= points[-1]:
            end += step
            step *= 2
        body = mp.quad(lambda u: mp.exp(log_f(u) - top), points + [end])
        return head + correction + mp.exp(top) * body


def dead_term(R, A, S, B, X, TX, T):
    """D_dead: integral over t_x < tau < T of Gamma(r+x) (alpha+tau)^-(r+x) Gamma(s+1) (beta+tau)^-(s+1).

    With tau = t_x + c y, where c is the shortest decay length of the integrand, the quadrature in y has an integrand
    that starts at one and an integral of order one, with break points at the powers of two.
    """
    if TX == T:
        return mp.mpf(0)
    with mp.workdps(mp.mp.dps + 20):
        K = R + X
        a, b, W = A + TX, B + TX, T - TX
        c = min(a / K, b / (S + 1))
        f = lambda y: mp.exp(-K * mp.log1p(c * y / a) - (S + 1) * mp.log1p(c * y / b))
        top = W / c
        points, y = [mp.mpf(0)], mp.mpf(1) / 2
        while y < top:
            points.append(y)
            y *= 2
        points.append(top)
        integral = c * mp.quad(f, points)
        return +(mp.exp(mp.loggamma(K) + mp.loggamma(S + 1) - K * mp.log(a) - (S + 1) * mp.log(b)) * integral)


def route_definition(case):
    R, A, S, B, TX, T, D = map(exact, (case["r"], case["alpha"], case["s"], case["beta"], case["tx"], case["t"], case["delta"]))
    X = mp.mpf(case["x"])
    # lambda = y / alpha: integral of lambda^(n + r - 1) e^-(alpha + T) lambda = alpha^-(r+n) mixture(r + n, 1 + T/alpha).
    lam = lambda n: mp.exp(-(R + n) * mp.log(A)) * mixture_integral(R + n, 1 + T / A)
    mu_plain = mp.exp(-S * mp.log(B)) * mixture_integral(S, 1 + T / B)
    mu_discount = mp.exp((1 - S) * mp.log(B)) * mixture_integral(S, 1 + T / B, B * D)
    numerator = lam(X + 1) * mu_discount
    alive = lam(X) * mu_plain
    return numerator / (alive + dead_term(R, A, S, B, X, TX, T))


# Route 2 ------------------------------------------------------------------------------------------------------------


def continued_fraction(S, Z, max_levels=2**14):
    """exp(z) E_s(z) from the continued fraction, or None when it does not converge within max_levels."""
    def truncation(levels):
        tail = mp.mpf(0)
        for k in range(levels, 1, -1):
            j = k // 2
            tail = (S + (j - 1)) / (1 + tail) if k % 2 == 0 else j / (Z + tail)
        return 1 / (Z + tail)
    levels = 16
    while levels <= max_levels:
        a, b = truncation(levels), truncation(levels - 1)
        if abs(a - b) <= abs(a) * mp.mpf(10) ** -(mp.mp.dps + 5):
            return a
        levels *= 2
    return None


def scaled_e(S, Z):
    """F(s, z) = exp(z) E_s(z): the continued fraction where it converges, mpmath's hyperu elsewhere."""
    with mp.workdps(mp.mp.dps + 10):
        value = continued_fraction(S, Z)
        if value is None:
            with mp.workdps(mp.mp.dps + 10 + int(mp.log10(1 + S))):
                value = mp.exp((S - 1) * mp.log(Z)) * mp.hyperu(S, S, Z)
        return +value


# hyp2f1 sums its series term by term; with r + x + s near 10000 and an argument near 1 the terms peak after tens of
# thousands of terms, beyond mpmath's default limit. The limit only lets the same series run longer.
MAXTERMS = 10**6


def log_likelihood_a1(R, A, S, B, X, TX, T, branch=None):
    """ln L from equation (A1), with the branch for alpha >= beta or alpha <= beta (or the one requested)."""
    with mp.workdps(mp.mp.dps + 40 + int(mp.log10(1 + R + S + X))):
        K = R + S + X
        if branch is None:
            branch = "alpha" if A >= B else "beta"
        if branch == "alpha":
            first = mp.hyp2f1(K, S + 1, K + 1, (A - B) / (A + TX), maxterms=MAXTERMS) * mp.exp(-K * mp.log(A + TX))
            second = mp.hyp2f1(K, S + 1, K + 1, (A - B) / (A + T), maxterms=MAXTERMS) * mp.exp(-K * mp.log(A + T))
        else:
            first = mp.hyp2f1(K, R + X, K + 1, (B - A) / (B + TX), maxterms=MAXTERMS) * mp.exp(-K * mp.log(B + TX))
            second = mp.hyp2f1(K, R + X, K + 1, (B - A) / (B + T), maxterms=MAXTERMS) * mp.exp(-K * mp.log(B + T))
        a0 = first - second
        alive = mp.exp(-(R + X) * mp.log(A + T) - S * mp.log(B + T))
        bracket = alive + S / K * a0
        return +(mp.loggamma(R + X) + R * mp.log(A) + S * mp.log(B) - mp.loggamma(R) + mp.log(bracket))


def route_closed(case):
    R, A, S, B, TX, T, D = map(exact, (case["r"], case["alpha"], case["s"], case["beta"], case["tx"], case["t"], case["delta"]))
    X = mp.mpf(case["x"])
    Z = D * (B + T)
    log_psi = (1 - S) * mp.log(Z) + mp.log(scaled_e(S, Z))
    log_det = (R * mp.log(A) + S * mp.log(B) + (S - 1) * mp.log(D) + mp.loggamma(R + X + 1) + log_psi
               - mp.loggamma(R) - (R + X + 1) * mp.log(A + T) - log_likelihood_a1(R, A, S, B, X, TX, T))
    return mp.exp(log_det)


def main():
    inputs = json.loads(open(sys.argv[1], encoding="utf-8").read())
    limit = mp.mpf(10) ** (-(DIGITS - 15))
    worst, cases = (mp.mpf(0), None), []
    for case in inputs["fixed"]:
        one, two = route_definition(case), route_closed(case)
        d = abs(one - two) / two
        if d > limit:
            raise SystemExit(f"{case['id']}: routes disagree by {mp.nstr(d, 5)}")
        if d > worst[0]:
            worst = (d, case["id"])
        value = float(two)
        if not (value == value and 2.0**-1022 <= value < float("inf")):
            raise SystemExit(f"{case['id']}: {value} is not a normal number")
        cases.append({"id": case["id"], "det": value})
    print(json.dumps({"digits": DIGITS, "largest_route_disagreement": mp.nstr(worst[0], 3), "case": worst[1]}), file=sys.stderr)
    out = {
        "schema": "pareto-nbd-det-expected-v1",
        "source": "Fader, Hardie and Lee (2005), Journal of Marketing Research 42(4), 415-430, equation (2), page 418",
        "answers_from": "route 2 (equation 2 with equation A1), rounded to the nearest binary64",
        "tolerance": TOLERANCE,
        "fixed": cases,
    }
    print(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
