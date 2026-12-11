#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent answers for two prediction corners: the gamma-gamma conditional
mean where p x + q - 1 nearly cancels, and the BG/BB activity with fixed
probabilities where the probability of the history is near or below the
binary64 underflow threshold.

Gamma-gamma, the conditional mean of Fader and Hardie's 2013 note on the
gamma-gamma model, equation 5, as the crate documents it:
    E(M | x, m) = p (v + x m) / (p x + q - 1), defined when p x + q > 1.
  Route 1: exact rational arithmetic (fractions.Fraction) on the binary64
  arguments.
  Route 2: mpmath at 400 significant digits, enough to hold p x + q - 1
  exactly for every sampled argument, from the weighted-average form
    E = w pv/(q - 1) + (1 - w) m,  w = (q - 1)/(p x + q - 1),
  when q != 1, and m + v/x when q == 1. It shares no operation with route 1.

BG/BB with fixed purchase probability p and dropout probability q, as the
crate documents it for one history (x purchases, last at tx, n opportunities):
    L = p^x (1-p)^(n-x) (1-q)^n
        + sum_{j=0}^{n-tx-1} p^x (1-p)^(tx-x+j) q (1-q)^(tx+j),
    P(alive at n+1) = p^x (1-p)^(n-x) (1-q)^(n+1) / L.
  Route 1: exact integer arithmetic, for K = n - tx up to 20,000. With
  p = P/U, 1-p = A/U, q = Q/V and
  1-q = B/V (U and V powers of two), every path carries the factor
  G = P^x A^(tx-x) B^tx / (U^tx V^tx), which cancels from the ratio exactly:
    P(alive) = (AB)^K B / ((AB)^K V + sum_{j<K} Q (AB)^j (UV)^(K-j)),
  The history has probability zero exactly when G or the denominator is
  zero; then the activity is undefined. For K above 20,000, where the exact
  integers grow too long, route 1 is mpmath at 120 significant digits summing
  the uncancelled paths one by one: the path alive through n and the K
  dropout paths, each the one before times (1-p)(1-q).
  Route 2: mpmath at 120 significant digits from the closed geometric sum
  derived here: with s = (1-p)(1-q),
    P(alive) = s^K (1-q) / (s^K + q (1 - s^K) / (1 - s))   (q > 0, s < 1),
  and s^K (1-q) / s^K = 1 - q when q == 0 or K == 0.
The two routes must agree to 1e-60 relative. The history log probability, ln G
plus the log of the bracket, is recorded from route 2 so that a reader can see
which side of the underflow threshold each case is on.

Inputs come from a seeded sample built with exact IEEE operations only (random
integers, ldexp, division and multiplication of binary64 numbers; no ln, exp
or pow of the platform), plus hand-chosen cases at the boundary. Each decimal
input string is the shortest round-trip form of its binary64 value. No library
output and no customer data supply a value.

Usage: python3 tools/reference/prediction_corners/generate.py [--overwrite]
Without --overwrite the generator refuses to replace existing files.
"""
import hashlib
import json
import math
import platform
import random
import sys
from fractions import Fraction
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / 'tests/fixtures/prediction_corners'
SEED = 20261202
DIGITS = 40
AGREEMENT = mp.mpf(10) ** -60
# Sample sizes per family.
GG_NEAR, GG_TINY_Q, GG_Q_FROM_P, BB_UNDER, BB_NUMERATOR = 220, 100, 120, 220, 80
GG_GATE = 16
# Above this K = n - tx, BG/BB route 1 sums the paths in mpmath instead of exact integers.
BB_EXACT_K = 20_000


def decimal(fr, digits=DIGITS):
    """A Fraction as a decimal string with `digits` significant digits, by integer arithmetic."""
    if fr == 0:
        return '0'
    sign = '-' if fr < 0 else ''
    fr = abs(fr)
    # An estimate of floor(log10(fr)) from the bit lengths, then corrected exactly.
    e = (fr.numerator.bit_length() - fr.denominator.bit_length()) * 30103 // 100000
    while Fraction(10) ** e > fr:
        e -= 1
    while Fraction(10) ** (e + 1) <= fr:
        e += 1
    scaled = round(fr * Fraction(10) ** (digits - 1 - e))
    if scaled >= 10 ** digits:
        e += 1
        scaled = round(fr * Fraction(10) ** (digits - 1 - e))
    s = str(scaled)
    return f'{sign}{s[0]}.{s[1:]}e{e}'


def to_mpf(fr):
    return mp.mpf(fr.numerator) / fr.denominator


def mpf_fraction(value):
    """An mpmath number as the exact Fraction of its binary value."""
    man, exp = value.man_exp
    return Fraction(man) * Fraction(2) ** exp


def same(a_fraction, b_mpf):
    a = to_mpf(a_fraction)
    if a == 0:
        return b_mpf == 0
    return abs(a - b_mpf) / abs(a) < AGREEMENT


def loguniform(rng, low_exponent, high_exponent):
    """A binary64 number in [2^low, 2^high), from exact operations."""
    return math.ldexp(1.0 + rng.random(), rng.randint(low_exponent, high_exponent - 1))


def show(x):
    s = repr(float(x))
    assert float(s) == x
    return s


# ----------------------------------------------------------------- gamma-gamma
def gg_route_exact(p, q, v, x, m):
    d = Fraction(p) * x + Fraction(q) - 1
    if d <= 0:
        return d, None
    return d, Fraction(p) * (Fraction(v) + x * Fraction(m)) / d


def gg_route_mpmath(p, q, v, x, m):
    mp.mp.dps = 400
    p, q, v, m = (mp.mpf(t) for t in (p, q, v, m))
    if q == 1:
        return m + v / x
    shape = p * x + q - 1
    if shape <= 0:
        return None
    w = (q - 1) / shape
    return w * p * v / (q - 1) + (1 - w) * m


def gg_case(ident, family, p, q, v, x, m):
    d, mean = gg_route_exact(p, q, v, x, m)
    second = gg_route_mpmath(p, q, v, x, m)
    if (mean is None) != (second is None):
        raise SystemExit(f'{ident}: routes disagree on existence')
    case = {
        'id': ident,
        'family': family,
        'parameters': {'p': show(p), 'q': show(q), 'v': show(v)},
        'x': x,
        'm': show(m),
        'exact_shape_minus_one': decimal(d, 25),
    }
    if mean is None:
        case['outcome'] = 'refusal'
        case['reason'] = 'p x + q - 1 <= 0 in exact arithmetic'
    else:
        if not same(mean, second):
            raise SystemExit(f'{ident}: routes differ')
        case['outcome'] = 'value'
        case['expected'] = decimal(mean)
    return case, mean


def gg_cases(rng):
    cases = [gg_case('gg-cancellation-example', 'hand', 0.003123562196147872,
                     0.00046009723268098263, 68.21390834569158, 320, 384.2772843898582)[0]]
    third = 1.0 / 3.0  # just below 1/3, so that 3 * third rounds up to one
    # Exact p x + q - 1 = q - 2^-54: negative, yet the rounded product is one.
    cases.append(gg_case('gg-negative-shape-rounds-positive', 'hand', third, 2.0 ** -60, 2.0, 3, 5.0)[0])
    # Exact p x + q - 1 = 2^-53 - 2^-54 = 2^-54: half the binary64 difference.
    cases.append(gg_case('gg-positive-shape-off-by-two', 'hand', third, 2.0 ** -53, 2.0, 3, 5.0)[0])
    # Exact zero: p x + q = 1 with q = 1 - p x representable.
    cases.append(gg_case('gg-exact-zero-shape', 'hand', 0.25, 0.5, 2.0, 2, 5.0)[0])

    def draw(family, low_q, high_q):
        while True:
            x = int(math.ldexp(1.0 + rng.random(), rng.randint(0, 16)))
            q = loguniform(rng, low_q, high_q)
            base = (1.0 - q) / x
            if rng.random() < 0.5:
                p = base
                for _ in range(rng.randint(0, 8)):
                    p = math.nextafter(p, math.inf if rng.random() < 0.5 else 0.0)
            else:
                delta = math.ldexp(1.0 + rng.random(), rng.randint(-62, -20))
                p = base + base * (delta if rng.random() < 0.5 else -delta)
            v = loguniform(rng, -10, 14)
            m = loguniform(rng, -7, 17)
            if not (p > 0 and math.isfinite(p)):
                continue
            ident = f'gg-{family}-{len(out[family])}'
            case, mean = gg_case(ident, family, p, q, v, x, m)
            if mean is not None and mean > Fraction(10) ** 300:
                continue  # too near the binary64 overflow to judge a rounded log
            out[family].append(case)
            return

    out = {'near': [], 'tiny-q': [], 'q-from-p': []}
    for _ in range(GG_NEAR):
        draw('near', -60, 0)
    for _ in range(GG_TINY_Q):
        draw('tiny-q', -80, -50)
    # q from p and x: 1 - p x in exact arithmetic, rounded once, then moved up to three units in the last
    # place, so that p x + q - 1 is zero or a few units in the last place of q. Its own stream, so that the
    # draws above and the BG/BB draws below do not depend on it.
    own = random.Random(SEED + 1)
    while len(out['q-from-p']) < GG_Q_FROM_P:
        x = int(math.ldexp(1.0 + own.random(), own.randint(0, 16)))
        mode = own.random()
        if mode < 0.5:
            p = (0.5 + 0.5 * own.random()) / x
        elif mode < 0.67:
            p = (0.01 + 0.49 * own.random()) / x
        else:  # p x just below one, so that q is tiny and p x - 1 needs the low part of the product
            p = 1.0 / x
            for _ in range(own.randint(1, 64)):
                p = math.nextafter(p, 0.0)
        q = float(1 - Fraction(p) * x)
        for _ in range(own.randint(0, 3)):
            q = math.nextafter(q, math.inf if own.random() < 0.5 else 0.0)
        v = loguniform(own, -10, 14)
        m = loguniform(own, -7, 17)
        if not (0 < p and 0 < q and math.isfinite(q)):
            continue
        case, mean = gg_case(f'gg-q-from-p-{len(out["q-from-p"])}', 'q-from-p', p, q, v, x, m)
        if mean is not None and mean > Fraction(10) ** 300:
            continue
        out['q-from-p'].append(case)
    # The binary64 direct form (p x - 1) + q or (q - 1) + p x close to the exact p x + q - 1 but outside the
    # agreement of 2^-44 at which the crate keeps the direct form: one by hand, at about 2^-40, and draws at
    # 2^-42 to 2^-41, so that a mean from the direct form is off by more than 2^-42. Its own stream, appended
    # after the families above.
    gate = [gg_case('gg-direct-form-near-gate', 'gate', 0.00013797292977978088, 0.9357116482614886,
                    20.0, 466, 50.0)[0]]
    own = random.Random(SEED + 2)
    while len(gate) < GG_GATE + 1:
        x = int(math.ldexp(1.0 + own.random(), own.randint(0, 12)))
        q = loguniform(own, -12, 0)
        delta = math.ldexp(1.0 + own.random(), own.randint(-16, -8))
        p = (1.0 - q) / x * (1.0 + (delta if own.random() < 0.5 else -delta))
        v = loguniform(own, -10, 14)
        m = loguniform(own, -7, 17)
        if not (p > 0 and math.isfinite(p)):
            continue
        a = p * x
        direct = (a - 1.0) + q if a >= 1.0 else (q - 1.0) + a
        d = Fraction(p) * x + Fraction(q) - 1
        if d <= 0 or not (Fraction(2) ** -42 <= abs(Fraction(direct) - d) / d <= Fraction(2) ** -41):
            continue
        case, mean = gg_case(f'gg-gate-{len(gate) - 1}', 'gate', p, q, v, x, m)
        if mean is not None and mean > Fraction(10) ** 300:
            continue
        gate.append(case)
    return cases + out['near'] + out['tiny-q'] + out['q-from-p'] + gate


# ------------------------------------------------------------------------ BG/BB
def parts(value):
    fr = Fraction(value)
    return fr.numerator, fr.denominator  # denominator is a power of two


def bb_route_paths(n, tx, x, p, q):
    """Route 1 for K above BB_EXACT_K: every uncancelled path, summed one by one at 120 digits."""
    mp.mp.dps = 120
    p, q = mp.mpf(p), mp.mpf(q)
    k = n - tx
    shared = p ** x * (1 - p) ** (tx - x) * (1 - q) ** tx
    s = (1 - p) * (1 - q)
    stay, dropped, path = shared, mp.mpf(0), shared * q
    for _ in range(k):
        dropped += path
        path *= s
        stay *= s
    total = stay + dropped
    if total == 0:
        return None
    return mpf_fraction(stay * (1 - q) / total)


def bb_route_exact(n, tx, x, p, q):
    if n - tx > BB_EXACT_K:
        return bb_route_paths(n, tx, x, p, q)
    P, U = parts(p)
    Q, V = parts(q)
    A, B = U - P, V - Q
    if (P == 0 and x > 0) or (A == 0 and tx > x) or (B == 0 and tx > 0):
        return None
    k = n - tx
    ab, uv = A * B, U * V
    silent = ab ** k
    # Path by path: sum_{j<K} (AB)^j (UV)^(K-1-j), one path added per step.
    paths, ab_j = 0, 1
    for _ in range(k):
        paths = paths * uv + ab_j
        ab_j *= ab
    denominator = silent * V + Q * uv * paths
    if denominator == 0:
        return None
    return Fraction(silent * B, denominator)


def bb_route_mpmath(n, tx, x, p, q):
    mp.mp.dps = 120
    p, q = mp.mpf(p), mp.mpf(q)
    k = n - tx
    s = (1 - p) * (1 - q)
    silent = s ** k
    if q == 0 or k == 0:
        rest = silent
        alive = (1 - q) if rest != 0 else None
    else:
        rest = silent + q * (1 - silent) / (1 - s)
        alive = silent * (1 - q) / rest if rest != 0 else None

    def ln_power(base, e):
        return mp.mpf(0) if e == 0 else (e * mp.log(base) if base > 0 else -mp.inf)
    ln_common = ln_power(p, x) + ln_power(1 - p, tx - x) + ln_power(1 - q, tx)
    ln_history = ln_common + (mp.log(rest) if rest > 0 else -mp.inf)
    if ln_common == -mp.inf:
        alive = None
    return alive, ln_history


def bb_case(ident, family, n, tx, x, p, q):
    first = bb_route_exact(n, tx, x, p, q)
    second, ln_history = bb_route_mpmath(n, tx, x, p, q)
    if (first is None) != (second is None):
        raise SystemExit(f'{ident}: routes disagree on existence')
    case = {
        'id': ident,
        'family': family,
        'history': {'n': n, 'tx': tx, 'x': x},
        'p': show(p),
        'q': show(q),
        'log2_history_probability': 'zero' if ln_history == -mp.inf
        else mp.nstr(ln_history / mp.log(2), 8),
    }
    if first is None:
        case['outcome'] = 'refusal'
        case['reason'] = 'the history has probability zero'
    else:
        if not same(first, second):
            raise SystemExit(f'{ident}: routes differ')
        case['outcome'] = 'value'
        case['expected'] = decimal(first)
    return case, first, ln_history


def bb_cases(rng):
    hand = [
        ('bb-underflow-example', 1963, 1960, 1301, 0.72, 0.07),
        ('bb-certain-purchase-silent', 1101, 1100, 1100, 1.0, 0.5),   # alive 0 exactly
        ('bb-certain-purchase-to-the-end', 1100, 1100, 1100, 1.0, 0.5),  # no period after tx: alive 1 - q
        ('bb-no-dropout-underflow', 2000, 1999, 1000, 0.5, 0.0),      # alive 1 exactly
        ('bb-subnormal-p', 3, 3, 3, 5e-324, 0.5),                    # alive 1 - q
        ('bb-subnormal-q', 2010, 2000, 1000, 0.5, 5e-324),
        ('bb-impossible-gap', 1600, 1500, 1000, 1.0, 0.3),           # p = 1 and a silent period before tx
        ('bb-impossible-silence', 1101, 1100, 1100, 1.0, 0.0),       # p = 1, q = 0, silent after tx
    ]
    cases = [bb_case(*c[:1], 'hand', *c[1:])[0] for c in hand]
    out = {'under': [], 'numerator': []}
    lo, hi = -1400 * mp.log(2), -850 * mp.log(2)  # bounds of the accepted history log probability

    def probability():
        return math.ldexp(rng.randint(1, 2 ** 53 - 1), -53)

    while len(out['under']) < BB_UNDER:
        p = probability()
        q = loguniform(rng, -14, -1)
        tx = rng.randint(10, 12000)
        x = min(tx, max(1, int(p * tx * (0.5 + rng.random()))))
        k = rng.randint(0, 40)
        alive, ln_history = bb_route_mpmath(tx + k, tx, x, p, q)
        if alive is None or not (lo <= ln_history <= hi) or alive < mp.mpf(10) ** -300:
            continue
        case = bb_case(f'bb-under-{len(out["under"])}', 'under', tx + k, tx, x, p, q)[0]
        out['under'].append(case)

    low, high = mp.mpf(2) ** -1070, mp.mpf(2) ** -1005  # bounds of the accepted alive path
    while len(out['numerator']) < BB_NUMERATOR:
        p = math.ldexp(rng.randint(2 ** 51, 2 ** 53 - 1), -53)  # p in [0.25, 1)
        q = loguniform(rng, -8, -1)
        tx = rng.randint(1, 60)
        x = min(tx, max(1, int(p * tx * (0.5 + rng.random()))))
        k = rng.randint(100, 2500)
        alive, ln_history = bb_route_mpmath(tx + k, tx, x, p, q)
        if alive is None or alive < mp.mpf(10) ** -300:
            continue
        numerator = alive * mp.exp(ln_history)
        if not (low < numerator < high and ln_history > -900 * mp.log(2)):
            continue
        case = bb_case(f'bb-numerator-{len(out["numerator"])}', 'numerator', tx + k, tx, x, p, q)[0]
        out['numerator'].append(case)
    # Long silences after the last purchase, n - tx from 200,000 to 1,000,000, with p and q so small that the
    # history probability is below 2^-970 while the activity is from 0.2 to 0.8. Each p and q is a power of two
    # plus small terms chosen so that 1 - p, 1 - q or (1 - p)(1 - q) lies nearly half a unit in the last place
    # from the nearest binary64 number. Appended after the draws above.
    long = [
        ('bb-long-1', 1_000_030, 30, 30, 2.0 ** -40 + 2.0 ** -54 + 2.0 ** -75, 2.0 ** -20 + 2.0 ** -54 + 2.0 ** -70),
        ('bb-long-2', 1_000_030, 30, 30, 2.0 ** -40 + 2.0 ** -54 + 2.0 ** -75, 2.0 ** -20 + 2.0 ** -70),
        ('bb-long-3', 500_040, 40, 35, 2.0 ** -30 + 2.0 ** -70, 3 * 2.0 ** -22 + 2.0 ** -54 + 2.0 ** -72),
        ('bb-long-4', 200_030, 30, 30, 2.0 ** -35 + 2.0 ** -54 + 2.0 ** -72, 2.0 ** -17 + 2.0 ** -54 + 2.0 ** -68),
        ('bb-long-5', 1_000_028, 28, 28, 2.0 ** -42 + 2.0 ** -54 + 2.0 ** -76, 2.0 ** -22 + 2.0 ** -54 + 2.0 ** -72),
    ]
    out['long'] = [bb_case(ident, 'long', n, tx, x, p, q)[0] for ident, n, tx, x, p, q in long]
    return cases + out['under'] + out['numerator'] + out['long']


README = """# Prediction corners: gamma-gamma cancellation and BG/BB underflow

Independent answers for two corners of the prediction functions.

`gamma_gamma.json`: the gamma-gamma conditional mean `p (v + x m) / (p x + q - 1)`
where `p x + q - 1` is far smaller than its terms, so that forming it in binary64
can change its value or its sign. {gg} cases: {gg_hand} chosen by hand, {gg_near}
with `q` from 2^-60 to 1 and {gg_tiny} with `q` from 2^-80 to 2^-50, and `p` within
a few units in the last place or a relative 2^-62 to 2^-20 of `(1 - q) / x`; and
{gg_qp} with `p x` from 0.5 to 1 (half the draws), from 0.01 to 0.5 (a sixth), or
`p` from one to 64 units in the last place below `1 / x` (a third), and `q` equal
to `1 - p x` in exact arithmetic, rounded once and moved by up to three units in
the last place, so that `p x + q - 1` is zero or a few units in the last place of
`q`. {gg_gate} more have the binary64 form `(p x - 1) + q` or `(q - 1) + p x`
close to the exact `p x + q - 1` but not within 2^-44 of it, relative to it:
one chosen by hand, at about 2^-40, and {gg_gate_drawn} drawn at 2^-42 to 2^-41, so
that a mean from that form is off by more than 2^-42.
{gg_refusals} have `p x + q <= 1` in exact arithmetic, where the mean does not
exist and the crate must refuse.

`bgbb.json`: the BG/BB probability of being alive at opportunity `n + 1` with
fixed purchase probability `p` and dropout probability `q`, for histories whose
probability is near or below the binary64 underflow threshold. {bb} cases: {bb_hand}
chosen by hand at the boundary values 0, 1 and the smallest subnormal number,
{bb_under} with a history probability from 2^-1400 to 2^-850, and {bb_num} with a
history probability above 2^-900 and a probability of the alive path from
2^-1070 to 2^-1005, and {bb_long} chosen by hand with `n - tx` from 200,000 to
1,000,000, `p` from 2^-42 to 2^-30 and `q` from 2^-22 to 2^-17, where the
history probability is below 2^-970 and the activity is from 0.2 to 0.8; `1 - p`,
`1 - q` or `(1 - p)(1 - q)` lies nearly half a unit in the last place from the
nearest binary64 number.
{bb_refusals} histories have probability zero; there the activity is undefined
and the crate must refuse.

Sources: Peter S. Fader and Bruce G. S. Hardie, 2013, "The Gamma-Gamma Model of
Monetary Value", the authors' technical note, not peer reviewed, equation 5 (the
conditional mean), <https://www.brucehardie.com/notes/025/gamma_gamma.pdf>;
Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee, 2005, "RFM and CLV: Using
Iso-Value Curves for Customer Base Analysis", Journal of Marketing Research
42(4), 415-430, DOI 10.1509/jmkr.2005.42.4.415; Peter S. Fader, Bruce G. S.
Hardie and Jen Shang, 2010, "Customer-Base Analysis in a Discrete-Time
Noncontractual Setting", Marketing Science 29(6), 1086-1108,
DOI 10.1287/mksc.1100.0580, for the BG/BB model with fixed probabilities. The
closed geometric form of route 2 for BG/BB is derived here.

`tools/reference/prediction_corners/generate.py` writes every file here. Every
expected value is computed by two routes that must agree to 1e-60 relative:
exact rational or integer arithmetic on the binary64 arguments (for BG/BB with
`n - tx` above 20,000, mpmath at 120 significant digits summing every path one
by one), and mpmath at 120 or 400 significant digits from a different form.
Expected values have 40 significant digits. Inputs come from a seeded sample
(seed {seed}) built with exact IEEE operations, plus the hand-chosen cases. No
customer data, published example data or library output supplies a value. The
generator refuses to overwrite without `--overwrite`. `manifest.json` records
the Python and mpmath versions and the SHA-256 of every other file. Expected
values must not be changed to make a test pass.
"""


def main():
    overwrite = '--overwrite' in sys.argv[1:]
    rng = random.Random(SEED)
    gg = gg_cases(rng)
    bb = bb_cases(rng)
    common = {
        'schema': 1,
        'digits': DIGITS,
        'agreement': 'relative difference between the two routes below 1e-60',
    }
    files = {
        'gamma_gamma.json': (json.dumps(dict(common, cases=gg), indent=2) + '\n').encode(),
        'bgbb.json': (json.dumps(dict(common, cases=bb), indent=2) + '\n').encode(),
    }
    count = lambda rows, key, value: sum(1 for r in rows if r[key] == value)  # noqa: E731
    files['README.md'] = README.format(
        gg=len(gg), gg_hand=count(gg, 'family', 'hand'), gg_near=count(gg, 'family', 'near'),
        gg_tiny=count(gg, 'family', 'tiny-q'), gg_qp=count(gg, 'family', 'q-from-p'),
        gg_gate=count(gg, 'family', 'gate'), gg_gate_drawn=count(gg, 'family', 'gate') - 1,
        gg_refusals=count(gg, 'outcome', 'refusal'),
        bb=len(bb), bb_hand=count(bb, 'family', 'hand'), bb_under=count(bb, 'family', 'under'),
        bb_num=count(bb, 'family', 'numerator'), bb_long=count(bb, 'family', 'long'),
        bb_refusals=count(bb, 'outcome', 'refusal'),
        seed=SEED).encode()
    for name in ('LICENSE-MIT', 'LICENSE-APACHE'):
        files[name] = (ROOT / name).read_bytes()
    manifest = {
        'schema': 1,
        'generator': 'tools/reference/prediction_corners/generate.py',
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'python': platform.python_version(),
        'mpmath': mp.__version__,
        'mpmath_backend': mp.libmp.BACKEND,
        'seed': SEED,
        'cases': {'gamma_gamma': len(gg), 'bgbb': len(bb)},
        'files': {n: {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
                  for n, b in sorted(files.items())},
    }
    files['manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    DEST.mkdir(parents=True, exist_ok=True)
    existing = [n for n in files if (DEST / n).exists()]
    if existing and not overwrite:
        raise SystemExit('Refusing to overwrite ' + ', '.join(existing) + '; pass --overwrite')
    for name, data in files.items():
        (DEST / name).write_bytes(data)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
