#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer key for clv::discounted_transactions_value, margin * expected_spend * discounted_transactions.

Usage: python3 -B generate.py OUT_FOLDER [--route both|1|2]

Writes inputs.json, expected.json and runtime.json into OUT_FOLDER. Every input is a binary64 number, stored as its
64-bit pattern in hexadecimal. The expected value is the exact product of the three inputs rounded once to the nearest
binary64 number, ties to even, computed by two independent routes:

  route 1: the exact product as fractions.Fraction, rounded by integer arithmetic on the binary64 grid written here;
  route 2: the exact product as decimal.Decimal at 2,500 digits with the Inexact signal trapped, then rounded by
           Python's own correctly rounded conversion of a decimal string to float.

With --route both (the default) the generator stops when the two routes disagree on any case. --route 1 or --route 2
writes expected.json from that route alone, so a reviewer can compare the bytes of each route from a clean start.
Standard library only; the crate is never called. The ties that only the bits dropped by the crate's fold decide were
found once by search_ties.py and are held in DROPPED_BIT_TIES as fixed bit patterns; this script checks each of them
again before it computes the expected values.
"""

import decimal
import hashlib
import json
import math
import random
import struct
import sys
from fractions import Fraction
from pathlib import Path

DECIMAL_DIGITS = 2500
MIN_NORMAL = Fraction(2) ** -1022
SEED = 20051105
SEARCH_SEED = 20251114
README = """# Answer key for the customer value from discounted expected transactions

`clv::discounted_transactions_value(margin, expected_spend, discounted_transactions)` is
`margin * expected_spend * discounted_transactions`, equation (1) on page 417 of Peter S. Fader, Bruce G. S. Hardie and
Ka Lok Lee (2005), "RFM and CLV: Using Iso-Value Curves for Customer Base Analysis", Journal of Marketing Research
42(4), 415-430, https://doi.org/10.1509/jmkr.2005.42.4.415.

All inputs are synthetic. Each input is stored as its binary64 bit pattern in hexadecimal; `readable` repeats it in
decimal for people. Each expected value is the exact product of the three inputs rounded once to the nearest binary64
number, ties to even, and is compared bit for bit. A refusal names the first failed check: `margin` (not finite),
`margin_fraction` (above 1: the margin is a fraction of revenue), `spend`, `transactions`, `overflow` (the rounded
product is infinite) or `underflow` (no input is zero and the rounded product is below 2^-1022 in magnitude). Any zero
input gives positive zero. A negative margin, for a customer served at a loss, has no lower limit.

Every case with a finite margin above 1 is followed by a companion case of the same family with the suffix
`_fraction`: the margin divided by a power of two into [0.5, 1), and the expected spend, or else the discounted
transactions, multiplied by the same power where that is exact. The exact product and the significands of the three
inputs are unchanged, so the companion tests the same rounding as the case it follows; {companions} cases have one.

The key has {cases} cases: {values} values and {refusals} refusals. The last {tail_text}, test the rounding of the
longest products. The crate forms the exact product of the three
significands, of up to 159 bits, folds it to 128 bits and keeps the dropped bits as one flag. In these cases the bits
below the kept 53 are exactly one half down to the fold, so only the dropped bits decide that the product rounds up.
They cover products of 157, 158 and 159 bits; a kept part that is even, odd, or all ones so that the result rounds up
into the next power of two; only the lowest, only the highest, all or some of the dropped bits set; and positive and
negative margins. `search_ties.py` in the same folder found them once with the Python standard library. The generator
holds them as fixed bit patterns and checks each one again.

Two independent routes computed every value and agree on every bit: exact `fractions.Fraction` arithmetic with an
integer rounding to the binary64 grid, and exact `decimal` multiplication at 2,500 digits, rounded by Python's
correctly rounded conversion from a decimal string. The generator is `tools/reference/customer_value/generate.py`; it
uses the Python standard library only and never calls the crate. `runtime.json` records the Python version.
`manifest.json` records the SHA-256 and size of every other file. An expected answer is never rewritten to make a test
pass.
"""


# Ties that only the bits dropped by the crate's fold to 128 bits decide: the bit length of the exact significand
# product, the kept part, which dropped bits are set, and the bit patterns of the margin, the expected spend and the
# discounted transactions. The rows up to the last one are the output of search_ties.py, unchanged. The last row is one
# more case, found by a separate search: a product whose 53 kept bits are even, so a rounding that
# ignored the dropped bits would return 0x3423c9e5e4033e48 in place of 0x3423c9e5e4033e49.
DROPPED_BIT_TIES = [
    (157, "even", "lowest", 0x3fe0f99d6eb1a729, 0x401a67db7db7c877, 0x406232cf99b7b2ef),
    (157, "even", "lowest", 0xbfe0ce4d2205aa7f, 0x4068a8d152a5e6a7, 0x403043e8afe60d69),
    (157, "even", "highest", 0x3fe06ef45091ad44, 0x4030ab69ac000000, 0x3fcdaf4bcc1e0753),
    (157, "even", "highest", 0xbfe083c95e800000, 0x40675e83c326cb20, 0x3ff51303f291c49d),
    (157, "even", "all", 0x3fe0fedc75c6b2e5, 0x4035386e275585cb, 0x3fb4e4a1ccc914d9),
    (157, "even", "all", 0xbfe13d931c03c6db, 0x40118cbc1fa96da7, 0x3f728415e099e78b),
    (157, "even", "random", 0x3fe05256c3507c09, 0x4029e24b4222fd2a, 0x3f82d2d7d22aab99),
    (157, "even", "random", 0xbfe069346cf22f0f, 0x40278eb678a2111c, 0x4053d90ac4d18d5b),
    (157, "odd", "lowest", 0x3fe406ae1dea7701, 0x4094f1aebb9a1de9, 0x3f926b57d0ec2b59),
    (157, "odd", "lowest", 0xbfe188aa376fa287, 0x403223746845250f, 0x3f86f70dec7a4f59),
    (157, "odd", "highest", 0x3fe0973f7099c000, 0x4010cf5f8d64c000, 0x3fb79768299707ad),
    (157, "odd", "highest", 0xbfe3623fcaf43680, 0x4053900347e00000, 0x3f9341a92471b35b),
    (157, "odd", "all", 0x3fe0d013815a3835, 0x40153ac7c403a0f7, 0x3f7410beff9a5375),
    (157, "odd", "all", 0xbfe0476a6d00411d, 0x408bce24f16af2ff, 0x3fa13f230d8ed835),
    (157, "odd", "random", 0x3fe0eec228065dae, 0x4038c3405417313c, 0x3f906869fdbd4e87),
    (157, "odd", "random", 0xbfe2a6842ac8ffa1, 0x4054f86a8fe6498b, 0x3f72685fcc0209e9),
    (158, "even", "lowest", 0x3fec69dfd4ef94a7, 0x402f9baa8cb42723, 0x3f812ef2ae2a5d7d),
    (158, "even", "lowest", 0xbfe550576c955fa1, 0x3ffa2c0558ad505d, 0x3fbb867334d393d5),
    (158, "even", "highest", 0x3fe496b2cdfc0640, 0x3ffc7b8756800000, 0x3f94c7c5094feeed),
    (158, "even", "highest", 0xbfe0ae4bb2723380, 0x401f33df83400000, 0x403c48aa620f55f3),
    (158, "even", "all", 0x3fe0911617d365ad, 0x406ace102b7942eb, 0x3f7dcf074cbf48d1),
    (158, "even", "all", 0xbfe7937de766f297, 0x407ad2fba8e789d7, 0x3fa933d9c1cf52cf),
    (158, "even", "random", 0x3fe024ba0bf1894d, 0x408e63c32d15819a, 0x406ad0c0b5d8d6f9),
    (158, "even", "random", 0xbfeaa660b7ac2ea2, 0x408b1926276c7f4e, 0x40317b0d06a349a7),
    (158, "odd", "lowest", 0x3fe1fa844b0310f3, 0x4079753201768435, 0x3f82afc4785688af),
    (158, "odd", "lowest", 0xbfe3a9a7b0b9a9bb, 0x3ffbcee2dc658cdb, 0x4035ca2a67476b49),
    (158, "odd", "highest", 0x3fe2be6406ebbe00, 0x409a867d3eb00000, 0x3fd13d2c5b43ed9d),
    (158, "odd", "highest", 0xbfe332926ad18000, 0x403db24c4b214000, 0x4000e8b6363ff54f),
    (158, "odd", "all", 0x3fe81b625bfdbbb3, 0x40196f457d5c70d1, 0x404925d536c7f575),
    (158, "odd", "all", 0xbfe0a04cd2f9a351, 0x409cf114c778144d, 0x3fc9af3086b9870b),
    (158, "odd", "random", 0x3fe35d1266373e79, 0x4047d6bcc7f4ed07, 0x404787204ff5f287),
    (158, "odd", "random", 0xbfe0e5042ff3fa4f, 0x401dad89413c6a94, 0x3f7f247d6e599c29),
    (159, "even", "lowest", 0x3fe2200cb6e8e3c9, 0x409ec51483bd551f, 0x402ed190c038b967),
    (159, "even", "lowest", 0xbfe73982becb216b, 0x4098742b62c516e9, 0x3fef8dd1365fc54b),
    (159, "even", "highest", 0x3fe81dca9a000000, 0x405fb85fc7b36420, 0x4026995c20b337e5),
    (159, "even", "highest", 0xbfeaa28d54537210, 0x404bd4126c000000, 0x4036f963a5f48633),
    (159, "even", "all", 0x3fe934c0fd2b62b7, 0x409967dea043c36f, 0x406f35731fea0a17),
    (159, "even", "all", 0xbfec360945a1c283, 0x3ffcdb012620e2a9, 0x3fe442fa9b1d5f4d),
    (159, "even", "random", 0x3fe68ccd2ce8ca1d, 0x405a9790d2939a8a, 0x3fafb931a17469db),
    (159, "even", "random", 0xbfe676cebece5ec6, 0x406d82717e1c9e8f, 0x3faa9d17720473a1),
    (159, "odd", "lowest", 0x3fe5ade2a3e45321, 0x405ee168a56a0599, 0x402cdbd27d7ac289),
    (159, "odd", "lowest", 0xbfe75e2ece188543, 0x408fd36829ddf3e3, 0x3f7c3dac8f44fcd9),
    (159, "odd", "highest", 0x3fe8be37594d9580, 0x404f0bc7be800000, 0x3fde52ab2e6f36ff),
    (159, "odd", "highest", 0xbfe2c26c84740000, 0x402f6012fcba1000, 0x404ca5217326d515),
    (159, "odd", "all", 0x3febb15ae7b77a85, 0x404f7b2a049baebd, 0x405ac21a612bc12f),
    (159, "odd", "all", 0xbfeac36cbf4e1e21, 0x403c3899c2580ff9, 0x3fdb6439a71f30d7),
    (159, "odd", "random", 0x3feac5c5c7b42ce9, 0x409c8403f5d32d45, 0x405b5ae1b9191479),
    (159, "odd", "random", 0xbfed3d90cb1bb16f, 0x3ffe3dc1172cdfeb, 0x3fcbdb508a2a0509),
    (157, "all ones", "random", 0x3fe74cb4e1011af3, 0x402071b0d6d87b1f, 0x402561918bdb40ed),
    (157, "all ones", "random", 0xbfe00e5eea4c4ab9, 0x40711ffc74852e3a, 0x3f7dcb1a9f7df5bf),
    (158, "all ones", "random", 0x3fe14eb00227a6bc, 0x409e5d75cc8d6bf2, 0x400f2cf2008b472f),
    (158, "all ones", "random", 0xbfe2c41fac8f3cbc, 0x408d1ff5a4dabe63, 0x403dfa016b0f29dd),
    (158, "even", "random", 0x3d9dcd1c41cd8719, 0x0cd46d344210a6ac, 0x6990a4db1792a4bf),
]


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def from_bits(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def round_route_1(q):
    """Round a Fraction with a power-of-two denominator to binary64, ties to even, by integer arithmetic."""
    if q == 0:
        return 0.0
    sign = -1 if q < 0 else 1
    q = abs(q)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if Fraction(2) ** e > q:
        e -= 1
    # Now 2^e <= q < 2^(e+1).
    if e >= 1024:
        return sign * math.inf
    k = max(e - 52, -1074)
    scaled = q / Fraction(2) ** k
    m = scaled.numerator // scaled.denominator
    rest = scaled - m
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and m % 2 == 1):
        m += 1
    if m == 2**53:
        m, k = 2**52, k + 1
    if m * Fraction(2) ** k >= Fraction(2) ** 1024:
        return sign * math.inf
    return sign * math.ldexp(m, k)


def product_route_1(a, b, c):
    return round_route_1(Fraction(a) * Fraction(b) * Fraction(c))


def product_route_2(a, b, c):
    context = decimal.Context(prec=DECIMAL_DIGITS, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN, traps=[decimal.Inexact])
    exact = context.multiply(context.multiply(decimal.Decimal(a), decimal.Decimal(b)), decimal.Decimal(c))
    return float(str(exact))


def outcome(margin, spend, transactions, product):
    """The crate's contract: refusal reason, or the value. product is called only when a value can result."""
    if not math.isfinite(margin):
        return ("refusal", "margin")
    if margin > 1:
        return ("refusal", "margin_fraction")
    if not math.isfinite(spend) or spend < 0:
        return ("refusal", "spend")
    if not math.isfinite(transactions) or transactions < 0:
        return ("refusal", "transactions")
    if margin == 0 or spend == 0 or transactions == 0:
        return ("value", 0.0)
    r = product(margin, spend, transactions)
    if math.isinf(r):
        return ("refusal", "overflow")
    if abs(r) < float(MIN_NORMAL):
        return ("refusal", "underflow")
    return ("value", r)


def significand(x):
    """The integer significand of a finite nonzero binary64 number, as the crate forms it: 53 bits when normal."""
    b = bits(x) & 0x7FFF_FFFF_FFFF_FFFF
    return (b & (2**52 - 1)) | (2**52 if b >> 52 else 0)


def dropped_bit_tie(m, s, t):
    """(n, kept, dropped) for a tie that only the bits dropped by the crate's fold to 128 bits decide, else None.

    P is the exact product of the three integer significands and n its bit length. For a normal result the crate keeps
    the top 53 bits of P, rounds on the L = n - 53 bits below them, and keeps the lowest n - 128 bits only as one flag.
    A tie of this kind has its L lower bits equal to 2^(L-1) + delta with 0 < delta < 2^(n-128). kept is "even",
    "odd" or "all ones" (the result rounds up into the next power of two); dropped says which bits of delta are set.
    """
    if abs(Fraction(m) * Fraction(s) * Fraction(t)) < MIN_NORMAL:
        return None
    p = significand(m) * significand(s) * significand(t)
    n = p.bit_length()
    low, fold = n - 53, n - 128
    if fold < 1:
        return None
    delta = p % 2**low - 2 ** (low - 1)
    if not 0 < delta < 2**fold:
        return None
    kept = p >> low
    kept = "all ones" if kept == 2**53 - 1 else ("odd" if kept % 2 else "even")
    dropped = {1: "lowest", 2 ** (fold - 1): "highest", 2**fold - 1: "all"}.get(delta, "random")
    return n, kept, dropped


def ulp_neighbours(x, n):
    """x and n binary64 neighbours on each side, finite and positive only."""
    out = []
    b = bits(x)
    for d in range(-n, n + 1):
        y = from_bits(b + d)
        if math.isfinite(y) and y > 0:
            out.append(y)
    return out


def nearest_finite(q):
    """The binary64 number nearest a positive Fraction, the largest finite one in place of infinity."""
    x = round_route_1(q)
    return 1.7976931348623157e308 if math.isinf(x) else x


def cases():
    rng = random.Random(SEED)
    out = []

    def add(family, m, s, t):
        m, s, t = float(m), float(s), float(t)
        out.append((family, m, s, t))
        # A margin above 1 refuses. The companion case divides the margin by a power of two into [0.5, 1) and
        # multiplies the expected spend, or else the discounted transactions, by the same power where that is
        # exact. The exact product and the significands are unchanged, so the companion tests the same rounding.
        if math.isfinite(m) and m > 1:
            e = math.frexp(m)[1]
            fraction = math.ldexp(m, -e)
            for i, x in ((1, s), (2, t)):
                try:
                    y = math.ldexp(x, e)
                except OverflowError:
                    continue
                if math.isfinite(y) and math.ldexp(y, -e) == x:
                    row = [fraction, s, t]
                    row[i] = y
                    out.append((family + "_fraction", *row))
                    break

    # Ordinary values: margins 0.05 to 0.9, spend 1 to 10,000, discounted transactions 0.001 to 500.
    for m in [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9]:
        for s in [1.0, 7.5, 19.99, 35.0, 120.0, 999.95, 10000.0]:
            for t in [0.001, 0.37, 1.0, 2.5, 13.7, 88.8, 500.0]:
                add("ordinary", m, s, t)
    for _ in range(40):
        add("ordinary_random", rng.uniform(0.05, 0.9), rng.uniform(1, 10000), rng.uniform(0.001, 500))
    # A customer served at a loss.
    for m in [-0.9, -0.3, -0.05, -1e-300, -1e300]:
        for s, t in [(35.0, 2.5), (10000.0, 500.0), (1.0, 0.001)]:
            add("negative_margin", m, s, t)
    # Zeros, including negative zero and zeros next to extreme values.
    big, tiny = 1.7976931348623157e308, 5e-324
    for z in [0.0, -0.0]:
        for other in [(0.3, 35.0), (-0.3, 35.0), (big, big), (tiny, tiny), (big, tiny)]:
            add("zero", z, other[0], other[1])
            add("zero", other[0], z, other[1]) if other[0] >= 0 else None
            add("zero", other[0], other[1], z)
    add("zero", 0.0, 0.0, 0.0)
    # Overflow threshold: the exact product near 2^1024 - 2^970, where rounding reaches infinity.
    threshold = Fraction(2) ** 1024 - Fraction(2) ** 970
    for a, b in [(1.0, 1.0), (0.5, 2.0), (0.9, 12345.678), (3.0, 1.0 / 3.0), (2.0**-500, 2.0**500), (1e-300, 1e300), (-0.75, 4096.5)]:
        c = nearest_finite(threshold / (abs(Fraction(a)) * Fraction(b)))
        for c2 in ulp_neighbours(c, 2):
            add("near_largest", a, b, c2)
    # The largest finite number itself, by several orders.
    add("near_largest", big, 1.0, 1.0)
    add("near_largest", 1.0, big, 1.0)
    add("near_largest", 1.0, 1.0, big)
    add("near_largest", -big, 1.0, 1.0)
    # Normal threshold: near 2^-1022, and the tie 2^-1022 - 2^-1075 that rounds up to it.
    low = Fraction(2) ** -1022 - Fraction(2) ** -1075
    for a, b in [(1.0, 1.0), (0.5, 2.0), (0.9, 12345.678), (2.0**500, 2.0**-500), (1e300, 1e-300), (-0.6, 0.001)]:
        for target in [MIN_NORMAL, low]:
            c = nearest_finite(target / (abs(Fraction(a)) * Fraction(b)))
            for c2 in ulp_neighbours(c, 2):
                add("near_smallest_normal", a, b, c2)
    add("near_smallest_normal", 2.0 - 2.0**-52, 2.0**-1023, 1.0)
    add("near_smallest_normal", 2.0 - 2.0**-52, 2.0**-500, 2.0**-523)
    add("near_smallest_normal", 2.0 - 2.0**-51, 2.0**-500, 2.0**-523)
    add("near_smallest_normal", 2.0**-1022, 1.0, 1.0)
    add("near_smallest_normal", 1.0, 2.0**-1022, 1.0)
    # Products where some order of floating-point multiplication overflows or underflows and the result does not.
    for e in [512, 520, 530, 542]:
        add("order_overflow", 2.0**e * 1.25, 2.0**e * 1.5, 2.0 ** (-2 * e + 10) * 1.75)
        add("order_overflow", 2.0 ** (-2 * e + 10) * 1.75, 2.0**e * 1.25, 2.0**e * 1.5)
    for e in [512, 514, 516]:
        add("order_underflow", 2.0**-e * (1 + 1 / 3), 2.0**-e * (1 + 1 / 7), 2.0 ** (2 * e - 10) * (1 + 1 / 11))
        add("order_underflow", 2.0 ** (2 * e - 10) * (1 + 1 / 11), 2.0**-e * (1 + 1 / 3), 2.0**-e * (1 + 1 / 7))
    for p, q, r in [(-1000, -100, 1023), (-900, -300, 1000), (1000, 100, -1060), (900, 300, -1030)]:
        add("order_mixed", 2.0**p * 1.25, 2.0**q * 1.5, 2.0**r * 1.75)
        add("order_mixed", 2.0**r * 1.75, 2.0**p * 1.25, 2.0**q * 1.5)
    for _ in range(20):
        e = rng.randint(520, 1000)
        x, y = rng.uniform(1, 2) * 2.0**e, rng.uniform(1, 2) * 2.0**e
        z = rng.uniform(1, 2) * 2.0 ** rng.randint(max(-1074, -2 * e - 900), min(1023, -2 * e + 900))
        add("order_random", x, y, z)
        w = rng.uniform(1, 2) * 2.0 ** rng.randint(min(2 * e - 1000, 1023), 1023)
        add("order_random", 1 / x, 1 / y, w)
    # Subnormal inputs with a normal result.
    for s, t in [(5e-324, 2.0**1000 * 1.5), (2.0**-1060 * 1.375, 2.0**1000), (2.0**-1040 * 1.1, 2.0**-30 * 1.7)]:
        add("subnormal_input", 2.0**60 * 1.3, s, t)
    add("subnormal_input", 5e-324, 5e-324, 1.0)
    # Exact ties at 53 bits, 3 * a with a odd and 3 * a below 2^54: the dropped bit is exactly one half.
    for _ in range(12):
        a = rng.randrange(2**52 + 1, 2**54 // 3, 2)
        add("tie", 3.0, math.ldexp(a, -52), 1.0)
        add("tie", 1.0, 0.75, math.ldexp(a, -50))
    # Refusals: each input nonfinite, negative spend or transactions, and the order of the checks.
    nan, inf = math.nan, math.inf
    for bad in [nan, inf, -inf]:
        add("refuse_margin", bad, 35.0, 2.5)
        add("refuse_spend", 0.3, bad, 2.5)
        add("refuse_transactions", 0.3, 35.0, bad)
        add("refuse_margin", bad, 0.0, 0.0)
    for neg in [-1.0, -5e-324, -1.7976931348623157e308]:
        add("refuse_spend", 0.3, neg, 2.5)
        add("refuse_transactions", 0.3, 35.0, neg)
        add("refuse_spend", 0.0, neg, 0.0)
        add("refuse_transactions", 0.0, 0.0, neg)
    add("refuse_order", nan, -1.0, -1.0)
    add("refuse_order", 0.3, nan, -1.0)
    add("refuse_order", 0.3, -1.0, nan)
    add("refuse_overflow", 1e300, 1e300, 1e300)
    add("refuse_overflow", -0.9, 1e200, 1e200)
    add("refuse_underflow", 1e-300, 1e-300, 1e-300)
    add("refuse_underflow", -0.9, 1e-200, 1e-200)
    add("refuse_underflow", 5e-324, 0.5, 1.0)
    # Ties that only the bits below the crate's fold to 128 bits decide, appended after every case above. The table
    # comes from search_ties.py; each row is checked here again.
    for n, kept, dropped, m, s, t in DROPPED_BIT_TIES:
        m, s, t = from_bits(m), from_bits(s), from_bits(t)
        if dropped_bit_tie(m, s, t) != (n, kept, dropped):
            sys.exit(f"not the stated dropped-bit tie: {n} {kept} {dropped} {m!r} {s!r} {t!r}")
        add("tie_dropped_bits", m, s, t)
    return out


def hexbits(x):
    return f"{bits(x):016x}"


def main():
    folder = Path(sys.argv[1])
    route = "both"
    if len(sys.argv) > 2:
        assert sys.argv[2] == "--route" and sys.argv[3] in ("both", "1", "2"), __doc__
        route = sys.argv[3]
    folder.mkdir(parents=True, exist_ok=True)
    inputs, expected = [], []
    counts = {}
    for i, (family, m, s, t) in enumerate(cases()):
        case_id = f"{family}-{i:04d}"
        inputs.append({"id": case_id, "margin": hexbits(m), "expected_spend": hexbits(s),
                       "discounted_transactions": hexbits(t), "readable": [repr(m), repr(s), repr(t)]})
        one = outcome(m, s, t, product_route_1) if route in ("both", "1") else None
        two = outcome(m, s, t, product_route_2) if route in ("both", "2") else None
        if route == "both" and (one[0] != two[0] or (one[0] == "value" and bits(one[1]) != bits(two[1]))
                                or (one[0] == "refusal" and one[1] != two[1])):
            sys.exit(f"routes disagree on {case_id}: {one} {two}")
        kind, value = one if one is not None else two
        row = {"id": case_id}
        if kind == "value":
            row["bits"] = hexbits(value)
            row["readable"] = repr(value)
        else:
            row["refusal"] = value
        key = row.get("refusal", "value")
        counts[key] = counts.get(key, 0) + 1
        expected.append(row)
    write = lambda name, data: (folder / name).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    write("inputs.json", {"cases": inputs})
    write("expected.json", {"rule": "exact product rounded once to binary64, ties to even; compare bits", "cases": expected})
    write("runtime.json", {"python": sys.version, "decimal_digits_route_2": DECIMAL_DIGITS,
                           "random_seed": SEED, "routes_run": route,
                           "dropped_bit_ties": f"{len(DROPPED_BIT_TIES)} rows found by search_ties.py, standard library "
                                               f"only, seed {SEARCH_SEED}"})
    ties = sum(1 for row in inputs if row["id"].startswith("tie_dropped_bits-"))
    tie_companions = sum(1 for row in inputs if row["id"].startswith("tie_dropped_bits_fraction-"))
    companions = sum(1 for row in inputs if row["id"].split("-")[0].endswith("_fraction"))
    tail = 0
    for row in reversed(inputs):
        if not row["id"].startswith("tie_dropped_bits"):
            break
        tail += 1
    assert tail == ties + tie_companions
    readme = README.format(cases=len(inputs), values=counts.get("value", 0),
                           refusals=len(inputs) - counts.get("value", 0), ties=ties,
                           companions=companions,
                           tail_text=(f"{ties}, of the family `tie_dropped_bits`" if tie_companions == 0 else
                                      f"{tail} cases, {ties} of the family `tie_dropped_bits` and their "
                                      f"{tie_companions} companions"))
    (folder / "README.md").write_text(readme, encoding="utf-8")
    files = {}
    for path in sorted(folder.iterdir()):
        if path.name != "manifest.json" and path.is_file():
            raw = path.read_bytes()
            files[path.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    manifest = {"licence": "The data in this folder were generated for this crate and are under MIT OR Apache-2.0; a third-party licence file here keeps its own terms.",
                "format": "customer-value-reference-v1", "source": "https://doi.org/10.1509/jmkr.2005.42.4.415",
                "stated_in": "equation (1), page 417", "fixed_cases": len(inputs), "outcomes": counts,
                "routes": "route 1: fractions.Fraction with integer rounding to binary64; route 2: decimal at "
                          f"{DECIMAL_DIGITS} digits with Inexact trapped, then float() of the decimal string",
                "native_calls_for_expected_answers": 0, "files": files}
    write("manifest.json", manifest)
    print(json.dumps({"cases": len(inputs), "outcomes": counts,
                      "manifest_sha256": hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()},
                     sort_keys=True))


if __name__ == "__main__":
    main()
