# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""The bits of the shares that the exponential-gamma fit forms, computed with exact rational arithmetic.

The fit divides each weight by the largest weight, sums those ratios from the first to the last, and divides each
ratio by that total; each of these operations is rounded once to the nearest binary64 number (ties to even). This
script repeats the same operations on Python `fractions`, rounding each exact result once (CPython's division of two
integers is correctly rounded), and prints the total and the shares as the hexadecimal bits that the test
`shares_have_the_bits_of_exact_rounding` in `tests/support/exponential_gamma_limit_checks.rs` pins. It also says, for
each input, whether a total summed from the last ratio to the first, or shares formed by multiplying with the rounded
reciprocal of the total, would give other bits, so that the inputs are seen to tell those orders apart.

Run: python3 -B share_bits.py
"""
import struct
from fractions import Fraction as F

INPUTS = [
    [0.7, 2.9, 0.6, 7.2],
    [2.0, 6.3, 5.4, 0.6],
    [1.0, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0],
    [1.0, 5e-324, 0.3],
]


def rounded(q):
    return q.numerator / q.denominator


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def shares(weights, reverse=False, reciprocal=False):
    largest = max(weights)
    relative = [rounded(F(w) / F(largest)) for w in weights]
    total = 0.0
    for v in reversed(relative) if reverse else relative:
        total = rounded(F(total) + F(v))
    if reciprocal:
        inverse = rounded(1 / F(total))
        return total, [rounded(F(v) * F(inverse)) for v in relative]
    return total, [rounded(F(v) / F(total)) for v in relative]


def main():
    for weights in INPUTS:
        total, values = shares(weights)
        print(f"weights {weights}")
        print(f"  total  0x{bits(total):016x}")
        print("  shares " + ", ".join(f"0x{bits(v):016x}" for v in values))
        print(f"  summed in reverse differs: {shares(weights, reverse=True) != (total, values)}; "
              f"reciprocal differs: {shares(weights, reciprocal=True) != (total, values)}")


if __name__ == "__main__":
    main()
