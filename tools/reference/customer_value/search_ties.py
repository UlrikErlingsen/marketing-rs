#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Search for the dropped-bit ties held in generate.py as fixed bit patterns.

Usage: python3 -B search_ties.py

Prints the rows of the table DROPPED_BIT_TIES in generate.py: the bit length n of the product, the kept part
(even, odd, or all ones so that it rounds up into the next power of two), which dropped bits are set (only the
lowest, only the highest, all, or a random pattern) and the bit patterns of the margin, the expected spend and the
discounted transactions. Standard library only, and deterministic: the seed and the work limits below fix every
choice, so a second run prints the same lines.

The crate forms the exact product P of the three integer significands, of up to 159 bits, keeps its top 128 bits and
remembers in one flag whether any of the s = n - 128 lower bits is set, where n is the bit length of P. For a normal
result it keeps the top 53 bits of P and rounds on the L = n - 53 bits below them. A case here has n of 157, 158 or
159, so s is 29, 30 or 31, and its L lower bits are 2^(L-1) + delta with 0 < delta < 2^s: bits s to L-1 are exactly
one half, and only the bits that the fold drops, delta, decide that the product rounds up. When the kept part is even,
a rounding that ignores those bits gives a result one unit too small.

A case with a free top half fixes the third significand C at random and solves P = Q * C for the product Q of the
other two modulo 2^L; Q then has at most four candidates below 2^106, and a candidate is used when it splits into
two significands in [2^52, 2^53). A case that rounds up into the next power of two has the kept part 2^53 - 1, so P is
fixed by n and delta, and P must split into three such significands. Factors come from trial division and Pollard's
rho method with Brent's cycle search, with a work limit; a number that the limit does not factor is skipped. The cycle
search is named after R. P. Brent, "An improved Monte Carlo factorization algorithm", BIT 20 (1980), 176-184 (not
opened).

The search only proposes inputs. generate.py checks every proposed case again with its own integer arithmetic, and
both of its routes compute the expected values.
"""

import math
import random
import struct

SEED = 20251114
TRIAL_PRIMES = [p for p in range(2, 1 << 12) if all(p % q for q in range(2, math.isqrt(p) + 1))]
RHO_STEPS = 1 << 15
LOW, HIGH = 1 << 52, 1 << 53


def probable_prime(n):
    if n < 2:
        return False
    for p in TRIAL_PRIMES[:20]:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in TRIAL_PRIMES[:24]:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n):
    """A nontrivial factor of a composite n by Brent's variant of Pollard's rho, or None within RHO_STEPS steps."""
    for c in (1, 3, 5):
        y, r, q, g, steps = 2, 1, 1, 1, 0
        x = ys = y
        while g == 1 and steps < RHO_STEPS:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(128, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = math.gcd(q, n)
                k += 128
            steps += r
            r *= 2
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
        if 1 < g < n:
            return g
    return None


def factor(n):
    """The prime factors of n with multiplicity, or None when the work limit is reached or a prime is above 2^53."""
    out = []
    for p in TRIAL_PRIMES:
        while n % p == 0:
            out.append(p)
            n //= p
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if probable_prime(m):
            if m >= HIGH:
                return None
            out.append(m)
            continue
        d = rho(m)
        if d is None:
            return None
        stack += [d, m // d]
    return sorted(out)


def divisors(primes):
    ds = {1}
    for p in primes:
        ds |= {d * p for d in ds}
    return sorted(ds)


def split(n, parts):
    """The smallest list of `parts` factors in [2^52, 2^53) whose product is n, in increasing order, or None."""
    primes = factor(n)
    if primes is None:
        return None
    for d in divisors(primes):
        if LOW <= d < HIGH and n % d == 0:
            rest = n // d
            if parts == 2:
                if LOW <= rest < HIGH and d <= rest:
                    return [d, rest]
            else:
                tail = split(rest, parts - 1)
                if tail is not None and d <= tail[0]:
                    return [d] + tail
    return None


def delta_for(kind, s, rng):
    return {"lowest": 1, "highest": 1 << (s - 1), "all": (1 << s) - 1,
            "random": rng.randrange(2, (1 << s) - 1)}[kind]


def free_top(n, parity, kind, rng):
    L, s = n - 53, n - 128
    while True:
        delta = delta_for(kind, s, rng)
        c = rng.randrange(LOW + 1, HIGH, 2)
        r = ((1 << (L - 1)) + delta) * pow(c, -1, 1 << L) % (1 << L)
        for q in range(r, 1 << 106, 1 << L):
            p = q * c
            if q < 1 << 104 or p.bit_length() != n or (p >> L) & 1 != parity:
                continue
            ab = split(q, 2)
            if ab is not None:
                return ab + [c], delta


def round_up(n, kind, rng):
    L, s = n - 53, n - 128
    while True:
        delta = delta_for(kind, s, rng)
        p = ((HIGH - 1) << L) + (1 << (L - 1)) + delta
        abc = split(p, 3)
        if abc is not None:
            rng.shuffle(abc)
            return abc, delta


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def inputs(sig, negative, rng):
    """Margin in [0.5, 1), spend in [1, 2048), discounted transactions in [2^-8, 2^9): the product stays normal."""
    m = math.ldexp(sig[0], -53)
    s = math.ldexp(sig[1], -52 + rng.randrange(0, 11))
    t = math.ldexp(sig[2], -52 + rng.randrange(-8, 9))
    return (-m if negative else m), s, t


def main():
    rng = random.Random(SEED)
    rows = []
    kinds = ["lowest", "highest", "all", "random"]
    for n in (157, 158, 159):
        for parity in (0, 1):
            for kind in kinds:
                for negative in (False, True):
                    sig, delta = free_top(n, parity, kind, rng)
                    rows.append((n, "odd" if parity else "even", kind, inputs(sig, negative, rng)))
    # n = 159 cannot round up into a power of two: (2^53 - 1)^3 is below 2^159 - 2^105.
    # With the kept part fixed, a fixed delta fixes P, so these cases draw delta at random.
    for i, n in enumerate((157, 157, 158, 158)):
        sig, delta = round_up(n, "random", rng)
        rows.append((n, "all ones", "random", inputs(sig, i % 2 == 1, rng)))
    for n, kept, dropped, (m, s, t) in rows:
        print(f'    ({n}, "{kept}", "{dropped}", 0x{bits(m):016x}, 0x{bits(s):016x}, 0x{bits(t):016x}),')


if __name__ == "__main__":
    main()
