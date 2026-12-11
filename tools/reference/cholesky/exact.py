"""Exact rational linear algebra for the Cholesky answer key. Every binary64 number is a dyadic rational, so
the exact solution of a system with binary64 entries is a rational number, which these functions compute with
Python integers. They do not use floating point and never call the crate."""

from fractions import Fraction
from math import lcm


def to_fraction(v):
    return Fraction(v)  # exact for every finite binary64 number


def solve(a, rhs, exchange=False):
    """Solve A X = R exactly. `a` is a list of n rows of Fractions, `rhs` a list of n rows of m Fractions.
    Returns (X as n rows of m Fractions, pivots d_1..d_n of A = L D L^T without pivoting), or (None, None) when a
    leading minor is zero. With exchange=True a zero pivot is replaced by a later row, and the pivots are None;
    (None, None) then means that A is singular. Fraction-free (Bareiss) elimination after scaling each row of
    [A | R] to integers; row scaling changes neither X nor the leading minors' ratios once undone."""
    n = len(a)
    m = len(rhs[0]) if rhs else 0
    rows, scales = [], []
    for i in range(n):
        entries = list(a[i]) + list(rhs[i])
        s = 1
        for v in entries:
            s = lcm(s, v.denominator)
        rows.append([int(v * s) for v in entries])
        scales.append(s)
    previous = 1
    minors = []
    for k in range(n):
        if rows[k][k] == 0 and exchange:
            # A row exchange keeps the solution; the leading minors, and so the pivots, are then lost.
            swap = next((i for i in range(k + 1, n) if rows[i][k] != 0), None)
            if swap is None:
                return None, None
            rows[k], rows[swap] = rows[swap], rows[k]
            scales[k], scales[swap] = scales[swap], scales[k]
            minors = None
        pivot = rows[k][k]
        if pivot == 0:
            return None, None
        if minors is not None:
            minors.append(pivot)
        for i in range(k + 1, n):
            factor = rows[i][k]
            row_i, row_k = rows[i], rows[k]
            for j in range(k + 1, n + m):
                row_i[j] = (pivot * row_i[j] - factor * row_k[j]) // previous
            row_i[k] = 0
        previous = pivot
    if minors is None:
        pivots = None
    else:
        pivots = leading(minors, scales, n)
    x = [[Fraction(0)] * m for _ in range(n)]
    for c in range(m):
        for i in range(n - 1, -1, -1):
            s = Fraction(rows[i][n + c])
            for k in range(i + 1, n):
                s -= rows[i][k] * x[k][c]
            x[i][c] = s / rows[i][i]
    return x, pivots


def leading(minors, scales, n):
    # minors[k] = det(scaled leading block of order k + 1) = det(A_{k+1}) * prod(scales[:k+1]).
    pivots = []
    prev = Fraction(1)
    for k in range(n):
        det = Fraction(minors[k])
        for s in scales[: k + 1]:
            det /= s
        pivots.append(det / prev)
        prev = det
    return pivots


def leading_pivots(a):
    """Pivots d_j of A = L D L^T without pivoting, exactly; a pivot after a zero one is not computed."""
    n = len(a)
    m = [list(r) for r in a]
    out = []
    for k in range(n):
        p = m[k][k]
        out.append(p)
        if p == 0:
            break
        for i in range(k + 1, n):
            f = m[i][k] / p
            for j in range(k + 1, n):
                m[i][j] -= f * m[k][j]
    return out
