#!/usr/bin/env python3
"""Write the Cholesky answer key to standard output as JSON.

Usage: python3 -B generate.py DIGITS > keys.json
       python3 -B generate.py DIGITS --mpmath-only > keys-route2.json

Every answer comes from two routes that never call the crate:
  route 1, exact rational elimination (exact.py) on the binary64 inputs, which are dyadic rationals;
  route 2, mpmath at DIGITS significant digits: LU solve, matrix inverse and Cholesky pivots.
The script stops unless both routes give the same binary64 number for every answer and agree to
10^-(DIGITS - 25) relative to the largest entry of each vector or column. The key holds route 1 rounded to the
nearest binary64 number. kappa, the 2-norm condition number of the matrix scaled to a unit diagonal, comes from
mpmath's symmetric eigenvalues and is checked against bounds from the exact inverse.
Standard error carries the largest disagreement between the routes.

With --mpmath-only the script skips route 1 and writes route 2 rounded to the nearest binary64 number, with the
decisions taken from mpmath's pivots; the output must equal keys.json byte for byte.
"""

import json
import random
import sys
from fractions import Fraction

import mpmath as mp

from exact import leading_pivots, solve, to_fraction

DIGITS = int(sys.argv[1])
ROUTE2_ONLY = sys.argv[2:] == ["--mpmath-only"]
mp.mp.dps = DIGITS
EPS = 2.0**-52
# The limit in src/cholesky.rs. The straddle cases are built around it.
LIMIT = 1
largest = {"solution": 0.0, "inverse": 0.0, "pivot": 0.0}


def f64(v):
    """The nearest binary64 number to an exact Fraction (int / int true division rounds correctly)."""
    return v.numerator / v.denominator


def mp_f64(v):
    """The nearest binary64 number to an mpmath number, ties to even. An mpf is an exact binary fraction, so it
    converts to a Fraction without error. mpmath's own float() breaks ties differently."""
    sign, man, exp, _ = mp.mpf(v)._mpf_
    value = Fraction(int(man)) * Fraction(2) ** int(exp)
    return f64(-value if sign else value)


def number(v):
    if v != v:
        return "nan"
    if v in (float("inf"), float("-inf")):
        return "inf" if v > 0 else "-inf"
    return v


def mp_matrix(a):
    return mp.matrix([[mp.mpf(v) for v in row] for row in a])


def agree(name, exact_vec, mp_vec):
    scale = max(abs(v) for v in exact_vec)
    if scale == 0:
        raise SystemExit(f"{name}: zero vector")
    worst = 0
    for e, m in zip(exact_vec, mp_vec):
        if f64(e) != mp_f64(m):
            raise SystemExit(f"{name}: routes round differently: {f64(e)!r} vs {mp_f64(m)!r}")
        worst = max(worst, abs(mp.mpf(e.numerator) / e.denominator - m) / (mp.mpf(scale.numerator) / scale.denominator))
    if worst > mp.mpf(10) ** -(DIGITS - 25):
        raise SystemExit(f"{name}: routes disagree by {mp.nstr(worst, 3)}")
    return float(worst)


def mp_pivot_ratios(a):
    """Route 2 for the pivot ratios d_j / a_jj: elimination without pivoting at DIGITS digits, up to the first
    pivot that is not positive."""
    n = len(a)
    m = mp_matrix(a)
    out = []
    for k in range(n):
        p = m[k, k]
        out.append(p / mp.mpf(a[k][k]))
        if p <= 0:
            break
        for i in range(k + 1, n):
            f = m[i, k] / p
            for j in range(k + 1, n):
                m[i, j] -= f * m[k, j]
    return out


def kappa_of(n, ma):
    """kappa of H = D^-1 A D^-1 with D = diag(sqrt(a_jj)), from mpmath's eigenvalues; also returns D and the
    smallest eigenvalue."""
    d = [mp.sqrt(ma[i, i]) for i in range(n)]
    h = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            h[i, j] = ma[i, j] / (d[i] * d[j])
    eig = mp.eigsy(h, eigvals_only=True)
    return max(eig) / min(eig), d, min(eig)


def answers_route2(name, n, a, b, want_inverse):
    ma = mp_matrix(a)
    out = {}
    if b is not None:
        mx = mp.lu_solve(ma, mp.matrix([mp.mpf(v) for v in b]))
        out["x"] = [mp_f64(mx[i]) for i in range(n)]
    if want_inverse:
        mi = mp.inverse(ma)
        inverse = [[mp_f64(mi[i, j]) for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(i):
                if inverse[i][j] != inverse[j][i]:
                    # mpmath's inverse is not symmetric to the last digit; the entries agree far below binary64.
                    raise SystemExit(f"{name}: mpmath inverse rounds asymmetrically")
        out["inverse"] = [v for row in inverse for v in row]
    chol = mp.cholesky(ma)
    out["smallest_ratio"] = mp_f64(min(chol[j, j] ** 2 / ma[j, j] for j in range(n)))
    out["kappa"] = float(kappa_of(n, ma)[0])
    return out


def answers(name, n, a, b, want_inverse):
    """Both routes for one accepted system. `a` is a list of rows of floats, `b` a list of floats or None."""
    if ROUTE2_ONLY:
        return answers_route2(name, n, a, b, want_inverse)
    fa = [[to_fraction(v) for v in row] for row in a]
    rhs = [([to_fraction(b[i])] if b is not None else []) + ([Fraction(int(i == j)) for j in range(n)] if want_inverse else []) for i in range(n)]
    x, pivots = solve(fa, rhs)
    if x is None or any(p <= 0 for p in pivots):
        raise SystemExit(f"{name}: not positive definite in exact arithmetic")
    ma = mp_matrix(a)
    out = {}
    offset = 0
    if b is not None:
        xs = [x[i][0] for i in range(n)]
        mx = mp.lu_solve(ma, mp.matrix([mp.mpf(v) for v in b]))
        largest["solution"] = max(largest["solution"], agree(name + " solution", xs, [mx[i] for i in range(n)]))
        out["x"] = [f64(v) for v in xs]
        offset = 1
    if want_inverse:
        mi = mp.inverse(ma)
        inverse = [[None] * n for _ in range(n)]
        for j in range(n):
            col = [x[i][offset + j] for i in range(n)]
            largest["inverse"] = max(largest["inverse"], agree(f"{name} inverse column {j}", col, [mi[i, j] for i in range(n)]))
            for i in range(n):
                inverse[i][j] = f64(col[i])
        for i in range(n):
            for j in range(n):
                if inverse[i][j] != inverse[j][i]:
                    raise SystemExit(f"{name}: exact inverse not symmetric")
        out["inverse"] = [v for row in inverse for v in row]
    # Pivot ratios d_j / a_jj: exact from the leading minors, and from mpmath's Cholesky factor.
    ratios = [p / fa[j][j] for j, p in enumerate(pivots)]
    chol = mp.cholesky(ma)
    for j in range(n):
        m_ratio = chol[j, j] ** 2 / ma[j, j]
        e_ratio = mp.mpf(ratios[j].numerator) / ratios[j].denominator
        rel = abs(m_ratio - e_ratio) / e_ratio
        largest["pivot"] = max(largest["pivot"], float(rel))
        if rel > mp.mpf(10) ** -(DIGITS - 25):
            raise SystemExit(f"{name}: pivot ratio routes disagree by {mp.nstr(rel, 3)}")
    out["smallest_ratio"] = f64(min(ratios))
    kappa, d, lo = kappa_of(n, ma)
    # Check lambda_min against the exact inverse when it was computed: with G = H^-1 (exact, scaled),
    # ||G||_F / sqrt(n) <= 1 / lambda_min <= ||G||_F.
    if want_inverse:
        frob = mp.mpf(0)
        for i in range(n):
            for j in range(n):
                g = x[i][offset + j]  # exact entry of A^-1
                gi = mp.mpf(g.numerator) / g.denominator * d[i] * d[j]
                frob += gi * gi
        frob = mp.sqrt(frob)
        if not (frob / mp.sqrt(n) * (1 - mp.mpf(10) ** -20) <= 1 / lo <= frob * (1 + mp.mpf(10) ** -20)):
            raise SystemExit(f"{name}: eigenvalue route inconsistent with the exact inverse")
    out["kappa"] = float(kappa)
    return out


def matrix_case(name, group, n, a, b, inverse=True, extra=None):
    case = {"name": name, "group": group, "n": n, "a": [number(v) for row in a for v in row]}
    if b is not None:
        case["b"] = list(b)
    case.update(answers(name, n, a, b, inverse))
    case["expect"] = "accept"
    if extra:
        case.update(extra)
    return case


def system_case(name, group, n, a, b):
    """A case whose decision follows from its exact pivots. "accept" when the smallest exact ratio d_j / a_jj is
    at least 16 times the limit, "refuse" (not positive definite or too ill-conditioned) when the matrix is not
    positive definite in exact arithmetic or the ratio is at most 1/16 of the limit, and "either" between, where
    rounding may move the computed ratio across the limit. An accepted "either" case must meet the same accuracy
    bound as any other accepted case."""
    if ROUTE2_ONLY:
        ratios = mp_pivot_ratios(a)
        threshold = LIMIT * n * mp.mpf(EPS)
        smallest = min(ratios)
        f64_of = mp_f64
    else:
        fa = [[to_fraction(v) for v in row] for row in a]
        pivots = leading_pivots(fa)
        ratios = [p / fa[j][j] for j, p in enumerate(pivots)]
        threshold = LIMIT * n * Fraction(EPS)
        smallest = min(ratios)
        f64_of = f64
    if smallest <= threshold / 16:
        return {"name": name, "group": group, "n": n, "a": [number(v) for row in a for v in row], "b": list(b),
                "expect": "refuse", "exact_smallest_ratio": f64_of(smallest)}
    case = matrix_case(name, group, n, a, b)
    if smallest < threshold * 16:
        case["expect"] = "either"
    return case


def lower_times_transpose(l):
    n = len(l)
    return [[sum(l[i][k] * l[j][k] for k in range(n)) for j in range(n)] for i in range(n)]


rng = random.Random(20261112)
cases = []

# Small systems with exact rational answers, orders 1 to 6: A = L L^T with small integer L, and an integer
# solution, so that b = A x is exact.
for n in range(1, 7):
    for t in range(3):
        l = [[(rng.choice([1, 2, 3]) if i == j else rng.randint(-3, 3)) if j <= i else 0 for j in range(n)] for i in range(n)]
        a = [[float(v) for v in row] for row in lower_times_transpose(l)]
        x = [rng.randint(-5, 5) or 1 for _ in range(n)]
        b = [float(sum(a[i][j] * x[j] for j in range(n))) for i in range(n)]
        c = matrix_case(f"small_{n}_{t}", "small", n, a, b)
        if c["x"] != [float(v) for v in x]:
            raise SystemExit("small: solution is not the integer vector")
        cases.append(c)

# Hilbert matrices a_ij = 1 / (i + j + 1), rounded to binary64, with b = ones.
for n in range(2, 16):
    a = [[1 / (i + j + 1) for j in range(n)] for i in range(n)]
    cases.append(system_case(f"hilbert_{n}", "hilbert", n, a, [1.0] * n))

# Gram matrices X^T X of nearly collinear columns, the logistic regression case: an intercept, an integer
# covariate t and t * 2^k + e with e in {-1, 0, 1}; the third column departs from the second by about 2^-k.
# A fourth and fifth column at k + 2 in the order-5 variant. All products are exact integers.
for k in range(2, 27, 2):
    for width in (3, 5):
        m = 48
        t = [rng.randint(-20, 20) for _ in range(m)]
        cols = [[1] * m, t, [ti * 2**k + rng.choice([-1, 0, 1]) for ti in t]]
        if width == 5:
            u = [rng.randint(-20, 20) for _ in range(m)]
            cols += [u, [ui * 2 ** (k + 2) + rng.choice([-1, 0, 1]) for ui in u]]
        a = [[float(sum(ci[r] * cj[r] for r in range(m))) for cj in cols] for ci in cols]
        y = [rng.choice([0, 1]) for _ in range(m)]
        b = [float(sum(ci[r] * y[r] for r in range(m))) for ci in cols]
        name = f"gram_{width}_k{k}"
        n = width
        cases.append(system_case(name, "gram", n, a, b))

# Straddle cases: the last pivot ratio sits about half above or half below the limit, and every operation of the
# factorization is exact, so the computed ratio equals the exact one. L is unit lower triangular with entries
# in {0, +-1/2, +-1/4}; a_nn = sum_k l_nk^2 + delta.
for n in (2, 3, 4, 8, 16, 32, 64):
    l = [[1.0 if i == j else (rng.choice([0, 0, 0.5, -0.5, 0.25, -0.25]) if j < i else 0.0) for j in range(n)] for i in range(n)]
    if all(l[n - 1][k] == 0 for k in range(n - 1)):
        l[n - 1][0] = 0.5
    base = lower_times_transpose(l)
    s = sum(l[n - 1][k] ** 2 for k in range(n - 1))
    # At order 2 the threshold is two units in the last place of a_nn, so a finer margin cannot be represented.
    for side, factor in (("above", Fraction(3, 2)), ("below", Fraction(1, 2))):
        # delta / (s + delta) = factor * LIMIT * n * EPS, solved for delta and rounded to the grid of a_nn.
        r = factor * LIMIT * n * Fraction(EPS)
        delta = r * Fraction(s) / (1 - r)
        a = [row[:] for row in base]
        a[n - 1][n - 1] = f64(Fraction(s) + delta)
        exact_delta = Fraction(a[n - 1][n - 1]) - Fraction(s)
        ratio = exact_delta / Fraction(a[n - 1][n - 1])
        threshold = LIMIT * n * Fraction(EPS)
        if side == "above" and not ratio > threshold * Fraction(5, 4):
            raise SystemExit("straddle above too close")
        if side == "below" and not ratio < threshold * Fraction(3, 4):
            raise SystemExit("straddle below too close")
        if ROUTE2_ONLY:
            last = mp.mpf(a[n - 1][n - 1])
            ratio_value = mp_f64((last - mp.fsum(mp.mpf(l[n - 1][k]) ** 2 for k in range(n - 1))) / last)
        else:
            ratio_value = f64(ratio)
        b = [rng.choice([1.0, -1.0, 0.5, 2.0]) for _ in range(n)]
        name = f"straddle_{n}_{side}"
        if side == "above":
            cases.append(matrix_case(name, "straddle", n, a, b, inverse=n <= 16, extra={"exact_last_ratio": ratio_value}))
        else:
            cases.append({"name": name, "group": "straddle", "n": n, "a": [v for row in a for v in row], "b": b,
                          "expect": "ill_conditioned", "exact_last_ratio": ratio_value})

# Random systems: A = G G^T + s I with integer G, exact in binary64. "well" has G in [-256, 256] and s equal to
# the mean diagonal; "moderate" has G in [-2^20, 2^20] of rank n - 1 and s about 1e-8 of the mean diagonal, so
# kappa is between 1e8 and 4e8.
for n in (2, 3, 4, 8, 16, 32, 64):
    for kind in ("well", "moderate"):
        rank = n if kind == "well" else max(1, n - 1)
        bound = 256 if kind == "well" else 2**20
        g = [[rng.randint(-bound, bound) for _ in range(rank)] for _ in range(n)]
        gg = [[sum(g[i][k] * g[j][k] for k in range(rank)) for j in range(n)] for i in range(n)]
        mean = sum(gg[i][i] for i in range(n)) // n
        shift = mean if kind == "well" else max(1, mean // 10**8)
        a = [[float(gg[i][j] + (shift if i == j else 0)) for j in range(n)] for i in range(n)]
        b = [float(rng.randint(-1000, 1000)) for _ in range(n)]
        cases.append(matrix_case(f"random_{kind}_{n}", "random", n, a, b))

# Entries above the diagonal are ignored: a matrix with NaN and infinities above the diagonal must give the
# same answers as its symmetric version.
base = next(c for c in cases if c["name"] == "small_4_1")
n = base["n"]
dirty = list(base["a"])
for i in range(n):
    for j in range(i + 1, n):
        dirty[i * n + j] = ["nan", "inf", "-inf"][(i + j) % 3]
upper = dict(base, name="upper_triangle_ignored", group="upper", a=dirty)
cases.append(upper)

# Refusals of the factor. Matrices are row-major; "length" gives the slice length when it is not n * n.
INF, NAN = float("inf"), float("nan")
refusals = [
    {"name": "order_zero", "n": 0, "a": [], "expect": "order"},
    {"name": "order_65", "n": 65, "a": [1.0 if i % 66 == 0 else 0.0 for i in range(65 * 65)], "expect": "order"},
    {"name": "length_short", "n": 2, "a": [1.0, 0.0, 1.0], "expect": "length"},
    {"name": "length_long", "n": 2, "a": [1.0, 0.0, 0.0, 1.0, 0.0], "expect": "length"},
    {"name": "nan_diagonal", "n": 2, "a": [NAN, 0.0, 0.0, 1.0], "expect": "nonfinite"},
    {"name": "inf_diagonal", "n": 2, "a": [1.0, 0.0, 0.0, INF], "expect": "nonfinite"},
    {"name": "nan_below", "n": 3, "a": [4.0, 0.0, 0.0, 1.0, 4.0, 0.0, NAN, 1.0, 4.0], "expect": "nonfinite"},
    {"name": "inf_below", "n": 3, "a": [4.0, 0.0, 0.0, 1.0, 4.0, 0.0, 1.0, -INF, 4.0], "expect": "nonfinite"},
    {"name": "zero_diagonal", "n": 2, "a": [1.0, 0.0, 0.0, 0.0], "expect": "diagonal"},
    {"name": "negative_diagonal", "n": 2, "a": [-1.0, 0.0, 0.0, 1.0], "expect": "diagonal"},
    {"name": "negative_zero_diagonal", "n": 1, "a": [-0.0], "expect": "diagonal"},
    # Positive semidefinite, singular: A = L L^T with the third column of L zero; every step is exact, so the
    # third pivot is exactly zero.
    {"name": "semidefinite", "n": 3, "a": [4.0, 2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 1.0, 1.0], "expect": "not_positive_definite"},
    {"name": "semidefinite_rank_one", "n": 4, "a": [1.0, 2.0, -1.0, 0.5, 2.0, 4.0, -2.0, 1.0, -1.0, -2.0, 1.0, -0.5, 0.5, 1.0, -0.5, 0.25], "expect": "not_positive_definite"},
    # Indefinite with a positive diagonal: the second pivot is 1 - 4 = -3.
    {"name": "indefinite", "n": 2, "a": [1.0, 2.0, 2.0, 1.0], "expect": "not_positive_definite"},
    {"name": "negative_last_diagonal", "n": 3, "a": [2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, -0.5], "expect": "diagonal"},
    {"name": "indefinite_4", "n": 4, "a": [1.0, 0.9, 0.9, 0.9, 0.9, 1.0, 0.9, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, 0.9, -0.9, 1.0], "expect": "not_positive_definite"},
    # A pivot that overflows: l_21 = 1e300, so d_2 = 1 - 1e600 is -inf.
    {"name": "pivot_overflow", "n": 2, "a": [1.0, 0.0, 1e300, 1.0], "expect": "pivot_nonfinite"},
]
for r in refusals:
    r["a"] = [number(v) for v in r["a"]]
    r["group"] = "refusal"
    if r["expect"] == "not_positive_definite":
        fa = [[to_fraction(r["a"][i * r["n"] + j]) for j in range(r["n"])] for i in range(r["n"])]
        for i in range(r["n"]):
            for j in range(i):
                if fa[i][j] != fa[j][i]:
                    raise SystemExit(r["name"] + " not symmetric")
        p = leading_pivots(fa)
        mp_ok = True
        try:
            mp.cholesky(mp_matrix([[float(v) for v in row] for row in fa]))
        except (ValueError, ZeroDivisionError):
            mp_ok = False
        if all(v > 0 for v in p) or mp_ok:
            raise SystemExit(r["name"] + " is positive definite")

# Refusals of solve and inverse on an accepted factor.
solve_refusals = [
    {"name": "rhs_short", "n": 2, "a": [1.0, 0.0, 0.0, 1.0], "b": [1.0], "expect": "rhs_length"},
    {"name": "rhs_long", "n": 2, "a": [1.0, 0.0, 0.0, 1.0], "b": [1.0, 2.0, 3.0], "expect": "rhs_length"},
    {"name": "rhs_nan", "n": 2, "a": [1.0, 0.0, 0.0, 1.0], "b": ["nan", 1.0], "expect": "rhs_nonfinite"},
    {"name": "rhs_inf", "n": 2, "a": [1.0, 0.0, 0.0, 1.0], "b": [1.0, "-inf"], "expect": "rhs_nonfinite"},
    # x = 1e300 / 1e-300 overflows.
    {"name": "solution_overflow", "n": 1, "a": [1e-300], "b": [1e300], "expect": "solution_nonfinite"},
    {"name": "solution_overflow_2", "n": 2, "a": [1e-200, 0.0, 0.0, 1.0], "b": [1e200, 1.0], "expect": "solution_nonfinite"},
]
inverse_refusals = [
    # 1 / 2^-1060 overflows; the subnormal diagonal is positive and finite, so the factor accepts it.
    {"name": "inverse_overflow", "n": 1, "a": [2.0**-1060], "expect": "inverse_nonfinite"},
    {"name": "inverse_overflow_2", "n": 2, "a": [1.0, 0.0, 0.0, 2.0**-1060], "expect": "inverse_nonfinite"},
]
for r in solve_refusals + inverse_refusals:
    r["group"] = "refusal"

key = {
    "format": "cholesky-reference-v1",
    "limit": LIMIT,
    "cases": cases,
    "factor_refusals": refusals,
    "solve_refusals": solve_refusals,
    "inverse_refusals": inverse_refusals,
}
json.dump(key, sys.stdout, indent=1, allow_nan=False)
sys.stdout.write("\n")
print(json.dumps({"digits": DIGITS, "largest_route_disagreement": {k: f"{v:.2e}" for k, v in largest.items()}}), file=sys.stderr)
