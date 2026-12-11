#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write 185 ordinary and edge logistic designs, in the text format that the ignored test
`record_logistic_designs` of `tests/logistic_designs.rs` reads: `D name`, `N column values...`,
`C column levels...`, `Y outcomes...` and `E` per design. Usage: python3 -B designs.py > designs.txt

The designs: correlated predictors, rare levels, columns of very different sizes, Unix timestamps in seconds and
milliseconds, order ids, day numbers, polynomials in age, income and year, strong effects, complete and quasi
separation, one-row dummies, rare flags and many levels, at 200, 1,000 and 10,000 rows, and four designs of
5,000 and 20,000 rows, from fixed seeds of Python's own generator. The README of this folder gives the commands.
"""
import random, math, sys
R = random.Random(20261119)
out = []
def norm(): return R.gauss(0, 1)
def emit(name, nums, y, cats=()):
    s = [f"D {name}"]
    for n, v in nums: s.append("N " + n + " " + " ".join("NA" if x is None else repr(float(x)) for x in v))
    for n, v in cats: s.append("C " + n + " " + " ".join("NA" if x is None else x for x in v))
    s.append("Y " + " ".join("1" if t else "0" for t in y)); s.append("E"); out.append("\n".join(s))
def yfrom(eta): return [R.random() < 1/(1+math.exp(-e)) for e in eta]
for n in (200, 1000, 10000):
    z1 = [norm() for _ in range(n)]; z2 = [norm() for _ in range(n)]
    y = yfrom([0.3 + 0.8*a for a in z1])
    for rho in (0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999):
        x2 = [rho*a + math.sqrt(1-rho*rho)*b for a, b in zip(z1, z2)]
        emit(f"corr{rho}_n{n}", [("x1", z1), ("x2", x2)], y)
    # three predictors pairwise correlated 0.99 / 0.999
    for rho in (0.99, 0.999):
        z3 = [norm() for _ in range(n)]
        c = math.sqrt(rho); d = math.sqrt(1-rho)
        f = [norm() for _ in range(n)]
        xs = [[c*f[i] + d*zz[i] for i in range(n)] for zz in (z1, z2, z3)]
        emit(f"corr3_{rho}_n{n}", [("a", xs[0]), ("b", xs[1]), ("c", xs[2])], yfrom([0.5*v for v in f]))
    # rare levels
    for k in (1, 2, 3, 5):
        for pat in ("mixed", "allfail", "allsucc"):
            g = ["rare" if i < k else ("a" if i % 2 else "b") for i in range(n)]
            yy = list(y)
            for i in range(k): yy[i] = (i % 2 == 0) if pat == "mixed" else (pat == "allsucc")
            if pat == "mixed" and k == 1: continue
            emit(f"rare{k}_{pat}_n{n}", [("x1", z1)], yy, [("g", g)])
    # millions beside fractions
    rev = [max(1e5, 5e6 + 2e6*a) for a in z1]; rate = [R.random() for _ in range(n)]
    emit(f"millions_fraction_n{n}", [("revenue", rev), ("rate", rate)], yfrom([(r-5e6)/2e6*0.7 + (q-0.5) for r, q in zip(rev, rate)]))
    big = [3e9 + 1e9*abs(a) for a in z1]; tiny = [1e-4*R.random() for _ in range(n)]
    emit(f"billions_tiny_n{n}", [("big", big), ("tiny", tiny), ("x2", z2)], y)
    # timestamps and ids
    for span, lab in ((3600, "hour"), (86400, "day"), (2*86400, "2days"), (7*86400, "week"), (30*86400, "month"), (365*86400, "year")):
        t = sorted(1.76e9 + R.random()*span for _ in range(n)); t = [round(v) for v in t]
        emit(f"unix_{lab}_n{n}", [("x1", z1), ("ts", t)], y)
        tm = [v*1000 + R.randrange(1000) for v in t]
        emit(f"unixms_{lab}_n{n}", [("x1", z1), ("ts", tm)], y)
    for start, step, lab in ((5e7, 1, "consecutive50M"), (1e6, 37, "spread1M"), (1e5, 1, "consecutive100k"), (1000, 1, "consecutive1000")):
        ids = [start + i*step for i in range(n)]
        emit(f"orderid_{lab}_n{n}", [("x1", z1), ("id", ids)], y)
    # dates
    for base, lab in ((45900, "excel"), (739000, "ordinal")):
        for span in (7, 30, 90, 365):
            d = [base + R.randrange(span) for _ in range(n)]
            emit(f"date_{lab}_{span}d_n{n}", [("x1", z1), ("day", d)], y)
    # polynomials
    age = [R.randint(18, 80) for _ in range(n)]
    emit(f"age_age2_n{n}", [("age", age), ("age2", [a*a for a in age])], yfrom([-3 + 0.1*a - 0.0008*a*a for a in age]))
    emit(f"age_age2_age3_n{n}", [("age", age), ("age2", [a*a for a in age]), ("age3", [a**3 for a in age])], yfrom([-3 + 0.1*a - 0.0008*a*a for a in age]))
    inc = [max(5000, 60000 + 20000*a) for a in z2]
    emit(f"income_income2_n{n}", [("inc", inc), ("inc2", [v*v for v in inc])], yfrom([(v-60000)/20000*0.5 for v in inc]))
    yr = [R.randint(2015, 2024) for _ in range(n)]
    emit(f"year_n{n}", [("year", yr), ("x1", z1)], y)
    emit(f"year_year2_n{n}", [("year", yr), ("year2", [v*v for v in yr]), ("x1", z1)], y)
    # log and level of the same variable
    emit(f"rev_logrev_n{n}", [("rev", rev), ("logrev", [math.log(v) for v in rev])], y)
    # strong effect, not separated
    emit(f"strong8_n{n}", [("x1", z1)], yfrom([8*a for a in z1]))
    emit(f"strong20_n{n}", [("x1", z1)], yfrom([20*a for a in z1]))
    # separation
    emit(f"complete_sep_n{n}", [("x1", z1)], [a > 0 for a in z1])
    emit(f"quasi_sep_n{n}", [("x1", [max(a, 0) for a in z1])], [a > 0 or (R.random() < 0.5) for a in z1])
    for p in (1, 5, 10):
        cols = [(f"p{j}", [norm() for _ in range(n)]) for j in range(p)]
        yy = yfrom([0.5*cols[0][1][i] for i in range(n)])
        flag = [1.0 if i == 7 else 0.0 for i in range(n)]; yy[7] = False
        emit(f"onerow_dummy_fail_p{p}_n{n}", cols + [("flag", flag)], yy)
    # imbalanced flag and many levels
    flag = [1.0 if R.random() < 0.002 else 0.0 for _ in range(n)]
    emit(f"rareflag_n{n}", [("x1", z1), ("flag", flag)], y)
    if n >= 1000:
        g = [f"L{R.randrange(63):02d}" for _ in range(n)]
        emit(f"levels63_n{n}", [], yfrom([0.05*int(v[1:]) - 1.5 for v in g]), [("g", g)])
        g = [f"L{R.randrange(40):02d}" for _ in range(n)]
        emit(f"levels40_plus_x_n{n}", [("x1", z1), ("x2", z2)], y, [("g", g)])
# 20,000 rows, one-row dummy failure
n = 20000
for p in (5, 10):
    cols = [(f"p{j}", [norm() for _ in range(n)]) for j in range(p)]
    yy = yfrom([0.5*cols[0][1][i] for i in range(n)])
    flag = [1.0 if i == 7 else 0.0 for i in range(n)]; yy[7] = False
    emit(f"onerow_dummy_fail_p{p}_n{n}", cols + [("flag", flag)], yy)
# Two hard cases with their own seeds. A Unix timestamp in seconds over one year on 5,000 rows drawn from 96
# values, with 100 positive outcomes ranked by a logistic draw; and a 0/1 flag on 20,000 rows that equals the
# outcome except in 32 rows on each side.
from fractions import Fraction
def anchors_for(rows):
    basis, anchors = {}, []
    for index, row in enumerate(rows):
        rem = [Fraction(v) for v in (1, *row)]
        for pivot, vec in sorted(basis.items()):
            if rem[pivot]: rem = [a - rem[pivot]*b for a, b in zip(rem, vec)]
        for pivot, v in enumerate(rem):
            if v: basis[pivot] = [a / v for a in rem]; anchors.append(index); break
        if len(anchors) == len(row) + 1: return anchors
    raise ValueError("no full-rank anchor set")
def ranked_outcomes(rows, positives, rng, slope):
    # The last len(row) + 1 rows copy an anchor set with the outcome 1, so that the design keeps full rank.
    tail = len(rows) - len(rows[0]) - 1
    anchors = anchors_for(rows[:tail])
    for copy, original in enumerate(anchors, start=tail): rows[copy] = rows[original]
    lo, hi = min(r[0] for r in rows), max(r[0] for r in rows)
    keys = []
    for i, row in enumerate(rows[:tail]):
        if i in anchors: continue
        u = 1.0 - rng.random()
        keys.append((math.inf if u == 1 else math.log(u) - math.log1p(-u) - 1.6*((row[0] - lo)/(hi - lo) - 0.5)*(slope/1.6), i))
    y = [0]*tail + [1]*len(anchors)
    for _, i in sorted(keys)[:positives - len(anchors)]: y[i] = 1
    return y
rng = random.Random(20261237)
support = [(1700000000 + rng.randint(0, 365*86400),) for _ in range(96)]
rows = [rng.choice(support) for _ in range(5000)]
y = ranked_outcomes(rows, 100, rng, 2.8)
emit("unix_year_100_of_5000", [("ts", [r[0] for r in rows])], y)
items = [((i >= 10000) + 0, int(i >= 10000) ^ (10000 - 32 <= i < 10000 + 32)) for i in range(20000)]
random.Random(20261506).shuffle(items)
emit("flag_32_reversed_n20000", [("flag", [v for v, _ in items])], [t for _, t in items])
sys.stdout.write("\n".join(out) + "\n")
