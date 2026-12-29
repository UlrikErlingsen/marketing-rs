#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer keys for panels whose level is high next to the differences between rows.

Two routes that share no step after the data, in decimal arithmetic with 160 digits:

1. Sums. Exact fractions of the sums and products per entity give the within, between and pooled
   regressions. The random-effects step uses the within products plus (1 - theta)^2 times those of
   the entity means.
2. Rows. Fixed effects is least squares with one dummy column per entity. The between regression
   has one row per observation. Random effects is generalized least squares with the full error
   covariance of each entity, sigma_e^2 I + sigma_u^2 J, inverted by elimination.

The keys are written only when both agree to 1e-60. The variance components are those of
random_effects: the within and the weighted between residual sum of squares.

Usage: python3 tools/reference/panel/high_level_keys.py
"""

import hashlib
import json
import random
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from pathlib import Path

getcontext().prec = 160
OUT = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "panel_high_levels.json"


def dec(x):
    x = F(x)
    return D(x.numerator) / D(x.denominator)


def inverse(a):
    n = len(a)
    one, zero = type(a[0][0])(1), type(a[0][0])(0)
    m = [list(r) + [one if i == j else zero for j in range(n)] for i, r in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        q = m[c][c]
        m[c] = [v / q for v in m[c]]
        for r in range(n):
            if r != c and m[r][c]:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [r[n:] for r in m]


def product(a, b):
    columns = list(zip(*b))
    return [[sum(x * y for x, y in zip(r, c)) for c in columns] for r in a]


def fit(products, right, scores_of, rss_of, df):
    """Least squares from its normal equations, with plain and clustered standard errors."""
    bread = inverse(products)
    b = [sum(x * y for x, y in zip(r, right)) for r in bread]
    rss = rss_of(b)
    scores = scores_of(b)
    p = range(len(b))
    meat = [[sum(s[i] * s[j] for s in scores) for j in p] for i in p]
    clustered = product(product(bread, meat), bread)
    return {
        "coefficients": b,
        "standard_errors": [(dec_or(rss / df * bread[i][i])).sqrt() for i in p],
        "clustered_standard_errors": [dec_or(clustered[i][i]).sqrt() for i in p],
        "rss": rss,
        "bread": bread,
    }


def dec_or(x):
    return x if isinstance(x, D) else dec(x)


def tidy(r, tss, df, **more):
    keep = ("coefficients", "standard_errors", "clustered_standard_errors")
    out = {k: [dec_or(v) for v in r[k]] for k in keep}
    out["r_squared"] = [dec_or(1 - r["rss"] / tss)]
    out["residual_variance"] = [dec_or(r["rss"] / df)]
    out.update(more)
    return out


def split(rows):
    groups = {}
    for entity, y, x in rows:
        groups.setdefault(entity, []).append([F(1), *map(F, x), F(y)])
    return [groups[e] for e in sorted(groups)]


def by_sums(rows):
    groups = split(rows)
    n, count = len(groups), len(rows)
    k = len(rows[0][2])
    z, x, y = range(k + 1), range(1, k + 1), k + 1
    every = range(k + 2)
    sums = [[[sum(r[a] * r[b] for r in g) for b in every] for a in every] for g in groups]
    size = [len(g) for g in groups]
    mean = [[s[0][a] / t for a in every] for s, t in zip(sums, size)]
    within = [
        [[s[a][b] - t * m[a] * m[b] for b in every] for a in every]
        for s, m, t in zip(sums, mean, size)
    ]

    def regress(parts, use, df):
        total = [[sum(p[a][b] for p in parts) for b in every] for a in every]
        v = lambda b: [(a, -c) for a, c in zip(use, b)] + [(y, 1)]
        return total, fit(
            [[total[a][b] for b in use] for a in use],
            [total[a][y] for a in use],
            lambda b: [[sum(c * p[a][q] for q, c in v(b)) for a in use] for p in parts],
            lambda b: sum(c * d * total[a][q] for a, c in v(b) for q, d in v(b)),
            df,
        )

    total, r = regress(within, x, count - n - k)
    fixed = tidy(r, total[y][y], count - n - k)
    e2 = r["rss"] / (count - n - k)
    total, r = regress(sums, z, count - k - 1)
    pooled = tidy(r, total[y][y] - total[0][y] ** 2 / count, count - k - 1)
    parts = [[[t * m[a] * m[b] for b in every] for a in every] for m, t in zip(mean, size)]
    _, r = regress(parts, z, 1)
    trace = sum(
        t * t * sum(m[a] * r["bread"][a][b] * m[b] for a in z for b in z)
        for m, t in zip(mean, size)
    )
    u2 = max(F(0), (r["rss"] - (n - k - 1) * e2) / (count - trace))
    e2, u2 = dec(e2), dec(u2)
    keep = [(e2 / (e2 + t * u2)).sqrt() for t in size]
    parts = [
        [[dec(w[a][b]) + o * o * t * dec(m[a]) * dec(m[b]) for b in every] for a in every]
        for w, m, t, o in zip(within, mean, size, keep)
    ]
    total, r = regress(parts, z, count - k - 1)
    level = sum(o * t * dec(m[y]) for o, t, m in zip(keep, size, mean))
    more = dict(thetas=[1 - o for o in keep], sigma_u=[u2.sqrt()], sigma_e=[e2.sqrt()])
    tss = total[y][y] - level * level / count
    return {
        "pooled_ols": pooled,
        "fixed_effects": fixed,
        "random_effects": tidy(r, tss, count - k - 1, **more),
    }


def by_rows(rows):
    groups = [[[dec(v) for v in r] for r in g] for g in split(rows)]
    n, count = len(groups), len(rows)
    k = len(rows[0][2])

    def regress(designs, outcomes, inverses, df):
        """X' V X b = X' V y, summed over entities, where V is the inverse error covariance."""
        p = range(len(designs[0][0]))
        xv = [product(list(zip(*x)), v) for x, v in zip(designs, inverses)]
        normal = [[D(0)] * len(p) for _ in p]
        right = [D(0) for _ in p]
        for a, x, y in zip(xv, designs, outcomes):
            part = product(a, x)
            for i in p:
                right[i] += sum(u * w for u, w in zip(a[i], y))
                for j in p:
                    normal[i][j] += part[i][j]
        left = lambda b: [
            [v - sum(c * d for c, d in zip(b, r)) for r, v in zip(x, y)]
            for x, y in zip(designs, outcomes)
        ]
        return fit(
            normal,
            right,
            lambda b: [
                [sum(u * w for u, w in zip(a[i], e)) for i in p] for a, e in zip(xv, left(b))
            ],
            lambda b: sum(
                sum(e[i] * v[i][j] * e[j] for i in range(len(e)) for j in range(len(e)))
                for e, v in zip(left(b), inverses)
            ),
            df,
        )

    unit = lambda t: [[D(int(i == j)) for j in range(t)] for i in range(t)]
    units = [unit(len(g)) for g in groups]
    outcomes = [[r[-1] for r in g] for g in groups]
    designs = [[r[:-1] for r in g] for g in groups]
    about = lambda ys, m: sum((v - m) ** 2 for v in ys)
    average = lambda v: sum(v) / len(v)
    flat = [v for y in outcomes for v in y]

    r = regress(designs, outcomes, units, count - k - 1)
    pooled = tidy(r, about(flat, average(flat)), count - k - 1)
    dummies = [
        [r[1:-1] + [D(int(e == g)) for e in range(n)] for r in rows_] for g, rows_ in enumerate(groups)
    ]
    r = regress(dummies, outcomes, units, count - n - k)
    fixed = tidy(r, sum(about(y, average(y)) for y in outcomes), count - n - k)
    for name in ("coefficients", "standard_errors", "clustered_standard_errors"):
        fixed[name] = fixed[name][:k]
    e2 = r["rss"] / (count - n - k)
    spread = [[[average(c) for c in zip(*g)]] * len(g) for g in groups]
    r = regress([[q[:-1] for q in g] for g in spread], [[q[-1] for q in g] for g in spread], units, 1)
    # The expected between residual sum of squares, less its part from sigma_e^2.
    trace = D(0)
    for g in spread:
        s = [len(g) * v for v in g[0][:-1]]
        trace += sum(a * b * c for a, row in zip(s, r["bread"]) for b, c in zip(row, s))
    u2 = max(D(0), (r["rss"] - (n - k - 1) * e2) / (count - trace))
    inverses = []
    for g in groups:
        t = len(g)
        v = [[u2 / e2 + D(int(i == j)) for j in range(t)] for i in range(t)]
        inverses.append(inverse(v))
    r = regress(designs, outcomes, inverses, count - k - 1)
    thetas, starred = [], []
    for y, v in zip(outcomes, inverses):
        # Each row of the inverse sums to (1 - theta)^2.
        keep = sum(v[0]).sqrt()
        thetas.append(1 - keep)
        starred += [q - (1 - keep) * average(y) for q in y]
    more = dict(thetas=thetas, sigma_u=[u2.sqrt()], sigma_e=[e2.sqrt()])
    return {
        "pooled_ols": pooled,
        "fixed_effects": fixed,
        "random_effects": tidy(r, about(starred, average(starred)), count - k - 1, **more),
    }


def panels():
    rng = random.Random(20261222)

    def panel(name, sizes, level, x_levels, x_span, noise, unit=1):
        rows = []
        for entity, t in enumerate(sizes):
            own = rng.randrange(3 * noise)
            tilt = rng.randrange(x_span // 2 + 1)
            for _ in range(t):
                x = [rng.randrange(x_span) + (tilt if j == 0 else 0) for j in range(len(x_levels))]
                y = own + 3 * noise * sum(x) // x_span + rng.randrange(noise)
                at = level[entity] if isinstance(level, list) else level
                rows.append((entity, at + y / unit, [float(a + v) for a, v in zip(x_levels, x)]))
        rng.shuffle(rows)
        return name, rows

    return [
        panel("sales_of_a_billion_that_differ_by_single_units", [5] * 6, 1e9, [1e9], 12, 9),
        panel("a_trillion_unbalanced", [3, 5, 7, 4, 6, 3, 7], 1e12, [1e12, 0], 12, 9),
        panel("a_few_rounding_steps", [3, 3, 7, 7, 3, 7], 1e15, [1e13], 12, 9),
        panel("clock_time_within_a_day", [5, 7, 3, 6, 5, 9], 500.0, [1.7e9], 86_400, 640, 64),
        panel("small_and_large_entities", [5] * 6, [1e3, 1e9, 1e5, 1e10, 1e3, 1e6], [0], 12, 9),
    ]


def main():
    cases = []
    for name, rows in panels():
        first, second = by_sums(rows), by_rows(rows)
        for model, values in first.items():
            for key, numbers in values.items():
                for a, b in zip(numbers, second[model][key], strict=True):
                    if abs(a - b) > D("1e-60") * max(1, abs(a)):
                        raise SystemExit(f"{name} {model} {key}: {a} and {b}")
        cases.append({
            "name": name,
            "rows": [[e, y, x] for e, y, x in rows],
            **{m: {k: [float(v) for v in n] for k, n in r.items()} for m, r in first.items()},
        })
    text = json.dumps({"schema_version": 1, "digits": 160, "cases": cases}, indent=1) + "\n"
    OUT.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    OUT.with_suffix(".seal.json").write_text(json.dumps({"raw_sha256": digest}, indent=2) + "\n")
    print(digest)


if __name__ == "__main__":
    main()
