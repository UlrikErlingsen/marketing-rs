#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Generate an unseen synthetic sample of gamma-gamma customer bases and timing bases.

    python3 tools/reference/gamma_gamma_limit_forecasts/unseen_bases.py study SEED OUTPUT
    python3 tools/reference/gamma_gamma_limit_forecasts/unseen_bases.py timing SEED OUTPUT

`study` writes 1,200 synthetic customer bases (200 each across six families: interior ordinary, interior small with
unequal weights, common spend rate, subscription plans, heavy-tail fixed prices, and near-boundary draws) as
tab-separated rows `base\\tfamily\\tx\\tm\\tweight`.

`timing` writes four synthetic bases of 100, 1,000, 10,000 and 100,000 customers drawn from gamma-gamma (p = 2,
q = 4, v = 5) in the same format, for release-mode timing comparisons.

No customer data and no published observations. Original code and prose are MIT OR Apache-2.0.
"""
import random
import sys


def round_cents(val):
    return max(1, round(val * 100.0)) / 100.0


def gamma_gamma_rows(rnd, n, p, q, v, max_x, weighted=False):
    rows = []
    for _ in range(n):
        x = rnd.randint(1, max_x)
        nu = rnd.gammavariate(q, 1.0 / v)
        m = rnd.gammavariate(p * x, 1.0 / (nu * x))
        w = float(rnd.randint(1, 10)) if weighted else 1.0
        rows.append((x, round_cents(m), w))
    return rows


def common_rate_rows(rnd, n, p, mean_dollars, max_x):
    rate = p / mean_dollars
    rows = []
    for _ in range(n):
        x = rnd.randint(1, max_x)
        m = rnd.gammavariate(p * x, 1.0 / (rate * x))
        rows.append((x, round_cents(m), 1.0))
    return rows


def subscription_rows(rnd, n, plans, switch_prob, max_x):
    rows = []
    for _ in range(n):
        x = rnd.randint(1, max_x)
        price = rnd.choice(plans)
        if x > 1 and rnd.random() < switch_prob:
            k = rnd.randint(1, x - 1)
            other = rnd.choice(plans)
            total = k * price + (x - k) * other
            rows.append((x, round_cents(total / x), 1.0))
        else:
            rows.append((x, price, 1.0))
    return rows


def heavy_tail_rows(rnd, n, q, scale_dollars, max_x):
    rows = []
    for _ in range(n):
        x = rnd.randint(1, max_x)
        y = rnd.gammavariate(q, 1.0)
        m = scale_dollars / y
        rows.append((x, round_cents(min(m, 1e8)), 1.0))
    return rows


def write_study(seed, path):
    rnd = random.Random(seed)
    with open(path, "w") as out:
        out.write("base\tfamily\tx\tm\tweight\n")
        idx = 0

        def emit(family, rows):
            nonlocal idx
            name = f"u{idx:04d}"
            idx += 1
            for x, m, w in rows:
                out.write(f"{name}\t{family}\t{x}\t{m!r}\t{w!r}\n")

        # 1. Interior ordinary (200)
        for _ in range(200):
            n = rnd.randint(25, 150)
            p = 10.0 ** rnd.uniform(-0.3, 0.9)
            q = 10.0 ** rnd.uniform(0.18, 1.0)
            v = 10.0 ** rnd.uniform(0.7, 2.7)
            emit("interior-ordinary", gamma_gamma_rows(rnd, n, p, q, v, 10, False))

        # 2. Interior small weighted (200)
        for _ in range(200):
            n = rnd.randint(5, 30)
            p = 10.0 ** rnd.uniform(-0.3, 1.1)
            q = 10.0 ** rnd.uniform(0.08, 1.1)
            v = 10.0 ** rnd.uniform(0.3, 2.3)
            emit("interior-small-weighted", gamma_gamma_rows(rnd, n, p, q, v, 8, True))

        # 3. Common spend rate (200)
        for _ in range(200):
            n = rnd.randint(12, 100)
            p = 10.0 ** rnd.uniform(-0.3, 1.0)
            mean = 10.0 ** rnd.uniform(1.0, 2.3)
            emit("common-rate", common_rate_rows(rnd, n, p, mean, 12))

        # 4. Subscription plans (200)
        for _ in range(200):
            n = rnd.randint(15, 100)
            k_plans = rnd.randint(3, 8)
            plans = sorted({round_cents(10.0 ** rnd.uniform(0.7, 2.3)) for _ in range(k_plans)})
            if len(plans) < 2:
                plans = [9.99, 19.99, 29.99]
            switch_prob = rnd.choice([0.0, 0.0, 0.02, 0.05, 0.1])
            emit("subscriptions", subscription_rows(rnd, n, plans, switch_prob, 24))

        # 5. Heavy-tail fixed prices (200): q in [0.6, 3.0], covering both q <= 1 and q > 1
        for _ in range(200):
            n = rnd.randint(15, 80)
            q = rnd.uniform(0.6, 3.0)
            scale = 10.0 ** rnd.uniform(1.0, 2.5)
            emit("heavy-tail-prices", heavy_tail_rows(rnd, n, q, scale, 12))

        # 6. Mixed near-boundary (200)
        for _ in range(200):
            n = rnd.randint(15, 80)
            mode = rnd.randrange(3)
            if mode == 0:
                p = 10.0 ** rnd.uniform(1.7, 2.7)
                q = 10.0 ** rnd.uniform(0.1, 0.9)
            elif mode == 1:
                p = 10.0 ** rnd.uniform(-0.2, 0.9)
                q = 10.0 ** rnd.uniform(1.7, 2.7)
            else:
                p = 10.0 ** rnd.uniform(-0.2, 0.8)
                q = rnd.uniform(0.5, 1.5)
            v = 10.0 ** rnd.uniform(0.5, 2.5)
            emit("mixed-near-boundary", gamma_gamma_rows(rnd, n, p, q, v, 15, False))


def write_timing(seed, path):
    rnd = random.Random(seed)
    with open(path, "w") as out:
        out.write("base\tfamily\tx\tm\tweight\n")
        for n in (100, 1000, 10000, 100000):
            name = f"n{n}"
            for x, m, w in gamma_gamma_rows(rnd, n, 2.0, 4.0, 5.0, 8, False):
                out.write(f"{name}\ttiming\t{x}\t{m!r}\t{w!r}\n")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("study", "timing"):
        raise SystemExit(__doc__)
    mode, seed, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    {"study": write_study, "timing": write_timing}[mode](seed, path)
