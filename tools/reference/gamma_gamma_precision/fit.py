#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write the fit part of the gamma-gamma precision key.

Usage: python3 -B fit.py OUTPUT.json

Three synthetic cohorts of customer averages. Each customer has a latent rate
drawn from a gamma distribution with shape 4 and rate 40, and an average over
x purchases drawn from a gamma distribution with shape 3 x and rate x times
the latent rate (Fader, Hardie and Lee 2005, p. 419, with p = 3, q = 4,
v = 40). The averages are rounded to cents and written as decimal strings;
the file, not the random generator, defines the inputs. In the mixed cohort
two customers in three have 100,000, 10,000,000 or 1,000,000,000 purchases;
"mixed-120" is its first 120 customers, and "ordinary" keeps every count from
1 to 12. Each cohort has an interior maximum: along the ridge where p grows
and p v stays fixed, the likelihood stays below it (checked at p = 1e16).

Route A solves the three score equations of equation (1b) in log parameters
with mpmath's findroot at 80 digits, with digamma for the derivatives of
ln Gamma; its score must be below 1e-50 per customer. Route B differentiates
the total of equation (1a) numerically with mpmath's diff, without digamma, at
the root of route A: its gradient must be below 1e-40 per customer and its
Hessian negative definite. The crate is never called.
"""

import json
import random
import sys

import mpmath as mp

SEED = 20261121
START = (3., 4., 40.)


def cohorts():
    rng = random.Random(SEED)
    mixed, ordinary = [], []
    for i in range(240):
        for rows, large in ((mixed, True), (ordinary, False)):
            x = rng.randint(1, 12)
            if large and i % 3 != 0:
                x = (100_000, 10_000_000, 1_000_000_000)[i % 4 % 3]
            rate = rng.gammavariate(4., 1. / 40.)
            m = rng.gammavariate(3. * x, 1. / rate) / x
            rows.append((x, f"{m:.2f}"))
    return {"mixed": mixed, "mixed-120": mixed[:120], "ordinary": ordinary}


def density_1a(p, q, v, x, m):
    a = p * x
    return (mp.loggamma(a + q) - mp.loggamma(a) - mp.loggamma(q) + (a - 1) * mp.log(m)
            + a * mp.log(x) + q * mp.log(v) - (a + q) * mp.log(v + x * m))


def solve(rows):
    data = [(mp.mpf(x), mp.mpf(m)) for x, m in rows]

    def score(lp, lq, lv):
        p, q, v = mp.exp(lp), mp.exp(lq), mp.exp(lv)
        dq = mp.digamma(q)
        total = [mp.mpf(0)] * 3
        for x, m in data:
            a = p * x
            hi, lo = mp.digamma(a + q), mp.digamma(a)
            t = x * m / (v + x * m)
            total[0] += a * (hi - lo + mp.log(t))
            total[1] += q * (hi - dq + mp.log(1 - t))
            total[2] += q - (a + q) * (1 - t)
        return total

    root = mp.findroot(score, tuple(mp.log(s) for s in START), tol=mp.mpf("1e-100"), maxsteps=60,
                       verify=False)
    root = [root[i] for i in range(3)]
    score_norm = max(abs(g) for g in score(*root))

    def total(lp, lq, lv):
        p, q, v = mp.exp(lp), mp.exp(lq), mp.exp(lv)
        return mp.fsum(density_1a(p, q, v, x, m) for x, m in data)

    gradient = [mp.diff(lambda t, i=i: total(*[root[j] + (t if j == i else 0) for j in range(3)]), 0)
                for i in range(3)]
    hessian = mp.matrix(3, 3)
    for i in range(3):
        for j in range(3):
            orders = [0, 0, 0]
            orders[i] += 1
            orders[j] += 1
            hessian[i, j] = mp.diff(total, tuple(root), tuple(orders))
    mp.cholesky(-hessian)
    n = len(rows)
    if not score_norm < mp.mpf("1e-50") * n or not max(map(abs, gradient)) < mp.mpf("1e-40") * n:
        raise SystemExit("the two routes do not agree on a stationary point")
    p, q, v = (mp.exp(z) for z in root)
    if not total(*root) > total(mp.log(1e16), mp.log(q), mp.log(p * v / 1e16)):
        raise SystemExit("the ridge is higher than the stationary point")
    return root, total(*root), score_norm, gradient


def main():
    mp.mp.dps = 80
    out = {}
    for name, rows in cohorts().items():
        root, value, score_norm, gradient = solve(rows)
        out[name] = {
            "histories": [{"x": x, "m": m} for x, m in rows],
            "log_parameters": [mp.nstr(z, 40) for z in root],
            "parameters": [mp.nstr(mp.exp(z), 40) for z in root],
            "total_log_likelihood": mp.nstr(value, 40),
            "route_a_score_norm": mp.nstr(score_norm, 5),
            "route_b_gradient_norm": mp.nstr(max(map(abs, gradient)), 5),
        }
        print(name, [mp.nstr(mp.exp(z), 12) for z in root], file=sys.stderr, flush=True)
    document = {
        "format": "gamma-gamma-precision-fits-v1",
        "seed": SEED,
        "generating_parameters": {"p": 3, "q": 4, "v": 40},
        "routes": {
            "A": "findroot of the score of equation (1b), digamma derivatives, 80 digits",
            "B": "numerical gradient and Hessian of the total of equation (1a) with mpmath diff, 80 digits",
        },
        "fits": out,
    }
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
