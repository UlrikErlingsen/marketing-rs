#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Simulate a seeded sBG cohort and fit it with Decimal arithmetic.

Usage: python3 -B tools/reference/sbg_covariance/generate.py   (writes tests/fixtures/sbg_covariance/)
"""

from decimal import Decimal as D, localcontext
from hashlib import sha256
import json
from pathlib import Path
from random import Random

SEED = 2026112108
DEST = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "sbg_covariance"
README = """# A seeded sBG cohort and its fit

`key.json` holds a cohort of 1,531 customers observed for seven periods, drawn from seed 2026112108: each customer
gets a churn probability from a fixed list and churns in a period when a fresh draw falls below it. No customer data
or published series supplies a count. It also holds the maximum-likelihood fit of the shifted beta-geometric model of
Fader and Hardie (2007), "How to Project Customer Retention", Journal of Interactive Marketing 21(1), 76-90,
DOI 10.1002/dir.20074 (read in the authors' May 2006 working paper): the two shapes, the log likelihood and the inverse of the Hessian of the negative log
likelihood in (ln alpha, ln beta).

`tools/reference/sbg_covariance/generate.py` writes every file here. It fits with Decimal Newton steps at 95 and 120
digits, which must agree. `validate.py` beside it fits again with mpmath at 60 digits, with log-gamma functions,
mpmath.diff and mpmath.findroot, and requires agreement to 1e-25. `tests/sbg_covariance.rs` compares the crate's fit
with this key and pins this folder's manifest.

The data, generator and prose are MIT OR Apache-2.0.
"""


LICENCE = "The data in this folder were generated for this crate and are under MIT OR Apache-2.0."


def write_bundle(readme, key_text, extra):
    """Write README.md, the licence texts, key.json and a manifest that hashes every other file."""
    root = Path(__file__).resolve().parents[3]
    files = {"README.md": readme.encode(), "key.json": key_text.encode()}
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        files[name] = (root / "tests/fixtures/sbg_likelihood" / name).read_bytes()
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (DEST / name).write_bytes(data)
    manifest = {"licence": LICENCE, "generator": str(Path(__file__).resolve().relative_to(root)),
                "generator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), **extra,
                "files": {n: {"bytes": len(b), "sha256": sha256(b).hexdigest()} for n, b in sorted(files.items())}}
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


# Each customer's churn probability is one of these, picked by one draw of random(); each period a fresh draw below
# it ends the customer. Only random() and comparisons are used, so the cohort is the same on every platform.
CHURN = [0.05, 0.1, 0.2, 0.3, 0.45, 0.6]


def simulate():
    rng = Random(SEED)
    counts = [1531] + [0] * 7
    for _ in range(counts[0]):
        dropout = CHURN[int(rng.random() * len(CHURN))]
        for year in range(1, len(counts)):
            if rng.random() < dropout:
                break
            counts[year] += 1
    return counts


def likelihood(counts, log_a, log_b):
    a, b = log_a.exp(), log_b.exp()
    survival = D(1)
    total = D(0)
    for t, (left, right) in enumerate(zip(counts, counts[1:])):
        mass = survival * a / (a + b + t)
        total += (left - right) * mass.ln()
        survival *= (b + t) / (a + b + t)
    return total + counts[-1] * survival.ln()


def derivatives(f, z, h):
    x, y = z
    base = f(x, y)
    plus_x, minus_x = f(x + h, y), f(x - h, y)
    plus_y, minus_y = f(x, y + h), f(x, y - h)
    score = ((plus_x - minus_x) / (2 * h), (plus_y - minus_y) / (2 * h))
    xx = (plus_x - 2 * base + minus_x) / h**2
    yy = (plus_y - 2 * base + minus_y) / h**2
    xy = (f(x + h, y + h) - f(x + h, y - h) - f(x - h, y + h) + f(x - h, y - h)) / (4 * h**2)
    det = xx * yy - xy**2
    return score, ((-yy / det, xy / det), (xy / det, -xx / det))


def fit(counts, digits, h):
    with localcontext() as ctx:
        ctx.prec = digits
        z = (D("1.5").ln(), D("3.5").ln())

        def objective(x, y):
            return likelihood(counts, x, y)

        for _ in range(40):
            score, inverse = derivatives(objective, z, h)
            step = [sum(a * b for a, b in zip(row, score)) for row in inverse]
            z = tuple(old + d for old, d in zip(z, step))
            if max(map(abs, step)) < D("1e-35"):
                break
        else:
            raise ArithmeticError("sBG reference did not converge")
        score, covariance = derivatives(objective, z, h)
        assert max(map(abs, score)) < D("1e-32")
        return (*[v.exp() for v in z], objective(*z), *covariance[0], covariance[1][1])


def main():
    counts = simulate()
    lo = fit(counts, 95, D("1e-21"))
    hi = fit(counts, 120, D("1e-25"))
    with localcontext() as ctx:
        ctx.prec = 90
        assert max(abs((a - b) / b) for a, b in zip(lo, hi)) < D("1e-36")
    payload = {
        "survivors": counts,
        "estimates": [f"{v:.38e}" for v in hi],
    }
    write_bundle(README, json.dumps(payload, indent=2) + "\n", {"seed": SEED})


if __name__ == "__main__":
    main()
