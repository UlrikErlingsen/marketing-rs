#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Seed a repeat history and integrate BG/NBD forecasts with Decimal."""

from decimal import Decimal as D, localcontext
from hashlib import sha256
import json
from math import comb, factorial
from pathlib import Path
from random import Random

SEED = 2026112109
DEST = Path(__file__).resolve().parents[3] / "tests/fixtures/bgnbd_synthetic_history"
README = """# A seeded BG/NBD repeat history

`key.json` holds one repeat history and its forecasts at five horizons under the BG/NBD model of Fader, Hardie and
Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098. The parameters r = 1, a = 2 and b = 3 are integers and alpha and both times are
multiples of 1/8 drawn from seed 2026112109, so every input is exact. No customer data or published record supplies
a value.

`tools/reference/bgnbd_synthetic_history/generate.py` writes every file here. It integrates the active posterior in
closed form with Decimal at 75 and 110 digits, which must agree. `validate.py` beside it checks every value against
equation 10 of the article with mpmath's hyp2f1 at 80 digits. Values are kept to 39 significant digits.
`tests/bgnbd_synthetic_history.rs` requires each forecast within a relative 1e-9 and pins this folder's manifest.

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


def predictions(p, history, horizons, digits):
    with localcontext() as ctx:
        ctx.prec = digits
        r, alpha, a, b = [p[k] for k in ("r", "alpha", "a", "b")]
        x, tx, age = (history[k] for k in ("x", "tx", "t"))
        shape, beta = r + x, b + x
        rate = D(alpha) + D(age)
        alive = 1 / (1 + D(a) / (b + x - 1) * (rate / (D(alpha) + D(tx))) ** shape)
        norm = D(factorial(a + beta - 1)) / (factorial(a - 1) * factorial(beta - 1))
        rows = []
        for horizon in horizons:
            u = D(horizon) / rate
            # The active-posterior integrand is
            # [1 - (1+u*p)^(-shape)]/p = u * sum_j (1+u*p)^(-j).
            # Expand the integer-shape Beta density, set v=1+u*p,
            # then integrate each power of v over [1, 1+u].
            value = D(0)
            for n in range(beta):
                k = a - 1 + n
                subtotal = D(0)
                for i in range(k + 1):
                    for j in range(1, shape + 1):
                        power = i - j + 1
                        integral = ((1 + u) ** power - 1) / power if power else (1 + u).ln()
                        subtotal += comb(k, i) * (-1) ** (k - i) * integral
                value += comb(beta - 1, n) * (-1) ** n * subtotal / u**k
            conditional = value * norm
            rows.append((alive, conditional, conditional * alive))
        return rows


def main():
    rng = Random(SEED)
    p = {"r": 1, "alpha": rng.randrange(43, 68) / 8, "a": 2, "b": 3}
    history = {"x": 2, "tx": rng.randrange(70, 230) / 8,
               "t": rng.randrange(290, 406) / 8, "weight": 1}
    horizons = [1, 13, 52, 260, 1040]
    lo, hi = (predictions(p, history, horizons, digits) for digits in (75, 110))
    assert [[float(v) for v in row] for row in lo] == [[float(v) for v in row] for row in hi]
    with localcontext() as ctx:
        ctx.prec = 70
        assert max(abs(a / b - 1) for arow, brow in zip(lo, hi) for a,b in zip(arow, brow)) < D("1e-47")
    columns = ("probability_active", "expected_if_active", "expected_purchases")
    payload = {
        "id": "seeded_ordinary_small_r_x2",
        "parameters": p,
        "history": history,
        "predictions": [dict(horizon=h, **{k: f"{x:.38e}" for k, x in zip(columns, row, strict=True)})
                        for h, row in zip(horizons, hi, strict=True)]
    }
    write_bundle(README, json.dumps(payload, indent=2) + "\n", {"seed": SEED})


if __name__ == "__main__":
    main()
