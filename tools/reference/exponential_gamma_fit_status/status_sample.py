# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""The sample of the status measurement of the exponential-gamma fit (README.md beside this file).

    python3 -B tools/reference/exponential_gamma_fit_status/status_sample.py OUT_DIR

Writes OUT_DIR/bases.jsonl (one base per line: id, family, seed string, design, rows [t, cancelled, weight] and the
SHA-256 of the rows) and OUT_DIR/bases.lines (the input of status_measure.rs: `id;t,c,w;...`). Standard library only.

2,400 bases, 300 in each of the families A to H of the README. Each base has its own generator,
`random.Random("20261206-<family>-<index>")` (string seeds are hashed with SHA-512 by Python, the same on every
platform). Per base: `n = round(20 * 100^u)` customers; a shape `r` (log-uniform over the family's range); a window
`H` (the family's law); a mean rate `mu` with `mu H` log-uniform on `[0.05, 3]` (family G: `[1e-4, 0.02]`). Per
customer: a rate gamma with shape `r` and mean `mu` (`gammavariate(r, mu / r)`), a lifetime exponential with that rate,
an observed time `H (1 - random())`, uniform on `(0, H]`; cancelled when the lifetime is at most the observed time,
and the time served is the lifetime when cancelled and the observed time otherwise. Then the family's recording.
"""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

MASTER = 20261206
PER_FAMILY = 300
MONTH = 30.4375


def loguniform(rng, lo, hi):
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def customers(rng, n, r, mu, horizon):
    out = []
    for _ in range(n):
        rate = rng.gammavariate(r, mu / r)
        life = rng.expovariate(rate) if rate > 0 else math.inf
        seen = horizon * (1.0 - rng.random())
        out.append((life, True) if life <= seen else (seen, False))
    return out


def pooled(rows):
    weights = {}
    for t, c in rows:
        weights[(t, c)] = weights.get((t, c), 0) + 1
    return [(t, c, float(w)) for (t, c), w in sorted(weights.items())]


def base(family, index):
    seed = f"{MASTER}-{family}-{index}"
    rng = random.Random(seed)
    n = round(20 * 100 ** rng.random())
    design = {"n": n}
    low_rates = family == "G"
    r = {
        "A": (0.2, 20.0), "B": (50.0, 1e6), "C": (0.3, 1e4), "D": (0.3, 1e4), "E": (0.3, 50.0), "F": (0.3, 50.0),
        "G": (0.3, 20.0), "H": (0.3, 1e4),
    }[family]
    r = loguniform(rng, *r)
    if family in "ABG":
        horizon = loguniform(rng, 1.0, 1000.0)
    elif family in "CE":
        horizon = rng.uniform(30.0, 730.0)
    elif family == "D":
        horizon = rng.uniform(60.0, 1095.0)
    elif family == "F":
        horizon = rng.uniform(90.0, 1095.0)
    else:
        horizon = rng.uniform(30.0, 730.0)
    mu = loguniform(rng, 1e-4, 0.02) / horizon if low_rates else loguniform(rng, 0.05, 3.0) / horizon
    design.update(r=r, horizon=horizon, mu=mu)
    drawn = customers(rng, n, r, mu, horizon)
    if family == "G" and index % 3 == 0:
        drawn = [(t, False) for t, _ in drawn]
        design["all_active"] = True
    if family in "ABG":
        rows = [(t, c, 1.0) for t, c in drawn]
    elif family == "C":
        rows = [(float(math.ceil(t)), c, 1.0) for t, c in drawn]
    elif family == "D":
        unit = 7.0 if index % 2 == 0 else MONTH
        design["unit"] = unit
        rows = [(float(math.ceil(t / unit)), c, 1.0) for t, c in drawn]
    elif family == "E":
        rows = [(float(math.floor(t)), c, 1.0) for t, c in drawn]
    elif family == "F":
        rows = [(float(math.floor(t / MONTH)), c, 1.0) for t, c in drawn]
    else:
        if index % 2 == 0:
            up = index % 4 == 0
            design["times"] = "days up, pooled" if up else "days down, pooled"
            rounded = [(float(math.ceil(t) if up else math.floor(t)), c) for t, c in drawn]
            rows = pooled(rounded)
        else:
            design["times"] = "continuous, weights uniform on [0.5, 4]"
            rows = [(t, c, rng.uniform(0.5, 4.0)) for t, c in drawn]
    text = ";".join(f"{t!r},{int(c)},{w!r}" for t, c, w in rows)
    return {
        "id": f"{family}{index:03d}",
        "family": family,
        "seed": seed,
        "design": design,
        "rows": [[t, c, w] for t, c, w in rows],
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }, text


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bases.jsonl", "w") as js, open(out / "bases.lines", "w") as lines:
        for family in "ABCDEFGH":
            for index in range(PER_FAMILY):
                record, text = base(family, index)
                js.write(json.dumps(record) + "\n")
                lines.write(f"{record['id']};{text}\n")


if __name__ == "__main__":
    main()
