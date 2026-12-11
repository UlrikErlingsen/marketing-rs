# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""A sweep of the crate's sBG derivatives over the search box against route one of the key at 60 digits.

The crate writes its score and Hessian on a grid of the box for the key's cohorts (the ignored unit test
`sweep_dump` in tests/support/sbg_derivative_checks.rs); this script recomputes each line by the closed form of
`generate.py` at 60 digits, at the binary64 shapes the crate used, and reports the largest error of each entry in
units of its magnitude `M`, with its input. A second route checks every 50th line: mpmath's numerical
differentiation of the log-gamma form, as in the key.

    SBG_SWEEP_OUT=FILE cargo test --release --lib sbg::screen::key_checks::sweep_dump -- --ignored
    python3 tools/reference/sbg_derivatives/sweep.py FILE

The script exits with status 1 when an entry misses the bar of README.md, `1e-14 M`, or the routes disagree by more
than `1e-30 M`.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402

BAR = 1e-14


def check(line):
    mp.mp.dps = generate.DIGITS
    cid, alpha, beta, *got = line.split("\t")
    counts = generate.COHORTS[cid]
    values, magnitudes = generate.route_one(counts, float(alpha), float(beta))
    ratios = [abs(float(g) - v) / m if m > 0 else 0.0 for g, v, m in zip(got, values, magnitudes)]
    return cid, alpha, beta, [float(r) for r in ratios]


def second(line):
    mp.mp.dps = generate.DIGITS
    cid, alpha, beta, *_ = line.split("\t")
    counts = generate.COHORTS[cid]
    values, magnitudes = generate.route_one(counts, float(alpha), float(beta))
    other, _ = generate.route_two(counts, float(alpha), float(beta))
    return max(float(abs(v - o) / m) for v, o, m in zip(values, other, magnitudes) if m > 0)


def main(path):
    lines = Path(path).read_text().splitlines()
    with Pool(2) as pool:
        results = pool.map(check, lines, chunksize=64)
        agreement = pool.map(second, lines[::50], chunksize=4)
    worst = [(0.0, None)] * 5
    for cid, alpha, beta, ratios in results:
        for k, r in enumerate(ratios):
            if r > worst[k][0]:
                worst[k] = (r, (cid, alpha, beta))
    names = ["score ln alpha", "score ln beta", "hessian uu", "hessian uv", "hessian vv"]
    print(f"{len(lines)} points; second route on {len(agreement)}, agreeing to {max(agreement):.3g} M")
    for name, (r, where) in zip(names, worst):
        print(f"{name:>15}: largest error {r:.3g} M at {where}")
    failed = max(r for r, _ in worst) > BAR or max(agreement) > 1e-30
    print(json.dumps({"failed": failed, "largest": max(r for r, _ in worst)}))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
