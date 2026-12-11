# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""The same BG/NBD customer bases in four time units, and a comparison of their fits across the units.

    python3 tools/reference/bgnbd_time_scale/units.py tsv SEED COUNT OUT.tsv
    python3 tools/reference/bgnbd_time_scale/units.py compare INPUT.tsv OUTPUT.tsv

"tsv" draws COUNT bases with `tools/reference/bgnbd_two_starts/generate.py` from SEED (2 to 30 customers each,
unequal weights), reads their times as weeks, and writes each base four times, as an input file of
`tools/reference/weighted_fits/study/study.rs`: in weeks, and with every time multiplied in binary64 by 7 (days),
604,800 (seconds) and 604,800,000 (milliseconds). The ids are `units-SEED-INDEX-UNIT`.

"compare" reads that input file and the output of `study.rs` on it with the factor 1, and prints, for each unit,
the number of fits that reported `converged = true`, and across the four units of each base:

- "same answer": the same `converged` in all four, totals within 1e-10 (1 + |l|) of one another and the logarithms
  of the four parameters within 1e-4, after converting each fit to weeks (alpha divided by the unit's factor and
  the total plus `sum(w x)` times the logarithm of the factor, `l` the total in weeks);
- the bases whose `converged` differs between units, whose totals differ by more than 1e-10 (1 + |l|) and by
  more than 1e-3, and the largest spread of the totals;
- each base whose totals differ by more than 1e-3, with the unit whose total is highest.

The conversion to weeks is exact in the model (each history's likelihood in a unit `f` times finer is `f^-x`
times its likelihood in weeks); the comparison measures only what the fit does in each unit.
"""
import importlib.util
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNITS = [("weeks", 1.0), ("days", 7.0), ("seconds", 604800.0), ("milliseconds", 604800000.0)]


def two_starts():
    sys.dont_write_bytecode = True  # no __pycache__ folder next to the other generator
    spec = importlib.util.spec_from_file_location("bgnbd_two_starts_generate",
                                                  HERE.parent / "bgnbd_two_starts" / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_tsv(seed, count, path):
    with open(path, "w") as f:
        f.write("model\tid\tc1\tc2\tc3\tcount\n")
        for i, rows in enumerate(two_starts().bases(seed, count)):
            for unit, factor in UNITS:
                for x, tx, t, w in rows:
                    f.write(f"bgnbd\tunits-{seed}-{i:05d}-{unit}\t{x}\t{tx * factor!r}\t{t * factor!r}\t{w!r}\n")


def compare(inputs, output):
    repeats = defaultdict(float)
    for line in open(inputs).read().splitlines()[1:]:
        f = line.split("\t")
        repeats[f[1]] += float(f[5]) * int(f[2])
    fits = {}
    for line in open(output).read().splitlines():
        f = line.split("\t")
        if f[5] == "":
            fits[f[1]] = None
            continue
        fits[f[1]] = {"converged": f[5] == "true", "parameters": [float(v) for v in f[7:11]], "ll": float(f[11])}
    bases = sorted({k.rsplit("-", 1)[0] for k in fits})
    converged = {unit: 0 for unit, _ in UNITS}
    same = flag = total = above = refused = 0
    spread_max = 0.0
    listed = []
    for base in bases:
        rows = []
        for unit, factor in UNITS:
            fit = fits[f"{base}-{unit}"]
            if fit is None:
                break
            converged[unit] += fit["converged"]
            r, alpha, a, b = fit["parameters"]
            rows.append((unit, fit["converged"], fit["ll"] + repeats[f"{base}-{unit}"] * math.log(factor),
                         [math.log(r), math.log(alpha / factor), math.log(a), math.log(b)]))
        if len(rows) < len(UNITS):
            refused += 1
            continue
        lls = [r[2] for r in rows]
        spread = max(lls) - min(lls)
        flags_differ = len({r[1] for r in rows}) > 1
        totals_differ = spread > 1e-10 * (1 + abs(lls[0]))
        moved = max(abs(u - v) for r in rows for u, v in zip(r[3], rows[0][3]))
        same += not flags_differ and not totals_differ and moved <= 1e-4
        flag += flags_differ
        total += totals_differ
        above += spread > 1e-3
        spread_max = max(spread_max, spread)
        if spread > 1e-3:
            top = max(rows, key=lambda r: r[2])
            listed.append(f"  {base}: spread {spread:.4g}, highest in {top[0]}, converged "
                          + " ".join(f"{r[0]}={str(r[1]).lower()}" for r in rows))
    print(f"bases {len(bases)}; refused in some unit {refused}")
    print("converged: " + ", ".join(f"{unit} {converged[unit]}" for unit, _ in UNITS))
    print(f"same answer in all four units {same}; converged differs {flag}; totals differ by more than "
          f"1e-10 (1 + |l|) {total}, by more than 1e-3 {above}; largest spread {spread_max:.4g}")
    for line in listed:
        print(line)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "tsv":
        write_tsv(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif command == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        sys.exit(f"unknown command {command}")
