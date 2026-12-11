# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Look for a higher interior maximum of the BG/NBD likelihood than the total that `bgnbd::fit` keeps.

    python3 tools/reference/bgnbd_limit_models/multistart.py STUDY_INPUT FITS [EVERY]

STUDY_INPUT is a study input of status_study.rs (the format of `tools/reference/bgnbd_two_starts/generate.py tsv`),
FITS the output of status_study.rs on it. The script takes every EVERY-th base (10 when not given), in the order of
the input, and for each searches the full model in the crate's box `[-12, 16]^4` of `(ln r, ln alpha, ln a, ln b)`,
in the base's own time unit, by the float Nelder-Mead search of `tools/reference/weighted_fits/generate.py` on the
weighted mean log likelihood with the coordinates clamped to the box, from 32 starts: the crate's four fixed starts
from the plain median observation age, and 28 points drawn uniformly from `[-6, 10]^4` by Python's `random` seeded
with the base's position in the input. It reads no output of the crate other than the kept total, `log_likelihood`,
and the status.

A base counts as having a higher interior maximum when the best end of those searches lies at least 0.5 inside every
wall, a Newton polish at 30 digits of the closed-form likelihood (`ll_bgnbd` of the same generator) from there
converges inside the box to a point where minus the Hessian of the mean log likelihood is positive definite, and the
mean log likelihood there exceeds the kept total divided by the total weight by more than 1e-6 (1 + |that mean|).
Each such base is a lower bound: the searches can miss a higher point, and no base that fails these tests is
counted. The script prints, by the status of the fit, the bases sampled and those counted, with the largest gap in
the total log likelihood, and each counted base.

Original code and prose are MIT OR Apache-2.0.
"""
import importlib.util
import math
import random
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
WORKERS = 3
BOX = (-12.0, 16.0)
DIGITS = 30
RANDOM_STARTS = 28


def load(path, name):
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wf = load(HERE.parent / "weighted_fits" / "generate.py", "weighted_fits_generate")


def read_input(path):
    bases = {}
    with open(path) as f:
        next(f)
        for line in f:
            model, base, x, tx, t, w = line.rstrip("\n").split("\t")
            if model == "bgnbd":
                bases.setdefault(base, []).append((int(x), float(tx), float(t), float(w)))
    return bases


def read_fits(path):
    fits = {}
    for line in open(path):
        base, _, _, text = line.rstrip("\n").split("\t", 3)
        if text.startswith("error"):
            continue
        ll = float(re.search(r"\blog_likelihood: ([^,]+),", text).group(1))
        status = re.search(r"status: (\w+(?:\(\w+\))?)", text).group(1)
        fits[base] = (ll, status)
    return fits


def starts(rows, position):
    ages = sorted(t for _, _, t, w in rows if w > 0)
    n = len(ages)
    median = ages[n // 2] if n % 2 else (ages[n // 2 - 1] + ages[n // 2]) / 2
    fixed = [[0.5, median / 2, 1.5, 3.0], [1.0, median, 2.0, 4.0], [0.2, median / 10, 0.8, 2.0],
             [2.0, median * 2, 3.0, 3.0]]
    out = [[math.log(v) for v in s] for s in fixed]
    draw = random.Random(position)
    out += [[draw.uniform(-6.0, 10.0) for _ in range(4)] for _ in range(RANDOM_STARTS)]
    return out


def examine(task):
    position, base, rows, kept, status = task
    weight = sum(w for *_, w in rows)
    kept_mean = kept / weight
    cost = wf.float_cost("bgnbd", [[x, tx, t, w] for x, tx, t, w in rows])
    lo, hi = BOX
    clamped = lambda z: cost([min(max(v, lo), hi) for v in z])
    ends = []
    for s in starts(rows, position):
        z = [min(max(v, lo), hi) for v in wf.nelder_mead(clamped, s)]
        ends.append((-cost(z), z))
    value, z = max(ends)
    margin = 1e-6 * (1 + abs(kept_mean))
    if not (value > kept_mean + margin and all(lo + 0.5 < v < hi - 0.5 for v in z)):
        return (base, status, None)
    mp.mp.dps = DIGITS
    exact_rows = [[x, mp.mpf(tx), mp.mpf(t), mp.mpf(w)] for x, tx, t, w in rows]
    mean = lambda *v: wf.ll_bgnbd(v, exact_rows)
    point = [mp.mpf(v) for v in z]
    for _ in range(60):
        g, h = wf.derivatives(mean, point)
        try:
            step = mp.lu_solve(h, g)
        except ZeroDivisionError:
            return (base, status, None)
        point = [p - step[i] for i, p in enumerate(point)]
        if not all(lo < v < hi for v in point):
            return (base, status, None)
        if max(abs(v) for v in step) < mp.mpf(10) ** -(DIGITS - 10):
            break
    else:
        return (base, status, None)
    _, h = wf.derivatives(mean, point)
    if max(mp.eigsy(h)[0]) >= 0:
        return (base, status, None)
    top = mean(*point)
    if not top > kept_mean + margin:
        return (base, status, None)
    gap = float((top - kept_mean) * weight)
    return (base, status, (gap, [float(v) for v in point], len(rows)))


def main():
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    bases = read_input(sys.argv[1])
    fits = read_fits(sys.argv[2])
    every = int(sys.argv[3]) if len(sys.argv) == 4 else 10
    tasks = [(i, b, rows, *fits[b]) for i, (b, rows) in enumerate(bases.items()) if i % every == 0 and b in fits]
    with Pool(WORKERS) as pool:
        results = pool.map(examine, tasks, chunksize=4)
    sampled, found = defaultdict(int), defaultdict(list)
    for base, status, hit in results:
        sampled[status] += 1
        if hit:
            found[status].append((base, hit))
    print(f"{len(results)} bases sampled, every {every}-th of {len(bases)}")
    for status in sorted(sampled):
        hits = found[status]
        largest = max((h[0] for _, h in hits), default=0.0)
        print(f"{status}\t{sampled[status]} sampled\t{len(hits)} with a higher interior maximum\tlargest gap {largest:.4g}")
    for status in sorted(found):
        for base, (gap, z, n) in sorted(found[status]):
            print(f"  {base}\t{status}\t{n} histories\tgap {gap:.4g}\tz {[round(v, 4) for v in z]}")


if __name__ == "__main__":
    main()
