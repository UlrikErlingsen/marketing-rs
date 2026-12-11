#!/usr/bin/env python3
"""The wide sweep behind the ill-conditioning limit of src/cholesky.rs.

Usage: python3 -B sweep.py OUTPUT.jsonl [--reuse] [--debug] [--workers N]

Runs the ignored unit test `cholesky::internal::sweep` with CHOLESKY_SWEEP_OUT=OUTPUT.jsonl, in a release build,
or in a debug build with --debug. With --reuse the test is skipped when OUTPUT.jsonl exists. The test writes one
line per system, with the matrix of each system it keeps, and one summary line per part; its documentation
describes the two parts and what is kept. This script then solves every kept system exactly (exact.py), classifies
its matrix as positive definite,
exactly singular (determinant zero) or exactly indefinite (determinant not zero, not positive definite), and
prints the tables of tools/reference/cholesky/README.md. The scaled error of a solution x^ is
||D (x^ - x)||_2 / ||D x||_2 with D = diag(sqrt(a_jj)), formed exactly; it is computed for positive definite
matrices only. The exact results are cached in OUTPUT.jsonl.exact, which --reuse also reuses; a run that stops
before the cache is written leaves OUTPUT.jsonl.partial, from which --reuse resumes. The exact solutions run in 3
worker processes, or N with --workers N.

The script writes only OUTPUT.jsonl, OUTPUT.jsonl.exact, OUTPUT.jsonl.partial and the build folder that
CARGO_TARGET_DIR names, and builds with at most 3 jobs unless CARGO_BUILD_JOBS says otherwise. It
refuses to run when CARGO_TARGET_DIR is unset, is not an absolute path or lies inside the repository, or when
OUTPUT.jsonl lies inside the repository.
"""

import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

from exact import solve

EPS = 2.0**-52
# Worker processes for the exact solutions; --workers N overrides.
WORKERS = 3
ROOT = Path(__file__).resolve().parents[3]
TARGETS = (1e-2, 1e-6)
BANDS = [(0.5, 1), (1, 2), (2, 10), (10, 100), (100, 1e3), (1e3, 1e4), (1e4, 1e6), (1e6, 1e9), (1e9, 1e12),
         (1e12, math.inf)]


def scaled_error(a, got, x):
    """||D (got - x)||_2 / ||D x||_2 with D^2 = diag(a), from exact sums."""
    if got is None:
        return None
    n = len(x)
    num = sum(a[i][i] * (Fraction(got[i]) - x[i]) ** 2 for i in range(n))
    den = sum(a[i][i] * x[i] ** 2 for i in range(n))
    return math.sqrt(num / den) if den else (0.0 if num == 0 else math.inf)


def exact_result(line):
    case = json.loads(line)
    out = {k: case[k] for k in ("part", "family", "index", "n", "built_singular", "regular_sample", "decisions",
                                "ratio", "condition", "condition_unscaled")}
    out["class"] = None
    if case["lower"] is None:
        return out
    n = case["n"]
    a = [[None] * n for _ in range(n)]
    p = 0
    for i in range(n):
        for j in range(i + 1):
            a[i][j] = a[j][i] = Fraction(case["lower"][p])
            p += 1
    rhs = [[Fraction(v)] for v in case["b"]]
    x, pivots = solve(a, rhs)
    if pivots is not None and all(d > 0 for d in pivots):
        out["class"] = "pd"
        x = [row[0] for row in x]
        out["exact_ratio"] = float(min(pivots[j] / a[j][j] for j in range(n)))
        out["error"] = scaled_error(a, case["x"], x)
        return out
    if pivots is not None:
        out["class"] = "indefinite"  # every leading minor is nonzero, so the determinant is not zero
        return out
    x, _ = solve(a, rhs, exchange=True)
    out["class"] = "singular" if x is None else "indefinite"
    return out


def exact_indexed(item):
    position, line = item
    return position, exact_result(line)


def run(out, debug):
    target = os.environ.get("CARGO_TARGET_DIR")
    if not target or not Path(target).is_absolute() or Path(target).resolve().is_relative_to(ROOT):
        sys.exit("Set CARGO_TARGET_DIR to the absolute path of a build folder outside the repository.")
    command = ["cargo", "test", "--locked", "--lib", "cholesky::internal::sweep", "--", "--ignored"]
    if not debug:
        command.insert(2, "--release")
    env = dict(os.environ, CHOLESKY_SWEEP_OUT=str(out))
    env.setdefault("CARGO_BUILD_JOBS", "3")
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def over_t(r):
    return r["ratio"] / (r["n"] * EPS)


def accepted(r, k):
    return r["decisions"][k] == "ok"


def table_limits(rows, candidates):
    print("limit | systems with an exact reference | accepted exactly singular | accepted exactly indefinite | "
          "refused positive definite, error without the limit < 1e-2 | < 1e-6 | accepted with error >= 1 | "
          "largest error of an accepted system")
    for k, c in enumerate(candidates):
        acc = [r for r in rows if accepted(r, k)]
        ref = [r for r in rows if not accepted(r, k) and r["class"] == "pd" and r["error"] is not None]
        errors = [r["error"] for r in acc if r["class"] == "pd" and r["error"] is not None]
        print(f"{c:g} | {len(rows)} | {sum(r['class'] == 'singular' for r in acc)} | "
              f"{sum(r['class'] == 'indefinite' for r in acc)} | {sum(r['error'] < 1e-2 for r in ref)} | "
              f"{sum(r['error'] < 1e-6 for r in ref)} | {sum(e >= 1 for e in errors)} | "
              f"{max(errors, default=0):.2e}")


def table_bands(rows, k):
    print("smallest ratio / (n EPS) | accepted positive definite | largest error | median error | error >= 1e-6 | "
          "error >= 1e-2 | error >= 1 | accepted exactly singular | accepted exactly indefinite")
    acc = [r for r in rows if accepted(r, k)]
    for lo, hi in BANDS:
        band = [r for r in acc if lo <= over_t(r) < hi]
        if not band:
            continue
        e = sorted(r["error"] for r in band if r["class"] == "pd" and r["error"] is not None)
        largest = f"{e[-1]:.2e}" if e else "-"
        median = f"{e[len(e) // 2]:.2e}" if e else "-"
        print(f"[{lo:g}, {hi:g}) | {len(e)} | {largest} | {median} | {sum(v >= 1e-6 for v in e)} | "
              f"{sum(v >= 1e-2 for v in e)} | {sum(v >= 1 for v in e)} | "
              f"{sum(r['class'] == 'singular' for r in band)} | {sum(r['class'] == 'indefinite' for r in band)}")


def threshold(rows, k, target):
    """The largest smallest ratio / (n EPS) among the systems accepted at candidate k that are not positive
    definite or whose error is at least target: a caller who refuses every ratio at or below it keeps the
    target on every accepted system of the rows."""
    bad = [r for r in rows if accepted(r, k) and (r["class"] != "pd" or r["error"] is None or r["error"] >= target)]
    worst = max(bad, key=over_t, default=None)
    if worst is None:
        return "none needed"
    what = worst["class"] if worst["class"] != "pd" else f"error {worst['error']:.3g}"
    return f"{over_t(worst):.4g} ({worst['part']} {worst['family']} {worst['index']}, n = {worst['n']}, {what})"


def describe(r):
    exact = f", exact ratio / (n EPS) {r['exact_ratio'] / (r['n'] * EPS):.4g}" if "exact_ratio" in r else ""
    return (f"{r['part']} {r['family']} {r['index']} n = {r['n']}: ratio / (n EPS) {over_t(r):.4g}{exact}, "
            f"error {r.get('error')}, scaled condition {r.get('condition')}")


def main():
    out = Path(sys.argv[1]).resolve()
    flags = sys.argv[2:]
    if "--workers" in flags:
        global WORKERS
        WORKERS = int(flags[flags.index("--workers") + 1])
    if out.is_relative_to(ROOT):
        sys.exit("Write the sweep's output to a folder outside the repository.")
    if not ("--reuse" in flags and out.exists()):
        run(out, "--debug" in flags)
    cache = Path(str(out) + ".exact")
    with out.open(encoding="utf-8") as f:
        lines = f.read().splitlines()
    summaries = [json.loads(line) for line in lines if line.startswith('{"accepted"')]
    lines = [line for line in lines if not line.startswith('{"accepted"')]
    if "--reuse" in flags and cache.exists() and cache.stat().st_mtime > out.stat().st_mtime:
        rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
    else:
        # Exact results are appended to OUTPUT.jsonl.partial as they finish, so that a stopped run resumes with
        # --reuse. Each partial line carries the position of its system in OUTPUT.jsonl.
        partial = Path(str(out) + ".partial")
        done = {}
        if "--reuse" in flags and partial.exists() and partial.stat().st_mtime > out.stat().st_mtime:
            for line in partial.read_text(encoding="utf-8").splitlines():
                try:
                    position, row = json.loads(line)
                except ValueError:
                    break  # a line cut short when the run stopped
                done[position] = row
        todo = [(i, line) for i, line in enumerate(lines) if i not in done]
        with partial.open("a", encoding="utf-8") as sink, Pool(WORKERS) as pool:
            for position, row in pool.imap_unordered(exact_indexed, todo, chunksize=8):
                done[position] = row
                sink.write(json.dumps([position, row]) + "\n")
                sink.flush()
        rows = [done[i] for i in range(len(lines))]
        cache.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        partial.unlink()
    candidates = summaries[0]["candidates"]
    one = candidates.index(1.0)
    for s in summaries:
        print(json.dumps(s))
    exact = [r for r in rows if r["class"] is not None]
    groups = [("all parts", exact), ("integer part", [r for r in exact if r["part"] == "integer"]),
              ("families part", [r for r in exact if r["part"] == "families"]),
              ("all parts without kahan", [r for r in exact if r["family"] != "kahan"])]
    families = sorted({r["family"] for r in rows})
    print("\nsystems written per family, and the exact class of those with an exact reference:")
    for fam in families:
        rs = [r for r in rows if r["family"] == fam]
        print(f"{fam}: {len(rs)} written, {sum(r['class'] is not None for r in rs)} with an exact reference: "
              + ", ".join(f"{c} {sum(r['class'] == c for r in rs)}" for c in ("pd", "singular", "indefinite"))
              + "; decisions at limit 1: "
              + ", ".join(f"{d} {sum(r['decisions'][one] == d for r in rs)}"
                          for d in sorted({r["decisions"][one] for r in rs})))
    for name, rs in groups:
        print(f"\n## {name}: by limit")
        table_limits(rs, candidates)
    for name, rs in (groups[0], groups[3]):
        print(f"\n## {name}: accepted at limit 1 by band of the computed smallest ratio")
        table_bands(rs, one)
        print(f"\n## {name}: accepted at limit 0.5, band [0.5, 1)")
        table_bands([r for r in rs if over_t(r) < 1], candidates.index(0.5))
    print("\n## thresholds on the smallest ratio for systems accepted at limit 1")
    for name, rs in (groups[0], groups[3]):
        for target in TARGETS:
            print(f"{name}: to keep error < {target:g} on every accepted system, refuse ratio / (n EPS) at or "
                  f"below {threshold(rs, one, target)}")
    print("\n## refused at limit 1, positive definite, error without the limit < 1e-2, by family")
    lost = [r for r in exact if not accepted(r, one) and r["class"] == "pd" and r["error"] is not None
            and r["error"] < 1e-2]
    print(", ".join(f"{fam} {sum(r['family'] == fam for r in lost)}" for fam in families))
    for r in sorted(lost, key=lambda r: r["error"])[:8]:
        print("  " + describe(r))
    print("\n## the largest errors of positive definite systems accepted at limit 1")
    acc = [r for r in exact if accepted(r, one) and r["class"] == "pd" and r["error"] is not None]
    for r in sorted(acc, key=lambda r: -r["error"])[:8]:
        print("  " + describe(r))
    for fam in families:
        rs = [r for r in acc if r["family"] == fam]
        if rs:
            w = max(rs, key=lambda r: r["error"])
            print(f"  largest in {fam}: " + describe(w))
    print("\n## accepted at limit 1 but not positive definite")
    bad = [r for r in exact if accepted(r, one) and r["class"] != "pd"]
    print(", ".join(f"{fam} {sum(r['family'] == fam for r in bad)}" for fam in families))
    for r in sorted(bad, key=lambda r: -over_t(r))[:6]:
        print(f"  {r['class']} " + describe(r))


if __name__ == "__main__":
    main()
