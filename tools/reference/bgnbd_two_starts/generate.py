# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Small BG/NBD customer bases with unequal weights, and an answer key for the ones whose search can end at two
different maxima.

Model: Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy Way: An
Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.

Bases. Each base has 2 to 30 customers. Every value is drawn with Python's `random` module from one seed, formed
with additions and multiplications only (no `log`, `exp` or `pow`) and rounded to two decimals, so the bases are
the same on every platform. A customer has an observation age `T = 1 + 103 u^3` periods for a uniform `u`, so that
short ages are common; no repeat purchase with probability 0.4, and otherwise `x = 1 + floor(60 v^3)` repeat
purchases; a last purchase time `tx = T` with probability 0.05 and otherwise `T` times a uniform number, rounded
and kept in `[0.01, T]`; and a weight of 1 with probability 0.8, otherwise uniform from 0.01 to 5. A base whose
weights all came out equal gets a weight of 2.5 for its first customer.

Bounds. `LOWER_BOUND` names three more bases, on which the search from the weighted median ends converged and the
search from the plain median ends higher but not converged, at the edge of the search box. For each, bounds.json
holds a point inside the box and its total log likelihood at 50 digits: a lower bound on the largest total, with a
window for a search that stops short on the ridge (see `lower_bound`).

Key. `CASES` names eight bases of seed 20261124. On each, a search from the plain median observation age and a
search from the weighted median end at different maxima: on the first four the plain median's search ends higher,
on the last four the weighted median's. The bases were picked by running the crate's fit from each start; the key
itself uses no Rust code and no native output. It is the largest maximum of the weighted likelihood, found by the
two routes of `tools/reference/weighted_fits/generate.py` (closed form at 50 digits with Newton's method, and a
numerical integration at 40 digits that must give the same likelihood and a zero score), with route one started
from 24 points: the crate's four starting points at the plain median, at the weighted median, and at 0.1, 0.3, 3
and 10 times the plain median.

    python3 tools/reference/bgnbd_two_starts/generate.py bases SEED COUNT > bases.jsonl
    python3 tools/reference/bgnbd_two_starts/generate.py tsv SEED COUNT OUT.tsv
    python3 tools/reference/bgnbd_two_starts/generate.py large OUT.tsv ROWS...
    python3 tools/reference/bgnbd_two_starts/generate.py generate DIR
    python3 tools/reference/bgnbd_two_starts/generate.py seal DIR

"bases" prints one JSON line per base, {"seed": SEED, "index": i, "rows": [[x, tx, T, weight], ...]}. "tsv" writes
the same bases as an input file of `tools/reference/weighted_fits/study/study.rs`, with ids `two-starts-SEED-i`.
"large" writes one base of each number of rows, drawn customer by customer as above from the seed equal to that
number, with id `large-ROWS`, for timing. "generate" writes inputs.json and expected.json in the format of the
weighted-fit key, and bounds.json; "seal" writes manifest.json with the SHA-256 of every other file in DIR, of this
script and of the weighted-fit generator. Neither replaces an existing file.
"""

import hashlib
import importlib.util
import json
import math
import platform
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

SEED = 20261124
PLAIN_HIGHER = [18790, 6145, 3979, 3283]
WEIGHTED_HIGHER = [12251, 17965, 15159, 1697]
CASES = PLAIN_HIGHER + WEIGHTED_HIGHER
# Bases where the search from the weighted median ends converged and the search from the plain median ends higher
# but not converged, next to the edge of the search box. A converged end is not a reason to keep the lower one.
LOWER_BOUND = [9656, 8731, 4218]
WORKERS = 3
HERE = Path(__file__).resolve().parent
WEIGHTED_FITS = HERE.parent / "weighted_fits" / "generate.py"


def base(rng):
    rows = []
    for _ in range(rng.randint(2, 30)):
        u = rng.random()
        t = round(1.0 + 103.0 * u * u * u, 2)
        v = rng.random()
        x = 0 if rng.random() < 0.4 else 1 + int(60.0 * v * v * v)
        if x == 0:
            tx = 0.0
        elif rng.random() < 0.05:
            tx = t
        else:
            tx = min(t, max(0.01, round(t * rng.random(), 2)))
        weight = 1.0 if rng.random() < 0.8 else round(rng.uniform(0.01, 5.0), 2)
        rows.append([x, tx, t, weight])
    if len({r[3] for r in rows}) == 1:
        rows[0][3] = 2.5
    return rows


def bases(seed, count):
    rng = random.Random(seed)
    return [base(rng) for _ in range(count)]


def plain_median(values):
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def weighted_median(pairs):
    """The mean of the smallest age whose cumulative weight reaches half the total and the smallest whose
    cumulative weight exceeds it, in exact rational arithmetic."""
    from fractions import Fraction
    pairs = sorted((t, Fraction(w)) for t, w in pairs if w > 0)
    half = sum(w for _, w in pairs) / 2
    cumulative, lower, upper = Fraction(0), None, None
    for t, w in pairs:
        cumulative += w
        if lower is None and cumulative >= half:
            lower = t
        if cumulative > half:
            upper = t
            break
    return lower if lower == upper else (lower + upper) / 2


def load_weighted_fits():
    sys.dont_write_bytecode = True  # no __pycache__ folder next to the other generator
    spec = importlib.util.spec_from_file_location("weighted_fits_generate", WEIGHTED_FITS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wf = load_weighted_fits()


def start_points(rows):
    """The crate's four starting points at the plain median, at the weighted median and at 0.1, 0.3, 3 and 10 times
    the plain median: 24 points."""
    plain = plain_median([r[2] for r in rows])
    weighted = weighted_median([(r[2], r[3]) for r in rows])
    medians = [plain, weighted] + [plain * f for f in (0.1, 0.3, 3.0, 10.0)]
    return [s for m in medians for s in ([0.5, m / 2, 1.5, 3.0], [1.0, m, 2.0, 4.0], [0.2, m / 10, 0.8, 2.0],
                                         [2.0, m * 2, 3.0, 3.0])]


def route_one_wide(case):
    """Route one of the weighted-fit key with more starting points; the rest is that route unchanged."""
    mp.mp.dps = wf.ROUTE_ONE_DIGITS
    rows = wf.pooled(case)
    fl = wf.float_cost("bgnbd", [[*r[:3], float(r[3])] for r in rows])
    cost = lambda *z: -wf.ll_bgnbd(z, rows)
    starts = start_points(case["histories"])
    found = []
    for s in starts:
        z = [mp.mpf(v) for v in wf.nelder_mead(fl, [math.log(v) for v in s])]
        ok = False
        for _ in range(40):
            g, h = wf.derivatives(cost, z)
            step = mp.lu_solve(h, g)
            z = [zi - step[i] for i, zi in enumerate(z)]
            if max(abs(v) for v in step) < mp.mpf(10) ** -(wf.ROUTE_ONE_DIGITS - 12):
                ok = True
                break
        if not ok:
            continue
        g, h = wf.derivatives(cost, z)
        eig = mp.eigsy(h)[0]
        if min(eig) > 0 and max(abs(v) for v in g) < mp.mpf(10) ** -(wf.ROUTE_ONE_DIGITS - 15):
            found.append((cost(*z), z, h, eig))
    if not found:
        raise SystemExit(f"{case['id']}: no start reached a maximum")
    found.sort(key=lambda f: f[0])
    best = found[0]
    agree = sum(max(abs(a - b) for a, b in zip(f[1], best[1])) < mp.mpf(10) ** -20 for f in found)
    lo, hi = wf.BOX["bgnbd"]
    if any(v < lo + 1 or v > hi - 1 for v in best[1]):
        raise SystemExit(f"{case['id']}: the maximum is within 1 of the search box: {[mp.nstr(v, 5) for v in best[1]]}")
    others = []
    for f in found[1:]:
        if max(abs(a - b) for a, b in zip(f[1], best[1])) < mp.mpf(10) ** -20:
            continue
        if any(max(abs(a - b) for a, b in zip(f[1], o[1])) < mp.mpf(10) ** -20 for o in others):
            continue
        if any(v < lo + 1 or v > hi - 1 for v in f[1]):
            continue
        others.append(f)
    return {"cost": best[0], "z": best[1], "hessian": best[2], "eigen": best[3], "starts": len(starts),
            "starts_at_maximum": agree, "stationary_points": len(found), "others": others}


# wf.solve looks up route_one in its own module when it runs, so the wider route replaces it there.
wf.route_one = route_one_wide


def lower_bound(index, rows):
    """A point inside the search box and its total log likelihood at 50 digits, a lower bound on the largest total.

    The point is the best end of a float Nelder-Mead search (the weighted-fit key's) from the 24 starting points of
    route one here, with every point clamped to the box; the total is the closed form of route one at that point.
    No maximum is claimed, so the point may lie at the edge of the box. There the likelihood rises along a ridge
    toward the edge, and a search can stop short of the point found here, so the window is 1e-4 times (1 + |total|):
    wide enough for that, and far narrower than the gap to the lower end where the other search stops converged."""
    mp.mp.dps = wf.ROUTE_ONE_DIGITS
    lo, hi = wf.BOX["bgnbd"]
    clamp = lambda z: [min(max(v, lo), hi) for v in z]
    case = {"id": f"bgnbd-two-starts-bound-{index}", "model": "bgnbd", "histories": rows}
    pooled_rows = wf.pooled(case)
    fl = wf.float_cost("bgnbd", [[*r[:3], float(r[3])] for r in pooled_rows])
    cost = lambda z: fl(clamp(z))
    starts = start_points(rows)
    ends = [clamp(wf.nelder_mead(cost, [math.log(v) for v in s])) for s in starts]
    best = min(ends, key=fl)
    W = mp.fsum(wf.exact(r[3]) for r in rows)
    total = wf.ll_bgnbd([mp.mpf(v) for v in best], pooled_rows) * W
    window = mp.mpf("1e-4") * (1 + abs(total))
    return {"id": case["id"], "model": "bgnbd", "seed": SEED, "index": index, "histories": rows, "log_parameters": best,
            "log_likelihood": float(total), "log_likelihood_digits": mp.nstr(total, 40),
            "log_likelihood_absolute": float(window)}


def solve_case(case):
    return wf.solve_or_report(case)


def cases():
    all_bases = bases(SEED, max(CASES) + 1)
    out = []
    for i in CASES:
        higher = "plain" if i in PLAIN_HIGHER else "weighted"
        out.append({"id": f"bgnbd-two-starts-{i}", "model": "bgnbd", "family": f"{higher}_median_higher",
                    "seed": SEED, "index": i, "histories": all_bases[i]})
    return out


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json", "bounds.json"):
        wf.refuse(folder / name)
    all_cases = cases()
    with Pool(WORKERS) as pool:
        keys = pool.map(solve_case, all_cases)
    failures = [k["failure"] for k in keys if "failure" in k]
    if failures:
        sys.exit("no key written:\n" + "\n".join(failures))
    for c, k in zip(all_cases, keys):
        print(json.dumps({"id": c["id"], "rows": len(c["histories"]), **k["routes"],
                          "log_parameters_tolerance": k["tolerance"]["log_parameters_absolute"]}), file=sys.stderr)
    (folder / "inputs.json").write_text(json.dumps({"schema": 1, "cases": all_cases}, indent=1, allow_nan=False) + "\n")
    all_bases = bases(SEED, max(LOWER_BOUND) + 1)
    bounds = [lower_bound(i, all_bases[i]) for i in LOWER_BOUND]
    (folder / "bounds.json").write_text(json.dumps({"schema": 1, "cases": bounds}, indent=1, allow_nan=False) + "\n")
    (folder / "expected.json").write_text(json.dumps({"schema": 1, "cases": keys}, indent=1, allow_nan=False) + "\n")


def seal(folder):
    folder = Path(folder)
    wf.refuse(folder / "manifest.json")
    expected = json.loads((folder / "expected.json").read_text())["cases"]
    worst = max(expected, key=lambda k: float(k["routes"]["likelihood_disagreement"]))
    worst_score = max(expected, key=lambda k: float(k["routes"]["route_two_score"]))
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "schema": 1,
        "data_origin": "Synthetic histories from a seeded generator that uses additions, multiplications and rounding only; no customer data and no published numerical observations.",
        "model": "Fader, Hardie and Lee (2005), Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.",
        "generator": {"path": "tools/reference/bgnbd_two_starts/generate.py", "sha256": digest(Path(__file__).resolve())},
        "routes_from": {"path": "tools/reference/weighted_fits/generate.py", "sha256": digest(WEIGHTED_FITS)},
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__},
        "mpmath_backend": mp.libmp.BACKEND,
        "route_one": f"closed forms with log-gamma at {wf.ROUTE_ONE_DIGITS} digits from 24 starts, maximum by Newton's method on the score from numerical differentiation",
        "route_two": f"numerical integration over the mixing densities at {wf.ROUTE_TWO_DIGITS} digits, likelihood and score at route one's maximum",
        "route_agreement": "likelihood relative 1e-30 or better and route two's score below 1e-25 times (1 + |mean log likelihood|) for every case",
        "max_likelihood_disagreement": {"case": worst["id"], "relative": worst["routes"]["likelihood_disagreement"]},
        "max_route_two_score": {"case": worst_score["id"], "relative": worst_score["routes"]["route_two_score"]},
        "case_count": len(expected),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
                  for p in sorted(folder.iterdir()) if p.is_file() and p.name != "manifest.json"},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(digest(folder / "manifest.json"))


def write_tsv(path, named_bases):
    with open(path, "w") as f:
        f.write("model\tid\tc1\tc2\tc3\tcount\n")
        for name, rows in named_bases:
            for x, tx, t, w in rows:
                f.write(f"bgnbd\t{name}\t{x}\t{tx!r}\t{t!r}\t{w!r}\n")


def large(rows):
    rng = random.Random(rows)
    out = []
    while len(out) < rows:
        out.extend(base(rng))
    return out[:rows]


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "bases":
        seed, count = int(sys.argv[2]), int(sys.argv[3])
        for i, rows in enumerate(bases(seed, count)):
            print(json.dumps({"seed": seed, "index": i, "rows": rows}))
    elif command == "tsv":
        seed, count = int(sys.argv[2]), int(sys.argv[3])
        write_tsv(sys.argv[4], [(f"two-starts-{seed}-{i:05d}", rows) for i, rows in enumerate(bases(seed, count))])
    elif command == "large":
        write_tsv(sys.argv[2], [(f"large-{int(n):07d}", large(int(n))) for n in sys.argv[3:]])
    elif command == "generate":
        generate(sys.argv[2])
    elif command == "seal":
        seal(sys.argv[2])
    else:
        sys.exit(f"unknown command {command}")
