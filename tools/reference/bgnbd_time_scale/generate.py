# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""BG/NBD customer bases in seconds and milliseconds, and an answer key: the largest maximum of each likelihood in
the base's own time unit.

Model: Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy Way: An
Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.

Bases. `seconds-three-histories` is three invented histories in days, `(x, tx, T, weight)` = `(0, 0, 320, 4)`,
`(6, 560, 640, 1)` and `(2, 160, 640, 1)`, with every time multiplied by 86,400. `milliseconds-1501` and
`milliseconds-1719` are the bases of index 1501 and 1719 that `tools/reference/bgnbd_two_starts/generate.py` draws
from seed 20261202, read as weeks, with every time multiplied by 604,800,000 in binary64. Each JSON float is used
at its exact binary64 value. A search that holds `ln alpha` within `[-12, 16]` and starts from the median
observation age, both in the base's own unit, does not reach the largest maximum: in `seconds-three-histories` and
`milliseconds-1719` it puts `ln alpha` at 16.2 and 21.5, beyond that range; in `milliseconds-1501` at 13.2, inside
it, but the starting values from the plain median observation age put `ln alpha` between 20.1
and 23.1, beyond the range.

Key. The largest maximum of the weighted likelihood in the base's own unit, found by the two routes of
`tools/reference/weighted_fits/generate.py`: route one, the closed form with log-gamma functions at 50 digits,
Newton's method on the score from numerical differentiation, started from the ends of a float Nelder-Mead search
from 24 points (the crate's four starting points at the plain median observation age, at the weighted median and
at 0.1, 0.3, 3 and 10 times the plain median, all in the base's own unit); and route two, a numerical integration
over the mixing densities at 40 digits, which must give the same likelihood to 1e-30 relative and a score below
1e-25 times (1 + |mean log likelihood|) at route one's point. Route one here does not require the maximum to lie
inside the crate's search box: the box is what these bases test. It requires a stationary point with a positive
definite Hessian of minus the mean log likelihood. The script uses no Rust code and no output of the crate; the
bases were picked by running the crate's fit.

    python3 tools/reference/bgnbd_time_scale/generate.py generate DIR
    python3 tools/reference/bgnbd_time_scale/generate.py seal DIR

"generate" writes inputs.json and expected.json in the format of the weighted-fit key; "seal" writes manifest.json
with the SHA-256 of every other file in DIR, of this script and of the two generators it imports. Neither replaces
an existing file.
"""

import hashlib
import importlib.util
import json
import math
import platform
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
TWO_STARTS = HERE.parent / "bgnbd_two_starts" / "generate.py"
WORKERS = 3
DAY_SECONDS = 86400.0
WEEK_MILLISECONDS = 604800000.0
DRAWN_SEED = 20261202
DRAWN = [1501, 1719]


def load(path, name):
    sys.dont_write_bytecode = True  # no __pycache__ folder next to the other generators
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ts = load(TWO_STARTS, "bgnbd_two_starts_generate")
wf = ts.wf


def route_one_unboxed(case):
    """Route one of the weighted-fit key from the 24 starting points of `ts.start_points`, with no condition on the
    crate's search box; the rest is that route unchanged."""
    mp.mp.dps = wf.ROUTE_ONE_DIGITS
    rows = wf.pooled(case)
    fl = wf.float_cost("bgnbd", [[*r[:3], float(r[3])] for r in rows])
    cost = lambda *z: -wf.ll_bgnbd(z, rows)
    starts = ts.start_points(case["histories"])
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
    others = []
    for f in found[1:]:
        if max(abs(a - b) for a, b in zip(f[1], best[1])) < mp.mpf(10) ** -20:
            continue
        if any(max(abs(a - b) for a, b in zip(f[1], o[1])) < mp.mpf(10) ** -20 for o in others):
            continue
        others.append(f)
    return {"cost": best[0], "z": best[1], "hessian": best[2], "eigen": best[3], "starts": len(starts),
            "starts_at_maximum": agree, "stationary_points": len(found), "others": others}


# wf.solve looks up route_one in its own module when it runs, so this route replaces it there.
wf.route_one = route_one_unboxed


def solve_case(case):
    return wf.solve_or_report(case)


def cases():
    days = [[0, 0.0, 320.0, 4.0], [6, 560.0, 640.0, 1.0], [2, 160.0, 640.0, 1.0]]
    out = [{"id": "bgnbd-time-scale-seconds-three-histories", "model": "bgnbd", "family": "seconds",
            "unit": "seconds; the times in days multiplied by 86400",
            "histories": [[x, tx * DAY_SECONDS, t * DAY_SECONDS, w] for x, tx, t, w in days]}]
    drawn = ts.bases(DRAWN_SEED, max(DRAWN) + 1)
    for i in DRAWN:
        out.append({"id": f"bgnbd-time-scale-milliseconds-{i}", "model": "bgnbd", "family": "milliseconds",
                    "unit": "milliseconds; the times in weeks multiplied by 604800000",
                    "seed": DRAWN_SEED, "index": i,
                    "histories": [[x, tx * WEEK_MILLISECONDS, t * WEEK_MILLISECONDS, w] for x, tx, t, w in drawn[i]]})
    return out


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json"):
        wf.refuse(folder / name)
    all_cases = cases()
    with Pool(WORKERS) as pool:
        keys = pool.map(solve_case, all_cases)
    failures = [k["failure"] for k in keys if "failure" in k]
    if failures:
        sys.exit("no key written:\n" + "\n".join(failures))
    for c, k in zip(all_cases, keys):
        print(json.dumps({"id": c["id"], "rows": len(c["histories"]), **k["routes"],
                          "log_parameters": k["maximum"]["log_parameters"],
                          "log_parameters_tolerance": k["tolerance"]["log_parameters_absolute"]}), file=sys.stderr)
    (folder / "inputs.json").write_text(json.dumps({"schema": 1, "cases": all_cases}, indent=1, allow_nan=False) + "\n")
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
        "data_origin": "Invented histories, and synthetic histories from a seeded generator that uses additions, multiplications and rounding only; no customer data and no published numerical observations.",
        "model": "Fader, Hardie and Lee (2005), Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.",
        "generator": {"path": "tools/reference/bgnbd_time_scale/generate.py", "sha256": digest(Path(__file__).resolve())},
        "bases_from": {"path": "tools/reference/bgnbd_two_starts/generate.py", "sha256": digest(TWO_STARTS)},
        "routes_from": {"path": "tools/reference/weighted_fits/generate.py", "sha256": digest(ts.WEIGHTED_FITS)},
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__},
        "mpmath_backend": mp.libmp.BACKEND,
        "route_one": f"closed forms with log-gamma at {wf.ROUTE_ONE_DIGITS} digits from 24 starts in the base's own unit, maximum by Newton's method on the score from numerical differentiation, no condition on the crate's search box",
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


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "generate":
        generate(sys.argv[2])
    elif command == "seal":
        seal(sys.argv[2])
    else:
        sys.exit(f"unknown command {command}")
