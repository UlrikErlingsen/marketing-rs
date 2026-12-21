# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""The oracle and the grading of the status measurement of the exponential-gamma fit (README.md beside this file).

    python3 -B tools/reference/exponential_gamma_fit_status/status_oracle.py SAMPLE_DIR [--workers 3] [--only ID,ID]

Reads SAMPLE_DIR/bases.jsonl (status_sample.py) and SAMPLE_DIR/head.out and base.out (status_measure.rs on the
library to grade and on one whose fit reports no status, for the comparison of `converged` and of the bits), never calls the crate, and
writes SAMPLE_DIR/oracle.jsonl (one record per base) and SAMPLE_DIR/report.txt. Python with numpy and mpmath.

The oracle works on the exact shares `w_i / sum w_j` of the binary64 weights (fractions) and the exact times, with
histories of the same `(t, cancelled)` pooled (their shares added exactly):

- the limit means at 50 digits: common dropout `D (ln D - ln m - 1)`, and the wall mean
  `W = D (ln D - 1 - ln alpha_w - ln M_w) - C_w` at the exact `alpha_w = m e^-12` (`r` not clamped);
- route 1, the profile scan: `l_p(z) = max_r l` at `alpha = m e^z`, `r = D / M` (closed form), on a grid of `z` from
  -12 to 12 in steps of 1/32 in binary64; each strict local maximum of the grid strictly inside it is refined at 50
  digits by a bracketing root search (Illinois) on the score in `z` along the profile, `g1 = r SQ - SPc`, in the grid
  cell on either side where it changes sign;
- route 2, a multi-start search in both coordinates: Newton's method with backtracking on the exact score and Hessian
  in binary64 from the 25 starts of a 5 x 5 grid on [-8, 8]^2 in `(ln r, ln(alpha / m))`, each end refined by Newton's
  method at 50 digits;
- a stationary point is an interior local maximum when it lies strictly inside the box in both coordinates
  (`|ln r| < 12`, `|z| < 12`), its score is below 1e-30 in both coordinates, and minus the Hessian is positive
  definite. In closed form (derived by differentiating the mean log likelihood in `ln r` and `ln alpha`), with
  `SL = sum s ln(1 + t / alpha)`, `SQ = sum s t / (alpha + t)`, `SQP = sum s t alpha / (alpha + t)^2`, and `SPc`,
  `SQPc` the sums of `s alpha / (alpha + t)` and `s t alpha / (alpha + t)^2` over the cancellations: score
  `(D - r SL, r SQ - SPc)`, Hessian `H00 = -r SL`, `H01 = r SQ`, `H11 = -(r SQP + SQPc)`. `M*` is the highest
  interior local maximum; maxima found by one route only are listed.

Class, expected status and grade follow the README, with `eps = 1e-9 (1 + |l|)`, `l` the larger of the two means
compared.
"""
import argparse
import collections
import json
import math
import multiprocessing
import struct
import sys
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_lines import read  # noqa: E402

DPS = 50
LIMIT_TAG = "AtModelLimit(CommonDropout)"
NO_DROPOUT_TAG = "AtModelLimit(NoDropout)"


def pooled(rows):
    weights = [Fraction(w) for _, _, w in rows]
    total = sum(weights)
    kinds = collections.OrderedDict()
    for (t, c, _), w in zip(rows, weights):
        if w > 0:
            key = (Fraction(t), bool(c))
            kinds[key] = kinds.get(key, Fraction(0)) + w / total
    return kinds


class Base:
    def __init__(self, rows):
        kinds = pooled(rows)
        self.kinds = kinds
        self.D = sum(s for (t, c), s in kinds.items() if c)
        self.D0 = sum(s for (t, c), s in kinds.items() if c and t == 0)
        self.m = sum(s * t for (t, c), s in kinds.items())
        relevant = {k for k in kinds if k[0] > 0 or k[1]}
        self.flat = len(relevant) == 1
        # binary64 arrays for the scans (shares rounded once)
        self.t = np.array([float(t) for (t, c) in kinds])
        self.c = np.array([c for (t, c) in kinds], dtype=bool)
        self.s = np.array([float(s) for s in kinds.values()])
        self.mf = float(self.m)
        self.Df = float(self.D)
        # mp versions
        mp.mp.dps = DPS
        self.tm = [mp.mpf(t.numerator) / t.denominator for (t, c) in kinds]
        self.cm = [c for (t, c) in kinds]
        self.sm = [mp.mpf(s.numerator) / s.denominator for s in kinds.values()]
        self.Dm = mp.mpf(self.D.numerator) / self.D.denominator
        self.mm = mp.mpf(self.m.numerator) / self.m.denominator

    # ---- binary64 ----
    def profile64(self, z):
        alpha = self.mf * np.exp(z)
        L = np.log1p(self.t[None, :] / alpha[:, None])
        M = (self.s * L).sum(axis=1)
        C = (self.s * L * self.c).sum(axis=1)
        D = self.Df
        return D * (math.log(D) - 1 - np.log(alpha) - np.log(M)) - C

    def derivs64(self, z):
        r = math.exp(z[0])
        alpha = self.mf * math.exp(z[1])
        x = self.t / alpha
        L = np.log1p(x)
        q = x / (1 + x)
        p = 1 / (1 + x)
        s, c = self.s, self.c
        SL = (s * L).sum()
        SQ = (s * q).sum()
        SPc = (s * p * c).sum()
        SQP = (s * q * p).sum()
        SQPc = (s * q * p * c).sum()
        g = np.array([self.Df - r * SL, r * SQ - SPc])
        H = np.array([[-r * SL, r * SQ], [r * SQ, -(r * SQP + SQPc)]])
        mean = self.Df * (z[0] - math.log(alpha)) - (s * (r + c) * L).sum()
        return g, H, mean

    # ---- 50 digits ----
    def sums(self, r, alpha):
        SL = SQ = SPc = SQP = SQPc = C = mp.mpf(0)
        for t, c, s in zip(self.tm, self.cm, self.sm):
            L = mp.log1p(t / alpha)
            q = t / (alpha + t)
            p = alpha / (alpha + t)
            SL += s * L
            SQ += s * q
            SQP += s * q * p
            if c:
                C += s * L
                SPc += s * p
                SQPc += s * q * p
        return SL, SQ, SPc, SQP, SQPc, C

    def at(self, z0, z1):
        """Mean, score and Hessian at 50 digits at (ln r, ln(alpha / m))."""
        r = mp.exp(z0)
        alpha = self.mm * mp.exp(z1)
        SL, SQ, SPc, SQP, SQPc, C = self.sums(r, alpha)
        D = self.Dm
        mean = D * (z0 - mp.log(alpha)) - r * SL - C
        g = (D - r * SL, r * SQ - SPc)
        H = ((-r * SL, r * SQ), (r * SQ, -(r * SQP + SQPc)))
        return mean, g, H

    def profile_score(self, z1):
        alpha = self.mm * mp.exp(z1)
        SL, SQ, SPc, _, _, _ = self.sums(mp.mpf(1), alpha)
        r = self.Dm / SL
        return r * SQ - SPc

    def common_dropout(self):
        D, m = self.Dm, self.mm
        return D * (mp.log(D) - mp.log(m) - 1), D / m

    def wall(self):
        alpha = self.mm * mp.exp(-12)
        SL, _, _, _, _, C = self.sums(mp.mpf(1), alpha)
        D = self.Dm
        return D * (mp.log(D) - 1 - mp.log(alpha) - mp.log(SL)) - C


def interior(base, z0, z1):
    """The 50-digit check of a stationary point: inside the box, score below 1e-30, -H positive definite."""
    if not (abs(z0) < 12 and abs(z1) < 12):
        return None
    mean, g, H = base.at(z0, z1)
    if max(abs(g[0]), abs(g[1])) >= mp.mpf("1e-30"):
        return None
    a, b, d = -H[0][0], -H[0][1], -H[1][1]
    if not (a > 0 and a * d - b * b > 0):
        return None
    return {"z0": float(z0), "z1": float(z1), "mean": mean}


def route1(base):
    grid = np.arange(-12 * 32, 12 * 32 + 1) / 32.0
    lp = base.profile64(grid)
    found = []
    for i in range(1, len(grid) - 1):
        if lp[i] > lp[i - 1] and lp[i] > lp[i + 1]:
            lo, hi = mp.mpf(grid[i - 1]), mp.mpf(grid[i + 1])
            f_lo, f_mid, f_hi = base.profile_score(lo), base.profile_score(mp.mpf(grid[i])), base.profile_score(hi)
            if f_lo > 0 and f_mid < 0:
                bracket = (lo, mp.mpf(grid[i]))
            elif f_mid > 0 and f_hi < 0:
                bracket = (mp.mpf(grid[i]), hi)
            elif f_mid == 0:
                bracket = None
                z1 = mp.mpf(grid[i])
            else:
                continue
            if bracket is not None:
                try:
                    z1 = mp.findroot(base.profile_score, bracket, solver="illinois", tol=mp.mpf("1e-45"),
                                     maxsteps=200)
                except (ValueError, ZeroDivisionError):
                    continue
            alpha = base.mm * mp.exp(z1)
            SL = base.sums(mp.mpf(1), alpha)[0]
            z0 = mp.log(base.Dm / SL)
            point = interior(base, z0, z1)
            if point:
                found.append(point)
    return found


def newton64(base, z):
    z = np.array(z, dtype=float)
    for _ in range(300):
        g, H, f = base.derivs64(z)
        a, b, d = -H[0][0], -H[0][1], -H[1][1]
        det = a * d - b * b
        if a > 0 and det > 0:
            step = np.array([(d * g[0] - b * g[1]) / det, (a * g[1] - b * g[0]) / det])
        else:
            step = g / max(1.0, np.abs(g).max())
        t = 1.0
        moved = False
        for _ in range(60):
            zn = z + t * step
            if np.all(np.abs(zn) <= 12) and base.derivs64(zn)[2] >= f:
                z, moved = zn, True
                break
            t /= 2
        if not moved or np.abs(t * step).max() < 1e-12:
            break
    return z


def route2(base):
    found = []
    starts = [(a, b) for a in np.linspace(-8, 8, 5) for b in np.linspace(-8, 8, 5)]
    ends = []
    for s in starts:
        z = newton64(base, s)
        if np.all(np.abs(z) < 12 - 1e-9) and not any(np.abs(z - e).max() < 1e-6 for e in ends):
            ends.append(z)
    for z in ends:
        z0, z1 = mp.mpf(z[0]), mp.mpf(z[1])
        ok = True
        for _ in range(40):
            mean, g, H = base.at(z0, z1)
            a, b, d = H[0][0], H[0][1], H[1][1]
            det = a * d - b * b
            if det == 0:
                ok = False
                break
            d0 = (d * g[0] - b * g[1]) / det
            d1 = (a * g[1] - b * g[0]) / det
            z0, z1 = z0 - d0, z1 - d1
            if abs(z0) > 50 or abs(z1) > 50:
                ok = False
                break
            if max(abs(d0), abs(d1)) < mp.mpf("1e-45"):
                break
        if ok:
            point = interior(base, z0, z1)
            if point and not any(abs(point["z0"] - p["z0"]) < 1e-7 and abs(point["z1"] - p["z1"]) < 1e-7
                                 for p in found):
                found.append(point)
    return found


def eps(*means):
    return mp.mpf("1e-9") * (1 + max(abs(x) for x in means))


def bits(x):
    return struct.pack("<d", x)


def classify(record):
    """The oracle's class and its values for one base."""
    rows = record["rows"]
    base = Base(rows)
    out = {"id": record["id"], "family": record["family"], "seed": record["seed"], "n": len(rows),
           "kinds": len(base.kinds), "D": float(base.D), "D0": float(base.D0)}
    if base.D == 0:
        out["class"] = "no_cancellation"
        return out
    common, rate = base.common_dropout()
    out["common_dropout"] = mp.nstr(common, 30)
    out["rate"] = mp.nstr(rate, 30)
    if base.flat:
        out["class"] = "flat"
        return out
    r1 = route1(base)
    r2 = route2(base)
    maxima = list(r1)
    only1 = [p for p in r1 if not any(abs(p["z0"] - q["z0"]) < 1e-5 and abs(p["z1"] - q["z1"]) < 1e-5 for q in r2)]
    only2 = [p for p in r2 if not any(abs(p["z0"] - q["z0"]) < 1e-5 and abs(p["z1"] - q["z1"]) < 1e-5 for q in r1)]
    maxima += only2
    out["maxima"] = [{"z0": p["z0"], "z1": p["z1"], "mean": mp.nstr(p["mean"], 30)} for p in maxima]
    out["route1_only"] = len(only1)
    out["route2_only"] = len(only2)
    best = max((p["mean"] for p in maxima), default=None)
    out["best"] = mp.nstr(best, 30) if best is not None else None
    if base.D0 == 0:
        if best is not None and best - common > eps(best, common):
            out["class"] = "interior"
        elif best is None or common - best > eps(best, common):
            out["class"] = "limit"
        else:
            out["class"] = "tie"
        return out
    wall = base.wall()
    out["wall"] = mp.nstr(wall, 30)
    top = common if best is None else max(best, common)
    if top - wall > eps(top, wall):
        if best is not None and best - common > eps(best, common):
            out["class"] = "t0_interior"
        elif best is None or common - best > eps(best, common):
            out["class"] = "t0_limit"
        else:
            out["class"] = "t0_tie"
    elif wall - top > eps(top, wall):
        out["class"] = "t0_box"
    else:
        out["class"] = "t0_wall_tie"
    return out


EXPECTED = {
    "no_cancellation": {NO_DROPOUT_TAG},
    "flat": {LIMIT_TAG},
    "interior": {"InteriorMaximum"},
    "limit": {LIMIT_TAG},
    "tie": {"InteriorMaximum", LIMIT_TAG},
    "t0_interior": {"InteriorMaximum"},
    "t0_limit": {LIMIT_TAG},
    "t0_tie": {"InteriorMaximum", LIMIT_TAG},
    "t0_box": {"BoxLimited"},
    "t0_wall_tie": {"BoxLimited", "InteriorMaximum", LIMIT_TAG},
}


def grade(o, fit):
    """right, wrong, lost or other_unqualified, with a reason."""
    status = fit["status"]
    expected = EXPECTED[o["class"]]
    qualified = status == "InteriorMaximum" or status.startswith("AtModelLimit")
    mp.mp.dps = DPS
    if status in expected:
        if status == "InteriorMaximum":
            best = mp.mpf(o["best"]) if o.get("best") else None
            mean = mp.mpf(fit["mean_log_likelihood"])
            if best is None:
                return "wrong", "InteriorMaximum without an interior maximum"
            if best - mean > eps(best, mean):
                return "wrong", f"InteriorMaximum {mp.nstr(best - mean, 3)} below M*"
            if "wall" in o and not mean - mp.mpf(o["wall"]) > eps(mean, mp.mpf(o["wall"])):
                if o["class"] != "t0_wall_tie":
                    return "wrong", "InteriorMaximum not above the wall"
        if status == LIMIT_TAG:
            rate = mp.mpf(o["rate"])
            if abs(mp.mpf(fit["rate"]) - rate) > mp.mpf("1e-12") * rate:
                return "wrong", "rate off"
        return "right", ""
    if qualified:
        return "wrong", f"{status} where the class is {o['class']}"
    if expected & {"InteriorMaximum", LIMIT_TAG, NO_DROPOUT_TAG}:
        return "lost", f"{status} where the class is {o['class']}"
    return "other_unqualified", f"{status} where the class is {o['class']}"


def work(line):
    record = json.loads(line)
    return classify(record)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    lines = (args.sample / "bases.jsonl").read_text().splitlines()
    if args.only:
        keep = set(args.only.split(","))
        lines = [ln for ln in lines if json.loads(ln)["id"] in keep]
    head = read(args.sample / "head.out")
    base = read(args.sample / "base.out")
    with multiprocessing.Pool(args.workers) as pool:
        oracle = pool.map(work, lines, chunksize=4)
    table = collections.Counter()
    grades = collections.Counter()
    listed = []
    flips = collections.Counter()
    same_bits = 0
    for o in oracle:
        fit = head[o["id"]]
        old = base[o["id"]]
        g, why = grade(o, fit)
        o["status"] = fit["status"]
        o["grade"], o["why"] = g, why
        o["fit_mean"] = fit["mean_log_likelihood"]
        table[(o["class"], fit["status"])] += 1
        grades[g] += 1
        flips[(old["converged"], fit["converged"])] += 1
        same_bits += bits(fit["r"]) == bits(old["r"]) and bits(fit["alpha"]) == bits(old["alpha"]) and \
            bits(fit["search_log_likelihood"]) == bits(old["log_likelihood"])
        if g != "right" or o.get("route1_only") or o.get("route2_only"):
            listed.append(o)
    suffix = "-only" if args.only else ""
    with open(args.sample / f"oracle{suffix}.jsonl", "w") as f:
        for o in oracle:
            f.write(json.dumps(o) + "\n")
    report = [f"bases {len(oracle)}", "", "class x status:"]
    for (c, s), v in sorted(table.items()):
        report.append(f"  {c:16s} {s:30s} {v}")
    report += ["", "grades: " + ", ".join(f"{k} {v}" for k, v in sorted(grades.items())),
               "converged base -> fit: " + ", ".join(f"{k[0]}->{k[1]} {v}" for k, v in sorted(flips.items())),
               f"parameters and search total with the bits of the base: {same_bits} of {len(oracle)}", "",
               "listed (not right, or a maximum found by one route only):"]
    for o in listed:
        report.append(f"  {o['id']} seed {o['seed']} n {o['n']} class {o['class']} status {o['status']} "
                      f"grade {o['grade']} {o['why']} route1_only {o.get('route1_only')} "
                      f"route2_only {o.get('route2_only')} best {o.get('best')} cd {o.get('common_dropout')} "
                      f"wall {o.get('wall')} fit {o['fit_mean']}")
    text = "\n".join(report) + "\n"
    (args.sample / f"report{suffix}.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
