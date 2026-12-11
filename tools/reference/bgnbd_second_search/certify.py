# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Certify the oracle's maxima at 50 digits and decide, base by base, whether the fit missed a higher maximum.

    python3 certify.py INPUT FITS ORACLE OUT.jsonl [WORKERS]
    python3 certify.py kept INPUT FITS IDS OUT.jsonl [WORKERS]

INPUT is a study input (the format of `tools/reference/bgnbd_two_starts/generate.py tsv`), FITS the output of
`tools/reference/bgnbd_limit_models/status_study.rs` on it, ORACLE the output of `oracle.rs`
on it. The measure is documented in README.md of this folder; this script applies it and writes one JSON line per
base.

The second form only recomputes `t` below at 50 digits for the bases listed in IDS (one id per line), and writes
the id, the status and `t`.

For each base, with the relative weights `v_i = w_i / max w`, their total `W`, and every likelihood summed over the
histories in the base's own time unit, at 50 significant digits (mpmath):

- `t` is the total of what the fit keeps, recomputed from the closed form at the kept parameters: the limit model's
  own parameters when the fit keeps one (as `{:?}` prints them, which round-trips binary64), else the search's
  point. `tau = 1e-10 (W + |t|)`.
- The oracle's candidates are its interior ends (converged first, by total) and the best end of each limit model
  that is not at the edge of its own box. When the best of them in binary64 lies above `t + tau / 2`, or below
  `t - tau` (a possible failure of the oracle), the candidates are certified in the order of their binary64 totals,
  interior and limit lists separately, each list until one passes: a Newton polish at 50 digits, then the
  certification tests (the score's largest component below `1e-20 (W + |L|)` in the model's log coordinates, minus
  the Hessian positive definite, and for an interior point every log parameter at least 0.5 inside the box). `L*` is
  the higher of the certified interior and limit totals.
- The box of an interior point (derived here): `ln r`, `ln a` and `ln b` in `[-11.5, 15.5]`, and `ln alpha` at least
  0.5 inside the union of the fit's two boxes in the caller's unit, `[-12 + ln c, 16 + ln c]` and `[-12, 16]`, with
  `c` the time scale of "The time unit of the search" as `oracle.rs` computes it. The line also says whether
  `ln alpha` lies in `[-11.5, 15.5]` itself (`literal_box`).
- A base is missed when `L* - t > tau`, missed at an interior maximum when `L*` is the interior point, and a failure
  of the oracle when `t - L* > tau`.

The likelihood (Fader, Hardie and Lee 2005, in the closed form that the module documentation of `bgnbd` gives,
`G(x, T) M(0, x) + [x > 0] G(x, tx) M(1, x - 1)`) is written here from those formulas, with its analytic gradient in
`(ln r, ln alpha, ln a, ln b)` (derived here) and the Hessian from central differences of that gradient with step
1e-15. The limit models use central differences of the likelihood for both (steps 1e-20 and 1e-12).

Original code and prose are MIT OR Apache-2.0.
"""
import json
import math
import re
import sys
from multiprocessing import Pool

import mpmath as mp

DIGITS = 50
mp.mp.dps = DIGITS
BOX = (-12.0, 16.0)
INSIDE = 0.5
FAMILIES = ["Gamma-Never", "Gamma-Common", "Gamma-Polarized", "Gamma-Immediate", "Common-Beta", "Common-Never",
            "Common-Common", "Common-Polarized", "Common-Immediate"]


def read_input(path):
    bases = {}
    order = []
    with open(path) as f:
        next(f)
        for line in f:
            model, base, x, tx, t, w = line.rstrip("\n").split("\t")
            if model != "bgnbd":
                continue
            if base not in bases:
                bases[base] = []
                order.append(base)
            bases[base].append((int(x), float(tx), float(t), float(w)))
    return bases, order


NUM = r"(-?[0-9.eE+-]+|inf|-inf|NaN)"


def parse_fit(text):
    """The fields of one `{:?}` print of bgnbd::Fit that this script reads."""
    if text.startswith("error"):
        return None
    p = re.search(r"parameters: Parameters \{ r: " + NUM + ", alpha: " + NUM + ", a: " + NUM + ", b: " + NUM + r" \}",
                  text)
    out = {"parameters": [float(v) for v in p.groups()]}
    out["log_likelihood"] = float(re.search(r"\blog_likelihood: " + NUM + ",", text).group(1))
    out["status"] = re.search(r"status: (\w+(?:\(\w+\))?)", text).group(1)
    m = re.search(r"limit_model: Some\(LimitModel \{ purchase: (.*?), dropout: (.*?) \}\)", text)
    if m:
        purchase, dropout = m.group(1), m.group(2)
        g = re.match(r"Gamma \{ r: " + NUM + ", alpha: " + NUM + r" \}", purchase)
        c = re.match(r"Common \{ rate: " + NUM + r" \}", purchase)
        if g:
            pu = ("Gamma", [float(g.group(1)), float(g.group(2))])
        else:
            pu = ("Common", [float(c.group(1))])
        b = re.match(r"Beta \{ a: " + NUM + ", b: " + NUM + r" \}", dropout)
        cm = re.match(r"Common \{ p: " + NUM + r" \}", dropout)
        po = re.match(r"Polarized \{ share: " + NUM + r" \}", dropout)
        if b:
            lo = ("Beta", [float(b.group(1)), float(b.group(2))])
        elif cm:
            lo = ("Common", [float(cm.group(1))])
        elif po:
            lo = ("Polarized", [float(po.group(1))])
        elif dropout.startswith("Never"):
            lo = ("Never", [])
        else:
            lo = ("Immediate", [])
        out["limit"] = (pu, lo)
    else:
        out["limit"] = None
    s = re.search(r"search_log_likelihood: " + NUM, text)
    out["search_log_likelihood"] = float(s.group(1)) if s else out["log_likelihood"]
    return out


def read_fits(path):
    fits = {}
    for line in open(path):
        base, n, nanos, text = line.rstrip("\n").split("\t", 3)
        fits[base] = parse_fit(text)
    return fits


def parse_point(text):
    return [float(v) for v in text.split(",")] if text else []


def read_oracle(path):
    out = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        i, j = f.index("interior"), f.index("any")
        interior = []
        for item in f[i + 1:j]:
            total, z, count, converged = item.split(";")
            interior.append({"total": float(total), "z": parse_point(z), "count": int(count),
                             "converged": converged == "1"})
        anyend = None if f[j + 1] == "none" else f[j + 1].split(";")
        limits = []
        for item in f[j + 2:]:
            family, total, coords, edge = item.split(";")
            if total == "none":
                continue
            limits.append({"family": family, "total": float(total), "coords": parse_point(coords), "edge": edge == "1"})
        out[f[0]] = {"rows": int(f[1]), "distinct": int(f[2]), "W": float(f[3]), "lnc": float(f[4]),
                     "alpha_box": (float(f[5]), float(f[6])), "starts": int(f[7]), "interior": interior,
                     "any": None if anyend is None else {"total": float(anyend[0]), "z": parse_point(anyend[1])},
                     "limits": limits}
    return out


class Data:
    """The histories of one base pooled by (x, tx, T), with relative weights, at 50 digits."""

    def __init__(self, rows):
        largest = max(w for *_, w in rows)
        pooled = {}
        for x, tx, t, w in rows:
            v = mp.mpf(w) / mp.mpf(largest)
            if v > 0:
                pooled[(x, tx, t)] = pooled.get((x, tx, t), mp.mpf(0)) + v
        self.rows = [(x, mp.mpf(tx), mp.mpf(t), v) for (x, tx, t), v in sorted(pooled.items())]
        self.W = mp.fsum(v for *_, v in self.rows)
        self.max_x = max(x for x, *_ in self.rows)
        self.xs = sorted({x for x, *_ in self.rows} | {max(x - 1, 0) for x, *_ in self.rows})


def prefix(values_needed, term):
    """Sums of term(j) over j < n for each n in values_needed (sorted), as a dict."""
    out = {}
    acc = mp.mpf(0)
    j = 0
    for n in values_needed:
        while j < n:
            acc += term(j)
            j += 1
        out[n] = acc
    return out


def full_total(d, z, gradient=False):
    """The total log likelihood of the full model over the relative weights at z = (ln r, ln alpha, ln a, ln b),
    and its gradient when asked."""
    r, alpha, a, b = (mp.exp(v) for v in z)
    s = a + b
    xs = d.xs
    rising = prefix(xs, lambda j: mp.log(r + j))
    beta = prefix(xs, lambda j: mp.log(b + j) - mp.log(s + j))
    if gradient:
        r1 = prefix(xs, lambda j: r / (r + j))
        a1 = prefix(xs, lambda j: a / (s + j))
        b1 = prefix(xs, lambda j: a * b / ((b + j) * (s + j)))
    total = mp.mpf(0)
    g = [mp.mpf(0)] * 4
    for x, tx, t, v in d.rows:
        l1 = mp.log1p(t / alpha)
        e1 = -r * l1 - x * mp.log(alpha + t)
        if x > 0:
            l2 = mp.log1p(tx / alpha)
            e2 = -r * l2 - x * mp.log(alpha + tx) + z[2] - mp.log(b + (x - 1))
            m = max(e1, e2)
            lse = m + mp.log(mp.exp(e1 - m) + mp.exp(e2 - m))
            w2 = mp.exp(e2 - lse)
        else:
            lse, w2, l2 = e1, mp.mpf(0), mp.mpf(0)
        total += v * (rising[x] + beta[x] + lse)
        if gradient:
            w1 = 1 - w2
            g[0] += v * (r1[x] - r * (w1 * l1 + w2 * l2))
            k1 = (r * t - x * alpha) / (alpha + t)
            k2 = (r * tx - x * alpha) / (alpha + tx) if x > 0 else 0
            g[1] += v * (w1 * k1 + w2 * k2)
            g[2] += v * (-a1[x] + w2)
            db = -b / (b + (x - 1)) if x > 0 else 0
            g[3] += v * (b1[x] + w2 * db)
    return (total, g) if gradient else total


def log_one_minus(l):
    """ln(1 - m) for the log odds l of m."""
    return -(max(l, 0) + mp.log1p(mp.exp(-abs(l))))


def limit_total(d, family, y):
    """The total log likelihood of a limit model at its coordinates y: (ln r, ln alpha) or ln mu, then (ln a, ln b)
    or the log odds of m or nothing."""
    purchase, loss = family.split("-")
    pd = 2 if purchase == "Gamma" else 1
    xs = d.xs
    if purchase == "Gamma":
        r, alpha = mp.exp(y[0]), mp.exp(y[1])
        rising = prefix(xs, lambda j: mp.log(r + j))
        lg = lambda x, t: rising[x] - r * mp.log1p(t / alpha) - x * mp.log(alpha + t)
    else:
        lmu = y[0]
        mu = mp.exp(lmu)
        lg = lambda x, t: x * lmu - mu * t
    if loss == "Beta":
        a, b = mp.exp(y[pd]), mp.exp(y[pd + 1])
        beta = prefix(xs, lambda j: mp.log(b + j) - mp.log(a + b + j))
    elif loss in ("Common", "Polarized"):
        stay, leave = log_one_minus(y[pd]), log_one_minus(-y[pd])
    total = mp.mpf(0)
    for x, tx, t, v in d.rows:
        if loss == "Beta":
            m0 = beta[x]
            m1 = None if x == 0 else y[pd] - mp.log(b + (x - 1)) + beta[x]
        elif loss == "Common":
            m0, m1 = (0, None) if x == 0 else (x * stay, leave + (x - 1) * stay)
        elif loss == "Polarized":
            m0, m1 = (0, None) if x == 0 else ((stay, leave) if x == 1 else (stay, None))
        elif loss == "Never":
            m0, m1 = 0, None
        else:
            m0, m1 = (0, None) if x == 0 else ((None, 0) if x == 1 else (None, None))
        terms = []
        if m0 is not None:
            terms.append(lg(x, t) + m0)
        if m1 is not None:
            terms.append(lg(x, tx) + m1)
        if not terms:
            return mp.ninf
        m = max(terms)
        total += v * (m + mp.log(mp.fsum(mp.exp(u - m) for u in terms)))
    return total


def kept_total(d, fit):
    """t: the total of what the fit keeps, at 50 digits."""
    if fit["limit"] is None:
        return full_total(d, [mp.log(mp.mpf(v)) for v in fit["parameters"]])
    (pu, pv), (lo, lv) = fit["limit"]
    y = [mp.log(mp.mpf(v)) for v in pv]
    if lo == "Beta":
        y += [mp.log(mp.mpf(v)) for v in lv]
    elif lo in ("Common", "Polarized"):
        m = mp.mpf(lv[0])
        y.append(mp.log(m) - mp.log1p(-m))
    return limit_total(d, f"{pu}-{lo}", y)


def solve(h, g):
    n = len(g)
    return mp.lu_solve(mp.matrix(h), mp.matrix(g))


def certify_interior(d, z0, box):
    """Newton polish of the full model from z0 at 50 digits, and the certification tests. Returns a dict or None."""
    z = [mp.mpf(v) for v in z0]
    step_h = mp.mpf("1e-15")

    def grad(zz):
        return full_total(d, zz, gradient=True)

    value, g = grad(z)
    for _ in range(80):
        hess = [[mp.mpf(0)] * 4 for _ in range(4)]
        for j in range(4):
            zp, zm = list(z), list(z)
            zp[j] += step_h
            zm[j] -= step_h
            gp, gm = grad(zp)[1], grad(zm)[1]
            for i in range(4):
                hess[i][j] = (gp[i] - gm[i]) / (2 * step_h)
        hess = [[(hess[i][j] + hess[j][i]) / 2 for j in range(4)] for i in range(4)]
        try:
            step = solve(hess, g)
        except ZeroDivisionError:
            return None
        lam = mp.mpf(1)
        for _ in range(40):
            trial = [z[i] - lam * step[i] for i in range(4)]
            if all(-40 < v < 40 for v in trial):
                tv, tg = grad(trial)
                if tv >= value - mp.mpf(10) ** (-DIGITS + 8) * (1 + abs(value)):
                    break
            lam /= 2
        else:
            return None
        moved = max(abs(lam * step[i]) for i in range(4))
        z, value, g = trial, tv, tg
        if moved < mp.mpf(10) ** -36:
            break
    else:
        return None
    score = max(abs(v) for v in g)
    if not score < mp.mpf("1e-20") * (d.W + abs(value)):
        return None
    hess = [[mp.mpf(0)] * 4 for _ in range(4)]
    for j in range(4):
        zp, zm = list(z), list(z)
        zp[j] += step_h
        zm[j] -= step_h
        gp, gm = grad(zp)[1], grad(zm)[1]
        for i in range(4):
            hess[i][j] = (gp[i] - gm[i]) / (2 * step_h)
    hess = [[(hess[i][j] + hess[j][i]) / 2 for j in range(4)] for i in range(4)]
    eig = mp.eigsy(mp.matrix([[-v for v in row] for row in hess]), eigvals_only=True)
    if not min(eig) > 0:
        return None
    lo = [BOX[0], box[0], BOX[0], BOX[0]]
    hi = [BOX[1], box[1], BOX[1], BOX[1]]
    inside = all(lo[i] + INSIDE <= z[i] <= hi[i] - INSIDE for i in range(4))
    literal = all(BOX[0] + INSIDE <= z[i] <= BOX[1] - INSIDE for i in range(4))
    return {"total": value, "z": z, "score": score, "min_eigen": min(eig), "inside": inside, "literal_box": literal}


def certify_limit(d, family, y0):
    """Newton polish of a limit model from y0 at 50 digits with numerical derivatives, and the certification tests."""
    n = len(y0)
    f = lambda y: limit_total(d, family, y)
    y = [mp.mpf(v) for v in y0]
    hg, hh = mp.mpf("1e-20"), mp.mpf("1e-12")

    def derivatives(y):
        v0 = f(y)
        g = []
        for i in range(n):
            yp, ym = list(y), list(y)
            yp[i] += hg
            ym[i] -= hg
            g.append((f(yp) - f(ym)) / (2 * hg))
        h = [[mp.mpf(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    yp, ym = list(y), list(y)
                    yp[i] += hh
                    ym[i] -= hh
                    h[i][i] = (f(yp) - 2 * v0 + f(ym)) / hh ** 2
                else:
                    vals = []
                    for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                        yy = list(y)
                        yy[i] += si * hh
                        yy[j] += sj * hh
                        vals.append(f(yy))
                    h[i][j] = h[j][i] = (vals[0] - vals[1] - vals[2] + vals[3]) / (4 * hh ** 2)
        return v0, g, h

    if n == 0:
        return {"total": f(y), "y": y, "score": mp.mpf(0), "min_eigen": None}
    value, g, h = derivatives(y)
    for _ in range(80):
        try:
            step = solve(h, g)
        except ZeroDivisionError:
            return None
        lam = mp.mpf(1)
        for _ in range(40):
            trial = [y[i] - lam * step[i] for i in range(n)]
            if all(-60 < v < 60 for v in trial):
                tv = f(trial)
                if tv >= value - mp.mpf(10) ** (-DIGITS + 8) * (1 + abs(value)):
                    break
            lam /= 2
        else:
            return None
        moved = max(abs(lam * step[i]) for i in range(n))
        y = trial
        value, g, h = derivatives(y)
        if moved < mp.mpf(10) ** -30:
            break
    else:
        return None
    score = max(abs(v) for v in g)
    if not score < mp.mpf("1e-20") * (d.W + abs(value)):
        return None
    eig = mp.eigsy(mp.matrix([[-v for v in row] for row in h]), eigvals_only=True) if n > 1 else [-h[0][0]]
    if not min(eig) > 0:
        return None
    return {"total": value, "y": y, "score": score, "min_eigen": min(eig)}


def band(gap, W):
    if gap <= 1e-6 * W:
        return "tau..1e-6W"
    if gap <= 1e-3 * W:
        return "1e-6W..1e-3W"
    return ">1e-3W"


def examine(task):
    base, rows, fit, oracle = task
    d = Data(rows)
    out = {"id": base, "rows": len(rows), "W": float(d.W)}
    if fit is None:
        out["status"] = "error"
        return out
    out["status"] = fit["status"]
    out["kept_limit"] = None if fit["limit"] is None else f"{fit['limit'][0][0]}-{fit['limit'][1][0]}"
    out["fit"] = {"parameters": fit["parameters"], "limit": fit["limit"]}
    t = kept_total(d, fit)
    tau = mp.mpf("1e-10") * (d.W + abs(t))
    out["t"] = mp.nstr(t, 30)
    out["tau"] = float(tau)
    interior = sorted(oracle["interior"], key=lambda c: (not c["converged"], -c["total"]))
    limits = sorted((c for c in oracle["limits"] if not c["edge"]), key=lambda c: -c["total"])
    best_float = max([c["total"] for c in interior] + [c["total"] for c in limits] or [-math.inf])
    out["oracle_float_best"] = best_float
    tf = float(t)
    out["checked"] = bool(best_float > tf + float(tau) / 2 or best_float < tf - float(tau))
    if not out["checked"]:
        out.update({"missed": False, "failure": False, "L_star": None})
        return out
    # Above t + tau / 2: certify the candidates that lie there, best first, until one passes. Below t - tau: certify
    # the best three of each list, to confirm or refute a failure of the oracle.
    beats = best_float > tf + float(tau) / 2
    wanted = lambda c: c["total"] > tf + float(tau) / 2 if beats else True
    certified_interior = None
    for c in [c for c in interior if wanted(c)][: None if beats else 3]:
        res = certify_interior(d, c["z"], oracle["alpha_box"])
        if res is not None and res["inside"]:
            certified_interior = res
            break
    certified_limit = None
    for c in [c for c in limits if wanted(c)][: None if beats else 3]:
        res = certify_limit(d, c["family"], c["coords"])
        if res is not None:
            res["family"] = c["family"]
            certified_limit = res
            break
    if certified_interior:
        out["interior"] = {"total": mp.nstr(certified_interior["total"], 30),
                           "z": [float(v) for v in certified_interior["z"]],
                           "score": float(certified_interior["score"]),
                           "min_eigen": float(certified_interior["min_eigen"]),
                           "literal_box": certified_interior["literal_box"],
                           "gap": float(certified_interior["total"] - t)}
    if certified_limit:
        out["limit"] = {"family": certified_limit["family"], "total": mp.nstr(certified_limit["total"], 30),
                        "y": [float(v) for v in certified_limit["y"]], "gap": float(certified_limit["total"] - t)}
    candidates = []
    if certified_interior:
        candidates.append((certified_interior["total"], "interior"))
    if certified_limit:
        candidates.append((certified_limit["total"], certified_limit["family"]))
    if not candidates:
        out.update({"missed": False, "failure": False, "L_star": None, "uncertified": True})
        return out
    top, where = max(candidates, key=lambda c: c[0])
    gap = top - t
    out["L_star"] = mp.nstr(top, 30)
    out["where"] = where
    out["gap"] = float(gap)
    out["missed"] = bool(gap > tau)
    out["missed_interior"] = bool(gap > tau and where == "interior")
    out["failure"] = bool(-gap > tau)
    if out["missed"]:
        out["band"] = band(float(gap), float(d.W))
    return out


def kept_only(task):
    base, rows, fit = task
    d = Data(rows)
    if fit is None:
        return {"id": base, "status": "error"}
    return {"id": base, "status": fit["status"], "t": mp.nstr(kept_total(d, fit), 30), "W": float(d.W),
            "kept_limit": None if fit["limit"] is None else f"{fit['limit'][0][0]}-{fit['limit'][1][0]}"}


def main():
    if sys.argv[1] == "kept":
        bases, order = read_input(sys.argv[2])
        fits = read_fits(sys.argv[3])
        ids = set(open(sys.argv[4]).read().split())
        workers = int(sys.argv[6]) if len(sys.argv) == 7 else 3
        tasks = [(b, bases[b], fits[b]) for b in order if b in ids]
        with open(sys.argv[5], "w") as out, Pool(workers) as pool:
            for res in pool.imap(kept_only, tasks):
                out.write(json.dumps(res) + "\n")
        return
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    bases, order = read_input(sys.argv[1])
    fits = read_fits(sys.argv[2])
    oracle = read_oracle(sys.argv[3])
    workers = int(sys.argv[5]) if len(sys.argv) == 6 else 3
    tasks = [(b, bases[b], fits[b], oracle[b]) for b in order if b in oracle and b in fits]
    with open(sys.argv[4], "w") as out, Pool(workers) as pool:
        for res in pool.imap(examine, tasks, chunksize=1):
            out.write(json.dumps(res) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
