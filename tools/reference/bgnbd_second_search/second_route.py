# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Recompute claimed maxima of certify.py by a second route.

    python3 second_route.py INPUT CERTIFIED.jsonl OUT.jsonl COUNT [WORKERS]

For COUNT of the bases that certify.py counts as missed (all of them when there are fewer; otherwise an even spread
over the list, taken in the order of the file), this script recomputes at 60 digits, independently of certify.py:

- the interior maximum `L*` (or the limit model's, when `L*` is at a limit), by Newton's method in other
  coordinates, `(ln r, ln alpha - ln r, the log odds of a / (a + b), ln(a + b))` for the full model, with the score
  and the Hessian from central differences of the likelihood (steps 1e-18 and 1e-9), from the certified point moved
  by 1e-3 in every coordinate; the likelihood is that of Fader, Hardie and Lee (2005) in the closed form
  that the module documentation of `bgnbd` gives, with `ln Gamma` and `ln B` taken from mpmath's `loggamma`, not from the sums of
  logarithms of certify.py, and with every power formed directly, without `log1p`;
- the fit's kept total `t`, by the same closed form at the kept parameters (a limit model's from the formulas of "The
  limit models" with `ln Gamma` from `loggamma`);

and writes, per base, the two values of `L*` and of `t`, the score and the smallest eigenvalue of minus the
Hessian at the second route's point (in its own coordinates), their differences, the largest difference of the maximum's
log parameters, and the second route's own gap `L* - t` against `tau`.

Original code and prose are MIT OR Apache-2.0.
"""
import json
import sys
from multiprocessing import Pool

import mpmath as mp

sys.dont_write_bytecode = True  # no __pycache__ folder in the tools folder
import certify  # noqa: E402

DIGITS = 60


def ll_full(rows, r, alpha, a, b):
    total = mp.mpf(0)
    lb = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)
    for x, tx, t, v in rows:
        head = mp.loggamma(r + x) - mp.loggamma(r) + r * mp.log(alpha) + \
            (mp.loggamma(a) + mp.loggamma(b + x) - mp.loggamma(a + b + x)) - lb
        first = mp.power(alpha + t, -(r + x))
        second = a / (b + x - 1) * mp.power(alpha + tx, -(r + x)) if x > 0 else 0
        total += v * (head + mp.log(first + second))
    return total


def to_phi(z):
    lr, la, lsa, lsb = z
    m = lsa - lsb  # log odds of a / (a + b)
    s = mp.log(mp.exp(lsa) + mp.exp(lsb))
    return [lr, la - lr, m, s]


def from_phi(phi):
    lr, d, m, s = phi
    a = mp.exp(s) / (1 + mp.exp(-m))
    b = mp.exp(s) / (1 + mp.exp(m))
    return mp.exp(lr), mp.exp(lr + d), a, b


def limit_ll(rows, family, y):
    purchase, loss = family.split("-")
    pd = 2 if purchase == "Gamma" else 1
    total = mp.mpf(0)
    for x, tx, t, v in rows:
        if purchase == "Gamma":
            r, alpha = mp.exp(y[0]), mp.exp(y[1])
            g = lambda tt: mp.exp(mp.loggamma(r + x) - mp.loggamma(r)) * mp.power(alpha, r) * mp.power(alpha + tt, -(r + x))
        else:
            mu = mp.exp(y[0])
            g = lambda tt: mp.power(mu, x) * mp.exp(-mu * tt)
        if loss == "Beta":
            a, b = mp.exp(y[pd]), mp.exp(y[pd + 1])
            m0 = mp.exp(mp.loggamma(b + x) + mp.loggamma(a + b) - mp.loggamma(b) - mp.loggamma(a + b + x))
            m1 = mp.exp(mp.loggamma(a + 1) + mp.loggamma(b + x - 1) + mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b)
                        - mp.loggamma(a + b + x)) if x > 0 else 0
        elif loss in ("Common", "Polarized"):
            m = 1 / (1 + mp.exp(-y[pd]))
            if loss == "Common":
                m0, m1 = mp.power(1 - m, x), (m * mp.power(1 - m, x - 1) if x > 0 else 0)
            else:
                m0 = 1 if x == 0 else 1 - m
                m1 = m if x == 1 else 0
        elif loss == "Never":
            m0, m1 = 1, 0
        else:
            m0, m1 = (1 if x == 0 else 0), (1 if x == 1 else 0)
        value = g(t) * m0 + (g(tx) * m1 if x > 0 else 0)
        total += v * mp.log(value)
    return total


def newton(f, start, hg=mp.mpf("1e-18"), hh=mp.mpf("1e-9")):
    y = [mp.mpf(v) for v in start]
    n = len(y)
    for _ in range(60):
        v0 = f(y)
        g = []
        for i in range(n):
            p, m = list(y), list(y)
            p[i] += hg
            m[i] -= hg
            g.append((f(p) - f(m)) / (2 * hg))
        h = [[mp.mpf(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                vals = []
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    q = list(y)
                    q[i] += si * hh
                    q[j] += sj * hh
                    vals.append(f(q))
                h[i][j] = h[j][i] = (vals[0] - vals[1] - vals[2] + vals[3]) / (4 * hh * hh)
        step = mp.lu_solve(mp.matrix(h), mp.matrix(g))
        lam = mp.mpf(1)
        while lam > mp.mpf(10) ** -12:
            trial = [y[i] - lam * step[i] for i in range(n)]
            if f(trial) >= v0 - mp.mpf(10) ** -40 * (1 + abs(v0)):
                break
            lam /= 2
        y = trial
        if max(abs(lam * step[i]) for i in range(n)) < mp.mpf(10) ** -30:
            break
    eig = mp.eigsy(mp.matrix([[-v for v in row] for row in h]), eigvals_only=True) if n > 1 else [-h[0][0]]
    return f(y), y, max(abs(v) for v in g), min(eig)


def examine(task):
    cert, rows_in, fit = task
    mp.mp.dps = DIGITS
    largest = max(w for *_, w in rows_in)
    pooled = {}
    for x, tx, t, w in rows_in:
        v = mp.mpf(w) / mp.mpf(largest)
        if v > 0:
            pooled[(x, tx, t)] = pooled.get((x, tx, t), mp.mpf(0)) + v
    rows = [(x, mp.mpf(tx), mp.mpf(t), v) for (x, tx, t), v in pooled.items()]
    W = mp.fsum(v for *_, v in rows)
    # t by the second route.
    if fit["limit"] is None:
        t2 = ll_full(rows, *(mp.mpf(v) for v in fit["parameters"]))
    else:
        (pu, pv), (lo, lv) = fit["limit"]
        y = [mp.log(mp.mpf(v)) for v in pv]
        if lo == "Beta":
            y += [mp.log(mp.mpf(v)) for v in lv]
        elif lo in ("Common", "Polarized"):
            m = mp.mpf(lv[0])
            y.append(mp.log(m / (1 - m)))
        t2 = limit_ll(rows, f"{pu}-{lo}", y)
    out = {"id": cert["id"], "where": cert["where"], "t_route1": cert["t"], "t_route2": mp.nstr(t2, 30),
           "t_difference": float(t2 - mp.mpf(cert["t"]))}
    if cert["where"] == "interior":
        z1 = [mp.mpf(v) for v in cert["interior"]["z"]]
        start = [v + mp.mpf("1e-3") for v in to_phi(z1)]
        f = lambda phi: ll_full(rows, *from_phi(phi))
        value, phi, score, eigen = newton(f, start)
        r, alpha, a, b = from_phi(phi)
        z2 = [mp.log(r), mp.log(alpha), mp.log(a), mp.log(b)]
        out["z_difference"] = float(max(abs(z2[i] - z1[i]) for i in range(4)))
    else:
        y1 = [mp.mpf(v) for v in cert["limit"]["y"]]
        f = lambda y: limit_ll(rows, cert["where"], y)
        value, y2, score, eigen = newton(f, [v + mp.mpf("1e-3") for v in y1])
        out["z_difference"] = float(max(abs(y2[i] - y1[i]) for i in range(len(y1)))) if y1 else 0.0
    out["L_route1"] = cert["L_star"]
    out["L_route2"] = mp.nstr(value, 30)
    out["L_difference"] = float(value - mp.mpf(cert["L_star"]))
    out["score_route2"] = float(score)
    out["min_eigen_route2"] = float(eigen)
    tau = mp.mpf("1e-10") * (W + abs(t2))
    out["gap_route2"] = float(value - t2)
    out["missed_route2"] = bool(value - t2 > tau)
    return out


def main():
    bases, _ = certify.read_input(sys.argv[1])
    missed = [json.loads(l) for l in open(sys.argv[2])]
    missed = [c for c in missed if c.get("missed")]
    count = int(sys.argv[4])
    if len(missed) > count:
        missed = [missed[round(i * (len(missed) - 1) / (count - 1))] for i in range(count)] if count > 1 else missed[:1]
    fits_needed = {c["id"] for c in missed}
    tasks = [(c, bases[c["id"]], c["fit"]) for c in missed if c["id"] in fits_needed]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    with open(sys.argv[3], "w") as out, Pool(workers) as pool:
        for res in pool.imap(examine, tasks):
            out.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
