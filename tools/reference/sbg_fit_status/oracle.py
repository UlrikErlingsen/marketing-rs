# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""The independent check of the status of sBG fits at high precision (README.md beside this file).

    python3 oracle.py COHORTS FITS [WORKERS]

COHORTS is an output of `generate.py`, FITS the output of `status_study.rs` on it from the library with the status.
For every fit that the exact rules of the limit models do not decide as a limit (every status but `AtModelLimit`,
and `AtModelLimit` on cohorts where only the comparison of totals decides), the script recomputes at 60 digits the
score and Hessian of the mean log likelihood in (ln alpha, ln beta) at the fit's point, applies the Newton screen and
the wall test in exact arithmetic (no condition limit), and runs Newton's method from the point to a stationary
point. It prints one line per checked fit and a summary.

The route shares no formula with the crate: with d_t = s_(t-1) - s_t departures in period t, the log likelihood is

    LL = sum_t d_t [ln B(alpha + 1, beta + t - 1) - ln B(alpha, beta)] + s_n [ln B(alpha, beta + n) - ln B(alpha, beta)],

differentiated through the digamma and trigamma functions, with the recurrences psi(x + 1) = psi(x) + 1/x and
psi_1(x + 1) = psi_1(x) - 1/x^2 along the periods. Periods after the survivors reach zero add nothing.
"""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import mpmath as mp

mp.mp.dps = 60
BOX = (mp.mpf(-12), mp.mpf(12))
MARGIN = mp.mpf("1e-4")


def parse_fits(path):
    import re
    fits = {}
    for line in open(path):
        cohort, periods, nanos, text = line.rstrip("\n").split("\t", 3)
        if text.startswith("error"):
            continue
        get = lambda p: re.search(p, text).group(1)
        fits[cohort] = {
            "alpha": get(r"alpha: ([0-9.e+-]+)"),
            "beta": get(r"beta: ([0-9.e+-]+)"),
            "status": get(r"status: (.*?), converged"),
            "search": get(r"search_log_likelihood: (-?[0-9.e+-]+)"),
            "limit": get(r"limit_model: (None|Some\(.*?\)), search"),
        }
    return fits


def at_risk(s):
    """The counts of the periods with anyone at risk."""
    for k in range(1, len(s)):
        if s[k] == 0:
            return s[: k + 1]
    return s


def derivatives(a, b, s):
    """Mean log likelihood, its gradient and Hessian in (alpha, beta), at 60 digits."""
    s = at_risk(s)
    n = len(s) - 1
    psi_a, psi_b, psi_ab = mp.digamma(a), mp.digamma(b), mp.digamma(a + b)
    tri_a, tri_b, tri_ab = mp.psi(1, a), mp.psi(1, b), mp.psi(1, a + b)
    lb = mp.log(mp.beta(a, b))
    # Running values at j = t - 1 = 0: psi(beta + j), psi(alpha + beta + j + 1) and their trigammas.
    pb, pabj, tb, tabj = psi_b, mp.digamma(a + b + 1), tri_b, mp.psi(1, a + b + 1)
    psi_a1, tri_a1 = mp.digamma(a + 1), mp.psi(1, a + 1)
    ll = mp.mpf(0)
    fa = fb = faa = fab = fbb = mp.mpf(0)
    # ln B(alpha + 1, beta + j) - ln B(alpha, beta) = ln(alpha / (alpha + beta + j)) + sum_{i<j} ln((beta + i) / (alpha + beta + i)).
    log_surv = mp.mpf(0)
    for t in range(1, n + 1):
        j = t - 1
        d = s[t - 1] - s[t]
        if d:
            ll += d * (mp.log(a / (a + b + j)) + log_surv)
            fa += d * (psi_a1 - pabj - psi_a + psi_ab)
            fb += d * (pb - pabj - psi_b + psi_ab)
            faa += d * (tri_a1 - tabj - tri_a + tri_ab)
            fab += d * (-tabj + tri_ab)
            fbb += d * (tb - tabj - tri_b + tri_ab)
        log_surv += mp.log((b + j) / (a + b + j))
        x, y = b + j, a + b + j + 1
        pb, tb = pb + 1 / x, tb - 1 / x**2
        pabj, tabj = pabj + 1 / y, tabj - 1 / y**2
    last = s[n]
    if last:
        # ln B(alpha, beta + n) - ln B(alpha, beta): psi(beta + n) and psi(alpha + beta + n) are the running values.
        p_bn, p_abn = pb, pabj - 1 / (a + b + n)
        t_bn, t_abn = tb, tabj + 1 / (a + b + n) ** 2
        ll += last * log_surv
        fa += last * (psi_a - p_abn - psi_a + psi_ab)
        fb += last * (p_bn - p_abn - psi_b + psi_ab)
        faa += last * (tri_a - t_abn - tri_a + tri_ab)
        fab += last * (-t_abn + tri_ab)
        fbb += last * (t_bn - t_abn - tri_b + tri_ab)
    s0 = mp.mpf(s[0])
    return ll / s0, [fa / s0, fb / s0], [[faa / s0, fab / s0], [fab / s0, fbb / s0]]


def in_logs(a, b, s):
    """Mean log likelihood, score and Hessian in (ln alpha, ln beta)."""
    l, (fa, fb), ((faa, fab), (_, fbb)) = derivatives(a, b, s)
    g = [a * fa, b * fb]
    h = [[a * a * faa + a * fa, a * b * fab], [a * b * fab, b * b * fbb + b * fb]]
    return l, g, h


def newton_screen(z, g, h, free, tau):
    """The Newton screen in exact arithmetic on the coordinates `free`."""
    if not free:
        return "Pass", None
    m = [[-h[i][j] for j in free] for i in free]
    gg = [g[i] for i in free]
    if len(free) == 1:
        if m[0][0] <= 0:
            return "Indefinite", None
        step = [gg[0] / m[0][0]]
    else:
        det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
        if m[0][0] <= 0 or det <= 0:
            return "Indefinite", None
        step = [(m[1][1] * gg[0] - m[0][1] * gg[1]) / det, (m[0][0] * gg[1] - m[1][0] * gg[0]) / det]
    for k, i in enumerate(free):
        if not (BOX[0] < z[i] + step[k] < BOX[1]):
            return "Moves", step
    gain = sum(gg[k] * step[k] for k in range(len(free))) / 2
    return ("Pass" if 0 <= gain <= tau else "Moves"), step


def scaled_condition(h):
    m = [[-h[0][0], -h[0][1]], [-h[1][0], -h[1][1]]]
    if m[0][0] <= 0 or m[1][1] <= 0:
        return mp.inf
    c = m[0][1] / mp.sqrt(m[0][0] * m[1][1])
    return (1 + abs(c)) / (1 - abs(c)) if abs(c) < 1 else mp.inf


def check(job):
    cohort, s, fit = job
    a, b = mp.mpf(fit["alpha"]), mp.mpf(fit["beta"])
    z = [mp.log(a), mp.log(b)]
    l, g, h = in_logs(a, b, s)
    cost = -mp.mpf(fit["search"]) / s[0]
    tau = mp.mpf("1e-10") * (1 + abs(cost))
    screen, _ = newton_screen(z, g, h, [0, 1], tau)
    free, wall = [], True
    walls = 0
    for i in range(2):
        if z[i] <= BOX[0] + MARGIN:
            wall &= g[i] < 0
            walls += 1
        elif z[i] >= BOX[1] - MARGIN:
            wall &= g[i] > 0
            walls += 1
        else:
            free.append(i)
    wall = wall and walls > 0 and newton_screen(z, g, h, free, tau)[0] == "Pass"
    # Newton's method from the point, with step halving, to a stationary point.
    zz, ll0 = list(z), l
    reached = "none"
    for _ in range(80):
        l1, g1, h1 = in_logs(mp.exp(zz[0]), mp.exp(zz[1]), s)
        verdict, step = newton_screen(zz, g1, h1, [0, 1], mp.inf)
        if step is None or verdict == "Indefinite":
            reached = "indefinite"
            break
        if max(abs(x) for x in step) < mp.mpf("1e-40"):
            reached = "maximum"
            break
        if any(abs(x) > 30 for x in step) or any(abs(zz[i] + step[i]) > 40 for i in range(2)):
            reached = "leaves"
            break
        zz = [zz[i] + step[i] for i in range(2)]
    lmax = in_logs(mp.exp(zz[0]), mp.exp(zz[1]), s)[0]
    inside = all(BOX[0] < v < BOX[1] for v in zz)
    return {
        "cohort": cohort, "customers": s[0], "periods": len(s) - 1, "at_risk": len(at_risk(s)) - 1,
        "status": fit["status"], "exact_screen": screen, "exact_wall": wall,
        "condition": mp.nstr(scaled_condition(h), 3), "newton": reached, "inside": inside,
        "gain_total": mp.nstr((lmax - ll0) * s[0], 3), "distance": mp.nstr(max(abs(zz[i] - z[i]) for i in range(2)), 3),
        "z_max": [mp.nstr(v, 8) for v in zz],
    }


def main():
    cohorts = {}
    for line in list(open(sys.argv[1]))[1:]:
        f = line.rstrip("\n").split("\t")
        cohorts[f[0]] = [int(v) for v in f[4].split(",")]
    fits = parse_fits(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    jobs = [(c, cohorts[c], fit) for c, fit in fits.items()
            if not fit["status"].startswith("AtModelLimit")]
    summary = Counter()
    lost = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(check, jobs, chunksize=4):
            print("\t".join(str(r[k]) for k in r))
            decided_by_rule = r["at_risk"] == 2
            key = (r["status"], "rule" if decided_by_rule else "screen", r["exact_screen"], r["exact_wall"], r["newton"],
                   r["inside"])
            summary[key] += 1
            if (r["status"] == "Stalled(UnstableScore)" and not decided_by_rule and r["exact_screen"] == "Pass"):
                lost.append((r["customers"], r["periods"], r["cohort"], r["condition"]))
    print("\nstatus | decided by | exact screen | exact wall test | Newton from the point | maximum inside the box | fits")
    for key, count in sorted(summary.items(), key=lambda kv: -kv[1]):
        print(" | ".join(map(str, key)), "|", count)
    lost.sort()
    print(f"\nlost to the shared screen: {len(lost)} of {len(fits)} fits")
    for row in lost[:10]:
        print("  customers {} periods {} {} scaled condition {}".format(*row))


if __name__ == "__main__":
    main()
