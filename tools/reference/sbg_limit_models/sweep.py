# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Two checks of the rules of DERIVATION.md against a brute-force search of the full sBG likelihood, in binary64.

    python3 tools/reference/sbg_limit_models/sweep.py two SEED COUNT
    python3 tools/reference/sbg_limit_models/sweep.py gap SEED COUNT

The search (`search`): the log likelihood (2) of DERIVATION.md with the conditional churn probabilities
pi_t = mu / (1 + (t - 1) kappa), with mu = alpha / (alpha + beta) and kappa = 1 / (alpha + beta), on 2,601 values of
kappa from 1e-16 to 1e10 evenly spaced in ln kappa; at each kappa the highest value over mu in (0, 1) by
golden-section search (at fixed kappa every pi_t is a fixed multiple of mu, so the log likelihood is concave in mu);
then golden-section search in ln kappa between the neighbours of the best kappa. The profile in kappa is not known
to have one peak, so this is a search, not a proof.

"two": COUNT random cohorts with two periods with anyone at risk (s_0 log-uniform up to 10^7, the two churn shares
drawn so that q_1 < q_0, q_1 = q_0, q_1 > q_0, q_1 = 0, q_0 = 0 and q_1 = 1 all occur). For each, the decision of the
exact rule (the `decide` of generate.py, in fractions) against the search. Bars: the search never exceeds the rule's
total by more than 1e-12 (1 + |total|); where the rule names an interior maximum inside the box (-12, 12)^2, the
search reaches its total within 1e-9 (1 + |total|), and the likelihood at the rule's shapes is the rule's total
within 1e-12 (1 + |total|). Exits 1 on a breach.

"gap": random cohorts of three to seven periods, kept only when the rules decide nothing (the head-rate condition
fails, the derivative along the path into common churn is zero or negative, and someone leaves after period 1). For
each, the search against common churn's total. Prints how many cohorts had a point above common churn by more than
1e-9 (1 + |total|), and the largest difference. This is an observation, not a check with a bar.

Neither reads the crate's output.
"""

import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as g  # noqa: E402

GOLDEN = (math.sqrt(5) - 1) / 2


def profile(s, kappa):
    """For each kappa of an array, the highest log likelihood over mu in (0, 1)."""
    k = g.at_risk(s)
    t = np.arange(1, k + 1, dtype=float)
    d = np.array([s[i - 1] - s[i] for i in range(1, k + 1)], float)
    st = np.array(s[1:k + 1], float)
    scale = 1 / (1 + (t[None, :] - 1) * kappa[:, None])

    def f(mu):
        h = mu[:, None] * scale
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(d > 0, d * np.log(h), 0.) + np.where(st > 0, st * np.log1p(-h), 0.)
        return terms.sum(axis=1)

    lo, hi = np.full(kappa.shape, 1e-300), np.full(kappa.shape, 1 - 2 ** -53)
    for _ in range(160):
        a = hi - GOLDEN * (hi - lo)
        b = lo + GOLDEN * (hi - lo)
        left = f(a) < f(b)
        lo = np.where(left, a, lo)
        hi = np.where(left, hi, b)
    return f((lo + hi) / 2)


def search(s):
    lk = np.linspace(math.log(1e-16), math.log(1e10), 2601)
    values = profile(s, np.exp(lk))
    i = int(np.nanargmax(values))
    best = float(values[i])
    lo, hi = lk[max(i - 1, 0)], lk[min(i + 1, len(lk) - 1)]
    for _ in range(60):
        a = hi - GOLDEN * (hi - lo)
        b = lo + GOLDEN * (hi - lo)
        fa, fb = profile(s, np.exp(np.array([a, b])))
        best = max(best, float(fa), float(fb))
        if fa < fb:
            lo = a
        else:
            hi = b
    return best


def likelihood_at(s, alpha, beta):
    """The log likelihood at given shapes, through (2) and (3) of DERIVATION.md."""
    total = 0.
    for t in range(1, g.at_risk(s) + 1):
        h = alpha / (alpha + beta + t - 1)
        d = s[t - 1] - s[t]
        if d:
            total += d * math.log(h)
        if s[t]:
            total += s[t] * math.log1p(-h)
    return total


def random_two(rng):
    s0 = max(2, int(10 ** rng.uniform(0, 7)))
    kind = rng.randrange(8)
    s1 = s0 if kind == 0 else s0 - rng.randint(0, s0 - 1)
    if kind == 1:
        s2 = s1
    elif kind == 2:
        s2 = 0
    elif kind == 3:
        # q_1 = q_0: s = (4k, 2k, k).
        k = rng.randint(1, max(1, s0 // 4))
        s0, s1, s2 = 4 * k, 2 * k, k
    else:
        s2 = rng.randint(0, s1)
    return [s0, s1, s2]


def sweep_two(seed, count):
    rng = random.Random(seed)
    tally, worst_above, worst_short, breaches = {}, -math.inf, -math.inf, 0
    for _ in range(count):
        s = random_two(rng)
        limits = g.route_one_limits(s)
        dec = g.decide(s, limits)
        if dec["rule"] == "interior":
            total = float(dec["total"])
            label = "interior/" + ("inside" if dec["inside_box"] else "outside")
            at = likelihood_at(s, float(dec["alpha"]), float(dec["beta"]))
            if abs(at - total) > 1e-12 * (1 + abs(total)):
                breaches += 1
                print("the likelihood at the rule's shapes is not its total:", s, at, total)
        else:
            total = float(limits[dec["limit"]]["total"])
            label = "limit/" + dec["limit"]
        tally[label] = tally.get(label, 0) + 1
        best = search(s)
        above = (best - total) / (1 + abs(total))
        worst_above = max(worst_above, above)
        if above > 1e-12:
            breaches += 1
            print("above the rule:", s, dec["rule"], best, total)
        if label == "interior/inside":
            short = (total - best) / (1 + abs(total))
            worst_short = max(worst_short, short)
            if short > 1e-9:
                breaches += 1
                print("short of the interior maximum:", s, best, total)
    print({"cohorts": count, "seed": seed, "decisions": dict(sorted(tally.items())),
           "largest excess of the search over the rule, relative": worst_above,
           "largest shortfall at an interior maximum inside the box, relative": worst_short, "breaches": breaches})
    return 1 if breaches else 0


def random_long(rng):
    n = rng.randint(3, 7)
    s = [rng.randint(10, 2000)]
    for _ in range(n):
        h = rng.choice([0.02, 0.05, 0.1, 0.2, 0.3, 0.5]) * rng.uniform(0.7, 1.3)
        s.append(s[-1] - round(s[-1] * h))
    return s


def sweep_gap(seed, count):
    rng = random.Random(seed)
    found, kept, tries, largest = 0, 0, 0, -math.inf
    while kept < count:
        tries += 1
        s = random_long(rng)
        D, X, E = g.sums(s)
        if s[1] == 0 or D == 0 or s[1] == s[-1] or g.head_condition(s) or g.common_slope_exact(s) > 0:
            continue
        kept += 1
        common = float(g.binent(D, E))
        diff = (search(s) - common) / (1 + abs(common))
        largest = max(largest, diff)
        if diff > 1e-9:
            found += 1
            print("a beta law above common churn:", s, diff)
    print({"seed": seed, "cohorts drawn": tries, "cohorts the rules leave open": kept,
           "with a point above common churn": found,
           "largest search maximum less common churn's total, relative": largest})
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("two", "gap"):
        raise SystemExit(__doc__)
    seed, count = int(sys.argv[2]), int(sys.argv[3])
    sys.exit(sweep_two(seed, count) if sys.argv[1] == "two" else sweep_gap(seed, count))
