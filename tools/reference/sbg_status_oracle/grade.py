# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Grades the fit status against the oracle by the rule of README.md beside this file (section "The grading rule").

    python3 grade.py SAMPLE FITS_NEW FITS_OLD RESULTS ORACLE...

SAMPLE is the output of generate.py; FITS_NEW and FITS_OLD the outputs of fit_print.rs for the library under test
and for the earlier library (whose fits have `converged` and no status); ORACLE one or more outputs of oracle.py.
Writes one line per cohort to RESULTS and prints the tables of the README's section "Results".
"""
import collections
import json
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fits import parse_fit, read_sample  # noqa: E402
from oracle import BOX, DPS, WALL_MARGIN, limit_total_at, ll_at  # noqa: E402

mp.mp.dps = DPS
MODEL = {"Never": "NoDropout", "Common": "CommonDropout", "Polarized": "PolarizedDropout", "Immediate": "ImmediateDropout"}
# the order in which equal limit totals name the oracle's verdict: fewer parameters first, then the fit's tie order
LIMIT_ORDER = ["NoDropout", "ImmediateDropout", "CommonDropout", "PolarizedDropout"]
SCALES = [0.1, 1, 10, 1000]


def rule_class(s):
    """Which exact rule of the fit's documentation ("The status of a fit", step 1) applies to the counts, recomputed
    here in integer arithmetic: the class of the cohort, not a grade. The slope into common churn is the one-sided
    derivative in kappa = 1 / (alpha + beta) at kappa = 0 and p = D / X of
    sum_i [d_(i+1) (ln p - ln(1 + i kappa)) + s_(i+1) (ln(1 - p + i kappa) - ln(1 + i kappa))],
    which is sum_i i (s_(i+1) X / (X - D) - s_i), of the sign of sum_i i (s_(i+1) X - s_i (X - D))."""
    n = len(s) - 1
    D = s[0] - s[-1]
    X = sum(s[:-1])
    if D == 0:
        return "no one leaves"
    if s[1] == 0:
        return "all leave in period 1"
    if s[1] == s[n]:
        return "no one leaves after period 1"
    if all((s[0] - s[k]) * X <= D * sum(s[:k]) for k in range(1, n)):
        return "head-rate condition"
    if sum(1 for t in range(1, n + 1) if s[t - 1] > 0) == 2:
        return "two periods at risk"
    if sum(i * (s[i + 1] * X - s[i] * (X - D)) for i in range(n)) > 0:
        return "rises from common churn"
    return "rules silent"


def read_fits(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            cid, text = line.rstrip("\n").split("\t", 1)
            out[cid] = parse_fit(text)
    return out


def verdict(row, orc):
    """The oracle's verdict on one cohort: the supremum S, the kind that attains it, and the kinds within r of it."""
    s = row["counts"]
    limits = {k: mp.mpf(v) for k, v in orc["limits"].items() if v is not None}
    best_limit = max(limits.values())
    interior = orc["maxima"][0] if orc["maxima"] else None
    i_star = mp.mpf(interior["ll"]) if interior else mp.ninf
    lower = [mp.mpf(orc[k]["ll"]) for k in ("range_edge", "other") if orc[k]]
    sup = max([best_limit, i_star] + lower)
    r = mp.mpf("1e-10") * (s[0] + abs(sup))
    exact = mp.mpf(10) ** (-35) * (1 + abs(sup))
    inside = None
    if interior:
        u, v = abs(mp.mpf(interior["u"])), abs(mp.mpf(interior["v"]))
        inside = u < BOX and v < BOX
        near_wall = inside and max(u, v) > BOX - WALL_MARGIN
    unresolved = bool(lower) and max(lower) > max(best_limit, i_star) + exact
    # the kind that attains the supremum
    if interior and i_star > best_limit + exact:
        kind = "interior_inside" if inside else "interior_outside"
    elif interior and abs(i_star - best_limit) <= exact:
        kind = "interior_or_limit_tie"
    else:
        kind = next(k for k in LIMIT_ORDER if k in limits and limits[k] >= best_limit - exact)
    if unresolved:
        kind = "unresolved"
    accepted = set()
    if interior and sup - i_star <= r:
        accepted.add("interior_inside" if inside else "interior_outside")
        if inside and near_wall:
            accepted.add("interior_outside")
    for k, t in limits.items():
        if sup - t <= r:
            accepted.add(k)
    return {
        "sup": sup,
        "r": r,
        "kind": kind,
        "accepted": accepted,
        "i_star": i_star,
        "interior": interior,
        "limits": limits,
        "local_maxima": len(orc["maxima"]),
    }


def claimed(row, fit, orc):
    """The kind of a status and the total that it claims, at 50 digits."""
    status = fit.get("status")
    if status == "AtModelLimit":
        model = MODEL[fit["limit_model"]]
        total = limit_total_at(row["counts"], model, fit["limit_param"])
        return model, total
    total = ll_at(row["counts"], fit["alpha"], fit["beta"])
    return {"InteriorMaximum": "interior_inside", "BoxLimited": "interior_outside"}.get(status, status), total


def main():
    sample_path, new_path, old_path, results_path = sys.argv[1:5]
    sample = read_sample(sample_path)
    new, old = read_fits(new_path), read_fits(old_path)
    oracle = {}
    for path in sys.argv[5:]:
        with open(path) as fh:
            for line in fh:
                o = json.loads(line)
                oracle[o["id"]] = o
    table = collections.Counter()  # (status, verdict kind)
    wrong = collections.defaultdict(list)  # (status, verdict kind, reason) -> rows
    wrong_at = collections.Counter()
    stalled = collections.Counter()
    old_cmp = collections.Counter()
    same_point = 0
    worst_gap = collections.defaultdict(float)  # status -> largest (S - C) / r among the statuses not wrong
    ties = collections.Counter()  # (status, verdict kind) where the status is right only within r
    two_maxima = collections.Counter()
    families = collections.Counter()
    classes = collections.Counter()
    path_worst = 0.0
    lines = []
    missing = 0
    for row in sample:
        cid = row["id"]
        if cid not in oracle:
            missing += 1
            continue
        orc = oracle[cid]
        fn, fo = new[cid], old[cid]
        s = row["counts"]
        size, n = s[0], len(s) - 1
        for k, d in orc["path_check"].items():
            total = orc["limits"][k]
            path_worst = max(path_worst, abs(d) / (1 + abs(float(total))))
        v = verdict(row, orc)
        if "error" in fn:
            status = "error"
        else:
            status = fn["status"] + (f"({fn['status_detail']})" if fn.get("status_detail") else "")
        table[(status, v["kind"])] += 1
        gap = None
        reasons = []
        families[(row["family"], status)] += 1
        classes[(rule_class(s), v["kind"])] += 1
        if v["local_maxima"] >= 2:
            two_maxima[(status, v["kind"])] += 1
        if v["kind"] == "unresolved":
            reasons.append("unresolved")
            wrong[(status, "unresolved", "not graded")].append((n, size, cid, s, 0.0))
        elif "error" not in fn and fn["status"] != "Stalled":
            kind, total = claimed(row, fn, orc)
            gap = v["sup"] - total if total is not None else mp.inf
            for scale in SCALES:
                bad = gap > scale * v["r"] or kind not in v["accepted"]
                wrong_at[scale] += bad
            if gap > v["r"]:
                reasons.append("higher")
            if kind not in v["accepted"]:
                reasons.append("kind")
            if reasons:
                wrong[(status, v["kind"], "+".join(reasons))].append((n, size, cid, s, float(gap / v["r"])))
            else:
                worst_gap[status] = max(worst_gap[status], float(gap / v["r"]))
                if kind != v["kind"]:
                    ties[(status, v["kind"])] += 1
        elif "error" not in fn:
            stalled[(status, v["kind"])] += 1
            if "interior_inside" in v["accepted"]:
                stalled[(status, "interior_inside within r")] += 1
        # the earlier library's flag
        if "error" not in fo:
            limit_only = not (v["accepted"] & {"interior_inside", "interior_outside"})
            if limit_only and fo["converged"]:
                old_cmp["limit supremum, converged"] += 1
            if v["kind"] == "interior_inside" and not fo["converged"]:
                old_cmp["interior inside the box, not converged"] += 1
            if v["kind"] == "interior_outside" and fo["converged"]:
                old_cmp["interior outside the box, converged"] += 1
            if limit_only:
                old_cmp["limit supremum, all"] += 1
            if v["kind"] == "interior_inside":
                old_cmp["interior inside the box, all"] += 1
            if v["kind"] == "interior_outside":
                old_cmp["interior outside the box, all"] += 1
            if fo["converged"]:
                old_cmp["converged, all"] += 1
                if "error" not in fn and fn["status"] != "InteriorMaximum":
                    old_cmp["converged, now not InteriorMaximum"] += 1
                at = ll_at(s, fo["alpha"], fo["beta"])
                if at is not None and v["sup"] - at > v["r"] and not limit_only:
                    old_cmp["converged, a higher point by more than r"] += 1
            elif "error" not in fn and fn["status"] == "InteriorMaximum":
                old_cmp["not converged, now InteriorMaximum"] += 1
            if "error" not in fn and fn["alpha"] == fo["alpha"] and fn["beta"] == fo["beta"]:
                same_point += 1
        else:
            old_cmp["error"] += 1
        inter = v["interior"]
        lines.append(
            "\t".join(
                [
                    cid,
                    row["family"],
                    row["unit"],
                    rule_class(s).replace(" ", "_"),
                    str(size),
                    str(n),
                    status,
                    "-" if "error" in fo else str(fo["converged"]).lower(),
                    v["kind"],
                    ",".join(sorted(v["accepted"])),
                    "-" if gap is None else mp.nstr(gap / v["r"], 4),
                    "+".join(reasons) or "-",
                    "-" if inter is None else mp.nstr(mp.mpf(inter["u"]), 8),
                    "-" if inter is None else mp.nstr(mp.mpf(inter["v"]), 8),
                    str(v["local_maxima"]),
                    mp.nstr(v["sup"], 20),
                ]
            )
        )
    with open(results_path, "w") as fh:
        fh.write(
            "id\tfamily\tunit\texact_rule\tsize\tperiods\tstatus\tconverged_0_2_2\toracle\twithin_r\tgap_over_r\twrong\t"
            "ln_alpha_max\tln_beta_max\tlocal_maxima\tsupremum\n"
        )
        fh.write("\n".join(lines) + "\n")
    graded = len(lines)
    print(f"cohorts graded: {graded}; without an oracle line: {missing}")
    print(f"worst path check (difference / (1 + |total|)): {path_worst:.3g}")
    print("\nstatus x oracle verdict")
    kinds = sorted({k for _, k in table})
    statuses = sorted({s for s, _ in table})
    print("| status | " + " | ".join(kinds) + " | total |")
    print("|---|" + "---:|" * (len(kinds) + 1))
    for st in statuses:
        cells = [table[(st, k)] for k in kinds]
        print(f"| {st} | " + " | ".join(str(c) for c in cells) + f" | {sum(cells)} |")
    cells = [sum(table[(st, k)] for st in statuses) for k in kinds]
    print("| total | " + " | ".join(str(c) for c in cells) + f" | {sum(cells)} |")
    print("\nstatus by family")
    fams = sorted({f for f, _ in families})
    print("| family | " + " | ".join(statuses) + " |")
    print("|---|" + "---:|" * len(statuses))
    for fam in fams:
        print(f"| {fam} | " + " | ".join(str(families[(fam, st)]) for st in statuses) + " |")
    print("\nexact rule that applies (recomputed from the documentation) by oracle verdict")
    for key, c in sorted(classes.items()):
        print(f"- {key}: {c}")
    print("\nwrong (status, oracle verdict, reason): count; smallest input (fewest periods, then customers)")
    for key, rows in sorted(wrong.items()):
        rows.sort()
        nn, size, cid, s, ratio = rows[0]
        print(f"- {key}: {len(rows)}; smallest {cid} n={nn} s0={size} gap/r={ratio:.3g} counts={s}")
    total_wrong = sum(len(r) for k, r in wrong.items() if k[1] != "unresolved")
    print(f"\nwrong in all: {total_wrong} of {graded}")
    for scale in SCALES:
        print(f"wrong at resolution {scale} r: {wrong_at[scale]}")
    print("\nlargest (S - C) / r among the statuses that are not wrong")
    for key, c in sorted(worst_gap.items()):
        print(f"- {key}: {c:.3g}")
    print("\nright only within r (the status names another kind than the verdict, within the resolution)")
    for key, c in sorted(ties.items()):
        print(f"- {key}: {c}")
    print("\ncohorts on which the oracle found two or more stationary maxima, by status and verdict")
    for key, c in sorted(two_maxima.items()):
        print(f"- {key}: {c}")
    print("\nStalled, by oracle verdict")
    for key, c in sorted(stalled.items()):
        print(f"- {key}: {c}")
    print("\nthe earlier library's converged flag on the same sample")
    for key, c in sorted(old_cmp.items()):
        print(f"- {key}: {c}")
    print(f"- same returned point (alpha and beta bit for bit): {same_point}")


if __name__ == "__main__":
    main()
