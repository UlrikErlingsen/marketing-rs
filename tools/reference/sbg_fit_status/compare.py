# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compare two outputs of status_study.rs, before and after a change of the sBG fit, cohort by cohort.

    python3 compare.py BEFORE AFTER

BEFORE may come from a library whose `sbg::Fit` has no status; its fits are named by `converged`. The script prints
the table of the status before against the status after, the counts of changed `converged`, covariance and kept
total, and fails when the search's point or its total changed its bits on any cohort, or when an error changed.
"""
import re
import sys
from collections import Counter

NUMBER = r"(-?[0-9.e+-]+|NaN|inf|-inf)"
FIELDS = {
    "alpha": re.compile(r"alpha: " + NUMBER),
    "beta": re.compile(r"beta: " + NUMBER),
    "log_likelihood": re.compile(r"\blog_likelihood: " + NUMBER),
    "converged": re.compile(r"converged: (true|false)"),
    "covariance": re.compile(r"log_covariance: (None|Some\(\[\[.*?\]\]\))"),
    "status": re.compile(r"status: (.*?), converged"),
    "limit_model": re.compile(r"limit_model: (None|Some\(.*?\)), search"),
    "search": re.compile(r"search_log_likelihood: " + NUMBER),
}


def read(path):
    fits = {}
    with open(path) as f:
        for line in f:
            cohort, periods, nanos, text = line.rstrip("\n").split("\t", 3)
            if text.startswith("error"):
                fits[cohort] = {"error": text, "nanos": int(nanos), "periods": int(periods)}
                continue
            fit = {"nanos": int(nanos), "periods": int(periods)}
            for name, pattern in FIELDS.items():
                m = pattern.search(text)
                fit[name] = m.group(1) if m else None
            fits[cohort] = fit
    return fits


def before_status(fit):
    if "error" in fit:
        return "error"
    if fit["status"] is not None:
        return fit["status"]
    return "converged" if fit["converged"] == "true" else "not converged"


def main():
    before, after = read(sys.argv[1]), read(sys.argv[2])
    if before.keys() != after.keys():
        raise AssertionError("the two runs fitted different cohorts")
    table = Counter()
    failures = []
    changes = Counter()
    higher = []
    for cohort, b in before.items():
        a = after[cohort]
        table[(before_status(b), a.get("status") or "error")] += 1
        if ("error" in b) != ("error" in a) or ("error" in b and b["error"] != a["error"]):
            failures.append(f"{cohort}: error changed")
            continue
        if "error" in b:
            continue
        search_before = b["search"] if b["search"] is not None else b["log_likelihood"]
        for name, old, new in (("alpha", b["alpha"], a["alpha"]), ("beta", b["beta"], a["beta"]),
                               ("search total", search_before, a["search"])):
            if old != new:
                failures.append(f"{cohort}: {name} {old} -> {new}")
        if b["converged"] != a["converged"]:
            changes[f"converged {b['converged']} -> {a['converged']}"] += 1
        has_b, has_a = b["covariance"] != "None", a["covariance"] != "None"
        if has_b and not has_a:
            changes["covariance lost"] += 1
        elif has_a and not has_b:
            changes["covariance gained"] += 1
        elif has_a and b["covariance"] != a["covariance"]:
            failures.append(f"{cohort}: covariance values changed")
        if a["log_likelihood"] != b["log_likelihood"]:
            gain = float(a["log_likelihood"]) - float(b["log_likelihood"])
            higher.append((gain, cohort))
            changes["kept total higher" if gain > 0 else "kept total lower or equal"] += 1
    print("| Before | After | Fits |\n|---|---|---|")
    for (old, new), count in sorted(table.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"| `{old}` | `{new}` | {count:,} |")
    print()
    for name, count in sorted(changes.items()):
        print(f"{name}: {count}")
    if higher:
        higher.sort()
        print(f"kept total changed on {len(higher)} fits; smallest change {higher[0][0]:.3g} ({higher[0][1]}),"
              f" largest {higher[-1][0]:.3g} ({higher[-1][1]}); above 1e-3 on {sum(g > 1e-3 for g, _ in higher)}")
    print(f"cohorts {len(before)}; failures {len(failures)}")
    for line in failures[:20]:
        print("FAILURE", line)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
