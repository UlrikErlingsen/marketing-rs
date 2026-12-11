# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compare two outputs of forecast_study.rs, before and after a change of the checked forecasts of an sBG fit.

    python3 compare.py BEFORE AFTER

BEFORE comes from a library whose checked forecasts return the value itself; AFTER from one that returns it with a
warning (`FitForecast { value, warning }`). The script counts, forecast by forecast, the answers that keep their
text (the shortest decimal that round-trips, so the same bits), the refusals that now answer (by the warning's limit),
the answers that now refuse, and the refusals in both; it fails when a fit's status changed, when an answer without a
warning changed its value, or when an answer carries a warning under a status that is not `AtModelLimit`.
"""
import re
import sys
from collections import Counter

AFTER_OK = re.compile(r"^Ok\(FitForecast \{ value: (.*), warning: (None|Some\((\w+)\)) \}\)$")
BEFORE_OK = re.compile(r"^Ok\((.*)\)$")


def read(path):
    out = {}
    with open(path) as f:
        for line in f:
            cid, status, name, result = line.rstrip("\n").split("\t", 3)
            out[(cid, name)] = (status, result)
    return out


def main():
    before, after = read(sys.argv[1]), read(sys.argv[2])
    if before.keys() != after.keys():
        raise AssertionError("the two runs cover different forecasts")
    counts, failures = Counter(), []
    cohorts = Counter()
    for key in sorted(before):
        (s0, r0), (s1, r1) = before[key], after[key]
        if s0 != s1:
            failures.append(f"{key}: status {s0} -> {s1}")
            continue
        m0, m1 = BEFORE_OK.match(r0), AFTER_OK.match(r1)
        if m1 and m1.group(2) != "None" and not s1.startswith("AtModelLimit"):
            failures.append(f"{key}: a warning under {s1}")
        if m0 and m1:
            if m1.group(2) == "None" and m0.group(1) == m1.group(1):
                counts["answer in both, same value, no warning"] += 1
            else:
                failures.append(f"{key}: {r0} -> {r1}")
        elif m1:
            counts[f"refusal -> answer, {m1.group(3) or 'no warning'}"] += 1
            cohorts[key[0]] += 1
        elif m0:
            counts[f"answer -> refusal under {s1}: {r1}"] += 1
        else:
            counts["refusal in both" + ("" if r0 == r1 else f": {r0} -> {r1}")] += 1
    for name, n in sorted(counts.items()):
        print(f"{n:8d}  {name}")
    print(f"cohorts with a refusal that now answers: {len(cohorts)}")
    if failures:
        print("\n".join(failures[:20]))
        raise SystemExit(f"{len(failures)} failures")


if __name__ == "__main__":
    main()
