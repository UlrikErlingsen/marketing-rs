# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compare two outputs of forecast_study.rs, before and after a change of the BG/NBD fit or its checked forecast.

    python3 tools/reference/bgnbd_limit_forecasts/compare.py BEFORE AFTER

Prints how many forecasts go from a refusal to an answer and back, by the warning of the answer after; how many
answers keep their bits; and, where both answer with other bits, the largest relative change of the probability of
being active and of the expected purchases, and how many of those changes exceed 1e-9, 1e-6 and 1e-3, separately for
answers after with no warning and with a warning.
"""
import collections
import re
import sys

NUMBER = r"(-?[0-9.eE+-]+|inf|NaN)"


def parse(text):
    if not text.startswith("Ok("):
        return None
    out = {}
    for field in ("probability_active", "expected_if_active", "expected_purchases"):
        out[field] = float(re.search(field + r": " + NUMBER, text).group(1))
    m = re.search(r"warning: (None|Some\((\w+)\))", text)
    out["warning"] = (m.group(2) or "None") if m else "None"
    return out


def load(path):
    rows = {}
    for line in open(path):
        base, i, horizon, converged, text = line.rstrip("\n").split("\t", 4)
        rows[(base, i, horizon)] = parse(text)
    return rows


def change(u, v):
    if u == v:
        return 0.0
    return abs(u - v) / max(abs(u), abs(v))


def main():
    before, after = load(sys.argv[1]), load(sys.argv[2])
    if before.keys() != after.keys():
        raise AssertionError("the two runs cover different forecasts")
    moves = collections.Counter()
    bases = collections.defaultdict(set)
    same = 0
    changed = collections.defaultdict(list)
    for key in before:
        b, a = before[key], after[key]
        if b is None and a is None:
            moves["refused -> refused"] += 1
        elif b is None:
            moves[f"refused -> answered, warning {a['warning']}"] += 1
            bases["refused -> answered"].add(key[0])
        elif a is None:
            moves["answered -> refused"] += 1
            bases["answered -> refused"].add(key[0])
        else:
            moves[f"answered -> answered, warning {a['warning']}"] += 1
            if all(b[f] == a[f] for f in ("probability_active", "expected_if_active", "expected_purchases")):
                same += 1
            else:
                group = "no warning" if a["warning"] == "None" else "a warning"
                for f in ("probability_active", "expected_purchases"):
                    changed[(group, f)].append((change(b[f], a[f]), key))
    print(f"forecasts {len(before)}")
    for k, c in sorted(moves.items()):
        print(f"  {k}: {c}")
    for k, v in sorted(bases.items()):
        print(f"  bases with a forecast {k}: {len(v)}")
    print(f"answered before and after with the same bits: {same}")
    for (group, f), v in sorted(changed.items()):
        v.sort()
        big = {t: sum(1 for d, _ in v if d > t) for t in (1e-9, 1e-6, 1e-3)}
        median = v[len(v) // 2][0]
        print(f"  after with {group}, {f}: {len(v)} changed, median {median:.3e}, largest {v[-1][0]:.3e} at "
              f"{v[-1][1]}, above 1e-9/1e-6/1e-3: {big}")


if __name__ == "__main__":
    main()
