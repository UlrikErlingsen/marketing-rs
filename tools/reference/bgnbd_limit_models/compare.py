# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compare two outputs of status_study.rs, before and after a change of the BG/NBD fit, base by base.

    python3 tools/reference/bgnbd_limit_models/compare.py BEFORE AFTER
    python3 tools/reference/bgnbd_limit_models/compare.py fixtures OUTPUT

The first form prints: the status changes; how many fits keep a limit model (a `limit_model` that is not `None`),
by status; whether the search's point (`parameters`) and its own total (`search_log_likelihood` after,
`log_likelihood` before) keep their bits; the changes of `converged` and of the covariance; how many kept totals are
higher or lower than before, and by how much; and the total fit time. The second form writes the bases of
tests/fixtures/bgnbd_customer_bases as a study input to OUTPUT.
"""
import collections
import json
import re
import sys
from pathlib import Path

FIELD = re.compile(r"(\w+): ")


def parse(text):
    """The fields of one `{:?}` print of bgnbd::Fit that this script reads."""
    if text.startswith("error"):
        return None
    out = {}
    p = re.search(r"parameters: Parameters \{ r: ([^,]+), alpha: ([^,]+), a: ([^,]+), b: ([^ ]+) \}", text)
    out["parameters"] = p.groups()
    out["log_likelihood"] = float(re.search(r"\blog_likelihood: ([^,]+),", text).group(1))
    out["status"] = re.search(r"status: (\w+(?:\(\w+\))?)", text).group(1)
    out["converged"] = re.search(r"converged: (\w+)", text).group(1) == "true"
    out["covariance"] = "log_covariance: Some" in text
    m = re.search(r"search_log_likelihood: ([^ ,}]+)", text)
    out["search"] = float(m.group(1)) if m else out["log_likelihood"]
    out["limit"] = "limit_model: Some" in text
    return out


def load(path):
    rows = {}
    for line in open(path):
        base, n, nanos, text = line.rstrip("\n").split("\t", 3)
        rows[base] = (int(n), int(nanos), parse(text))
    return rows


def compare(before_path, after_path):
    before, after = load(before_path), load(after_path)
    if before.keys() != after.keys():
        raise AssertionError("the two runs cover different bases")
    statuses, kept, converged, covariance = (collections.Counter() for _ in range(4))
    same, higher, lower = 0, [], []
    for key in before:
        b, a = before[key][2], after[key][2]
        if b is None or a is None:
            statuses[("error" if b is None else b["status"], "error" if a is None else a["status"])] += 1
            continue
        statuses[(b["status"], a["status"])] += 1
        if a["limit"]:
            kept[a["status"]] += 1
        same += a["parameters"] == b["parameters"] and a["search"] == b["log_likelihood"]
        converged[(b["converged"], a["converged"])] += 1
        covariance[(b["covariance"], a["covariance"])] += 1
        d = a["log_likelihood"] - b["log_likelihood"]
        if d > 0:
            higher.append((d, d / (1 + abs(b["log_likelihood"])), key))
        elif d < 0:
            lower.append((d, key, a["status"]))
    print(f"bases {len(before)}")
    print("status before -> after:")
    for (s, t), c in sorted(statuses.items(), key=lambda v: -v[1]):
        print(f"  {s} -> {t}: {c}")
    print("fits that keep a limit model, by status:", dict(kept))
    print(f"search point and its own total with the bits of before: {same}")
    print("converged (before, after):", dict(converged))
    print("covariance present (before, after):", dict(covariance))
    print(f"kept total higher: {len(higher)}, by more than 1e-3: {sum(1 for h in higher if h[0] > 1e-3)}, "
          f"largest {max(higher) if higher else None}")
    print(f"kept total lower: {len(lower)}, of which NotIdentified: {sum(1 for l in lower if l[2] == 'NotIdentified')}, "
          f"lowest {min(lower) if lower else None}")
    t0 = sum(v[1] for v in before.values()) / 1e9
    t1 = sum(v[1] for v in after.values()) / 1e9
    print(f"fit time in all: {t0:.1f} s before, {t1:.1f} s after")


def fixtures(output):
    root = Path(__file__).resolve().parents[3] / "tests/fixtures/bgnbd_customer_bases"
    lines = ["model\tid\tx\ttx\tT\tweight"]
    for name in ("bases.json", "regular_bases.json"):
        for base in json.loads((root / name).read_text()):
            for x, tx, t in base["histories"]:
                lines.append(f"bgnbd\t{base['name']}\t{int(x)}\t{tx!r}\t{t!r}\t1.0")
    Path(output).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "fixtures":
        fixtures(sys.argv[2])
    elif len(sys.argv) == 3:
        compare(sys.argv[1], sys.argv[2])
    else:
        raise SystemExit(__doc__)
