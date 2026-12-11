# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Summarise how far the forecast of a kept limit model lies from that of the search's point.

    python3 -B tools/reference/exponential_gamma_limit_forecasts/distance.py FORECASTS

FORECASTS is the output of `forecast_measure.rs`. For every fit at `AtModelLimit`, each checked forecast (`fit`, the
limit model's) is compared with the free function at the fit's returned parameters (`full`, the point where the
search stopped). Per limit and forecast: the number of pairs, the relative difference `|full - fit| / |fit|` and, for
survival and retention, the absolute difference (largest, 99th percentile, median, with the base of the largest), and
the pairs where one side answers and the other does not (an error, or an unbounded mean).
"""
import json
import sys
from collections import defaultdict


def quantile(sorted_values, q):
    if not sorted_values:
        return float("nan")
    return sorted_values[min(len(sorted_values) - 1, int(q * (len(sorted_values) - 1) + 0.5))]


def main():
    rows = [json.loads(line) for line in open(sys.argv[1])]
    statuses = defaultdict(int)
    relative, absolute, mismatch = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(int))
    for row in rows:
        statuses[row.get("status", "error")] += 1
        if not row.get("status", "").startswith("AtModelLimit"):
            continue
        limit = row["status"][len("AtModelLimit("):-1]
        for f in row["forecasts"]:
            key = (limit, f["forecast"], tuple("m" if a == row["m"] else "T" if a == row["T"] else "4T"
                                               if a == 4 * row["T"] else "0" if a == 0 else "d" for a in f["args"]))
            a, b = f["fit"], f["full"]
            if isinstance(a, float) or isinstance(a, int):
                if isinstance(b, (float, int)):
                    relative[key].append((abs(b - a) / abs(a), row["id"]))
                    if f["forecast"] in ("survival", "retention"):
                        absolute[key].append((abs(b - a), row["id"]))
                    continue
            kind = ("number" if isinstance(a, (float, int)) else "unbounded" if a is None else "error",
                    "number" if isinstance(b, (float, int)) else "unbounded" if b is None else "error")
            mismatch[key][kind] += 1
    print("statuses:", dict(sorted(statuses.items())))
    for key in sorted(set(relative) | set(mismatch)):
        rel = sorted(relative.get(key, []))
        line = f"{key[0]:>13} {key[1]:<20} {','.join(key[2]):<6} n={len(rel):4d}"
        if rel:
            line += (f"  relative: max {rel[-1][0]:.3g} ({rel[-1][1]}), p99 {quantile(rel, 0.99)[0]:.3g}, "
                     f"median {quantile(rel, 0.5)[0]:.3g}")
        ab = sorted(absolute.get(key, []))
        if ab:
            line += f"; absolute: max {ab[-1][0]:.3g} ({ab[-1][1]}), p99 {quantile(ab, 0.99)[0]:.3g}"
        if key in mismatch:
            line += "; other pairs (limit, full): " + ", ".join(f"{k}: {v}" for k, v in sorted(mismatch[key].items()))
        print(line)


if __name__ == "__main__":
    main()
