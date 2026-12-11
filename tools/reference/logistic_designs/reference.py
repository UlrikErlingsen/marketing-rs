#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""High-precision logistic fits of exported designs, and a comparison of fit records against them.

Usage: python3 -B reference.py EXPORT.jsonl BEFORE.jsonl AFTER.jsonl [--workers N] [--all] [--condition]

EXPORT.jsonl holds the prepared design and outcomes of each design, and BEFORE.jsonl and AFTER.jsonl records of the
crate's fits of them, one JSON line per design with the bits of each coefficient and standard error; the ignored
test `record_logistic_designs` of `tests/logistic_designs.rs` writes the export and one record. Pass the same
record twice to measure one version of the crate. For every design that both records answer with different
values (with --all, for every design that AFTER answers), the script finds the maximum-likelihood coefficients by
Newton steps at 50 significant digits in mpmath, started from the AFTER coefficients, until a step is below 1e-40
relative to the coefficients, and the standard errors as the square roots of the diagonal of the inverse
information at that point. The design and the outcomes are exact binary64 numbers and booleans, so this is the
exact optimum of the same data to far more digits than a binary64 fit has.

Errors: for a coefficient in reference standard errors, |b - b_ref| / se_ref, and for a standard error relative,
|se - se_ref| / se_ref; a design counts by its largest error over the terms. Without --all, the script prints
whether the AFTER answer is closer to the reference than the BEFORE answer, equally close or farther, by design
and by entry. With --all it prints the largest errors of AFTER and, where it answers, of BEFORE for each design,
then the largest over all designs. With --all and --condition it also prints, for each design, the condition
number of the information matrix at the 50-digit fit, for the design standardised as the crate's fit does
(every column but the intercept less its mean, divided by its root mean square deviation) and scaled to a unit
diagonal: the number that the crate's solver compares with 1e10. It uses at most N worker processes (default 3).
"""

import json
import struct
import sys
from multiprocessing import Pool

import mpmath as mp

DIGITS = 50


def value(hexbits):
    return struct.unpack("<d", struct.pack("<Q", int(hexbits, 16)))[0]


def fit(item):
    ident, design, outcomes, start = item
    mp.mp.dps = DIGITS
    x = [[mp.mpf(v) for v in row] for row in design]
    y = [1 if o else 0 for o in outcomes]
    k = len(start)
    b = [mp.mpf(v) for v in start]
    for iteration in range(20):
        info = mp.matrix(k, k)
        score = mp.matrix(k, 1)
        for row, yi in zip(x, y):
            z = mp.fsum(r * c for r, c in zip(row, b))
            p = 1 / (1 + mp.exp(-z))
            w = p * (1 - p)
            r = yi - p
            for i in range(k):
                score[i] += row[i] * r
                wi = w * row[i]
                for j in range(i + 1):
                    info[i, j] += wi * row[j]
        for i in range(k):
            for j in range(i):
                info[j, i] = info[i, j]
        step = mp.lu_solve(info, score)
        b = [b[i] + step[i] for i in range(k)]
        size = max(abs(step[i]) for i in range(k)) / max(max(abs(v) for v in b), mp.mpf(1))
        if size < mp.mpf(10) ** -40:
            break
    else:
        raise RuntimeError(f"{ident}: no convergence")
    # The information at the final point, for the standard errors.
    info = mp.matrix(k, k)
    for row in x:
        z = mp.fsum(r * c for r, c in zip(row, b))
        p = 1 / (1 + mp.exp(-z))
        w = p * (1 - p)
        for i in range(k):
            wi = w * row[i]
            for j in range(i + 1):
                info[i, j] += wi * row[j]
    for i in range(k):
        for j in range(i):
            info[j, i] = info[i, j]
    inverse = mp.inverse(info)
    se = [mp.sqrt(inverse[i, i]) for i in range(k)]
    return ident, [str(v) for v in b], [str(v) for v in se], iteration + 1


def condition(item):
    """The scaled condition number of the standardised information at the coefficients `b` (strings)."""
    ident, design, b = item
    mp.mp.dps = DIGITS
    n, k = len(design), len(design[0])
    x = [[mp.mpf(v) for v in row] for row in design]
    b = [mp.mpf(v) for v in b]
    means = [mp.mpf(0)] + [mp.fsum(r[j] for r in x) / n for j in range(1, k)]
    scales = [mp.mpf(1)] + [mp.sqrt(mp.fsum((r[j] - means[j]) ** 2 for r in x) / n) for j in range(1, k)]
    info = mp.matrix(k, k)
    for row in x:
        p = 1 / (1 + mp.exp(-mp.fsum(r * c for r, c in zip(row, b))))
        w = p * (1 - p)
        t = [row[0]] + [(row[j] - means[j]) / scales[j] for j in range(1, k)]
        for i in range(k):
            for j in range(k):
                info[i, j] += w * t[i] * t[j]
    d = [1 / mp.sqrt(info[i, i]) for i in range(k)]
    for i in range(k):
        for j in range(k):
            info[i, j] *= d[i] * d[j]
    values = mp.eigsy(info, eigvals_only=True)
    values = [values[i] for i in range(k)]
    return ident, float(max(values) / min(values))


def errors(record, b, se):
    k = len(b)
    ce = [abs(mp.mpf(value(record["fields"][f"coefficient_{i}"])) - b[i]) / se[i] for i in range(k)]
    sr = [abs(mp.mpf(value(record["fields"][f"std_error_{i}"])) - se[i]) / se[i] for i in range(k)]
    return ce, sr


def main():
    export, before, after = sys.argv[1:4]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    load = lambda p: {r["id"]: r for r in map(json.loads, open(p)) if r["function"] == "logistic::fit"
                      and r["id"].startswith("synthetic")}
    every = "--all" in sys.argv
    if every:
        load = lambda p: {r["id"]: r for r in map(json.loads, open(p)) if r["function"] == "logistic::fit"}
    a, c = load(before), load(after)
    if every:
        changed = [i for i in c if "error" not in c[i]]
    else:
        changed = [i for i in a if i in c and "error" not in a[i] and "error" not in c[i]
                   and a[i]["fields"] != c[i]["fields"]]
    designs = {}
    for line in open(export):
        r = json.loads(line)
        if r["id"] in changed:
            designs[r["id"]] = r
    items = []
    for i in sorted(changed, key=lambda i: (len(i), i)):
        k = c[i]["terms"]
        start = [value(c[i]["fields"][f"coefficient_{j}"]) for j in range(k)]
        items.append((i, designs[i]["design"], designs[i]["outcomes"], start))
    mp.mp.dps = DIGITS
    with Pool(workers) as pool:
        results = pool.map(fit, items, chunksize=1)
    if every:
        conditions = {}
        if "--condition" in sys.argv:
            with Pool(workers) as pool:
                conditions = dict(pool.map(condition, [(i, designs[i]["design"], b) for i, b, _, _ in results],
                                           chunksize=1))
        worst = {"after": [0.0, 0.0, "", ""], "before": [0.0, 0.0, "", ""]}
        print("design | terms | coefficient error (reference SE) after | SE error (relative) after | coefficient error before | SE error before"
              + (" | condition" if conditions else ""))
        for ident, b, se, steps in results:
            b = [mp.mpf(v) for v in b]
            se = [mp.mpf(v) for v in se]
            ca, sa = errors(c[ident], b, se)
            row = [float(max(ca)), float(max(sa))]
            if ident in a and "error" not in a[ident]:
                cb, sb = errors(a[ident], b, se)
                row += [float(max(cb)), float(max(sb))]
            for name, (cx, sx) in (("after", row[0:2]), ("before", row[2:4])) if len(row) > 2 else (("after", row),):
                if cx > worst[name][0]:
                    worst[name][0], worst[name][2] = cx, ident
                if sx > worst[name][1]:
                    worst[name][1], worst[name][3] = sx, ident
            print(f"{ident} | {len(b)} | " + " | ".join(f"{v:.3e}" for v in row)
                  + (f" | {conditions[ident]:.3e}" if conditions else ""))
        for name, (cx, sx, ci, si) in worst.items():
            print(f"largest {name}: coefficient {cx:.3e} SE ({ci}), standard error {sx:.3e} relative ({si})")
        return
    tally = {"coefficient": [0, 0, 0], "std_error": [0, 0, 0]}
    entries = {"coefficient": [0, 0, 0], "std_error": [0, 0, 0]}
    largest = {"coefficient": 0, "std_error": 0}
    worse = []
    print("design | terms | Newton steps | coefficient error before / after (reference SE) | "
          "SE error before / after (relative)")
    for ident, b, se, steps in results:
        b = [mp.mpf(v) for v in b]
        se = [mp.mpf(v) for v in se]
        (cb, sb), (ca, sa) = errors(a[ident], b, se), errors(c[ident], b, se)
        for name, eb, ea in (("coefficient", cb, ca), ("std_error", sb, sa)):
            mb, ma = max(eb), max(ea)
            slot = 0 if ma < mb else 1 if ma == mb else 2
            tally[name][slot] += 1
            if slot == 2:
                worse.append((ident, name, float(mb), float(ma)))
            for u, v in zip(eb, ea):
                entries[name][0 if v < u else 1 if v == u else 2] += 1
            largest[name] = max(largest[name], max(abs(u - v) for u, v in zip(eb, ea)))
        print(f"{ident} | {len(b)} | {steps} | {float(max(cb)):.3e} / {float(max(ca)):.3e} | "
              f"{float(max(sb)):.3e} / {float(max(sa)):.3e}")
    print(f"\n{len(results)} designs that both answer with different values")
    for name in tally:
        t, e = tally[name], entries[name]
        print(f"{name}: by design closer {t[0]}, equal {t[1]}, worse {t[2]}; by entry closer {e[0]}, "
              f"equal {e[1]}, worse {e[2]}; largest change of an error {float(largest[name]):.3e}")
    print(f"\n{len(worse)} worse:")
    for w in worse:
        print(f"{w[0]} {w[1]}: {w[2]:.3e} -> {w[3]:.3e}")


if __name__ == "__main__":
    main()
