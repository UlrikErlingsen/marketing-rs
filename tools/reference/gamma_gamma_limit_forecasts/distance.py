#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compare the gamma-gamma checked means of a fit without a status and of a fit with one, and measure the distance
between limit-model means and search-point means on the unseen sample.

    python3 tools/reference/gamma_gamma_limit_forecasts/distance.py BEFORE AFTER

BEFORE and AFTER are outputs of `study.rs fit` on the same TSV input (BEFORE built against a checkout whose
gamma-gamma fit reports no status, AFTER against this checkout). Prints:
- status counts across all bases (total and per family),
- before -> after transitions for population means and conditional means,
- distance between limit-model means and search-point means (`population_mean(parameters)` and
  `conditional_mean(parameters, x, m)`) on every `AtModelLimit` base, separately for CommonSpendRate and
  NoSpendVariation.
"""
import collections
import re
import sys

NUM = r"(-?[0-9.eE+-]+)"


def parse_ok(text):
    m = re.match(r"Ok\(" + NUM, text)
    return float(m.group(1)) if m else None


def parse_warn(text):
    m = re.search(r"Some\((\w+)\)", text)
    return m.group(1) if m else "None"


def load(path):
    fits = {}
    conds = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[0] == "FIT":
                _, bid, family, status, conv, p, q, v, ll, sll, lm, pop, spop = parts
                fits[bid] = {
                    "family": family,
                    "status": status,
                    "converged": conv == "true",
                    "p": float(p),
                    "q": float(q),
                    "v": float(v),
                    "ll": None if ll == "None" else float(ll),
                    "sll": None if sll == "None" else float(sll),
                    "limit_model": lm,
                    "pop": parse_ok(pop),
                    "pop_warn": parse_warn(pop),
                    "spop": parse_ok(spop),
                }
            elif parts[0] == "COND":
                _, bid, idx, x, m, c, w, sc = parts
                conds[(bid, int(idx))] = {
                    "x": int(x),
                    "m": float(m),
                    "c": parse_ok(c),
                    "warn": parse_warn(w),
                    "sc": parse_ok(sc),
                }
    return fits, conds


def rel_dist(a, b):
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b))


def summarize(label, vals):
    if not vals:
        print(f"  {label}: 0")
        return
    vals.sort()
    n = len(vals)
    med = vals[n // 2][0]
    p95 = vals[int(0.95 * (n - 1))][0]
    mx, where = vals[-1]
    gt1e3 = sum(1 for d, _ in vals if d > 1e-3)
    gt1e2 = sum(1 for d, _ in vals if d > 1e-2)
    gt1e1 = sum(1 for d, _ in vals if d > 1e-1)
    print(
        f"  {label}: n={n}, median={med:.3e}, p95={p95:.3e}, max={mx:.3e} (at {where}), "
        f">1e-3: {gt1e3}, >1e-2: {gt1e2}, >0.1: {gt1e1}"
    )


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    bf, bc = load(sys.argv[1])
    af, ac = load(sys.argv[2])
    if bf.keys() != af.keys() or bc.keys() != ac.keys():
        raise AssertionError("the two runs cover different bases or histories")

    print(f"Total bases: {len(af)}, total histories: {len(ac)}")
    by_status = collections.Counter(f["status"] for f in af.values())
    print("Statuses (after):")
    for k, v in sorted(by_status.items()):
        print(f"  {k}: {v}")

    by_fam = collections.defaultdict(collections.Counter)
    for f in af.values():
        by_fam[f["family"]][f["status"]] += 1
    print("Statuses by family:")
    for fam in sorted(by_fam):
        summary = ", ".join(f"{k}={v}" for k, v in sorted(by_fam[fam].items()))
        print(f"  {fam}: {summary}")

    # Before -> after transitions for population_mean and conditional_mean
    for kind_name, pairs in [
        ("population_mean", [(bid, bf[bid]["pop"], af[bid]["pop"], af[bid]["pop_warn"], af[bid]["status"]) for bid in af]),
        ("conditional_mean", [(k, bc[k]["c"], ac[k]["c"], ac[k]["warn"], af[k[0]]["status"]) for k in ac]),
    ]:
        trans = collections.Counter()
        both_moved_limit = []
        both_moved_interior = []
        same_bits = 0
        for key, bval, aval, warn, status in pairs:
            if bval is None and aval is None:
                trans["refused -> refused"] += 1
            elif bval is None:
                trans[f"refused -> answered ({warn})"] += 1
            elif aval is None:
                trans[f"answered -> refused ({status})"] += 1
            else:
                trans[f"answered -> answered ({warn})"] += 1
                if bval == aval:
                    same_bits += 1
                else:
                    d = rel_dist(bval, aval)
                    if warn == "None":
                        both_moved_interior.append((d, key))
                    else:
                        both_moved_limit.append((d, key))
        print(f"\nBefore -> After ({kind_name}):")
        for k, v in sorted(trans.items()):
            print(f"  {k}: {v}")
        print(f"  answered -> answered exact same bits: {same_bits}")
        summarize("answered -> answered moved (interior)", both_moved_interior)
        summarize("answered -> answered moved (limit)", both_moved_limit)

    # Distance between limit-model means and search-point means on every AtModelLimit base
    print("\nDistance between limit-model mean and search-point mean (free function at fit.parameters()) on AtModelLimit bases:")
    for limit in ("CommonSpendRate", "NoSpendVariation"):
        status = f"AtModelLimit({limit})"
        pop_dists = []
        pop_limit_only = 0
        pop_search_only = 0
        pop_neither = 0
        cond_dists = []
        cond_limit_only = 0
        cond_search_only = 0
        for bid, f in af.items():
            if f["status"] != status:
                continue
            lp, sp = f["pop"], f["spop"]
            if lp is not None and sp is not None:
                pop_dists.append((rel_dist(lp, sp), bid))
            elif lp is not None:
                pop_limit_only += 1
            elif sp is not None:
                pop_search_only += 1
            else:
                pop_neither += 1
        for (bid, idx), c in ac.items():
            if af[bid]["status"] != status:
                continue
            lc, sc = c["c"], c["sc"]
            if lc is not None and sc is not None:
                cond_dists.append((rel_dist(lc, sc), (bid, idx)))
            elif lc is not None:
                cond_limit_only += 1
            elif sc is not None:
                cond_search_only += 1
        print(f" Limit: {limit}")
        summarize("population_mean (both finite)", pop_dists)
        print(f"    population_mean limit-only={pop_limit_only}, search-only={pop_search_only}, neither={pop_neither}")
        summarize("conditional_mean (both finite)", cond_dists)
        print(f"    conditional_mean limit-only={cond_limit_only}, search-only={cond_search_only}")


if __name__ == "__main__":
    main()
