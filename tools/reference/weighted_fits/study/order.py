# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compare each row order and the copies of a base with the base as drawn, in one output of study.rs.

    python3 tools/reference/weighted_fits/study/order.py OUTPUT

OUTPUT comes from `study INPUT "" --forecasts 1` on the file of `make_order_inputs.py`. For every base and each of
the variants `reverse`, `shuffle` and `copies`, the script compares the fit with that of `weighted`: whether every
field is equal by bits, whether `converged` or `at_bound` changed, the largest absolute difference of the logarithms
of the parameters, the relative difference of the total log likelihood, and the largest relative difference of the
forecasts, |f1 - f2| / max(|f1|, |f2|). It prints one line per base and variant that differs, then a summary per
model and variant: over all bases, over the bases whose fit is converged in both and kept `converged` and
`at_bound`, and over the bases whose fit changed `converged` or `at_bound`.
"""
import math
import sys
from collections import defaultdict


def parse(path):
    fits = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        base, variant = f[1].rsplit("/", 1)
        fits[(f[0], base, variant)] = {
            "fields": f[5:13] + [f[14]], "converged": f[5], "at_bound": f[6],
            "params": [float(v) for v in f[7:11]] if f[7] else None, "ll": float(f[11]) if f[11] else None,
            "forecasts": [float(v) for v in f[15].split(",")] if len(f) > 15 and f[15] else None,
        }
    return fits


def rel(a, b):
    if a == b:
        return 0.0
    if math.isnan(a) or math.isnan(b):
        return math.nan
    return abs(a - b) / max(abs(a), abs(b))


def main():
    fits = parse(sys.argv[1])
    sizes = lambda: {"dlog": 0.0, "dll": 0.0, "dfc": 0.0}
    summary = defaultdict(lambda: {"bases": 0, "bits": 0, "flags": 0, "all": sizes(), "converged": sizes(),
                                   "changed": sizes()})
    for (model, base, variant), fit in sorted(fits.items()):
        if variant == "weighted":
            continue
        ref = fits[(model, base, "weighted")]
        s = summary[(model, variant)]
        s["bases"] += 1
        if fit["fields"] == ref["fields"] and fit["forecasts"] == ref["forecasts"]:
            s["bits"] += 1
            continue
        flags = fit["converged"] != ref["converged"] or fit["at_bound"] != ref["at_bound"]
        s["flags"] += flags
        dlog = dll = dfc = math.nan
        if fit["params"] and ref["params"]:
            dlog = max(abs(math.log(a) - math.log(b)) for a, b in zip(fit["params"], ref["params"]))
            dll = rel(fit["ll"], ref["ll"])
        if fit["forecasts"] and ref["forecasts"]:
            dfc = max((rel(a, b) for a, b in zip(fit["forecasts"], ref["forecasts"]) if not math.isnan(rel(a, b))),
                      default=math.nan)
        groups = ["all", "changed" if flags else "converged" if ref["converged"] == fit["converged"] == "true" else None]
        for g in filter(None, groups):
            for k, v in (("dlog", dlog), ("dll", dll), ("dfc", dfc)):
                if not math.isnan(v):
                    s[g][k] = max(s[g][k], v)
        print(f"{base} {variant}: converged {ref['converged']} -> {fit['converged']}, at_bound {ref['at_bound'] or '-'} -> "
              f"{fit['at_bound'] or '-'}; |d ln parameter| {dlog:.3g}; relative d log likelihood {dll:.3g}; "
              f"largest relative forecast difference {dfc:.3g}")
    print()
    for (model, variant), s in sorted(summary.items()):
        print(f"{model} {variant}: {s['bases']} bases, {s['bits']} equal by bits, {s['flags']} change converged or at_bound")
        for g in ("all", "converged", "changed"):
            z = s[g]
            print(f"    {g}: largest |d ln parameter| {z['dlog']:.3g}, relative d log likelihood {z['dll']:.3g}, "
                  f"relative forecast difference {z['dfc']:.3g}")


if __name__ == "__main__":
    main()
