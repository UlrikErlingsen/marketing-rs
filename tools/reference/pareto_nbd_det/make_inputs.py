#!/usr/bin/env python3
"""Write the synthetic inputs of the Pareto/NBD discounted-expected-transactions key.

Usage: python3 -B make_inputs.py OUTPUT.json

The fixed cases are a deterministic grid over the dropout shape s, the relation of alpha to beta, the history
(x, t_x, T) and the discount rate delta, plus cases at the edges of the range the crate admits. No answer is computed
here: each grid cell takes the first two discount rates, in a fixed order, for which the closed form at 30 digits gives
a normal binary64 value with a margin of 2^100 on both sides; that check only selects inputs.
"""

import json
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402  (route functions only, to select inputs)

SHAPES_S = [1e-8, 0.05, 0.5, 0.999, 1.0, 1.001, 1.5, 3.0, 20.0, 500.0]
SHAPES_R = [0.3, 1.2, 8.0]
# (label, alpha, beta): alpha below, equal to, a hair above and above beta.
RATES = [("alpha_below_beta", 2.0, 11.0), ("alpha_equal_beta", 6.0, 6.0), ("alpha_near_beta", 6.0 * (1 + 2.0**-30), 6.0),
         ("alpha_above_beta", 14.0, 3.0)]
# (label, x, t_x, T): no repeat, inside, at T, many repeats.
HISTORIES = [("no_repeat", 0, 0.0, 30.0), ("one_inside", 1, 7.5, 30.0), ("five_at_T", 5, 52.0, 52.0),
             ("fifty_inside", 50, 20.0, 39.0), ("many_inside", 2000, 38.0, 39.0)]
DELTAS = [1e-8, 0.0953101798043249, 2.5, 1e3]  # tiny, ln(1.1), large, very large


def representable(r, alpha, s, beta, x, tx, T, d):
    with mp.workdps(30):
        value = generate.route_closed({"r": r, "alpha": alpha, "s": s, "beta": beta, "x": x, "tx": tx, "t": T, "delta": d})
    return mp.mpf(2) ** -922 <= value <= mp.mpf(2) ** 923


def fixed():
    cases = []
    k = 0
    for i, s in enumerate(SHAPES_S):
        for j, (rate_label, alpha, beta) in enumerate(RATES):
            for m, (history_label, x, tx, T) in enumerate(HISTORIES):
                r = SHAPES_R[(i + j + m) % len(SHAPES_R)]
                if r + x + s > 1e4:
                    continue
                order = [DELTAS[(i + m + q) % len(DELTAS)] for q in (0, 2, 1, 3)]
                chosen = [d for d in order if representable(r, alpha, s, beta, x, tx, T, d)][:2]
                for d in chosen:
                    cases.append({"id": f"f{k:03d}", "kind": f"s={s} {rate_label} {history_label}", "r": r, "alpha": alpha,
                                  "s": s, "beta": beta, "x": x, "tx": tx, "t": T, "delta": d})
                    k += 1
    edges = [
        # z = delta * (beta + T) at the edges of the shared function's range; beta + T = 2 exactly.
        ("z_at_smallest", 1.2, 3.0, 0.7, 1.0, 1, 0.5, 1.0, 2.0**-1001),
        ("z_at_largest", 1.2, 3.0, 0.7, 1.0, 1, 0.5, 1.0, 2.0**999),
        ("z_smallest_s_above_one", 1.2, 3.0, 4.0, 1.0, 1, 0.5, 1.0, 2.0**-1001),
        # r + x + s at the module's limit of 10000.
        ("count_at_limit", 5.0, 2.0, 4.0, 3.0, 9991, 38.0, 39.0, 0.1),
        # the smallest supported shapes.
        ("smallest_r", 1e-8, 2.0, 0.8, 3.0, 2, 10.0, 20.0, 0.1),
        ("smallest_s", 0.9, 2.0, 1e-8, 3.0, 2, 10.0, 20.0, 0.1),
        # time ratios near the module's 1e-150 limit after scaling by max(alpha, beta, T).
        ("tiny_alpha", 1.5, 1e-140, 0.6, 2.0, 3, 5.0, 9.0, 0.2),
        ("tiny_beta", 1.5, 2.0, 0.6, 1e-140, 3, 5.0, 9.0, 0.2),
        ("tiny_times", 1.5, 2.0, 0.6, 3.0, 3, 5e-141, 9e-141, 0.2),
        ("huge_times", 1.5, 1e140, 0.6, 3e140, 3, 5e140, 9e140, 1e-141),
        # t_x just below T, and an observation much longer than both rate parameters.
        ("tx_just_below_T", 0.7, 5.0, 1.3, 8.0, 4, 30.0 * (1 - 2.0**-40), 30.0, 0.05),
        ("long_observation", 0.7, 0.01, 1.3, 0.02, 4, 900.0, 1000.0, 0.05),
        # t_x within a few units in the last place of T, where the rounding of the scaled times dominates the
        # error of the likelihood ratio; and t_x one unit below T = 1 with alpha = 3, where the scaled times
        # round to the same number.
        ("narrow_width", float.fromhex("0x1.3b19ab24c43bdp+6"), float.fromhex("0x1.7652020845c49p-12"),
         float.fromhex("0x1.d79b38245db06p+9"), float.fromhex("0x1.7653785a47ccdp-12"), 8977,
         float.fromhex("0x1.57f561e46c42bp-2"), float.fromhex("0x1.57f561e46c42ep-2"), float.fromhex("0x1.32147145ab75dp-4")),
        ("scaled_times_equal", 1e-8, 3.0, 9998.0, 1e-6, 1, 1 - 2.0**-53, 1.0, 0.5),
    ]
    for label, r, alpha, s, beta, x, tx, T, d in edges:
        cases.append({"id": f"f{k:03d}", "kind": f"edge {label}", "r": r, "alpha": alpha, "s": s, "beta": beta, "x": x,
                      "tx": tx, "t": T, "delta": d})
        k += 1
    return cases


NAN, INF = "nan", "inf"
REFUSALS = [
    # parameters r, alpha, s, beta; history x, tx, t; delta; strings nan and inf denote nonfinite values
    ([1.0, 2.0, 1.0, 2.0], [1, 1.0, 2.0], 0.0, "zero discount rate"),
    ([1.0, 2.0, 1.0, 2.0], [1, 1.0, 2.0], -0.1, "negative discount rate"),
    ([1.0, 2.0, 1.0, 2.0], [1, 1.0, 2.0], NAN, "discount rate not a number"),
    ([1.0, 2.0, 1.0, 2.0], [1, 1.0, 2.0], INF, "infinite discount rate"),
    ([0.0, 2.0, 1.0, 2.0], [1, 1.0, 2.0], 0.1, "zero r"),
    ([1.0, 2.0, -1.0, 2.0], [1, 1.0, 2.0], 0.1, "negative s"),
    ([1.0, NAN, 1.0, 2.0], [1, 1.0, 2.0], 0.1, "alpha not a number"),
    ([1.0, 2.0, 1.0, INF], [1, 1.0, 2.0], 0.1, "infinite beta"),
    ([1.0, 2.0, 1.0, 2.0], [1, 3.0, 2.0], 0.1, "t_x after T"),
    ([1.0, 2.0, 1.0, 2.0], [0, 1.0, 2.0], 0.1, "no repeat with positive t_x"),
    ([1.0, 2.0, 1.0, 2.0], [1, 1.0, 0.0], 0.1, "zero T"),
    ([1e-9, 2.0, 1.0, 2.0], [1, 1.0, 2.0], 0.1, "r below the supported 1e-8"),
    ([5.0, 2.0, 6.0, 2.0], [9990, 1.0, 2.0], 0.1, "r + x + s above 10000"),
    ([1.0, 1e-160, 1.0, 2.0], [1, 1.0, 2.0], 0.1, "time ratio below 1e-150"),
    ([1.0, 2.0, 1.0, 1.0], [1, 0.5, 1.0], 2.0**-1003, "delta (beta + T) below 2^-1000"),
    ([1.0, 2.0, 1.0, 1.0], [1, 0.5, 1.0], 2.0**1000, "delta (beta + T) above 2^1000"),
    ([1.0, 2.0, 1.0, 1.0], [1, 0.5, 1.0], 1e-320, "subnormal delta, z below 2^-1000"),
]


def main():
    data = {
        "schema": "pareto-nbd-det-inputs-v1",
        "input_semantics": "Each JSON number denotes its binary64 value, read exactly. The strings nan and inf denote nonfinite values in refusal cases.",
        "fixed": fixed(),
        "refusals": [{"r": p[0], "alpha": p[1], "s": p[2], "beta": p[3], "x": h[0], "tx": h[1], "t": h[2], "delta": d, "reason": why}
                     for p, h, d, why in REFUSALS],
    }
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        out.write(json.dumps(data, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
