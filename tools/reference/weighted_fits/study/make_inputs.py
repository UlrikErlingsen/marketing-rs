# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Write the pooled customer bases of the weighted-fit study to inputs.tsv.

Each base is simulated from the model it is fitted with, and identical histories are pooled into one row whose
weight is their count. BG/NBD bases record times in whole weeks, in five cohorts of 26 to 104 weeks, so that customers share histories; BG/BB histories
are discrete already. A second family gives the distinct histories of some bases random integer counts from 1 to
1e6 or to 1e9, which no model draws but a caller can pass.

The simulation uses Python's random module, whose gamma and beta draws call the platform's log and exp, so a run on
another machine can give other rows. The file is not kept in the repository: README.md records the SHA-256 of the
file that the recorded study used, so that a rerun can tell whether it has the same rows. It reads no Rust output.

    python3 tools/reference/weighted_fits/study/make_inputs.py OUTPUT
"""
import random
import sys
from collections import Counter

# The first set was chosen near the BG/NBD estimates (0.243, 4.414, 0.793, 2.426)
# of Fader, Hardie and Lee (2005), Marketing Science 24(2), Table 2.
BGNBD_PARAMETERS = [  # r, alpha (weeks), a, b
    (0.25, 4.0, 0.8, 2.5), (0.5, 8.0, 1.0, 4.0), (1.0, 10.0, 0.6, 3.0), (2.0, 20.0, 1.5, 6.0),
    (0.4, 6.0, 0.3, 5.0), (1.5, 30.0, 2.0, 10.0), (0.8, 3.0, 0.5, 1.5), (3.0, 50.0, 1.0, 8.0),
]
# The first BG/BB set was chosen near the BG/BB estimates of Fader, Hardie and Shang (2010), Marketing Science 29(6),
# 1086-1108, Table 4, p. 1093 (1.204, 0.750, 0.657, 2.783; the published article was read); the other sets were chosen
# for this study.
BGBB_PARAMETERS = [  # alpha, beta, gamma, delta
    (1.2, 0.8, 0.7, 2.8), (0.5, 2.0, 1.0, 5.0), (2.0, 3.0, 0.4, 1.5), (0.8, 0.6, 1.5, 6.0),
    (3.0, 1.0, 0.6, 3.0), (0.3, 1.2, 0.9, 1.2), (1.0, 4.0, 2.0, 2.0), (0.7, 0.7, 0.3, 4.0),
]


def bgnbd_customer(rng, r, alpha, a, b, weeks):
    rate = rng.gammavariate(r, 1.0 / alpha)
    p = rng.betavariate(a, b)
    t, x, last = 0.0, 0, 0.0
    while True:
        t += rng.expovariate(rate) if rate > 0 else float("inf")
        if t > weeks:
            break
        x, last = x + 1, t
        if rng.random() < p:
            break
    tx = int(last) if x else 0
    return x, tx, weeks


def bgbb_customer(rng, alpha, beta, gamma, delta, n):
    p, theta = rng.betavariate(alpha, beta), rng.betavariate(gamma, delta)
    x = tx = 0
    for i in range(1, n + 1):
        if rng.random() < theta:
            break
        if rng.random() < p:
            x, tx = x + 1, i
    return n, tx, x


def main():
    out = []
    rng = random.Random(20261119)
    sizes = [1000, 10000, 100000, 1000000]
    for model, table in (("bgnbd", BGNBD_PARAMETERS), ("bgbb", BGBB_PARAMETERS)):
        for k, params in enumerate(table):
            for size in sizes:
                if size == 1000000 and k % 2:
                    continue
                counts = Counter()
                for _ in range(size):
                    if model == "bgnbd":
                        # five quarterly cohorts; a repeat purchase in the first week is recorded at week 1
                        weeks = rng.choice((26, 39, 52, 78, 104))
                        x, tx, t = bgnbd_customer(rng, *params, weeks)
                        if x and tx == 0:
                            tx = 1
                        counts[(x, tx, t)] += 1
                    else:
                        n = rng.randrange(6, 13)
                        counts[bgbb_customer(rng, *params, n)] += 1
                ident = f"{model}-p{k}-n{size}"
                for key in sorted(counts):
                    out.append((model, ident, *key, counts[key]))
                if size == 10000:
                    for top in (10**6, 10**9):
                        ident2 = f"{model}-p{k}-random-{top:.0e}".replace("+", "")
                        for key in sorted(counts):
                            out.append((model, ident2, *key, rng.randrange(1, top + 1)))
    with open(sys.argv[1], "w") as f:
        f.write("model\tid\tc1\tc2\tc3\tcount\n")
        for row in out:
            f.write("\t".join(str(v) for v in row) + "\n")


if __name__ == "__main__":
    main()
