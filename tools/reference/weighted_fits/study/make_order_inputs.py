# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Write small weighted customer bases in several row orders, for the row-order run of the weighted-fit study.

Each base is simulated from the model it is fitted with: n customers, one row each, with an integer weight from 1
to 7 drawn per row (the first two rows get 1 and 7). Every base is written in four variants:

- `weighted`: the rows as drawn;
- `reverse`: the same rows in reverse order;
- `shuffle`: the same rows in an order drawn from the same seed;
- `copies`: every row repeated as many times as its weight, each copy with weight one.

The bases: for each model, three regimes (ordinary, low dropout, short histories) at 100, 200, 400 and 800
customers, 12 bases per model with seeds 20261170 + 100 m + 10 g + i (model m, regime g, size i); and four more
BG/NBD low-dropout bases of 100 customers with seeds 20261184 to 20261187. BG/NBD times are continuous, in periods
of 15 to 40 (4 to 12 for short histories). BG/BB bases have 8 to 20 opportunities (3 to 8 for short histories).

The simulation uses Python's random module, whose gamma, beta and exponential draws call the platform's log and exp,
so another machine can draw other rows. The output has the format of `make_inputs.py`; README.md records the
SHA-256 of the file that the recorded run used.

    python3 tools/reference/weighted_fits/study/make_order_inputs.py OUTPUT
"""
import random
import sys

REGIMES = {
    "bgnbd": (("ordinary", (0.8, 5, 1.5, 4), (15, 40)),
              ("low_dropout", (1.2, 8, 0.25, 8), (15, 40)),
              ("short", (0.65, 7, 1.3, 3), (4, 12))),
    "bgbb": (("ordinary", (1.8, 4, 1.2, 7), (8, 20)),
             ("low_dropout", (2.5, 5, 0.2, 9), (8, 20)),
             ("short", (1.4, 5, 1.4, 5), (3, 8))),
}
SIZES = (100, 200, 400, 800)


def bgnbd_customer(rng, p, window):
    """(x, tx, T): purchases at exponential gaps, each followed by a dropout with probability drawn per customer."""
    r, alpha, a, b = p
    t = rng.randint(*window)
    rate = rng.gammavariate(r, 1 / alpha)
    dropout = rng.betavariate(a, b)
    x, last, age = 0, 0.0, rng.expovariate(rate)
    while age <= t:
        x += 1
        last = age
        if rng.random() < dropout:
            break
        age += rng.expovariate(rate)
    return x, last, t


def bgbb_customer(rng, p, window):
    """(n, tx, x): at each opportunity the customer drops out first, then buys with the drawn probability."""
    alpha, beta, gamma, delta = p
    n = rng.randint(*window)
    buy = rng.betavariate(alpha, beta)
    dropout = rng.betavariate(gamma, delta)
    x = tx = 0
    for j in range(1, n + 1):
        if rng.random() < dropout:
            break
        if rng.random() < buy:
            x += 1
            tx = j
    return n, tx, x


CUSTOMER = {"bgnbd": bgnbd_customer, "bgbb": bgbb_customer}


def base(model, params, window, seed, n):
    rng = random.Random(seed)
    histories = [CUSTOMER[model](rng, params, window) for _ in range(n)]
    weights = [rng.randint(1, 7) for _ in histories]
    weights[:2] = (1, 7)
    rows = [(*h, w) for h, w in zip(histories, weights)]
    order = list(range(n))
    rng.shuffle(order)
    return rows, order


def bases():
    for m, model in enumerate(("bgnbd", "bgbb")):
        for g, (regime, params, window) in enumerate(REGIMES[model]):
            for i, n in enumerate(SIZES):
                seed = 20261170 + 100 * m + 10 * g + i
                yield model, f"{model}-{regime}-{seed}", base(model, params, window, seed, n)
    regime, params, window = REGIMES["bgnbd"][1]
    for seed in range(20261184, 20261188):
        yield "bgnbd", f"bgnbd-{regime}-{seed}", base("bgnbd", params, window, seed, 100)


def main():
    with open(sys.argv[1], "w") as out:
        out.write("model\tbase\tv1\tv2\tv3\tweight\n")
        for model, name, (rows, order) in bases():
            variants = {
                "weighted": rows,
                "reverse": rows[::-1],
                "shuffle": [rows[i] for i in order],
                "copies": [(*r[:3], 1) for r in rows for _ in range(r[3])],
            }
            for variant, vrows in variants.items():
                for r in vrows:
                    out.write(f"{model}\t{name}/{variant}\t" + "\t".join(repr(float(v)) for v in r) + "\n")


if __name__ == "__main__":
    main()
