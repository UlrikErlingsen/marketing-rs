# SPDX-License-Identifier: MIT OR Apache-2.0
"""Forty synthetic BG/NBD customer bases for tests/fixtures/bgnbd_customer_bases.

Each base is simulated from the model of Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model,
Marketing Science 24(2), 275-284: a customer starts on a random day, buys after exponential gaps with a
gamma-distributed rate, and after each purchase drops out with a beta-distributed probability. Times are in weeks
and purchase days are whole days. Each base also has a 13-week holdout: the calibration histories up to 91 days
before the end and the purchases inside those 91 days.

- "loyal" bases l00 to l15 (seed 31337) have almost no dropout, p ~ Beta(a, b) with a in [0.01, 0.5] and
  b in [50, 2000]. Their fits tend to the corner of the fit box, a near e^-12 and b near e^16.
- "mixed" bases m00 to m23 (seed 4711) draw r, alpha, a and b over ordinary ranges.

With --regular it writes the "regular" bases r00 to r11 (seed 20261119) instead. Their customers do not follow the
model's purchase process: each base has a common gap between purchases, drawn from 1 to 8 weeks; each customer buys
at a gap within 15 % of it, and each actual gap is that customer's gap times a factor within 10 % of one. After each
purchase a customer drops out with a beta-distributed probability, as in the model, with ordinary shapes. Fits of
such bases end with a very large r and alpha near the upper bound of the fit box.

usage: python3 tools/reference/bgnbd_customer_bases/generate.py --output NEW_FILE
       python3 tools/reference/bgnbd_customer_bases/generate.py --regular --output NEW_FILE
Writes the bases; it refuses an existing output. It needs numpy. tools/reference/bgnbd_customer_bases/record.py
records the outcomes and seals the folder.
"""
import argparse
import json
from pathlib import Path

import numpy as np

KINDS = (
    # name, seed, bases, customers per base (low, high exclusive)
    ('loyal', 31337, 16, (80, 400)),
    ('mixed', 4711, 24, (80, 300)),
)
REGULAR = ('regular', 20261119, 12, (150, 400))
HOLDOUT_DAYS = 91


def parameters(rng, kind):
    if kind == 'loyal':
        r, alpha = rng.uniform(0.2, 3), rng.uniform(2, 40)
        a, b = np.exp(rng.uniform(np.log(0.01), np.log(0.5))), np.exp(rng.uniform(np.log(50), np.log(2000)))
    else:
        r, alpha = rng.uniform(0.1, 4), rng.uniform(1, 60)
        a, b = np.exp(rng.uniform(np.log(0.3), np.log(8))), np.exp(rng.uniform(np.log(0.5), np.log(25)))
    return r, alpha, a, b


def customer(rng, r, alpha, a, b, end):
    """Purchase days of one customer who starts on a uniform day before the end."""
    start = int(rng.integers(0, end - 7))
    rate, dropout = rng.gamma(r, 1 / alpha), rng.beta(a, b)
    t, days = 0., set()
    while True:
        t += rng.exponential(1 / rate) if rate > 0 else 1e18
        day = start + int(round(t * 7))
        if day > end:
            break
        if day > start:
            days.add(day)
        if rng.random() < dropout:
            break
    return start, sorted(days)


def regular_customer(rng, gap, a, b, end):
    """Purchase days of one customer who buys at near-equal gaps, starting on a uniform day before the end."""
    start = int(rng.integers(0, end - 7))
    own, dropout = gap * rng.uniform(0.85, 1.15), rng.beta(a, b)
    t, days = 0., set()
    while True:
        t += own * rng.uniform(0.9, 1.1)
        day = start + int(round(t * 7))
        if day > end:
            break
        if day > start:
            days.add(day)
        if rng.random() < dropout:
            break
    return start, sorted(days)


def bases(kind, seed, count, sizes):
    rng = np.random.default_rng(seed)
    out = []
    for d in range(count):
        if kind == 'regular':
            gap = rng.uniform(1, 8)
            a, b = np.exp(rng.uniform(np.log(0.3), np.log(3))), np.exp(rng.uniform(np.log(2), np.log(30)))
            generating = [gap, a, b]
        else:
            r, alpha, a, b = parameters(rng, kind)
            generating = [r, alpha, a, b]
        n = int(rng.integers(*sizes))
        end = 7 * int(rng.integers(40, 160))
        histories, calibration, actual = [], [], []
        for _ in range(n):
            if kind == 'regular':
                start, days = regular_customer(rng, gap, a, b, end)
            else:
                start, days = customer(rng, r, alpha, a, b, end)
            x = len(days)
            histories.append([x, (days[-1] - start) / 7 if x else 0., (end - start) / 7])
            cut = end - HOLDOUT_DAYS
            if start <= cut - 1:
                before = [q for q in days if q <= cut]
                calibration.append([len(before), (before[-1] - start) / 7 if before else 0., (cut - start) / 7])
                actual.append(sum(1 for q in days if cut < q <= end))
        out.append({'name': f'{kind[0]}{d:02d}', 'gen': generating, 'histories': histories,
                    'cal': calibration, 'actual': actual})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--regular', action='store_true', help='write the regular-buyer bases only')
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f'refusing to overwrite {args.output}')
    kinds = (REGULAR,) if args.regular else KINDS
    everything = [base for kind, seed, count, sizes in kinds for base in bases(kind, seed, count, sizes)]
    args.output.write_text(json.dumps(everything) + '\n')
    print(json.dumps({'bases': len(everything), 'customers': sum(len(b['histories']) for b in everything),
                      'numpy': np.__version__}))


if __name__ == '__main__':
    main()
