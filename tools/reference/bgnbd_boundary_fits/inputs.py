# SPDX-License-Identifier: MIT OR Apache-2.0
"""Inputs for tests/fixtures/bgnbd_boundary_fits: BG/NBD forecasts at fits on the edges of the fit box.

Four groups, every value an exact binary64 number:

- `alpha_bound_*`: the twelve regular-buyer bases r00 to r11 of tests/fixtures/bgnbd_customer_bases, with the
  parameters that this crate's fit returns for them (given in --fits). Those fits end with alpha near the upper
  bound of the fit box, e^16, and r from about 1e6 to 6e6. Per base, eight repeat customers: the five whose
  probability of being active loses the most digits in the arithmetic of `ln((alpha + T) / (alpha + tx))`, as
  this script measures it in binary64 against 60 digits, and three at evenly spaced positions in the base. Each at
  horizon zero and at 13 weeks (the five) or 52 weeks (the three).
- `corner_*`: the loyal bases l00, l13 and l15, whose fits end at the corner of the fit box, a near e^-12 and b near
  e^16. Ten customers each, at evenly spaced positions, at 13 weeks and at 36 months of 365.25/12/7 weeks.
- `small_b_x1_*`: one repeat purchase with b from 1e-17 to e^-12, at horizon zero and 13 weeks, for two values of a.
- `knife_edge_*`: forecasts whose candidate value lies within about 1e-5 of the 1e-9 allowance, given in --knife
  as JSON lines {"id", "p": [r, alpha, a, b], "h": [x, tx, T], "horizon"}.

The fitted parameters are in `fits.jsonl` beside this script: the parameters that this crate's `bgnbd::fit`
returned on macOS arm64 for the bases named, with their binary64 values written in full. The knife-edge inputs are
in `knife_edges.jsonl`: twelve near the corner of the fit box, found by scanning horizons in steps of 0.01 weeks at
the documented example's parameters and at the fits of l00, l13 and l15, and one from a pseudo-random sample; at
each of them the ordinary forecast without the midpoint of an undecided forecast refuses. The documented example's
parameters are a converged fit of a simulated customer base in which almost no customer drops out, not of a
published data set.

usage: python3 tools/reference/bgnbd_boundary_fits/inputs.py --fits tools/reference/bgnbd_boundary_fits/fits.jsonl \
           --knife tools/reference/bgnbd_boundary_fits/knife_edges.jsonl --output NEW_FILE
It refuses an existing output.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import mpmath as mp

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bgnbd_keys_common import REPOSITORY, exact, refuse  # noqa: E402

BASES = REPOSITORY / 'tests' / 'fixtures' / 'bgnbd_customer_bases'
MONTH = 365.25 / 12. / 7.


def binary64_active(r, alpha, a, b, x, tx, T):
    """The probability of being active in the binary64 operations of the earlier forecast."""
    log_factor = math.log(a) - math.log(b + x - 1.) + (r + x) * math.log((alpha + T) / (alpha + tx))
    if log_factor > 0.:
        e = math.exp(-log_factor)
        return e / (1. + e)
    return 1. / (1. + math.exp(log_factor))


def exact_active(r, alpha, a, b, x, tx, T):
    with mp.workdps(60):
        r, alpha, a, b, tx, T = (exact(mp, v) for v in (r, alpha, a, b, tx, T))
        return 1 / (1 + a / (b + (x - 1)) * ((alpha + T) / (alpha + tx)) ** (r + x))


def row(id_, p, h, horizon):
    return {'id': id_, 'parameters': dict(zip(('r', 'alpha', 'a', 'b'), p)),
            'history': {'x': int(h[0]), 'tx': h[1], 't': h[2], 'weight': 1.0}, 'horizon': horizon}


def spread(indices, count):
    return [indices[(2 * j + 1) * len(indices) // (2 * count)] for j in range(count)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fits', type=Path, required=True)
    parser.add_argument('--knife', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    refuse(args.output)
    fits = {d['name']: d['p'] for d in map(json.loads, args.fits.read_text().splitlines())}
    bases = {b['name']: b['histories'] for f in ('bases.json', 'regular_bases.json')
             for b in json.loads((BASES / f).read_text())}
    rows = []
    for k in range(12):
        name = f'r{k:02d}'
        p, histories = fits[name], bases[name]
        repeat = [i for i, h in enumerate(histories) if h[0] > 0]
        error = {i: abs(binary64_active(*p, *histories[i]) / exact_active(*p, *histories[i]) - 1) for i in repeat}
        worst = sorted(repeat, key=lambda i: (-error[i], i))[:5]
        even = [i for i in spread(repeat, 3) if i not in worst][:3]
        for i in worst + even:
            for horizon in (0.0, 13.0 if i in worst else 52.0):
                rows.append(row(f'alpha_bound_{name}_c{i}_h{horizon:g}', p, histories[i], horizon))
    for name in ('l00', 'l13', 'l15'):
        p, histories = fits[name], bases[name]
        for i in spread(list(range(len(histories))), 10):
            for horizon, label in ((13.0, '13w'), (36 * MONTH, 'month36')):
                rows.append(row(f'corner_{name}_c{i}_{label}', p, histories[i], horizon))
    # r = 0.243, alpha = 4.414 and a = 0.793 are three of the BG/NBD estimates for the CDNOW sample in Fader, Hardie
    # and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing
    # Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098, Table 2, p. 281 (the published article was read). b, a = 2.3,
    # the history [1, 20, 39] and the horizons were chosen for this key.
    for a in (0.793, 2.3):
        for b, label in ((1e-17, '1e-17'), (1e-12, '1e-12'), (1e-9, '1e-9'), (1e-8, '1e-8'), (1.48e-8, '1.48e-8'),
                       (1e-7, '1e-7'), (1e-6, '1e-6'), (math.exp(-12.), 'e^-12')):
            for horizon in (0.0, 13.0):
                rows.append(row(f'small_b_x1_a{a:g}_b{label}_h{horizon:g}', [0.243, 4.414, a, b], [1, 20.0, 39.0],
                                horizon))
    for d in map(json.loads, args.knife.read_text().splitlines()):
        rows.append(row(d['id'], d['p'], d['h'], d['horizon']))
    ids = [r['id'] for r in rows]
    assert len(ids) == len(set(ids))
    args.output.write_text(json.dumps(rows, indent=1) + '\n')
    print(json.dumps({'cases': len(rows)}))


if __name__ == '__main__':
    main()
