# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer key for tests/fixtures/bgnbd_equal_recency: the probability of being active when tx = T.

In the BG/NBD model of Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science
24(2), 275-284, DOI 10.1287/mksc.1040.0098, the probability of being active is
1/(1 + a/(b+x-1) ((alpha+T)/(alpha+tx))^(r+x)) for x > 0. At tx = T the ratio is exactly one, so the probability
is (b+x-1)/(b+x-1+a). This generator computes it as an exact rational number from the binary64 inputs and prints
it at 160 and 220 significant digits, which must agree to the 100 digits kept. It uses only the Python standard
library. Each case is stored as the bits of its binary64 inputs and appears at horizons 0.5 and 6.

usage: python3 tools/reference/bgnbd_equal_recency/generate.py --output NEW_FILE
       python3 tools/reference/bgnbd_equal_recency/generate.py --seal
Neither mode replaces an existing file; generate into a new file and compare it with expected.json.
"""
import argparse
import json
import struct
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bgnbd_keys_common import REPOSITORY, refuse, seal  # noqa: E402

ROOT = REPOSITORY / 'tests' / 'fixtures' / 'bgnbd_equal_recency'
CASES = [
    ({'r': 1.2953023203390375, 'alpha': .5521200653506673, 'a': .9128397512167964, 'b': 32.16781776738801},
     {'x': 225, 'tx': 74.85714285714286, 't': 74.85714285714286, 'weight': 1.}),
    ({'r': .8, 'alpha': 7.5, 'a': 1.4, 'b': 3.2}, {'x': 3, 'tx': 8., 't': 8., 'weight': 1.}),
    ({'r': 20., 'alpha': 20., 'a': 1.5, 'b': .6}, {'x': 3, 'tx': 30., 't': 30., 'weight': 1.}),
    ({'r': .2, 'alpha': 2., 'a': .7, 'b': .3}, {'x': 1, 'tx': 3., 't': 3., 'weight': 1.}),
]


def bits(v):
    return struct.unpack('>Q', struct.pack('>d', v))[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if args.seal:
        seal(ROOT, __file__)
        return
    if args.output is None:
        raise SystemExit('give a new --output path')
    refuse(args.output)
    cases = []
    for i, (p, h) in enumerate(CASES):
        posterior = Fraction(p['b']) + h['x'] - 1
        truth = posterior / (posterior + Fraction(p['a']))
        answers = []
        for precision in [160, 220]:
            with localcontext() as context:
                context.prec = precision
                answers.append(format(Decimal(truth.numerator) / Decimal(truth.denominator), '.100g'))
        assert answers[0] == answers[1]
        for horizon in [.5, 6.]:
            cases.append(dict(id=f'equal_recency_{i}_{horizon}', parameters_bits={k: bits(v) for k, v in p.items()},
                              history_bits={k: (v if k == 'x' else bits(v)) for k, v in h.items()},
                              horizon_bits=bits(horizon), active=answers[0]))
    args.output.write_text(json.dumps(cases, indent=2) + '\n')


if __name__ == '__main__':
    main()
