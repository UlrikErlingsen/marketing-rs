# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer keys for tests/fixtures/bgnbd_accuracy_preservation, bgnbd_earlier_errors and bgnbd_routes.

The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098. Every input is read as its exact binary64 value. With u = t/(alpha+T),
z = u/(1+u), k = r+x, q = a-1 and c = q+b+x, the conditional mean comes from two forms of equation 10 that must
agree to 1e-70:

  direct: c/q * (1 - (1+u)^-k * 2F1(k, b+x; c; z))
  transformed (Euler): c/q * (1 - (1+u)^-q * 2F1(q+b-r, q; c; z))

At q = 0 both use their limit, the derivative in q. Where u*max(k,1) < 0.2 a third route checks the key: the
alternating posterior series k u - (k)_2 u^2 E[p]/2 + ..., summed until a term falls below 10^(15-precision)
of the first. Where r = a, b = 1 and x = 0 a fourth checks it: the elementary a/(a-1) (1 - (1+u)^-(a-1)).
No library output enters a key.

usage: python3 tools/reference/bgnbd_posterior_keys/generate.py --key earlier_errors --precision 120 --output NEW
       python3 tools/reference/bgnbd_posterior_keys/generate.py --key earlier_errors --seal
--key is accuracy_preservation, earlier_errors or routes. Generate at two precisions of at least 100 digits into new
files, compare them, and copy the agreed file into place by hand. Neither mode replaces an existing file.
"""
import argparse
import json
import sys
from pathlib import Path

import mpmath as mp

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bgnbd_keys_common import REPOSITORY, exact, refuse, seal  # noqa: E402

KEYS = ('accuracy_preservation', 'earlier_errors', 'routes')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--key', choices=KEYS, required=True)
    parser.add_argument('--precision', type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    root = REPOSITORY / 'tests' / 'fixtures' / f'bgnbd_{args.key}'
    if args.seal:
        seal(root, __file__)
        return
    if args.precision is None or args.precision < 100 or args.output is None:
        raise SystemExit('give --precision of at least 100 and a new --output path')
    refuse(args.output)
    mp.mp.dps = args.precision
    out = []
    for row in json.loads((root / 'inputs.json').read_text()):
        p, h = row['parameters'], row['history']
        r, alpha, a, b = (exact(mp, p[k]) for k in ('r', 'alpha', 'a', 'b'))
        x = h['x']
        k = r + x
        u = exact(mp, row['horizon']) / (alpha + exact(mp, h['t']))
        z = u / (1 + u)
        q = a - 1
        c = q + b + x
        if q:
            direct = c / q * (1 - (1 + u) ** (-k) * mp.hyp2f1(k, b + x, c, z))
            transformed = c / q * (1 - (1 + u) ** (-q) * mp.hyp2f1(q + b - r, q, c, z))
        else:
            direct = -(b + x) * mp.diff(lambda v: (1 + u) ** (-k) * mp.hyp2f1(k, b + x, b + x + v, z), 0)
            transformed = -(b + x) * mp.diff(lambda v: (1 + u) ** (-v) * mp.hyp2f1(v + b - r, v, v + b + x, z), 0)
        assert abs((direct - transformed) / direct) < mp.mpf('1e-70'), row['id']
        if u * max(k, 1) < mp.mpf('.2'):
            term = k * u
            terms = [term]
            for n in range(1, 2000):
                term *= -u * (k + n) / (n + 1) * (a + n - 1) / (a + b + x + n - 1)
                terms.append(term)
                if abs(term) < abs(terms[0]) * mp.mpf(10) ** (-args.precision + 15):
                    break
            assert abs((mp.fsum(terms) - direct) / direct) < mp.mpf('1e-70'), row['id']
        if r == a and b == 1 and x == 0:
            elementary = a / (a - 1) * -mp.expm1(-(a - 1) * mp.log1p(u))
            assert abs((elementary - direct) / direct) < mp.mpf('1e-70')
        alive = mp.mpf(1) if x == 0 else 1 / (1 + a / (b + x - 1) * ((alpha + exact(mp, h['t'])) / (alpha + exact(mp, h['tx']))) ** k)
        out.append(dict(id=row['id'], probability_active=float(alive), expected_if_active=float(direct),
                        expected_purchases=float(alive * direct)))
    args.output.write_text(json.dumps(out, indent=2) + '\n')
    print('references', len(out), 'precision', args.precision)


if __name__ == '__main__':
    main()
