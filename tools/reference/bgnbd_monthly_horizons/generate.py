# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer keys for tests/fixtures/bgnbd_monthly_horizons: thirteen BG/NBD forecasts at long horizons.

The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098. Every input is read as its exact binary64 value. With u = t/(alpha+T),
z = u/(1+u), k = r+x, q = a-1 and c = q+b+x, the conditional mean comes from two routes that must agree to 1e-90:

  equation 10: c/q * (1 - (1+u)^-k * 2F1(k, b+x; c; z))
  posterior integral: the integral over v in [0, 1] of v^(a-2) (1-v)^(b+x-1) (1 - (1+u v)^-k) / B(a, b+x),
  split at 1/(k u) times 0.1, 1 and 10, and at 0.01, 0.1 and 0.5.

The probability of being active is 1/(1 + a/(b+x-1) ((alpha+T)/(alpha+tx))^(r+x)). Each value is printed to 95
digits. The keys are computed at two precisions, which must give identical bytes. No library output enters a key.

usage: python3 tools/reference/bgnbd_monthly_horizons/generate.py --precision 120 --precision 180 --output NEW
       python3 tools/reference/bgnbd_monthly_horizons/generate.py --seal
Neither mode replaces an existing file; generate into a new file and compare it with expected.json.
"""
import argparse
import json
import sys
from pathlib import Path

import mpmath as m

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bgnbd_keys_common import REPOSITORY, exact, refuse, seal  # noqa: E402

ROOT = REPOSITORY / 'tests' / 'fixtures' / 'bgnbd_monthly_horizons'


def keys(rows, dps):
    m.mp.dps = dps
    out = []
    for row in rows:
        p, h = row['parameters'], row['history']
        r, al, a, b = (exact(m, p[k]) for k in ('r', 'alpha', 'a', 'b'))
        x = h['x']
        k = r + x
        u = exact(m, row['horizon']) / (al + exact(m, h['t']))
        q = a - 1
        c = q + b + x
        z = u / (1 + u)
        analytic = c / q * (1 - (1 + u) ** (-k) * m.hyp2f1(k, b + x, c, z))

        def fun(v):
            if not v:
                return m.mpf(0)
            return v ** (a - 2) * (1 - v) ** (b + x - 1) * (-m.expm1(-k * m.log1p(u * v))) / m.beta(a, b + x)

        scale = 1 / (k * u)
        points = sorted(set([m.mpf(0), scale / 10, scale, scale * 10, m.mpf('.01'), m.mpf('.1'), m.mpf('.5'),
                             m.mpf(1)]))
        points = [v for v in points if 0 <= v <= 1]
        integral = m.quad(fun, points)
        assert abs(integral / analytic - 1) < m.mpf('1e-90'), (row['id'], m.nstr(integral / analytic - 1))
        active = 1 / (1 + a / (b + x - 1) * ((al + exact(m, h['t'])) / (al + exact(m, h['tx']))) ** k)
        out.append(dict(id=row['id'], conditional=m.nstr(analytic, 95), active=m.nstr(active, 95),
                        unconditional=m.nstr(analytic * active, 95), integral=m.nstr(integral, 95)))
    return json.dumps(out, indent=2) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--precision', type=int, action='append')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if args.seal:
        seal(ROOT, __file__)
        return
    if not args.precision or len(args.precision) != 2 or min(args.precision) < 100 or args.output is None:
        raise SystemExit('give --precision twice, each at least 100, and a new --output path')
    refuse(args.output)
    rows = json.loads((ROOT / 'inputs.json').read_text())
    first, second = (keys(rows, dps) for dps in args.precision)
    if first != second:
        raise SystemExit('the two precisions disagree')
    args.output.write_text(first)
    print('keys', len(rows), 'precisions', args.precision)


if __name__ == '__main__':
    main()
