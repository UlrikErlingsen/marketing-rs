# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer keys for tests/fixtures/bgnbd_boundary_fits: BG/NBD forecasts at fits on the edges of the fit box.

The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD
Model, Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098; the conditional mean is its equation 10
(p. 279). Every input is read as its exact binary64 value. The conditional mean comes from two routes that must
agree to 1e-30:

  equation 10: (a+b+x-1)/(a-1) * [1 - ((alpha+T)/(alpha+T+t))^(r+x) * 2F1(r+x, b+x; a+b+x-1; t/(alpha+T+t))]
  posterior mixture: given active, lambda ~ Gamma(r+x, alpha+T) and p ~ Beta(a, b+x) independently (derived here:
  given that the customer is active, the likelihood factorises as lambda^x e^(-lambda T) (1-p)^x, so the gamma
  prior on lambda updates to Gamma(r+x, alpha+T) and the beta prior on p to Beta(a, b+x)), with
  E[Y(t) | lambda, p] = (1 - exp(-lambda p t))/p. The gamma mixture is (1+p u)^-(r+x) with u = t/(alpha+T), and
  the beta mixture is integrated numerically. Each half of [0, 1] is mapped to [ln 2, inf) by p = e^-y or
  1-p = e^-y, which removes the endpoint powers of the density, with breakpoints around its mode.

The probability of being active is the reciprocal of the denominator of equation 10,
1/(1 + [x>0] a/(b+x-1) ((alpha+T)/(alpha+tx))^(r+x)), also written as exp(-log1p(exp(D))) with D its log odds,
D = ln a - ln(b+x-1) + (r+x) log1p((T-tx)/(alpha+tx)); both forms must agree to 1e-30. At horizon zero the
conditional mean is zero. No library output enters a key.

usage: python3 tools/reference/bgnbd_boundary_fits/generate.py --precision 110 --output /some/new/file.json
       python3 tools/reference/bgnbd_boundary_fits/generate.py --seal   (writes manifest.json; refuses if it exists)
The generator refuses to write to an existing path, so expected.json is never replaced. Generate into a new file
at two precisions of at least 100 digits, compare, and copy the agreed file into place by hand.
"""
import argparse
import json
import sys
from pathlib import Path

import mpmath as mp

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bgnbd_keys_common import REPOSITORY, exact, refuse, seal  # noqa: E402

ROOT = REPOSITORY / 'tests' / 'fixtures' / 'bgnbd_boundary_fits'


def equation_10(r, alpha, a, b, x, T, t):
    k = r + x
    z = t / (alpha + T + t)
    c = a + b + x - 1
    return c / (a - 1) * (1 - (1 - z) ** k * mp.hyp2f1(k, b + x, c, z))


def mixture(r, alpha, a, b, x, T, t):
    k = r + x
    u = t / (alpha + T)
    beta = b + x

    # The integrand is g(p) - k u, which vanishes like p at p = 0, and k u is added back: the same expectation, but
    # without the slowly decaying constant part when a is tiny.
    def g(p):
        if p == 0:
            return mp.mpf(0)
        return -mp.expm1(-k * mp.log1p(p * u)) / p - k * u

    mode = a / (a + beta - 1) if a + beta > 1 else mp.mpf(1) / 2
    sd = mp.sqrt(a * beta) / (a + beta) ** mp.mpf(1.5)
    near = [mode + j * sd for j in range(-40, 41, 2)]

    def points(scale, lower):
        base = [mp.log(2), 1, 10, 100, 1 / scale, 10 / scale, 100 / scale]
        for q in near:
            if 0 < q < 1:
                base.append(-mp.log(q) if lower else -mp.log(1 - q))
        return sorted(set(q for q in base if q >= mp.log(2))) + [mp.inf]

    low = mp.quad(lambda y: g(mp.exp(-y)) * (-mp.expm1(-y)) ** (beta - 1) * mp.exp(-a * y), points(a, True))
    high = mp.quad(lambda y: g(-mp.expm1(-y)) * (-mp.expm1(-y)) ** (a - 1) * mp.exp(-beta * y), points(beta, False))
    return k * u + (low + high) / mp.beta(a, beta)


def active(r, alpha, a, b, x, tx, T):
    if x == 0:
        return mp.mpf(1), mp.mpf(1)
    direct = 1 / (1 + a / (b + (x - 1)) * ((alpha + T) / (alpha + tx)) ** (r + x))
    odds = mp.log(a) - mp.log(b + (x - 1)) + (r + x) * mp.log1p((T - tx) / (alpha + tx))
    return direct, mp.exp(-mp.log1p(mp.exp(odds)))


def keys(case, precision):
    p, h = case['parameters'], case['history']
    r, alpha, a, b = (exact(mp, p[k]) for k in ('r', 'alpha', 'a', 'b'))
    x = int(h['x'])
    tx, T, t = exact(mp, h['tx']), exact(mp, h['t']), exact(mp, case['horizon'])
    with mp.workdps(precision):
        one, two = active(r, alpha, a, b, x, tx, T)
        forms = abs(one - two) / abs(one)
        if t == 0:
            first, routes = mp.mpf(0), mp.mpf(0)
        else:
            first, second = equation_10(r, alpha, a, b, x, T, t), mixture(r, alpha, a, b, x, T, t)
            routes = abs(first - second) / abs(first)
        limit = mp.mpf(10) ** -30
        assert routes < limit and forms < limit, (case['id'], routes, forms)
        return {
            'id': case['id'],
            'probability_active': mp.nstr(one, 40, min_fixed=1, max_fixed=0),
            'expected_if_active': mp.nstr(first, 40, min_fixed=1, max_fixed=0),
            'expected_purchases': mp.nstr(one * first, 40, min_fixed=1, max_fixed=0),
        }, routes, forms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--precision', type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if args.seal:
        seal(ROOT, __file__)
        return
    if args.precision is None or args.precision < 100 or args.output is None:
        raise SystemExit('give --precision of at least 100 and a new --output path')
    refuse(args.output)
    cases = json.loads((ROOT / 'inputs.json').read_text())
    rows, worst_routes, worst_forms = [], mp.mpf(0), mp.mpf(0)
    for case in cases:
        row, routes, forms = keys(case, args.precision)
        rows.append(row)
        worst_routes, worst_forms = max(worst_routes, routes), max(worst_forms, forms)
    args.output.write_text(json.dumps(rows, indent=2) + '\n')
    print(json.dumps({'precision': args.precision, 'cases': len(rows),
                      'largest_route_difference': mp.nstr(worst_routes, 6),
                      'largest_active_form_difference': mp.nstr(worst_forms, 6)}))


if __name__ == '__main__':
    main()
