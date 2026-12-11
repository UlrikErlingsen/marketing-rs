# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer keys for tests/fixtures/bgnbd_accuracy: zero-repeat BG/NBD forecasts at short and long horizons.

The model is Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2),
275-284, DOI 10.1287/mksc.1040.0098. Every input is read as its exact binary64 value. The conditional mean is
computed by two routes that must agree to 1e-40:

  posterior integral: E[(1 - (1 + p u)^-(r+x)) / p] over p ~ Beta(a, b+x), with u = t/(alpha+T). The posterior is
  derived here: given that the customer is active, the likelihood factorises as lambda^x e^(-lambda T) (1-p)^x, so
  the beta prior on p updates to Beta(a, b+x). The substitution
  s = v^m, p = 1 - exp(-s/(b+x)), with m = max(1, ceil(4/a)), removes the endpoint powers of the beta density.
  equation 10, in its Euler-transformed form: c/q * (1 - (1-z)^q * 2F1(q+b-r, q; c; z)), with q = a-1, c = q+b+x and
  z = t/(alpha+T+t); at q = 0 its limit, the derivative in q.

The key holds the integral; `analytic_expected_if_active` holds equation 10. No library output enters a key.

usage: python3 tools/reference/bgnbd_accuracy/generate.py --precision 110 --output NEW_FILE
       python3 tools/reference/bgnbd_accuracy/generate.py --seal
Generate at two precisions of at least 100 digits into new files, compare them, and copy the agreed file into
place by hand. Neither mode replaces an existing file.
"""
import argparse
import json
import sys
from pathlib import Path

import mpmath as mp

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bgnbd_keys_common import REPOSITORY, exact, refuse, seal  # noqa: E402

ROOT = REPOSITORY / 'tests' / 'fixtures' / 'bgnbd_accuracy'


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
    mp.mp.dps = args.precision
    cases = json.loads((ROOT / 'inputs.json').read_text())
    answers, worst = [], mp.mpf(0)
    for case in cases:
        p, h = case['parameters'], case['history']
        r, alpha, a, b = (exact(mp, p[k]) for k in ('r', 'alpha', 'a', 'b'))
        x = h['x']
        k = r + x
        B = alpha + exact(mp, h['t'])
        H = exact(mp, case['horizon'])
        u = H / B
        beta_b = b + x
        power = max(1, int(mp.ceil(4 / a)))

        def integrand(v):
            if not v:
                return mp.mpf(0)
            s = v ** power
            chance = -mp.expm1(-s / beta_b)
            kernel = -mp.expm1(-k * mp.log1p(chance * u)) / chance
            return kernel * chance ** (a - 1) * mp.exp(-s) / (beta_b * mp.beta(a, beta_b)) * power * v ** (power - 1)

        integral = mp.quad(integrand, [0, mp.mpf('.25'), mp.mpf('.5'), 1, 2, 10, mp.inf])
        z = H / (B + H)
        q = a - 1
        c = q + beta_b
        if q:
            analytic = c / q * (1 - (1 - z) ** q * mp.hyp2f1(q + b - r, q, c, z))
        else:
            analytic = -beta_b * mp.diff(
                lambda offset: (1 - z) ** offset * mp.hyp2f1(offset + b - r, offset, offset + beta_b, z), 0)
        difference = abs(integral - analytic) / abs(analytic)
        worst = max(worst, difference)
        assert difference < mp.mpf('1e-40'), (case['id'], difference)
        alive = mp.mpf(1) if not x else 1 / (1 + a / (b + x - 1) * (B / (alpha + exact(mp, h['tx']))) ** k)
        answers.append({'id': case['id'], 'probability_active': float(alive), 'expected_if_active': float(integral),
                        'expected_purchases': float(alive * integral), 'analytic_expected_if_active': float(analytic)})
    args.output.write_text(json.dumps(answers, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'precision': args.precision, 'cases': len(answers),
                      'max_relative_equation_difference': mp.nstr(worst, 12)}))


if __name__ == '__main__':
    main()
