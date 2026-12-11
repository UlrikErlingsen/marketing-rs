# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for tests/fixtures/pareto_nbd_sum_order: the Pareto/NBD log likelihood of one history at the limit
r + x + s = 10000, with the sum formed as (r + x) + s.

For the model, the crate cites Schmittlein, Morrison and Colombo (1987), "Counting Your Customers: Who-Are They and What Will
They Do Next?", Management Science 33(1), 1-24, DOI 10.1287/mnsc.33.1.1 (not opened). The likelihood of a history (x, tx, T) is
the one this crate evaluates, written out in tests/fixtures/pareto_nbd/EQUATIONS.md:

    log L = r ln(alpha) + s ln(beta) + ln Gamma(r + x) - ln Gamma(r) + ln(A + D),
    A = (alpha + T)^-(r + x) (beta + T)^-s,
    D = s * integral from tx to T of (alpha + u)^-(r + x) (beta + u)^-(s + 1) du.

The case has alpha = beta = 2, tx = 1, T = 2, x = 5000, r = 408.71631176196854 and s = 4591.2836882380325, where
(r + x) + s is 10000 exactly in binary64 and r + (x + s) rounds to 10000.000000000002. Two routes compute D, with
mpmath from the exact binary64 inputs:

1. closed form, derived here: with alpha = beta = a the integrand is (a + u)^-(v + 1) with v = r + x + s, so
   D = s / v * ((a + tx)^-v - (a + T)^-v); at 70 and at 95 digits;
2. numerical quadrature of the integral itself over 40 equal panels of [tx, T]; at 95 digits.

The three values must agree to 1e-60. The key keeps the 95-digit closed form to 60 significant digits and the
binary64 number nearest to it, found by exact rational comparison with its two neighbours.

usage: python3 tools/reference/pareto_nbd_sum_order/generate.py --output NEW_FILE
       python3 tools/reference/pareto_nbd_sum_order/generate.py --seal
Neither mode replaces an existing file; generate into a new file and compare it with expected.json. Needs mpmath
1.3.0.
"""
import argparse
import hashlib
import json
import math
import platform
import struct
import sys
from fractions import Fraction
from pathlib import Path

import mpmath as mp

sys.dont_write_bytecode = True
REPOSITORY = Path(__file__).resolve().parents[3]
ROOT = REPOSITORY / 'tests' / 'fixtures' / 'pareto_nbd_sum_order'
CASE = dict(r=408.71631176196854, alpha=2.0, s=4591.2836882380325, beta=2.0, x=5000, tx=1.0, t=2.0)


def bits(v):
    return struct.unpack('>Q', struct.pack('>d', v))[0]


def refuse(path):
    if Path(path).exists():
        raise SystemExit(f'refusing to overwrite {path}; write to a new path and compare')


def log_likelihood(digits, route):
    with mp.workdps(digits):
        r, a, s, b = (mp.mpf(CASE[k]) for k in ('r', 'alpha', 's', 'beta'))
        tx, t, x = mp.mpf(CASE['tx']), mp.mpf(CASE['t']), CASE['x']
        q = r + x
        big_a = mp.exp(-q * mp.log(a + t) - s * mp.log(b + t))
        if route == 'closed':
            assert a == b
            v = q + s
            d = s / v * ((a + tx) ** (-v) - (a + t) ** (-v))
        else:
            offset = -q * mp.log(a + tx) - (s + 1) * mp.log(b + tx)
            d = s * mp.exp(offset) * mp.quad(
                lambda u: mp.exp(-q * mp.log(a + u) - (s + 1) * mp.log(b + u) - offset), mp.linspace(tx, t, 41))
        return r * mp.log(a) + s * mp.log(b) + mp.loggamma(q) - mp.loggamma(r) + mp.log(big_a + d)


def nearest_binary64(value):
    """The binary64 number nearest to the mpf `value`, by exact rational comparison; ties are not accepted."""
    man, exp = mp.mpf(value).man_exp
    exact = Fraction(man) * (Fraction(2) ** exp)
    guess = float(exact)
    below, above = math.nextafter(guess, -math.inf), math.nextafter(guess, math.inf)
    distances = sorted((abs(Fraction(c) - exact), c) for c in (below, guess, above))
    assert distances[0][0] < distances[1][0], 'a tie between two binary64 numbers'
    return distances[0][1], float(distances[1][0] - distances[0][0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if args.seal:
        seal()
        return
    if args.output is None:
        raise SystemExit('give a new --output path')
    refuse(args.output)
    r, s, x = CASE['r'], CASE['s'], float(CASE['x'])
    assert (r + x) + s == 1e4 and r + (x + s) == 10000.000000000002
    closed70 = log_likelihood(70, 'closed')
    closed95 = log_likelihood(95, 'closed')
    quadrature95 = log_likelihood(95, 'quadrature')
    with mp.workdps(100):
        disagreement = max(abs(closed70 - closed95), abs(quadrature95 - closed95))
        assert disagreement < mp.mpf('1e-60'), disagreement
        nearest, margin = nearest_binary64(closed95)
        key = dict(
            format='pareto-nbd-sum-order-v1',
            inputs={k: (v if k == 'x' else repr(v)) for k, v in CASE.items()},
            input_bits={k: (v if k == 'x' else bits(v)) for k, v in CASE.items()},
            sum_r_plus_x_then_s=repr((r + x) + s),
            sum_r_plus_x_plus_s_other_order=repr(r + (x + s)),
            log_likelihood=dict(
                closed_form_70_digits=mp.nstr(closed70, 60),
                closed_form_95_digits=mp.nstr(closed95, 60),
                quadrature_95_digits=mp.nstr(quadrature95, 60),
                largest_route_disagreement=mp.nstr(disagreement, 3),
                nearest_binary64=repr(nearest),
                nearest_binary64_bits=bits(nearest),
                nearest_binary64_margin_to_next_neighbour=mp.nstr(mp.mpf(margin), 3),
            ),
            tolerance='2e-10 absolute plus 2e-12 relative, as the fixed cases of tests/fixtures/pareto_nbd',
        )
    args.output.write_text(json.dumps(key, indent=2) + '\n')


def seal():
    target = ROOT / 'manifest.json'
    refuse(target)
    generator = Path(__file__).resolve()
    files = sorted(f for f in ROOT.iterdir() if f.is_file() and f.name != 'manifest.json')
    manifest = {
        'generator': {
            'path': generator.relative_to(REPOSITORY).as_posix(),
            'sha256': hashlib.sha256(generator.read_bytes()).hexdigest(),
        },
        'python': platform.python_version(),
        'packages': {'mpmath': mp.__version__},
        'files': {f.name: {'bytes': f.stat().st_size, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()}
                  for f in files},
    }
    target.write_text(json.dumps(manifest, indent=2) + '\n')
    print(hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
