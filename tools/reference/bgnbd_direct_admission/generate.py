# SPDX-License-Identifier: MIT OR Apache-2.0
"""Answer key for tests/fixtures/bgnbd_direct_admission: one bracket of the untransformed BG/NBD series.

The bracket 1 - w 2F1(A, B; S-1; z), with w = exp(log_weight), comes from equation 10 of Fader, Hardie and Lee
(2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.
The input has S - 1 = B, so 2F1(A, B; B; z) = (1-z)^-A and the bracket is -expm1(log_weight - A log1p(-z)). The
key is that elementary form; the generator requires mpmath's hyp2f1 form to agree within 1e-80. Every input is
read as its exact binary64 value. No library output enters the key.

usage: python3 tools/reference/bgnbd_direct_admission/generate.py --precision 120 --output NEW_FILE
       python3 tools/reference/bgnbd_direct_admission/generate.py --seal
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

ROOT = REPOSITORY / 'tests' / 'fixtures' / 'bgnbd_direct_admission'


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
    rows = []
    for i in json.loads((ROOT / 'inputs.json').read_text()):
        A, B, S, Z, L = (exact(mp, i[k]) for k in ('a', 'b', 's', 'z', 'log_weight'))
        assert S - 1 == B
        elementary = -mp.expm1(L - A * mp.log1p(-Z))
        hyper = 1 - mp.exp(L) * mp.hyp2f1(A, B, S - 1, Z)
        assert abs(elementary - hyper) < mp.mpf('1e-80')
        rows.append(dict(id=i['id'], bracket=float(elementary)))
    args.output.write_text(json.dumps(rows, indent=2) + '\n')
    print('direct-series references', len(rows), 'precision', args.precision)


if __name__ == '__main__':
    main()
