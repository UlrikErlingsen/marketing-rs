#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record what a version of this crate returns for the inputs of a BG/NBD key.

The recorder in this folder reads forecast inputs and prints, for each, the bits
that `bgnbd::predict` of the crate source it is linked against returns, or the
refusal text. This script builds it in release against the crate source named
by --source, in a temporary folder with that source's Cargo.lock, feeds it the
`inputs.json` of the key folder named by --key, and writes `earlier_bits.json`
(or the file named by --name) there. The values are recorded outputs, not independent keys.

    python3 tools/reference/bgnbd_earlier_bits/record.py --source . --key bgnbd_monthly_horizons --name recorded_bits.json
    python3 tools/reference/bgnbd_earlier_bits/record.py --source . --key bgnbd_monthly_horizons --name recorded_bits.json --check
    python3 tools/reference/bgnbd_earlier_bits/record.py --source . --key bgnbd_routes --name recorded_bits.json

The recorder in `src/main.rs` targets the 0.3.0 `marketing::bgnbd` API (use `--source . --key bgnbd_routes --name recorded_bits.json`
against this release; historical `earlier_bits.json` files were recorded earlier from version 0.2.2).
--check records again and compares with the file in place, writing nothing. Without --check the script refuses to
replace a file. The cargo command comes from the environment variable CARGO (default: cargo).
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def record(source: Path, cases: list) -> list:
    cargo = shlex.split(os.environ.get('CARGO', 'cargo'))
    with tempfile.TemporaryDirectory(prefix='bgnbd-earlier-bits-') as directory:
        work = Path(directory)
        (work / 'src').mkdir()
        shutil.copyfile(HERE / 'src/main.rs', work / 'src/main.rs')
        shutil.copyfile(source / 'Cargo.lock', work / 'Cargo.lock')
        (work / 'Cargo.toml').write_text(
            '[package]\nname = "bgnbd-earlier-bits"\nversion = "0.0.0"\nedition = "2024"\n'
            'publish = false\nlicense = "MIT OR Apache-2.0"\n[workspace]\n[dependencies]\n'
            f'marketing = {{ path = {json.dumps(str(source))} }}\n')
        lines = ''.join(json.dumps({'id': c['id'], 'parameters': c['parameters'], 'history': c['history'],
                                    'horizon': c['horizon']}) + '\n' for c in cases)
        output = subprocess.run(
            cargo + ['run', '--release', '--quiet', '--offline', '--manifest-path', str(work / 'Cargo.toml')],
            cwd=HERE, input=lines, check=True, capture_output=True, text=True,
        ).stdout
    return [json.loads(line) for line in output.splitlines()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--key', required=True)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--name', default='earlier_bits.json',
                        help='file to write in the key folder (default earlier_bits.json)')
    args = parser.parse_args()
    source = args.source.expanduser().resolve(strict=True)
    package = (source / 'Cargo.toml').read_text()
    version = next(line.split('"')[1] for line in package.splitlines() if line.startswith('version'))
    folder = ROOT / 'tests' / 'fixtures' / args.key
    cases = json.loads((folder / 'inputs.json').read_text())
    rows = record(source, cases)
    if [r['id'] for r in rows] != [c['id'] for c in cases]:
        raise SystemExit('the recorder did not return every case in order')
    origin = {'crate_version': version} if args.name == 'earlier_bits.json' else {
        'source': 'the crate source in its repository, recorded with the key'}
    text = json.dumps({'schema': 1, 'function': 'bgnbd::predict', **origin, 'cases': rows}, indent=2) + '\n'
    target = folder / args.name
    if args.check:
        same = target.read_text() == text
        print('identical' if same else 'different')
        return int(not same)
    if target.exists():
        raise SystemExit(f'refusing to overwrite {target}')
    target.write_text(text)
    print(f'{len(rows)} cases recorded from version {version}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
