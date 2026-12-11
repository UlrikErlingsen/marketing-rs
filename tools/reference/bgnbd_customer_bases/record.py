#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record the outcomes of a version of this crate on the customer bases of tests/fixtures/bgnbd_customer_bases.

The recorder in this folder fits each base of `bases.json` and, for a converged fit, forecasts every history at
13, 26, 39, 52, 78 and 104 weeks and walks it month by month (see src/main.rs). This script builds it in release
against the crate source named by --source, in a temporary folder with that source's Cargo.lock, and writes
`outcomes.json`. With --seal it writes `manifest.json` instead. The outcomes are recorded outputs of the crate,
not independent keys.

    python3 tools/reference/bgnbd_customer_bases/record.py --source DIR
    python3 tools/reference/bgnbd_customer_bases/record.py --source DIR --check
    python3 tools/reference/bgnbd_customer_bases/record.py --source DIR --regular
    python3 tools/reference/bgnbd_customer_bases/record.py --seal

With --regular it reads `regular_bases.json` and writes `regular_outcomes.json`.

The recorder in `src/main.rs` targets the 0.3.0 `marketing::bgnbd` API (`--source .`), whereas the checked-in
`outcomes.json` and `regular_outcomes.json` were recorded earlier from version 0.2.2.
--check records again and compares with the file in place, writing nothing. No mode replaces a file. The cargo
command comes from the environment variable CARGO (default: cargo).
"""
import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEST = ROOT / 'tests' / 'fixtures' / 'bgnbd_customer_bases'


# The bases each set reads, the outcomes it writes, and the platform on which its outcomes were recorded. The
# outcomes of the main set were recorded on Linux x86_64 and record again identically on macOS arm64.
SETS = {
    'main': ('bases.json', 'outcomes.json', 'Linux x86_64'),
    'regular': ('regular_bases.json', 'regular_outcomes.json', 'Darwin arm64'),
}


def record(source: Path, bases_file: str) -> list:
    cargo = shlex.split(os.environ.get('CARGO', 'cargo'))
    bases = json.loads((DEST / bases_file).read_text())
    lines = ''.join(base['name'] + ' ' + json.dumps(base['histories']) + '\n' for base in bases)
    with tempfile.TemporaryDirectory(prefix='bgnbd-customer-bases-') as directory:
        work = Path(directory)
        (work / 'src').mkdir()
        shutil.copyfile(HERE / 'src/main.rs', work / 'src/main.rs')
        shutil.copyfile(source / 'Cargo.lock', work / 'Cargo.lock')
        (work / 'Cargo.toml').write_text(
            '[package]\nname = "bgnbd-customer-bases"\nversion = "0.0.0"\nedition = "2024"\n'
            'publish = false\nlicense = "MIT OR Apache-2.0"\n[workspace]\n[dependencies]\n'
            f'marketing = {{ path = {json.dumps(str(source))} }}\n')
        output = subprocess.run(
            cargo + ['run', '--release', '--quiet', '--offline', '--manifest-path', str(work / 'Cargo.toml')],
            cwd=HERE, input=lines, check=True, capture_output=True, text=True,
        ).stdout
    rows = [json.loads(line) for line in output.splitlines()]
    if [r['name'] for r in rows] != [b['name'] for b in bases]:
        raise SystemExit('the recorder did not return every base in order')
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--seal', action='store_true')
    parser.add_argument('--regular', action='store_true', help='the regular-buyer bases')
    args = parser.parse_args()
    bases_file, outcomes_file, _ = SETS['regular' if args.regular else 'main']
    if args.seal:
        target = DEST / 'manifest.json'
        if target.exists():
            raise SystemExit(f'refusing to overwrite {target}')
        files = sorted(f for f in DEST.iterdir() if f.is_file() and f.name != 'manifest.json')
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        def outcomes(name, recorded_on):
            return {'recorder': 'tools/reference/bgnbd_customer_bases (src/main.rs, record.py)',
                    'recorder_sha256': {n: sha(HERE / n) for n in ('src/main.rs', 'record.py')},
                    'crate_version': json.loads((DEST / name).read_text())['crate_version'],
                    'rustc': subprocess.check_output(['rustc', '--version'], text=True).strip(),
                    'platform': recorded_on, 'profile': 'release'}
        generator = {'generator': 'tools/reference/bgnbd_customer_bases/generate.py',
                     'generator_sha256': sha(HERE / 'generate.py'), 'python': '3.13.5', 'numpy': '2.1.3'}
        manifest = {
            'licence': "The data in this folder were generated for this crate and are under MIT OR Apache-2.0; a third-party licence file here keeps its own terms.",
            'bases': {**generator, 'seeds': {'loyal': 31337, 'mixed': 4711}},
            'outcomes': outcomes('outcomes.json', SETS['main'][2]),
            'regular_bases': {**generator, 'option': '--regular', 'seeds': {'regular': 20261119}},
            'regular_outcomes': outcomes('regular_outcomes.json', SETS['regular'][2]),
            'files': {f.name: {'bytes': f.stat().st_size, 'sha256': sha(f)} for f in files},
        }
        target.write_text(json.dumps(manifest, indent=2) + '\n')
        print(sha(target))
        return 0
    if args.source is None:
        raise SystemExit('give --source or --seal')
    source = args.source.expanduser().resolve(strict=True)
    package = (source / 'Cargo.toml').read_text()
    version = next(line.split('"')[1] for line in package.splitlines() if line.startswith('version'))
    text = json.dumps({'schema': 1, 'crate_version': version, 'bases': record(source, bases_file)}, indent=2) + '\n'
    target = DEST / outcomes_file
    if args.check:
        same = target.read_text() == text
        print('identical' if same else 'different')
        return int(not same)
    if target.exists():
        raise SystemExit(f'refusing to overwrite {target}')
    target.write_text(text)
    print(f'outcomes of version {version} recorded')
    return 0


if __name__ == '__main__':
    sys.exit(main())
