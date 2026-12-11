#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Record the outputs of sbg::discounted_series into tests/fixtures/sbg_series_bits/.

The recorder in this folder chooses 203 inputs and prints, for each, what the
crate source it is linked against returns: value bits, term count and tail-bound
bits, or the refusal text. This script builds it in release against the crate
source named by --source, in a temporary folder, with that source's Cargo.lock,
and writes keys.json, README.md, the licence files and manifest.json.

    python3 tools/reference/sbg_series_bits/record.py --source DIR [--overwrite]
    python3 tools/reference/sbg_series_bits/record.py --source DIR --check

--check records again and compares with the files in the fixture folder,
writing nothing. The cargo command comes from the environment variable CARGO
(default: cargo). Without --overwrite the script refuses to replace existing
fixture files.
"""
import argparse, hashlib, json, os, platform, shlex, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEST = ROOT / 'tests/fixtures/sbg_series_bits'

README = """# Recorded outputs of the sBG discounted series

`keys.json` holds 203 inputs of `sbg::discounted_series` and what the crate's
earlier implementation of the series returned for each: the value bits, the
term count and the tail-bound bits, or the refusal text. The current
implementation skips the two tail bounds at terms where neither can succeed and
advances the double-word bound only when it is read. It must return exactly the
same for every input; `tests/sbg_series_bits.rs` compares bit for bit.

The inputs were made for this key, except the shapes alpha = 0.704,
beta = 1.182 of the first refusal input, `refusal-0`, which are the estimates for the
Regular segment first reported in Fader and Hardie (2007), "How to Project Customer Retention", Journal of
Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074 (p. 9 of the May 2006 working paper, page 11 of the
PDF file), and restated in Table 2, p. 3, of Fader, Hardie,
Liu, Davin and Steenburgh (2018), "'How to Project Customer Retention' Revisited: The Role of Duration
Dependence", Journal of Interactive Marketing 43, 1-16, DOI 10.1016/j.intmar.2018.01.002 (which writes the shapes
gamma and delta).
Each pair `base-N-tightest` and `base-N-next-below`
sits at the smallest tolerance that still stops at the same term count and at
the next tolerance below it, so a success there is as close to its certificate
threshold as the arithmetic allows. Three more inputs refuse. Every input is
stored by its exact bits, and the recorder forms every input with exact or
correctly rounded operations, so it chooses the same inputs on every platform.

`tools/reference/sbg_series_bits/record.py` builds the recorder in that folder
against a crate source and writes every file here; with `--check` it records
again and compares. `manifest.json` records the tool versions and the SHA-256 of
every other file. Its `recorder_sha256`, `rustc` and `platform` are those of the
run that recorded `keys.json`. The recorder has changed since then in its
comments, in the README text it writes and in how it calls cargo; nothing was
recorded again. These values are recorded outputs of this crate, not
independent keys: the independent keys of the series are in
`tests/fixtures/sbg_duration/` and `tests/fixtures/sbg_boundary_keys/`.
"""


def build(source: Path) -> list[dict]:
    cargo = shlex.split(os.environ.get('CARGO', 'cargo'))
    with tempfile.TemporaryDirectory(prefix='sbg-series-bits-') as directory:
        work = Path(directory)
        (work / 'src').mkdir()
        shutil.copyfile(HERE / 'src/main.rs', work / 'src/main.rs')
        shutil.copyfile(source / 'Cargo.lock', work / 'Cargo.lock')
        (work / 'Cargo.toml').write_text(
            '[package]\nname = "sbg-series-bits-recorder"\nversion = "0.0.0"\nedition = "2024"\n'
            'publish = false\nlicense = "MIT OR Apache-2.0"\n[workspace]\n[dependencies]\n'
            f'marketing = {{ path = {json.dumps(str(source))} }}\n'
            '[profile.release]\nlto = "thin"\ncodegen-units = 1\n')
        output = subprocess.run(
            cargo + ['run', '--release', '--quiet', '--offline', '--manifest-path', str(work / 'Cargo.toml')],
            cwd=HERE, check=True, capture_output=True, text=True,
        ).stdout
    return [json.loads(line) for line in output.splitlines()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', required=True, type=Path, help='root of the crate source to record')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    source = args.source.expanduser().resolve(strict=True)
    cases = build(source)
    if len(cases) != 203:
        raise SystemExit(f'expected 203 cases, got {len(cases)}')
    files = {
        'keys.json': (json.dumps({'schema': 1, 'function': 'sbg::discounted_series', 'cases': cases},
                                 indent=2) + '\n').encode(),
        'README.md': README.encode(),
    }
    for name in ('LICENSE-MIT', 'LICENSE-APACHE'):
        files[name] = (ROOT / 'tests/fixtures/sbg_likelihood' / name).read_bytes()
    if args.check:
        different = [n for n, b in files.items() if (DEST / n).read_bytes() != b]
        print('identical' if not different else 'different: ' + ', '.join(different))
        return int(bool(different))
    rustc = subprocess.check_output(['rustc', '--version'], text=True).strip()
    manifest = {
        'schema': 1,
        'recorder': 'tools/reference/sbg_series_bits (src/main.rs, record.py)',
        'recorder_sha256': {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()
                            for n in ('src/main.rs', 'record.py')},
        'rustc': rustc,
        'platform': f'{platform.system()} {platform.machine()}',
        'profile': 'release',
        'cases': len(cases),
        'files': {n: {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()} for n, b in sorted(files.items())},
    }
    files['manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    DEST.mkdir(parents=True, exist_ok=True)
    existing = [n for n in files if (DEST / n).exists()]
    if existing and not args.overwrite:
        raise SystemExit('Refusing to overwrite ' + ', '.join(existing) + '; pass --overwrite')
    for name, data in files.items():
        (DEST / name).write_bytes(data)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
