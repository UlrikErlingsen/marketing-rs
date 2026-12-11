# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shared helpers for the BG/NBD answer-key generators in this folder's subfolders.

`exact` reads a JSON number as its exact binary64 value. `seal` writes `manifest.json` into a key folder with the
size and SHA-256 of every other file there, the generator's path and SHA-256, and the Python and mpmath versions.
It refuses to replace an existing manifest. `refresh` (run as `--refresh FOLDER`) rewrites only the file list of an
existing manifest, after a recorded file or an input's `expect` field changed, and refuses any other change to a
key or to `inputs.json`.
"""
import hashlib
import json
import platform
import subprocess
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]


def exact(mp, v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


def refuse(path):
    if Path(path).exists():
        raise SystemExit(f'refusing to overwrite {path}; write to a new path and compare')


def seal(folder, generator, extra=None):
    folder, generator = Path(folder), Path(generator).resolve()
    target = folder / 'manifest.json'
    refuse(target)
    files = sorted(f for f in folder.iterdir() if f.is_file() and f.name != 'manifest.json')
    try:
        import mpmath
        mpmath_version = mpmath.__version__
    except ImportError:
        mpmath_version = None
    manifest = {
        'generator': {
            'path': generator.relative_to(REPOSITORY).as_posix(),
            'sha256': hashlib.sha256(generator.read_bytes()).hexdigest(),
        },
        'python': platform.python_version(),
        'packages': {'mpmath': mpmath_version} if mpmath_version else {},
        **(extra or {}),
        'files': {f.name: {'bytes': f.stat().st_size, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()}
                  for f in files},
    }
    target.write_text(json.dumps(manifest, indent=2) + '\n')
    print(hashlib.sha256(target.read_bytes()).hexdigest())


def committed(path):
    """The text of `path` in the last commit of this repository, or None when it is not there."""
    relative = Path(path).resolve().relative_to(REPOSITORY).as_posix()
    result = subprocess.run(['git', '-C', str(REPOSITORY), 'show', f'HEAD:{relative}'], capture_output=True)
    return result.stdout if result.returncode == 0 else None


def same_inputs_but_expectations(old, new):
    """Whether two `inputs.json` texts hold the same cases in the same order, every field equal except `expect`."""
    def strip(text):
        cases = json.loads(text)
        if not isinstance(cases, list) or not all(isinstance(c, dict) for c in cases):
            return None
        return [{k: v for k, v in c.items() if k != 'expect'} for c in cases]
    first, second = strip(old), strip(new)
    return first is not None and first == second


def refresh(folder, previous_inputs=None):
    """Rewrite only the file list of an existing manifest, after a recorded file or an input's expectation changed.

    The generator, Python and package entries stay as the generator recorded them, since the keys are unchanged. It
    refuses when the generator's SHA-256 no longer matches its entry, when a file that the manifest lists as a key
    (`expected*.json`) changed or is gone, or when `inputs.json` changed in anything but the `expect` field of a
    case. The earlier `inputs.json` is `previous_inputs` when given, otherwise the committed one, which must match
    the hash in the manifest.
    """
    folder = Path(folder)
    target = folder / 'manifest.json'
    manifest = json.loads(target.read_text())
    generator = REPOSITORY / manifest['generator']['path']
    if hashlib.sha256(generator.read_bytes()).hexdigest() != manifest['generator']['sha256']:
        raise SystemExit(f'{generator} changed since the keys were made')
    files = sorted(f for f in folder.iterdir() if f.is_file() and f.name != 'manifest.json')
    entries = {f.name: {'bytes': f.stat().st_size, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()}
               for f in files}
    for name, entry in manifest['files'].items():
        if name.startswith('expected') and entries.get(name) != entry:
            raise SystemExit(f'the key {name} changed; make a new key instead')
    old_entry, new_entry = manifest['files'].get('inputs.json'), entries.get('inputs.json')
    if old_entry != new_entry:
        if old_entry is None or new_entry is None:
            raise SystemExit('inputs.json was added or removed; make a new key instead')
        previous = previous_inputs if previous_inputs is not None else committed(folder / 'inputs.json')
        if previous is None or hashlib.sha256(previous).hexdigest() != old_entry['sha256']:
            raise SystemExit('the earlier inputs.json is not available with the hash in the manifest')
        if not same_inputs_but_expectations(previous, (folder / 'inputs.json').read_bytes()):
            raise SystemExit('inputs.json changed in more than the expect field; make a new key instead')
    manifest['files'] = entries
    target.write_text(json.dumps(manifest, indent=2) + '\n')
    print(hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 3 or sys.argv[1] != '--refresh':
        raise SystemExit('usage: python3 tools/reference/bgnbd_keys_common.py --refresh tests/fixtures/FOLDER')
    refresh(sys.argv[2])
