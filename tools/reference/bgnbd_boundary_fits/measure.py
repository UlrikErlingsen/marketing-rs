#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare BG/NBD forecasts between two crate checkouts on the repository's boundary fixtures and walks.

The data: the 297 forecasts of tests/fixtures/bgnbd_boundary_fits, and every history of the twelve regular-buyer
bases of tests/fixtures/bgnbd_customer_bases, at the parameters of `fits.jsonl` beside this script, at horizons 0,
13, 26, 39, 52, 78 and 104 weeks and over its monthly walk (see src/main.rs). The recorder in src/ (targeting the
0.3.0 marketing::bgnbd API) is built in release against two crate checkouts, --before and --after, each with that
checkout's Cargo.lock (you can pass the same checkout to both flags to check a single release against exact keys).
The walk months are those of the --after source; the --before source is asked for the same horizons.

Against exact values it reports, per group (the key, the bases at the seven horizons, the bases' walks): the
forecasts that change, counted on every forecast; the largest error of the probability of being active before and
after (closed form at 50 digits), on every forecast; and whether the expected purchases moved closer to or farther
from the exact value, and by how much, for every changed forecast of the key and of the seven horizons and for
--walk-sample changed walk months drawn at random with seed 20261119 (the walks hold millions of them). The exact conditional mean is
the key for the 297 key forecasts and equation 10 of Fader, Hardie and Lee (2005), evaluated with mpmath's hyp2f1 at
30 digits, for the bases; --check-digits recomputes a sample of those at 50 digits. No crate output enters an exact
value.

usage: python3 tools/reference/bgnbd_boundary_fits/measure.py --before DIR --after DIR [--processes 3]
       [--walk-sample 30000] [--cache NEW_OR_EXISTING_FOLDER]
The cargo command comes from the environment variable CARGO (default: cargo).
"""
import argparse
import json
import os
import random
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HORIZONS = [0., 13., 26., 39., 52., 78., 104.]
FLOOR = 2.0 ** -1022


def bits(n):
    return struct.unpack('<d', struct.pack('<Q', n))[0]


def record(source, lines):
    cargo = shlex.split(os.environ.get('CARGO', 'cargo'))
    with tempfile.TemporaryDirectory(prefix='bgnbd-measure-') as directory:
        work = Path(directory)
        (work / 'src').mkdir()
        shutil.copyfile(HERE / 'src/main.rs', work / 'src/main.rs')
        shutil.copyfile(source / 'Cargo.lock', work / 'Cargo.lock')
        (work / 'Cargo.toml').write_text(
            '[package]\nname = "bgnbd-measure"\nversion = "0.0.0"\nedition = "2024"\npublish = false\n'
            f'license = "MIT OR Apache-2.0"\n[workspace]\n[dependencies]\nmarketing = {{ path = {json.dumps(str(source))} }}\n')
        text = ''.join(json.dumps(l) + '\n' for l in lines)
        out = subprocess.run(
            cargo + ['run', '--release', '--quiet', '--offline', '--manifest-path', str(work / 'Cargo.toml')],
            cwd=HERE, input=text, check=True, capture_output=True, text=True,
        ).stdout
    return {o['id']: o for o in map(json.loads, out.splitlines())}


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


def active(p, h, digits=50):
    with mp.workdps(digits):
        r, alpha, a, b = map(exact, p)
        x = int(h[0]); tx, T = exact(h[1]), exact(h[2])
        if x == 0:
            return mp.mpf(1)
        return 1 / (1 + a / (b + (x - 1)) * ((alpha + T) / (alpha + tx)) ** (r + x))


def conditional(task):
    p, h, t, digits = task
    with mp.workdps(digits):
        r, alpha, a, b = map(exact, p)
        x = int(h[0]); T, t = exact(h[2]), exact(t)
        k = r + x; z = t / (alpha + T + t); c = a + b + x - 1
        return +(c / (a - 1) * (1 - (1 - z) ** k * mp.hyp2f1(k, b + x, c, z, maxterms=10**7)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=3)
    parser.add_argument('--check-digits', type=int, default=200, help='bases forecasts recomputed at 50 digits')
    parser.add_argument('--walk-sample', type=int, default=30000, help='changed walk months compared exactly')
    parser.add_argument('--cache', type=Path, help='a folder that keeps the recorded outputs between runs')
    args = parser.parse_args()
    # Errors and differences are formed at 60 digits; the exact values themselves at 50 (probability) and 30 or 50
    # (conditional mean).
    mp.mp.dps = 60
    before, after = args.before.resolve(strict=True), args.after.resolve(strict=True)
    fits = {d['name']: d['p'] for d in map(json.loads, (HERE / 'fits.jsonl').read_text().splitlines())}
    bases = json.loads((ROOT / 'tests/fixtures/bgnbd_customer_bases/regular_bases.json').read_text())
    key_folder = ROOT / 'tests/fixtures/bgnbd_boundary_fits'
    key_inputs = json.loads((key_folder / 'inputs.json').read_text())
    keys = {k['id']: k for k in json.loads((key_folder / 'expected.json').read_text())}
    lines, meta = [], {}
    for c in key_inputs:
        q, h = c['parameters'], c['history']
        p, hh = [q['r'], q['alpha'], q['a'], q['b']], [h['x'], h['tx'], h['t']]
        lines.append({'id': c['id'], 'p': p, 'h': hh, 'hs': [c['horizon']]})
        meta[c['id']] = ('key', p, hh)
    for base in bases:
        p = fits[base['name']]
        for i, h in enumerate(base['histories']):
            for kind in ('six', 'walk'):
                name = f'{base["name"]}:{i}:{kind}'
                meta[name] = (kind, p, h)
                lines.append({'id': name, 'p': p, 'h': h, **({'hs': HORIZONS} if kind == 'six' else {'walk': True})})
    def cached(name, make):
        path = args.cache / name if args.cache else None
        if path and path.exists():
            return json.loads(path.read_text())
        value = make()
        if path:
            path.write_text(json.dumps(value))
        return value
    out_after = cached('after.json', lambda: record(after, lines))
    lines_before = [dict(l, hs=out_after[l['id']]['hs']) if l.get('walk') else l for l in lines]
    for l in lines_before:
        l.pop('walk', None)
    out_before = cached('before.json', lambda: record(before, lines_before))
    groups = ('key', 'six', 'walk')
    count = {g: {} for g in groups}
    worst_active = {g: [0., 0.] for g in groups}
    changed_products, exact_tasks, walk_refs = [], [], []
    customers_changed = {g: set() for g in groups}
    for name, (kind, p, h) in meta.items():
        group = kind
        a_out, b_out = out_after[name]['out'], out_before[name]['out']
        y = active(p, h)
        for j, (new, old) in enumerate(zip(a_out, b_out)):
            c = count[group]
            c['forecasts'] = c.get('forecasts', 0) + 1
            if isinstance(new, str) and isinstance(old, str):
                c['refuse in both'] = c.get('refuse in both', 0) + 1
                continue
            if isinstance(new, str):
                c['answer becomes refusal'] = c.get('answer becomes refusal', 0) + 1
                continue
            new_v = [bits(v) for v in new]
            for slot, value in ((1, new_v[0]),) + (((0, bits(old[0])),) if not isinstance(old, str) else ()):
                e = float(abs(mp.mpf(value) - y) / max(y, FLOOR))
                worst_active[group][slot] = max(worst_active[group][slot], e)
            if isinstance(old, str):
                c['refusal becomes answer'] = c.get('refusal becomes answer', 0) + 1
                continue
            if new == old:
                c['same bits'] = c.get('same bits', 0) + 1
                continue
            c['changed'] = c.get('changed', 0) + 1
            customers_changed[group].add(name.rsplit(':', 1)[0] if group != 'key' else name)
            if new[1] != old[1]:
                c['conditional mean changed'] = c.get('conditional mean changed', 0) + 1
            horizon = out_after[name]['hs'][j]
            if horizon == 0 or new[2] == old[2]:
                continue
            if group == 'walk':
                walk_refs.append((name, j))
                continue
            item = {'group': group, 'name': name, 'j': j, 'y': y, 'new': new_v[2], 'old': bits(old[2]),
                    'cond': new_v[1]}
            if group == 'key':
                item['C'] = mp.mpf(keys[name]['expected_if_active'])
            else:
                item['task'] = (p, h, horizon, 30)
            changed_products.append(item)
    changed_walk_products = len(walk_refs)
    for name, j in random.Random(20261119).sample(walk_refs, min(args.walk_sample, len(walk_refs))):
        _, p, h = meta[name]
        new, old = out_after[name]['out'][j], out_before[name]['out'][j]
        changed_products.append({'group': 'walk', 'name': name, 'j': j, 'y': active(p, h), 'new': bits(new[2]),
                                 'old': bits(old[2]), 'task': (p, h, out_after[name]['hs'][j], 30)})
    exact_tasks = [(i, it['task']) for i, it in enumerate(changed_products) if 'task' in it]
    print(f'{len(exact_tasks)} exact conditional means to compute', file=sys.stderr, flush=True)
    with Pool(args.processes) as pool:
        values = []
        for n, v in enumerate(pool.imap(conditional, [t for _, t in exact_tasks], chunksize=256), 1):
            values.append(v)
            if n % 50000 == 0:
                print(f'{n} done', file=sys.stderr, flush=True)
    for (i, _), v in zip(exact_tasks, values):
        changed_products[i]['C'] = v
    rng = random.Random(20261119)
    sample = rng.sample(exact_tasks, min(args.check_digits, len(exact_tasks)))
    with Pool(args.processes) as pool:
        check = pool.map(conditional, [(t[0], t[1], t[2], 50) for _, t in sample])
    digits_agree = max((float(abs(v / changed_products[i]['C'] - 1)) for (i, _), v in zip(sample, check)), default=0.)
    report = {}
    for group in groups:
        items = [it for it in changed_products if it['group'] == group]
        farther, closer, worst_move, worst_after = 0, 0, 0., 0.
        for it in items:
            truth = it['y'] * it['C']
            e_new = float(abs(mp.mpf(it['new']) - truth) / max(truth, FLOOR))
            e_old = float(abs(mp.mpf(it['old']) - truth) / max(truth, FLOOR))
            worst_after = max(worst_after, e_new)
            if e_new > e_old:
                farther += 1
                worst_move = max(worst_move, e_new - e_old)
            else:
                closer += 1
        report[group] = {'counts': count[group], 'histories with a changed forecast': len(customers_changed[group]),
                         'largest probability error before': worst_active[group][0],
                         'largest probability error after': worst_active[group][1],
                         'changed products compared with the exact value': len(items),
                         'products farther': farther, 'products closer or equal': closer,
                         'largest move farther': worst_move, 'largest product error after': worst_after}
    report['walk']['changed products in all walks'] = changed_walk_products
    report['exact conditional means at 30 and 50 digits agree to'] = digits_agree
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    sys.exit(main())
