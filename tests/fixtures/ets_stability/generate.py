"""Answer keys for the stability test of the AAA and AAdA fits.

usage: python3 generate.py OUTPUT_DIR

Writes keys.json and manifest.json into OUTPUT_DIR, which must not exist, and
copies this script, README.md, LICENSE-APACHE, LICENSE-MIT and requirements.txt
into it from this script's folder. Needs mpmath (requirements.txt pins it).

Every case is decided by two independent routes, which must agree:

Route 1, exact: P(z) = S_m(z) [(z - 1 + a)(z - p) + p b z] + g (z - p) is built
by polynomial multiplication in rational arithmetic from the binary64 inputs,
then reduced by a dense Schur-Cohn reduction with exact comparisons. A root on
the unit circle counts as outside.

Route 2, eigenvalues: the transition matrix of the innovation recursion of the
crate's ETS module (level, trend and m seasonal slots, oldest slot first), built
by applying the recursion to unit state differences with the observation held
fixed, and its eigenvalues computed by mpmath at 80 significant digits. The
matrix always has the eigenvalue 1 of the direction that adds one to the level
and subtracts one from every season, which changes no forecast; it is removed
(it must lie within 1e-60 of 1) and the largest remaining modulus decides.
"""
import hashlib
import json
import math
import shutil
import struct
import sys
from fractions import Fraction as Fr
from pathlib import Path

import mpmath

mpmath.mp.dps = 80
HERE = Path(__file__).resolve().parent
COPIED = ['LICENSE-APACHE', 'LICENSE-MIT', 'README.md', 'generate.py', 'requirements.txt']

def f2h(x): return struct.pack('>d', x).hex()
def h2f(h): return struct.unpack('>d', bytes.fromhex(h))[0]

def poly_mul(x, y):
    r = [Fr(0)] * (len(x) + len(y) - 1)
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            r[i + j] += a * b
    return r

def route1(a, b, g, p, m):
    a, b, g, p = map(Fr, (a, b, g, p))
    q = poly_mul([Fr(1)] * m, [Fr(1), a - 1 - p + p * b, p * (1 - a)])
    q[-2] += g
    q[-1] -= g * p
    while len(q) > 1:
        L, T = q[0], q[-1]
        if not abs(T) < abs(L):
            return False
        d = len(q) - 1
        q = [L * q[i] - T * q[d - i] for i in range(d)]
        s = max(abs(c) for c in q)
        q = [c / s for c in q]
    return True

def route2(a, b, g, p, m):
    a, b, g, p = map(mpmath.mpf, (a, b, g, p))
    n = m + 2
    D = mpmath.matrix(n, n)
    for j in range(n):
        x = [mpmath.mpf(0)] * n
        x[j] = mpmath.mpf(1)
        l, tr, s = x[0], x[1], x[2:]
        e = -(l + p * tr + s[0])           # observation difference zero
        l2 = l + p * tr + a * e
        tr2 = p * tr + b * e
        s0 = s[0] + g * e
        s2 = s[1:] + [s0]                  # the updated slot moves to the back
        y = [l2, tr2] + s2
        for i in range(n):
            D[i, j] = y[i]
    ev = mpmath.eig(D, left=False, right=False)
    mods = sorted(ev, key=lambda z: abs(z - 1))
    unit = mods[0]
    assert abs(unit - 1) < mpmath.mpf('1e-60'), unit
    return max(abs(z) for z in mods[1:])

def nextup(x): return math.nextafter(x, math.inf)
def nextdown(x): return math.nextafter(x, -math.inf)

def bisect_bits(f, lo, hi):
    """lo inside (f true), hi outside, both positive doubles: largest inside double."""
    ilo, ihi = struct.unpack('>q', struct.pack('>d', lo))[0], struct.unpack('>q', struct.pack('>d', hi))[0]
    assert f(lo) and not f(hi)
    while ihi - ilo > 1:
        mid = (ilo + ihi) // 2
        x = struct.unpack('>d', struct.pack('>q', mid))[0]
        if f(x): ilo = mid
        else: ihi = mid
    return struct.unpack('>d', struct.pack('>q', ilo))[0]

EPS = 1e-4; RANGE = 1 - 2 * EPS
def decode(z, damped):
    a = EPS + RANGE * z[0]; b = a * (EPS + RANGE * z[1]); g = (1 - a) * (EPS + RANGE * z[2])
    p = 0.8 + 0.18 * z[3] if damped else 1.0
    return a, b, g, p

cases = []
def add(name, a, b, g, p, m):
    cases.append((name, a, b, g, p, m))

# Boundary pairs in beta: largest inside double and the next double up.
for (a, g, p, m) in [(0.5, 0.25, 0.9, 7), (0.8, 0.02, 0.85, 7), (0.5, 0.25, 0.9, 12),
                     (0.8, 0.02, 0.85, 12), (0.2, 0.08, 1.0, 52), (0.2, 0.08, 0.98, 52)]:
    bi = bisect_bits(lambda b: route1(a, b, g, p, m), a * 1e-6, a)
    tag = 'beta m=%d p=%s' % (m, p)
    add('edge-in ' + tag, a, bi, g, p, m)
    add('edge-out ' + tag, a, nextup(bi), g, p, m)
    add('margin ' + tag, a, bi * (1 - 2.0 ** -30), g, p, m)
# Boundary pairs in alpha, gamma and phi with the other coefficients fixed: scan a
# grid for an inside point next to an outside one, then bisect on the doubles.
def crossing(f, lo, hi, steps=64):
    xs = [lo + (hi - lo) * i / steps for i in range(steps + 1)]
    vs = [f(x) for x in xs]
    for x0, x1, v0, v1 in zip(xs, xs[1:], vs, vs[1:]):
        if v0 and not v1:
            return bisect_bits(f, x0, x1)
        if v1 and not v0:
            # inside above: bisect on the mirrored order
            ilo = struct.unpack('>q', struct.pack('>d', x0))[0]
            ihi = struct.unpack('>q', struct.pack('>d', x1))[0]
            while ihi - ilo > 1:
                mid = (ilo + ihi) // 2
                x = struct.unpack('>d', struct.pack('>q', mid))[0]
                if f(x): ihi = mid
                else: ilo = mid
            return -struct.unpack('>d', struct.pack('>q', ihi))[0]
    return None
def pair(tag, make, lo, hi):
    f = lambda x: route1(*make(x))
    x = crossing(f, lo, hi)
    assert x is not None, tag
    if x > 0:   # x is the largest inside double, the next one up is outside
        add('edge-in ' + tag, *make(x)); add('edge-out ' + tag, *make(nextup(x)))
        add('margin ' + tag, *make(x * (1 - 2.0 ** -30)))
    else:       # -x is the smallest inside double, the next one down is outside
        x = -x
        add('edge-in ' + tag, *make(x)); add('edge-out ' + tag, *make(nextdown(x)))
        add('margin ' + tag, *make(x * (1 + 2.0 ** -30)))
pair('alpha m=12 p=1.0', lambda a: (a, 0.2, 0.05, 1.0, 12), 0.2, 0.949)
pair('gamma m=12 p=0.9', lambda g: (0.5, 0.2, g, 0.9, 12), 0.0001, 0.4999)
pair('gamma m=7 p=1.0', lambda g: (0.3, 0.3, g, 1.0, 7), 0.0001, 0.6999)
pair('phi m=12', lambda p: (0.5, 0.2, 0.2, p, 12), 0.8, 1.0)
pair('phi m=7', lambda p: (0.7, 0.5, 0.1, p, 7), 0.8, 1.0)
# Control: a = b = g = 1/2, undamped, period 5: P has the factor z^2 - z + 1.
add('control on circle m=5', 0.5, 0.5, 0.5, 1.0, 5)
add('control beta below m=5', 0.5, nextdown(0.5), 0.5, 1.0, 5)
add('control gamma below m=5', 0.5, 0.5, nextdown(0.5), 1.0, 5)
add('control alpha above m=5', nextup(0.5), 0.5, 0.5, 1.0, 5)
add('control phi below m=5', 0.5, 0.5, 0.5, nextdown(1.0), 5)
add('control on circle m=11', 0.5, 0.5, 0.5, 1.0, 11)
# The fitter's corner of smallest gains and the four starts, decoded.
STARTS = [[0.2, 0.1, 0.1, 0.5], [0.5, 0.3, 0.3, 0.7], [0.8, 0.7, 0.5, 0.2], [0.35, 0.8, 0.8, 0.8]]
for damped in (False, True):
    for m in (2, 4, 7, 12, 52):
        add('corner %s m=%d' % ('AAdA' if damped else 'AAA', m), *decode([0, 0, 0, 0], damped), m)
        for i, s in enumerate(STARTS):
            add('start %d %s m=%d' % (i, 'AAdA' if damped else 'AAA', m), *decode(s, damped), m)


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: generate.py OUTPUT_DIR')
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True)
    keys = []
    for (name, a, b, g, p, m) in cases:
        r1 = route1(a, b, g, p, m)
        rad = route2(a, b, g, p, m)
        on = abs(rad - 1) < mpmath.mpf('1e-60')
        if on:
            assert not r1, name
        else:
            assert r1 == (rad < 1), (name, r1, mpmath.nstr(rad, 30))
        keys.append({
            'name': name,
            'alpha': f2h(a), 'beta': f2h(b), 'gamma': f2h(g), 'phi': f2h(p),
            'period': m,
            'inside': r1,
            'route_2_radius_minus_one': mpmath.nstr(rad - 1, 6),
        })
    document = {
        'licence': 'The data in this folder were generated for this crate and are under MIT OR Apache-2.0.',
        'method': 'Exact dense Schur-Cohn reduction in rational arithmetic, and eigenvalues of the '
                  'transition matrix at 80 significant digits; the two routes agree on every case.',
        'bits': 'alpha, beta, gamma and phi are the big-endian hexadecimal bits of binary64 numbers',
        'cases': keys,
    }
    (out / 'keys.json').write_text(json.dumps(document, indent=1) + '\n')
    for name in COPIED:
        shutil.copyfile(HERE / name, out / name)
    files = {}
    for name in sorted(COPIED + ['keys.json']):
        data = (out / name).read_bytes()
        files[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    manifest = {
        'licence': document['licence'],
        'cases': len(keys),
        'inside': sum(k['inside'] for k in keys),
        'files': files,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')


if __name__ == '__main__':
    main()
