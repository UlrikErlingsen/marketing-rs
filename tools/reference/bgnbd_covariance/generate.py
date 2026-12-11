# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the covariance of a BG/NBD fit: the inverse of the exact total observed information at a point.

Model: Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy Way: An
Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098. The likelihood of
one history `(x, tx, T)` used below is the one the module documentation of `bgnbd` states ("The status of a fit"):

    L = B(a, b + x) / B(a, b) * Gamma(r + x) alpha^r / (Gamma(r) (alpha + T)^(r + x))
        + [x > 0] B(a + 1, b + x - 1) / B(a, b) * Gamma(r + x) alpha^r / (Gamma(r) (alpha + tx)^(r + x)).

The total log likelihood of a base is the sum of `w ln L` over its histories with their weights `w` as given. The
total observed information at a point is minus its Hessian in `z = (ln r, ln alpha, ln a, ln b)`, and the covariance
is the inverse of that matrix.

Two routes for the Hessian, which share no code beyond reading the inputs:

- Route A writes `ln L` with log-gamma functions and differentiates the total numerically with `mpmath.diff` at
  `DIGITS_A` working digits.
- Route B writes `ln L` with explicit sums of logarithms over `j < x` (`Gamma(r + x) / Gamma(r)` as the product of
  `r + j`, and each beta ratio as a product of linear factors) and forms central second differences with step
  `STEP_B` at `DIGITS_B` digits.

The generator stops unless the two Hessians agree to `AGREEMENT` times their largest entry. Route A's matrix is then
factored by Cholesky at `DIGITS_A` digits (its pivots decide whether it is positive definite), inverted at that
precision, and its condition number in the 1-norm after scaling to a unit diagonal is recorded. Every number is
written as a decimal string of `WRITTEN` significant digits. Every JSON float of the inputs is used at its exact
binary64 value. The script reads no Rust code and calls nothing of the crate.

    python3 tools/reference/bgnbd_covariance/generate.py generate FOLDER   # reads FOLDER/inputs.json
    python3 tools/reference/bgnbd_covariance/generate.py seal FOLDER

"generate" writes FOLDER/expected.json and refuses to replace it; "seal" writes FOLDER/manifest.json with the
SHA-256 of every other file in FOLDER and of this script, and refuses to replace it.
"""
import hashlib
import json
import platform
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

DIGITS_A = 60
DIGITS_B = 120
STEP_B = mp.mpf(10) ** -30
AGREEMENT = mp.mpf(10) ** -30
WRITTEN = 30


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


def pooled(rows):
    """The rows with a positive weight, equal histories merged with their weights added exactly."""
    out = {}
    for x, tx, t, w in rows:
        if w > 0:
            key = (int(x), float(tx), float(t))
            out[key] = out.get(key, mp.mpf(0)) + exact(w)
    return [(x, exact(tx), exact(t), w) for (x, tx, t), w in sorted(out.items())]


# Route A: log-gamma functions.
def log_l_gamma(r, alpha, a, b, x, tx, t):
    lb = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)
    purchase = mp.loggamma(r + x) - mp.loggamma(r) + r * mp.log(alpha)
    first = mp.loggamma(a) + mp.loggamma(b + x) - mp.loggamma(a + b + x) - lb + purchase - (r + x) * mp.log(alpha + t)
    if x == 0:
        return first
    second = (mp.loggamma(a + 1) + mp.loggamma(b + x - 1) - mp.loggamma(a + b + x) - lb + purchase
              - (r + x) * mp.log(alpha + tx))
    big = max(first, second)
    return big + mp.log(mp.exp(first - big) + mp.exp(second - big))


def total_a(rows, z):
    r, alpha, a, b = (mp.exp(v) for v in z)
    return mp.fsum(w * log_l_gamma(r, alpha, a, b, x, tx, t) for x, tx, t, w in rows)


def information_a(rows, z):
    """Minus the Hessian of the total log likelihood in z by route A, at the current working precision raised to
    DIGITS_A."""
    with mp.workdps(DIGITS_A):
        z = [mp.mpf(v) for v in z]
        out = [[None] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(i + 1):
                order = [0] * 4
                order[i] += 1
                order[j] += 1
                v = -mp.diff(lambda *zz: total_a(rows, zz), z, tuple(order))
                out[i][j] = out[j][i] = v
        return out


# Route B: explicit sums of logarithms and central differences.
def log_l_sums(r, alpha, a, b, x, tx, t):
    s = a + b
    rising = mp.fsum(mp.log(r + j) for j in range(x))
    stay = mp.fsum(mp.log(b + j) - mp.log(s + j) for j in range(x))
    first = rising + r * mp.log(alpha) - (r + x) * mp.log(alpha + t) + stay
    if x == 0:
        return first
    drop = mp.log(a) - mp.log(s) + mp.fsum(mp.log(b + j) - mp.log(s + 1 + j) for j in range(x - 1))
    second = rising + r * mp.log(alpha) - (r + x) * mp.log(alpha + tx) + drop
    big = max(first, second)
    return big + mp.log(mp.exp(first - big) + mp.exp(second - big))


def total_b(rows, z):
    r, alpha, a, b = (mp.exp(v) for v in z)
    return mp.fsum(w * log_l_sums(r, alpha, a, b, x, tx, t) for x, tx, t, w in rows)


def information_b(rows, z):
    with mp.workdps(DIGITS_B):
        z = [mp.mpf(v) for v in z]
        h = STEP_B

        def f(moves):
            zz = list(z)
            for i, d in moves:
                zz[i] += d
            return total_b(rows, zz)

        centre = f([])
        out = [[None] * 4 for _ in range(4)]
        for i in range(4):
            out[i][i] = -(f([(i, h)]) - 2 * centre + f([(i, -h)])) / (h * h)
            for j in range(i):
                v = -(f([(i, h), (j, h)]) - f([(i, h), (j, -h)]) - f([(i, -h), (j, h)]) + f([(i, -h), (j, -h)])) \
                    / (4 * h * h)
                out[i][j] = out[j][i] = v
        return out


def cholesky(m):
    """The pivots of the Cholesky factorization of `m` without pivoting, the factor, and whether every pivot is
    positive; the factorization stops at the first pivot that is not."""
    n = len(m)
    low = [[mp.mpf(0)] * n for _ in range(n)]
    pivots = []
    for j in range(n):
        d = m[j][j] - mp.fsum(low[j][k] ** 2 for k in range(j))
        pivots.append(d)
        if d <= 0:
            return pivots, None, False
        low[j][j] = mp.sqrt(d)
        for i in range(j + 1, n):
            low[i][j] = (m[i][j] - mp.fsum(low[i][k] * low[j][k] for k in range(j))) / low[j][j]
    return pivots, low, True


def inverse_from(low):
    n = len(low)
    inv = mp.inverse(mp.matrix(low))
    return [[mp.fsum(inv[k, i] * inv[k, j] for k in range(n)) for j in range(n)] for i in range(n)]


def norm1(m):
    return max(mp.fsum(abs(m[i][j]) for i in range(len(m))) for j in range(len(m)))


def scaled_condition(m, inverse):
    """`||S||_1 ||S^-1||_1` with `S = D^-1 m D^-1`, `D = diag(sqrt(m_jj))`."""
    n = len(m)
    d = [mp.sqrt(m[i][i]) for i in range(n)]
    s = [[m[i][j] / (d[i] * d[j]) for j in range(n)] for i in range(n)]
    si = [[inverse[i][j] * d[i] * d[j] for j in range(n)] for i in range(n)]
    return norm1(s) * norm1(si)


def text(v):
    return mp.nstr(v, WRITTEN, strip_zeros=False, min_fixed=1, max_fixed=0)


def key(case):
    mp.mp.dps = DIGITS_A
    rows = pooled(case['rows'])
    z = [mp.log(exact(v)) for v in case['point']]
    ia = information_a(rows, z)
    ib = information_b(rows, z)
    with mp.workdps(DIGITS_A):
        largest = max(abs(v) for row in ia for v in row)
        gap = max(abs(ia[i][j] - ib[i][j]) for i in range(4) for j in range(4))
        if not gap <= AGREEMENT * largest:
            raise SystemExit(f"{case['id']}: the two routes differ by {mp.nstr(gap / largest, 5)} of the largest entry")
        pivots, low, definite = cholesky(ia)
        out = {
            'id': case['id'],
            'information': [[text(v) for v in row] for row in ia],
            'routes_agree_to': mp.nstr(gap / largest, 3),
            'pivots': [text(v) for v in pivots],
            'positive_definite': definite,
        }
        if definite:
            cov = inverse_from(low)
            out['condition'] = text(scaled_condition(ia, cov))
            out['covariance'] = [[text(v) for v in row] for row in cov]
        else:
            out['condition'] = None
            out['covariance'] = None
        return out


def refuse(path):
    if Path(path).exists():
        raise SystemExit(f'refusing to overwrite {path}; write to a new folder and compare')


def generate(folder):
    folder = Path(folder)
    target = folder / 'expected.json'
    refuse(target)
    cases = json.loads((folder / 'inputs.json').read_text())['cases']
    with Pool() as pool:
        keys = pool.map(key, cases)
    target.write_text(json.dumps({'digits': DIGITS_A, 'cases': keys}, indent=1) + '\n')


def seal(folder):
    folder = Path(folder)
    target = folder / 'manifest.json'
    refuse(target)
    here = Path(__file__).resolve()
    repository = here.parents[3]
    files = sorted(f for f in folder.iterdir() if f.is_file() and f.name != 'manifest.json')
    manifest = {
        'schema': 1,
        'data_origin': 'Synthetic customer bases only; no customer data and no published numerical observations.',
        'model': 'Fader, Hardie and Lee (2005), Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.',
        'generator': {'path': here.relative_to(repository).as_posix(),
                      'sha256': hashlib.sha256(here.read_bytes()).hexdigest()},
        'python': platform.python_version(),
        'python_implementation': platform.python_implementation(),
        'packages': {'mpmath': mp.__version__},
        'mpmath_backend': mp.libmp.BACKEND,
        'files': {f.name: {'bytes': f.stat().st_size, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()}
                  for f in files},
    }
    target.write_text(json.dumps(manifest, indent=2) + '\n')
    print(hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('generate', 'seal'):
        raise SystemExit(__doc__)
    (generate if sys.argv[1] == 'generate' else seal)(sys.argv[2])
