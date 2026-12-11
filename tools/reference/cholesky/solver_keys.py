#!/usr/bin/env python3
"""Write the key of the checked entry point `solver` of src/cholesky.rs to a new folder.

Usage: python3 -B solver_keys.py OUT_FOLDER

The folder gets three files, which tests/fixtures/cholesky_solver/ holds:

- condition.json: the exact condition number ||H||_1 ||H^-1||_1 of H = D^-1 A D^-1, D = diag(sqrt(a_jj)), for
  every case of tests/fixtures/cholesky/keys.json that is positive definite in exact arithmetic. Route 1 forms
  the exact inverse of A by rational elimination (exact.py) and the norms at 60 digits in mpmath, where the
  square roots of the diagonal enter. Route 2 is mpmath's LU inverse at 90 digits. The script stops unless the
  routes agree to 1e-40 relative, and writes route 1 with 25 significant digits, so no rounding to binary64 and no
  tie rule enters.
- bits.json: SHA-256 hashes of the bits that the module must compute for 512 random symmetric positive definite
  systems, eight of each order from 1 to 64: the factor, the solution, the inverse and the scaled condition
  number. This script computes them by emulating, in Python's binary64 arithmetic (every operation rounded to
  nearest, ties to even, no fused multiply-add), the operation order that the module documentation states. The
  systems come from the generator `random_spd` of tests/support/cholesky_checks.rs with the seed below, which the
  script reproduces with integer and exact binary64 operations.
- manifest.json: SHA-256 and byte size of the other two files and the routes. The script prints the hash of the
  manifest, which `SOLVER_MANIFEST_SHA256` in tests/support/cholesky_checks.rs pins.

The script never calls the crate. It writes only into OUT_FOLDER, which must not exist yet.
"""

import hashlib
import json
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path

import mpmath as mp

from exact import solve

ROOT = Path(__file__).resolve().parents[3]
KEY = ROOT / "tests/fixtures/cholesky/keys.json"
MASK = (1 << 64) - 1
SEED = 0xB175_0F_C0DE
PER_ORDER = 8


class Rng:
    """SplitMix64, as `Rng` in tests/support/cholesky_checks.rs."""

    def __init__(self, state):
        self.state = state

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def symmetric(self):
        return float(self.next() >> 11) * 2.0**-52 - 1.0


def random_spd(rng, n):
    g = [rng.symmetric() for _ in range(n * n)]
    a = [0.0] * (n * n)
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            for k in range(n):
                s += g[i * n + k] * g[j * n + k]
            a[i * n + j] = s
            a[j * n + i] = s
    k = rng.next() % 21
    m = float(rng.next() % 1024)
    shift = float(n) / 3.0 * 2.0**-k * (1.0 + m / 1024.0)
    for i in range(n):
        a[i * n + i] += shift
    return a


def factor(n, a):
    """The factor of `factor_unchecked`, or None when it refuses. The inputs here never reach a refusal."""
    l = [0.0] * (n * n)
    threshold = 1.0 * n * 2.0**-52
    for j in range(n):
        diagonal = a[j * n + j]
        pivot = diagonal
        for k in range(j):
            pivot -= l[j * n + k] * l[j * n + k]
        if not (math.isfinite(pivot) and pivot > 0 and pivot > threshold * diagonal):
            return None
        root = math.sqrt(pivot)
        l[j * n + j] = root
        for i in range(j + 1, n):
            s = a[i * n + j]
            for k in range(j):
                s -= l[i * n + k] * l[j * n + k]
            l[i * n + j] = s / root
    return l


def forward(n, l, x, start):
    for i in range(start, n):
        s = x[i]
        for k in range(start, i):
            s -= l[i * n + k] * x[k]
        x[i] = s / l[i * n + i]


def backward(n, l, x, stop):
    for i in range(n - 1, stop - 1, -1):
        dot = 0.0
        for k in range(i + 1, n):
            dot += l[k * n + i] * x[k]
        x[i] = (x[i] - dot) / l[i * n + i]


def solve_f64(n, l, b):
    x = list(b)
    forward(n, l, x, 0)
    backward(n, l, x, 0)
    return x


def inverse_f64(n, l):
    inv = [0.0] * (n * n)
    for j in range(n):
        x = [0.0] * n
        x[j] = 1.0
        forward(n, l, x, j)
        backward(n, l, x, j)
        for i in range(j, n):
            inv[i * n + j] = x[i]
            inv[j * n + i] = x[i]
    return inv


def scaled_condition_f64(n, a, inv):
    d = [math.sqrt(a[i * n + i]) for i in range(n)]
    norm = norm_inverse = 0.0
    for j in range(n):
        column = column_inverse = 0.0
        for i in range(n):
            entry = a[i * n + j] if i >= j else a[j * n + i]
            column += abs(entry) / d[i] / d[j]
            column_inverse += abs(inv[i * n + j]) * d[i] * d[j]
        norm = max(norm, column)
        norm_inverse = max(norm_inverse, column_inverse)
    return norm * norm_inverse


def digest(values):
    return hashlib.sha256(b"".join(struct.pack("<d", v) for v in values)).hexdigest()


def bits_key():
    rng = Rng(SEED)
    systems = []
    for n in range(1, 65):
        for t in range(PER_ORDER):
            a = random_spd(rng, n)
            b = [rng.symmetric() for _ in range(n)]
            l = factor(n, a)
            if l is None:
                raise SystemExit(f"order {n} system {t}: refused")
            x = solve_f64(n, l, b)
            inv = inverse_f64(n, l)
            c = scaled_condition_f64(n, a, inv)
            if not all(math.isfinite(v) for v in x + inv + [c]):
                raise SystemExit(f"order {n} system {t}: not finite")
            systems.append({"n": n, "system": t, "factor": digest(l), "solution": digest(x),
                            "inverse": digest(inv), "condition": digest([c]), "condition_value": repr(c)})
    return {"format": "cholesky-solver-bits-v1", "seed": SEED, "per_order": PER_ORDER, "systems": systems}


def exact_condition(n, a):
    """Route 1: the exact inverse, then the norms at 60 digits."""
    fa = [[Fraction(a[i * n + j]) for j in range(n)] for i in range(n)]
    x, pivots = solve(fa, [[Fraction(int(i == j)) for j in range(n)] for i in range(n)])
    if pivots is None or not all(p > 0 for p in pivots):
        return None
    with mp.workdps(60):
        to = lambda q: mp.mpf(q.numerator) / q.denominator
        d = [mp.sqrt(to(fa[i][i])) for i in range(n)]
        norm = max(sum(abs(to(fa[i][j])) / (d[i] * d[j]) for i in range(n)) for j in range(n))
        norm_inverse = max(sum(abs(to(x[i][j])) * d[i] * d[j] for i in range(n)) for j in range(n))
        return norm * norm_inverse


def mp_condition(n, a):
    """Route 2: mpmath's LU inverse and the norms at 90 digits."""
    with mp.workdps(90):
        m = mp.matrix([[mp.mpf(a[i * n + j]) for j in range(n)] for i in range(n)])
        inv = mp.inverse(m)
        d = [mp.sqrt(m[i, i]) for i in range(n)]
        norm = max(sum(abs(m[i, j]) / (d[i] * d[j]) for i in range(n)) for j in range(n))
        norm_inverse = max(sum(abs(inv[i, j]) * d[i] * d[j] for i in range(n)) for j in range(n))
        return norm * norm_inverse


def condition_key():
    key = json.loads(KEY.read_text(encoding="utf-8"))
    cases = []
    worst = mp.mpf(0)
    for case in key["cases"]:
        if "a" not in case or case["group"] == "upper":
            continue
        n = case["n"]
        a = [float(v) for v in case["a"]]
        c1 = exact_condition(n, a)
        if c1 is None:
            continue
        c2 = mp_condition(n, a)
        with mp.workdps(90):
            gap = abs(c1 - c2) / c1
        if gap > mp.mpf(10) ** -40:
            raise SystemExit(f"{case['name']}: routes disagree by {mp.nstr(gap, 3)}")
        worst = max(worst, gap)
        cases.append({"name": case["name"], "n": n, "condition": mp.nstr(c1, 25, strip_zeros=False)})
    print(json.dumps({"largest_route_disagreement": mp.nstr(worst, 3)}), file=sys.stderr)
    return {"format": "cholesky-solver-condition-v1", "cases": cases}, mp.nstr(worst, 3)


def main():
    out = Path(sys.argv[1]).resolve()
    if out.is_relative_to(ROOT) and out != ROOT / "tests/fixtures/cholesky_solver":
        sys.exit("Write the key to a new folder outside the repository.")
    out.mkdir(parents=False, exist_ok=False)
    condition, worst = condition_key()
    files = {"condition.json": condition, "bits.json": bits_key()}
    entries = {}
    for name, value in files.items():
        raw = (json.dumps(value, indent=1) + "\n").encode("utf-8")
        (out / name).write_bytes(raw)
        entries[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    manifest = {
        "format": "cholesky-solver-reference-v1",
        "inputs": {"keys.json": hashlib.sha256(KEY.read_bytes()).hexdigest()},
        "routes": {
            "condition.json": "route 1: exact rational inverse (Python integers), norms at 60 digits in mpmath; "
                              "route 2: mpmath LU inverse and norms at 90 digits; agreement within 1e-40 relative",
            "bits.json": "emulation of the documented operation order in Python binary64 arithmetic",
        },
        "largest_route_disagreement": worst,
        "conditions": len(condition["cases"]),
        "bit_systems": len(files["bits.json"]["systems"]),
        "native_calls_for_expected_answers": 0,
        "files": entries,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
