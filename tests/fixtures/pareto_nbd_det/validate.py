"""Check expected.json by a third route at 80 digits, and check the manifest. Reads only; writes nothing.

Usage: python3 -B validate.py               (every answer, then the manifest if present)
       python3 -B validate.py --manifest    (the manifest only)

The third route writes the discounted expected transactions as

    DET = P(alive) (r + x) / (alpha + T) (beta + T) F(s, delta (beta + T)),

the posterior mean purchase rate times the posterior mean of 1 / (mu + delta) for a customer alive at T, times the
probability of being alive. P(alive) is the alive term of the likelihood over the likelihood of equation (A1), with
the likelihood evaluated in the branch the article gives for the opposite sign of alpha - beta, through the analytic
continuation of mpmath's hyp2f1 (for alpha = beta both branches coincide). F(s, z) = exp(z) E_s(z) is the time integral
of exp(-z v) (1 + v)^(-s) over v > 0. Neither the generator's routes nor mpmath's hyperu and expint are used for F.
Every recomputed value must round to the same binary64 number as the key.
"""

import hashlib
import json
import sys
from pathlib import Path

import mpmath as mp

mp.mp.dps = 80
root = Path(__file__).resolve().parent


def check_manifest():
    count = 0
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, record in manifest["files"].items():
        raw = (root / name).read_bytes()
        if not (hashlib.sha256(raw).hexdigest() == record["sha256"] and len(raw) == record["bytes"]):
            raise AssertionError(name)
        count += 1
    return count


if sys.argv[1:] == ["--manifest"]:
    print(json.dumps({"status": "passed", "manifest_checks": check_manifest()}))
    sys.exit(0)


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


def time_integral(S, Z):
    """exp(z) E_s(z) as the integral over v > 0 of exp(-z v) (1 + v)^(-s), in y = (z + s) v."""
    with mp.workdps(mp.mp.dps + 20 + int(mp.log10(1 + S))):
        c = 1 / (Z + S)
        zc = Z * c

        def tail(y):
            bound = mp.exp(-zc * y - S * mp.log1p(c * y)) / zc
            if S > 1:
                bound = min(bound, mp.exp((1 - S) * mp.log1p(c * y)) / (c * (S - 1)))
            return bound

        points, y = [mp.mpf(0)], mp.mpf(1) / 2
        while True:
            points.append(y)
            if tail(y) < mp.mpf(10) ** (-(mp.mp.dps + 10)):
                break
            y *= 2
        return +(c * mp.quad(lambda y: mp.exp(-zc * y - S * mp.log1p(c * y)), points))


# hyp2f1 sums its series term by term; with r + x + s near 10000 and an argument near 1 the terms peak after tens of
# thousands of terms, beyond mpmath's default limit. The limit only lets the same series run longer.
MAXTERMS = 10**6


def log_probability_alive(R, A, S, B, X, TX, T):
    """ln P(alive): alive term over likelihood (A1), with the branch for the opposite sign of alpha - beta."""
    with mp.workdps(mp.mp.dps + 40 + int(mp.log10(1 + R + S + X))):
        K = R + S + X
        if A >= B:  # the article's alpha <= beta formula, by analytic continuation
            first = mp.hyp2f1(K, R + X, K + 1, (B - A) / (B + TX), maxterms=MAXTERMS) * mp.exp(-K * mp.log(B + TX))
            second = mp.hyp2f1(K, R + X, K + 1, (B - A) / (B + T), maxterms=MAXTERMS) * mp.exp(-K * mp.log(B + T))
        else:  # the article's alpha >= beta formula, by analytic continuation
            first = mp.hyp2f1(K, S + 1, K + 1, (A - B) / (A + TX), maxterms=MAXTERMS) * mp.exp(-K * mp.log(A + TX))
            second = mp.hyp2f1(K, S + 1, K + 1, (A - B) / (A + T), maxterms=MAXTERMS) * mp.exp(-K * mp.log(A + T))
        alive = mp.exp(-(R + X) * mp.log(A + T) - S * mp.log(B + T))
        return +(mp.log(alive) - mp.log(alive + S / K * (first - second)))


expected = json.loads((root / "expected.json").read_text(encoding="utf-8"))
inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
if [c["id"] for c in expected["fixed"]] != [c["id"] for c in inputs["fixed"]]:
    raise AssertionError("fixed input/expected id mismatch")
checks, largest = 0, 0.0
for case, row in zip(inputs["fixed"], expected["fixed"]):
    R, A, S, B, TX, T, D = map(exact, (case["r"], case["alpha"], case["s"], case["beta"], case["tx"], case["t"], case["delta"]))
    X = mp.mpf(case["x"])
    det = mp.exp(log_probability_alive(R, A, S, B, X, TX, T)) * (R + X) / (A + T) * (B + T) * time_integral(S, D * (B + T))
    largest = max(largest, float(abs(det / exact(row["det"]) - 1)))
    if not float(det) == row["det"]:
        raise AssertionError((case["id"], mp.nstr(det, 25), row["det"]))
    checks += 1

manifest_checks = check_manifest() if (root / "manifest.json").exists() else 0
print(json.dumps({
    "status": "passed",
    "answer_checks": checks,
    "manifest_checks": manifest_checks,
    "precision_digits": 80,
    "largest_difference_to_third_route": mp.nstr(largest, 3),
    "method": "opposite branch of equation A1 by analytic continuation of hyp2f1, and the time integral for exp(z) E_s(z)",
}, indent=1))
