# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Write independent answer keys for sBG mean churn and the constant-churn baseline.

Usage: python3 -B generate.py OUTPUT_DIR   writes cases.json and edge.json there (refuses to overwrite)
       python3 -B generate.py --check      regenerates both in memory and compares them with the files here
       python3 -B generate.py --manifest   writes manifest.json here and ../sbg_baseline.seal.json
                                           from the files present, after the --check comparison passes

Every input is a short decimal string, converted to its exact binary64 rational.
Mean churn, the discounted comparison and the baseline probability are exact
fractions. Logarithms use Decimal at 80 and 110 digits, and the two runs must
agree to 60 digits. Each answer is written with 30 significant digits. No
library output supplies an answer. The inputs come from a seeded generator.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as F
import json
import pathlib
import random
import sys

SEED = 20261112
DIGITS = 30


def exact(text):
    return F(float(text))


def decimal_text(value, digits=DIGITS):
    with localcontext() as c:
        c.prec = digits
        if isinstance(value, F):
            d = Decimal(value.numerator) / Decimal(value.denominator)
        else:
            d = +value
    return format(d, "e") if d != 0 else "0"


def ln(value, prec):
    with localcontext() as c:
        c.prec = prec
        return (Decimal(value.numerator) / Decimal(value.denominator)).ln()


def log_likelihood(s, p, prec):
    """sum (s[t-1]-s[t]) ln(p (1-p)^(t-1)) + n s[n] ln(1-p), p an exact fraction."""
    lp, lq = ln(p, prec), ln(1 - p, prec)
    n = len(s) - 1
    with localcontext() as c:
        c.prec = prec
        total = Decimal(0)
        for t in range(1, n + 1):
            total += Decimal(s[t - 1] - s[t]) * (lp + Decimal(t - 1) * lq)
        total += Decimal(n) * Decimal(s[n]) * lq
        return total


def checked_log_likelihood(s, p):
    a, b = log_likelihood(s, p, 80), log_likelihood(s, p, 110)
    with localcontext() as c:
        c.prec = 120
        if a != 0 and abs((a - b) / b) > Decimal("1e-60"):
            raise RuntimeError("Logarithm runs disagree")
    return decimal_text(b)


def number(rng, low, high):
    mantissa = rng.randint(1000, 9999)
    exponent = rng.randint(low, high)
    return f"{mantissa // 1000}.{mantissa % 1000:03d}e{exponent}"


def cohort(rng):
    periods = rng.randint(2, 24)
    s = [rng.randint(1, 10 ** rng.randint(1, 12))]
    for _ in range(periods):
        keep = rng.choice([1.0, rng.uniform(0.3, 1.0), rng.uniform(0.9, 1.0)])
        s.append(int(s[-1] * keep))
    return s


def cases():
    rng = random.Random(SEED)
    rows = []
    pairs = [(number(rng, -6, 6), number(rng, -6, 6)) for _ in range(80)]
    pairs += [("3.25e-200", "7.5e100"), ("6.125e150", "2.5e-150"), ("4.375e-3", "4.375e-3")]
    for i, (a, b) in enumerate(pairs):
        x, y = exact(a), exact(b)
        rows.append({"id": f"mean-{i}", "operation": "mean_churn", "alpha": a, "beta": b,
                     "expected": decimal_text(x / (x + y))})
    discounts = ["0", "4.5e-9", "1.5e-3", "2.75e-2", "0.0875", "0.3125", "1.25", "6.5"]
    for i in range(80):
        a, b = number(rng, -4, 4), number(rng, -4, 4)
        d = discounts[i % len(discounts)] if i < 40 else number(rng, -5, 0)
        x, y, z = exact(a), exact(b), exact(d)
        mean = x / (x + y)
        rows.append({"id": f"comparison-{i}", "operation": "mean_churn_discounted_lifetime",
                     "alpha": a, "beta": b, "discount": d,
                     "expected": decimal_text((1 + z) / (z + mean))})
    for i in range(60):
        s = cohort(rng)
        p = f"{rng.randint(1, 9999)}e-4" if i % 3 else number(rng, -9, -1)
        rows.append({"id": f"likelihood-{i}", "operation": "geometric_log_likelihood",
                     "survivors": s, "p": p, "expected": checked_log_likelihood(s, exact(p))})
    fits = [cohort(rng) for _ in range(60)]
    fits += [[400, 400, 400], [27, 0, 0], [27, 0, 0, 0], [1, 0, 0], [2, 1, 1, 1], [10 ** 18, 10 ** 18 - 1, 3]]
    for i, s in enumerate(fits):
        departed, exposure = s[0] - s[-1], sum(s[:-1])
        if departed == 0 or departed >= exposure:
            expected = None
        else:
            p = F(departed, exposure)
            expected = {"p": decimal_text(p), "log_likelihood": checked_log_likelihood(s, p)}
        rows.append({"id": f"baseline-{i}", "operation": "geometric_baseline",
                     "survivors": s, "expected": expected})
    return json.dumps(rows, indent=1) + "\n"


# Hand-chosen edge inputs: a shape far below the other, two tiny equal
# shapes, and a large discount. None of these inputs is refused by the
# functions they key, so each row records an answer.
EDGE_PAIRS = [("2", "1e-20"), ("1e-20", "1e-20"), ("0.5", "2"), ("2", "7")]
EDGE_DISCOUNTS = ["0", "16"]


def edge_cases():
    rows = []
    for i, (a, b) in enumerate(EDGE_PAIRS):
        x, y = exact(a), exact(b)
        mean = x / (x + y)
        rows.append({"id": f"edge-mean-{i}", "operation": "mean_churn", "alpha": a, "beta": b,
                     "expected": decimal_text(mean)})
        for d in EDGE_DISCOUNTS:
            z = exact(d)
            rows.append({"id": f"edge-comparison-{i}-{d}", "operation": "mean_churn_discounted_lifetime",
                         "alpha": a, "beta": b, "discount": d,
                         "expected": decimal_text((1 + z) / (z + mean))})
    return json.dumps(rows, indent=1) + "\n"


OUTPUTS = {"cases.json": cases, "edge.json": edge_cases}


def check(here):
    same = True
    for name, make in OUTPUTS.items():
        ok = (here / name).read_text() == make()
        print(name, "reproduced byte for byte" if ok else "differs")
        same = same and ok
    return same


def manifest(here):
    import hashlib
    files = {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
             for p in sorted(here.iterdir()) if p.name != "manifest.json"}
    rows = sum(len(json.loads((here / name).read_text())) for name in OUTPUTS)
    text = json.dumps({"cases": rows, "files": files}, indent=2) + "\n"
    (here / "manifest.json").write_text(text)
    total = len(text.encode()) + sum(f["bytes"] for f in files.values())
    seal = {"manifest_sha256": hashlib.sha256(text.encode()).hexdigest(), "bytes": total,
            "files": len(files) + 1}
    (here.parent / "sbg_baseline.seal.json").write_text(json.dumps(seal, indent=2) + "\n")
    print("wrote manifest.json and sbg_baseline.seal.json:", rows, "cases,", len(files) + 1, "files")


def main():
    here = pathlib.Path(__file__).resolve().parent
    if sys.argv[1:] == ["--check"]:
        raise SystemExit(0 if check(here) else 1)
    if sys.argv[1:] == ["--manifest"]:
        if not check(here):
            raise SystemExit("Refusing to seal answers that the generator does not reproduce")
        manifest(here)
        return
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    for name, make in OUTPUTS.items():
        dest = pathlib.Path(sys.argv[1]) / name
        if dest.exists():
            raise SystemExit("Refusing to replace expected answers")
        dest.write_text(make())
        print("wrote", dest)


if __name__ == "__main__":
    main()
