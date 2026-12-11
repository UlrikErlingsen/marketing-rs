#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Random sweep of clv::discounted_transactions_value against the exact product.

Usage: python3 -B sweep.py WORK_FOLDER [COUNT] [SEED]

Draws COUNT triples (default 1,000,000) over the whole binary64 range, writes them to WORK_FOLDER, runs the ignored
test `sweep_dump` in tests/customer_value_keys.rs with an optimized build, and compares every answer with the exact
product rounded by route 1 of generate.py (fractions.Fraction and integer rounding). Prints the largest error in units
in the last place, the number of disagreements, and the refusals by reason as JSON. Exits with status 1 on any
disagreement.

It writes only into WORK_FOLDER and into the build folder that CARGO_TARGET_DIR names. It refuses to run when
CARGO_TARGET_DIR is unset, is not an absolute path, or lies inside the repository, because Cargo would then write its
build into the repository.
"""

import json
import math
import os
import random
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402

REASONS = {
    "Margin must be finite.": "margin",
    "The margin is a fraction of revenue and must not exceed 1; enter 0.35 for 35%.": "margin_fraction",
    "Expected spend must be finite and not negative.": "spend",
    "Discounted expected transactions must be finite and not negative.": "transactions",
    "Customer value exceeds the finite numerical range.": "overflow",
    "Customer value is below the smallest normal number.": "underflow",
}


def any_finite(rng):
    """A finite binary64 number with a uniform exponent field, subnormals included, and a random significand."""
    return generate.from_bits(rng.randrange(2047) << 52 | rng.getrandbits(52))


def with_exponent(rng, e):
    """A number with leading bit 2^e and random lower bits; subnormal below 2^-1022."""
    if e < -1022:
        width = e + 1074
        return math.ldexp((1 << width) | rng.getrandbits(width) if width else 1, -1074)
    return math.ldexp(1 + rng.getrandbits(52) / 2**52, e)


def triple(rng):
    kind = rng.random()
    if kind < 0.35:
        # Whole range: each exponent field uniform.
        a, b, c = any_finite(rng), any_finite(rng), any_finite(rng)
    elif kind < 0.80:
        # Product near the representable range: the sum of exponents uniform in -1100..1050.
        total = rng.randint(-1100, 1050)
        x = rng.randint(max(-1074, total - 2046), min(1023, total + 2148))
        y = rng.randint(max(-1074, total - x - 1023), min(1023, total - x + 1074))
        a, b, c = with_exponent(rng, x), with_exponent(rng, y), with_exponent(rng, total - x - y)
    elif kind < 0.95:
        # Within a few units in the last place of the overflow or normal threshold.
        a, b = any_finite(rng), any_finite(rng)
        target = rng.choice([Fraction(2) ** 1024 - Fraction(2) ** 970, Fraction(2) ** -1022,
                             Fraction(2) ** -1022 - Fraction(2) ** -1075])
        c = generate.nearest_finite(target / (Fraction(a) * Fraction(b)))
        if c > 0:
            c = generate.from_bits(min(max(generate.bits(c) + rng.randint(-3, 3), 1), 0x7FEF_FFFF_FFFF_FFFF))
    else:
        # Zeros and invalid values.
        pool = [0.0, -0.0, math.nan, math.inf, -math.inf, -1.0, 5e-324, 1.7976931348623157e308]
        a, b, c = [rng.choice(pool) if rng.random() < 0.5 else any_finite(rng) for _ in range(3)]
    if rng.random() < 0.5:
        a = -a
    if rng.random() < 0.02:
        b = -b
    if rng.random() < 0.02:
        c = -c
    return a, b, c


def main():
    root = Path(__file__).resolve().parents[3]
    target = os.environ.get("CARGO_TARGET_DIR")
    if not target or not Path(target).is_absolute() or Path(target).resolve().is_relative_to(root):
        sys.exit("Set CARGO_TARGET_DIR to the absolute path of a build folder outside the repository.")
    work = Path(sys.argv[1])
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20251113
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    triples = [triple(rng) for _ in range(count)]
    (work / "in.bin").write_bytes(b"".join(struct.pack("<3d", *t) for t in triples))
    env = dict(os.environ, CUSTOMER_VALUE_SWEEP_IN=str(work / "in.bin"), CUSTOMER_VALUE_SWEEP_OUT=str(work / "out.txt"))
    subprocess.run(["cargo", "test", "--locked", "--release", "--test", "customer_value_keys", "--", "--ignored",
                    "--exact", "sweep_dump", "--quiet"], cwd=root, env=env, check=True, stdout=subprocess.DEVNULL)
    answers = (work / "out.txt").read_text(encoding="utf-8").splitlines()
    if len(answers) != count:
        raise AssertionError((len(answers), count))
    worst, disagreements, refusals, values, examples = 0, 0, {}, 0, []
    for (a, b, c), got in zip(triples, answers):
        kind, want = generate.outcome(a, b, c, generate.product_route_1)
        if got.startswith("!"):
            reason = REASONS[got[1:]]
            refusals[reason] = refusals.get(reason, 0) + 1
            ok = kind == "refusal" and want == reason
        else:
            values += 1
            g = generate.from_bits(int(got, 16))
            ok = kind == "value" and (g == want and math.copysign(1, g) == math.copysign(1, want))
            if kind == "value" and math.copysign(1, g) == math.copysign(1, want):
                worst = max(worst, abs(int(got, 16) - generate.bits(want)))
        if not ok:
            disagreements += 1
            if len(examples) < 5:
                examples.append([a.hex(), b.hex(), c.hex(), got, [kind, repr(want)]])
    report = {"triples": count, "seed": seed, "values": values, "refusals": refusals,
              "largest_error_ulp": worst, "disagreements": disagreements, "examples": examples}
    print(json.dumps(report, sort_keys=True))
    sys.exit(1 if disagreements else 0)


if __name__ == "__main__":
    main()
