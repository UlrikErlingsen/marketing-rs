#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer keys for geometric carryover (adstock) and its half-life.

The carryover of an input series x with retention r is A[t] = x[t] + r * A[t-1]
with A[-1] = 0. The half-life is h = ln(1/2) / ln(r). The source is
D. G. Clarke (1976), "Econometric measurement of the duration of advertising
effect on sales", Journal of Marketing Research 13(4), 345-357: equation (1)
and the geometric lag on pages 346 to 347, and the duration interval on pages
346 and 348. The recurrence is derived from equation (1) with b_j = r^j.

Inputs come from two files in tests/fixtures/adstock/. inputs.tsv holds synthetic
inputs written for these tests, with no generator or seed kept; this script reads it and never writes it. limits.tsv holds the
cases nearest the limits; this script builds it from exact operations (powers of
two, neighbours of binary64 numbers, correctly rounded decimal conversion) and
writes it.

Every value comes from Python, never from the Rust crate:

  two_step     the binary64 recurrence the crate computes: the exact product
               r * B[t-1] rounded once to binary64, then the exact sum with x[t]
               rounded once, round to nearest even, gradual underflow kept. Each
               rounding is CPython's correctly rounded int / int division of
               exact fractions.Fraction values. A rational has no sign of zero,
               so a zero takes the sign IEEE 754 gives it. Every value is also
               compared bit for bit with CPython's own float multiply and add.
  lower, upper the binary64 numbers within the stated error bound of the exact
               recurrence. A[t] is computed exactly as a dyadic rational, and
               E = ((1 + u)^(2n) - 1) * A + k * (1 + u)^(2n) * 2^-1075 with
               u = 2^-53, n the period counted from 1 and k the number of the
               first n periods whose exact product r * B[t-1] is positive and
               below 2^-1022. lower is the smallest binary64 number not below
               max(0, A - E) and upper the largest not above A + E, both found by
               exact comparison. A binary64 value lies within the bound exactly
               when it lies from lower to upper. The script checks that every
               two_step value does.
  half-life    ln(0.5) / ln(r) by two routes that must round to the same
               binary64 number: Python's decimal module at 220 significant
               digits (checked against 160), and mpmath at 800 bits, whose exact
               binary value is rounded here by int / int division. The key
               shows the decimal value rounded to 50 significant digits, which
               rounds to the same binary64 number.

Usage: python3 -I tools/reference/adstock/generate.py [--overwrite]
Without --overwrite the script refuses to replace existing files.
"""
import hashlib
import json
import math
import platform
import struct
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "tests/fixtures/adstock"
MAX = sys.float_info.max
TINY = math.ldexp(1.0, -1074)
OUTPUTS = ("limits.tsv", "recurrence.tsv", "half_life.tsv", "batch.tsv", "manifest.json")


def from_hex(text):
    return struct.unpack(">d", bytes.fromhex(text))[0]


def to_hex(value):
    return struct.pack(">d", value).hex()


def values(text):
    return [from_hex(v) for v in text.split(",")] if text else []


def joined(xs):
    return ",".join(map(to_hex, xs))


# Dyadic rationals m * 2^e as (m, e), exact.
def dyadic(x):
    n, d = Fraction(x).as_integer_ratio()
    return n, -(d.bit_length() - 1)


def d_mul(a, b):
    return a[0] * b[0], a[1] + b[1]


def d_add(a, b):
    e = min(a[1], b[1])
    return (a[0] << (a[1] - e)) + (b[0] << (b[1] - e)), e


def d_neg(a):
    return -a[0], a[1]


def d_cmp(a, b):
    m, _ = d_add(a, d_neg(b))
    return (m > 0) - (m < 0)


def nearest(q):
    """The binary64 number nearest the nonnegative dyadic q, ties to even, or None beyond the finite range."""
    m, e = q
    try:
        return float(m << e) if e >= 0 else m / (1 << -e)
    except OverflowError:
        return None


def round_up(q):
    """The smallest binary64 number not below the nonnegative dyadic q (q at most the largest finite number)."""
    f = nearest(q)
    assert f is not None and f <= MAX
    if d_cmp(dyadic(f), q) < 0:
        f = math.nextafter(f, math.inf)
    return f


def round_down(q):
    """The largest binary64 number not above the nonnegative dyadic q."""
    f = nearest(q)
    if f is None or f > MAX:
        return MAX
    if d_cmp(dyadic(f), q) > 0:
        f = math.nextafter(f, -math.inf)
    return f


# The two-step binary64 recurrence through exact fractions.
def rounded(q):
    try:
        return q.numerator / q.denominator
    except OverflowError:
        return None


def negative(value):
    return math.copysign(1.0, value) < 0


def multiply(left, right):
    product = rounded(Fraction(left) * Fraction(right))
    if product == 0:
        return -0.0 if negative(left) != negative(right) else 0.0
    return product


def add(left, right):
    total = rounded(Fraction(left) + Fraction(right))
    if total == 0:
        return -0.0 if negative(left) and negative(right) else 0.0
    return total


def two_step(r, xs):
    """The two-step binary64 recurrence, or None when a sum overflows."""
    out = []
    a = 0.0
    for x in xs:
        p = multiply(r, a)
        s = add(x, p)
        if s is None or s > MAX:
            return None
        native = x + r * a
        if struct.pack(">d", native) != struct.pack(">d", s):
            sys.exit(f"self-check failed: native float {native!r} differs from exact rounding {s!r}")
        a = s
        out.append(a)
    return out


SMALL_NORMAL = (1, -1022)
GROWTH = (2**53 + 1) ** 2  # (1 + u)^2 = GROWTH * 2^-106
HALF_TINY = (1, -1075)


def bracket(r, xs, ys):
    """lower and upper of every period: the binary64 numbers within the stated bound of the exact recurrence."""
    lows, highs = [], []
    exact = (0, 0)
    growth = (1, 0)  # (1 + u)^(2n)
    k = 0
    previous = 0.0
    rd = dyadic(r)
    for n, (x, y) in enumerate(zip(xs, ys), start=1):
        product = d_mul(rd, dyadic(previous))
        if product[0] > 0 and d_cmp(product, SMALL_NORMAL) < 0:
            k += 1
        exact = d_add(dyadic(x), d_mul(rd, exact))
        growth = (growth[0] * GROWTH, growth[1] - 106)
        excess = d_add(growth, d_neg((1, 0)))
        bound = d_add(d_mul(excess, exact), d_mul((k * growth[0], growth[1]), HALF_TINY))
        low = d_add(exact, d_neg(bound))
        low = round_up(low) if low[0] > 0 else 0.0
        high = round_down(d_add(exact, bound))
        if not low <= y <= high:
            sys.exit(f"two_step value {y!r} at period {n} is outside the stated bound [{low!r}, {high!r}]")
        lows.append(low)
        highs.append(high)
        previous = y
    return lows, highs


def valid_retention(r):
    return 0.0 <= r <= 1.0  # False for a NaN


def valid_series(xs):
    return bool(xs) and all(math.isfinite(x) and x >= 0.0 for x in xs)


def series_status(r, xs):
    """The refusal the crate must return before any arithmetic, or None."""
    if not valid_retention(r):
        return "retention"
    if not valid_series(xs):
        return "input"
    return None


def half_life_decimal(r, prec):
    with localcontext() as ctx:
        ctx.prec = prec
        return Decimal(0.5).ln() / Decimal(r).ln()


def half_life_mpmath(r):
    with mp.workprec(800):
        value = mp.log(mp.mpf(0.5)) / mp.log(mp.mpf(r))
        man, exp = mp.mpf(value).man_exp
        assert man > 0  # ln(0.5) / ln(r) is positive for 0 < r < 1
        return nearest((int(man), int(exp)))


# The cases nearest the limits, from exact operations only.
def limit_cases():
    max_ulp = math.ldexp(1.0, 971)  # spacing of binary64 numbers just below the largest finite number
    above_half = math.nextafter(0.5, 1.0)
    below_one = math.nextafter(1.0, 0.0)
    r08 = float("0.8")
    lines = []

    def rec(name, r, xs):
        lines.append(("recurrence", name, to_hex(r), joined(xs)))

    def half(name, r):
        lines.append(("half", name, to_hex(r), "-"))

    def batch(name, rs, rows):
        series = "none" if rows is None else ";".join(joined(row) for row in rows)
        lines.append(("batch", name, joined(rs), series))

    for r_name, r in (("zero", 0.0), ("half", 0.5), ("one", 1.0)):
        for x_name, x in (("zero", 0.0), ("tiny", TINY), ("one", 1.0), ("max", MAX)):
            rec(f"single_{r_name}_{x_name}", r, [x])
    rec("negative_zero_first", 0.5, [-0.0, 1.0])
    rec("negative_zero_both", -0.0, [-0.0, -0.0, 1.0])
    rec("negative_zero_after_input", -0.0, [1.0, -0.0])
    rec("max_exact_retention_one", 1.0, [MAX - max_ulp, max_ulp])
    rec("max_exact_retention_half", 0.5, [math.ldexp(1.0, 1023), MAX - math.ldexp(1.0, 1022)])
    rec("max_kept", 1.0, [MAX, 0.0])
    rec("max_rounds_back", 1.0, [MAX, max_ulp / 4])
    rec("max_tie_overflows", 1.0, [MAX, max_ulp / 2])
    rec("max_just_over", 1.0, [MAX, max_ulp])
    rec("max_retention_below_one", below_one, [MAX, max_ulp])
    rec("overflow_power_of_two", 1.0, [math.ldexp(1.0, 1023), math.ldexp(1.0, 1023)])
    rec("overflow_late", 0.5, [1.0, MAX, MAX, 2.0])
    rec("overflow_last", 1.0, [1.0, 2.0, 3.0, MAX, MAX])
    rec("invalid_after_overflow", 0.5, [1.0, MAX, MAX, -1.0])
    rec("nan_after_overflow", 0.5, [1.0, MAX, MAX, math.nan])
    rec("infinity_last", 0.5, [1.0, 2.0, math.inf])
    rec("negative_tiny", 0.5, [1.0, -TINY])
    rec("negative_retention_tiny", -TINY, [1.0])
    rec("retention_above_one_and_bad_input", math.nextafter(1.0, 2.0), [-1.0])
    rec("tiny_retention_max_input", TINY, [MAX, MAX])
    rec("tiny_retention_tiny_input", TINY, [TINY, TINY, 1.0])
    rec("subnormal_tie_to_zero", 0.5, [TINY, 0.0, 0.0])
    rec("subnormal_stall_above_half", above_half, [TINY, 0.0, 0.0, 0.0])
    rec("subnormal_stall_three_quarters", 0.75, [5 * TINY, 0.0, 0.0, 0.0, 0.0, 0.0])
    rec("subnormal_stall_point_eight", r08, [5 * TINY, 0.0, 0.0, 0.0])
    rec("subnormal_decay_point_two", 0.2, [3 * TINY, 0.0, 0.0, 0.0])
    rec("subnormal_held_at_one", 1.0, [TINY, 0.0, 0.0])
    rec("subnormal_sum_exact", 0.5, [math.ldexp(1.0, -1023), math.ldexp(1.0, -1024), TINY])
    rec("normal_to_subnormal_to_zero", float("1e-4"), [float("1e-300")] + [0.0] * 7 + [7.0])
    for zeros in (518, 519):
        rec(f"dark_stretch_{zeros}", 0.2, [1e4] + [0.0] * zeros + [5e4])
    rec("stall_point_eight_long", r08, [1.0] + [0.0] * 4000)
    rec("stall_point_eight_then_input", r08, [1.0] + [0.0] * 3400 + [3.0, 0.0])
    rec("retention_below_one_long", below_one, [1.0] * 2000)
    half("tiny_times_two", 2 * TINY)
    half("largest_subnormal", math.nextafter(math.ldexp(1.0, -1022), 0.0))
    half("one_minus_two_ulps", math.nextafter(below_one, 0.0))
    half("just_above_half", above_half)
    half("point_eight", r08)
    half("negative_tiny", -TINY)
    half("negative_infinity", -math.inf)
    half("above_one", math.nextafter(1.0, 2.0))
    batch("no_rows", [], None)
    batch("no_rows_one_retention", [0.5], None)
    batch("two_empty_rows", [0.5, 0.5], [[], []])
    batch("more_retentions", [0.5, 0.5], [[1.0]])
    batch("ragged_second_longer", [0.5, 0.5], [[1.0, 2.0], [1.0, 2.0, 3.0]])
    batch("ragged_second_shorter", [0.5, 0.5], [[1.0, 2.0], [1.0]])
    batch("ragged_second_empty", [0.5, 0.5], [[1.0, 2.0], []])
    batch("ragged_middle_shorter", [0.5, 0.5, 0.5], [[1.0, 2.0], [1.0], [1.0, 2.0]])
    batch("overflow_then_bad_retention", [0.5, math.nan], [[MAX, MAX], [1.0, 1.0]])
    batch("overflow_then_negative_input", [0.5, 0.5], [[MAX, MAX], [1.0, -1.0]])
    batch("bad_input_then_bad_retention", [0.5, 2.0], [[1.0, math.nan], [1.0, 1.0]])
    batch("overflow_second_row", [0.5, 1.0], [[1.0, 1.0], [MAX, MAX]])
    batch("single_row", [0.75], [[4.0, 0.0, 2.0]])
    batch("negative_zero_rows", [-0.0, 0.5], [[-0.0, 1.0], [-0.0, -0.0]])
    batch("subnormal_rows", [0.5, r08, 1.0], [[TINY, 0.0], [5 * TINY, 0.0], [TINY, TINY]])
    batch("edge_retentions", [0.0, TINY, below_one, 1.0], [[1.0, 2.0, 3.0]] * 4)
    return ["\t".join(line) + "\n" for line in lines]


def main():
    args = sys.argv[1:]
    overwrite = "--overwrite" in args
    if [a for a in args if a != "--overwrite"]:
        sys.exit(__doc__)
    existing = [name for name in OUTPUTS if (DEST / name).exists()]
    if existing and not overwrite:
        sys.exit(f"refusing to replace {', '.join(existing)}; pass --overwrite to replace them")

    limits = "".join(limit_cases())
    (DEST / "limits.tsv").write_text(limits)
    inputs = (DEST / "inputs.tsv").read_text() + limits
    lines = [line.split("\t") for line in inputs.split("\n") if line]
    if any(len(c) != 4 for c in lines):
        sys.exit("every input line has four tab-separated fields")
    names = [(c[0], c[1]) for c in lines]
    if len(set(names)) != len(names):
        sys.exit("an input name repeats")

    recurrence, halves, batches = [], [], []
    counts = {"recurrence": {}, "half_life": {}, "batch": {}}
    periods = 0
    for kind, name, retention, series in lines:
        if kind == "recurrence":
            r, xs = from_hex(retention), values(series)
            status = series_status(r, xs)
            fields = ["-", "-", "-"]
            if status is None:
                ys = two_step(r, xs)
                if ys is None:
                    status = "overflow"
                else:
                    status = "ok"
                    lows, highs = bracket(r, xs, ys)
                    fields = [joined(ys), joined(lows), joined(highs)]
                    periods += len(ys)
            recurrence.append("\t".join([name, status, *fields]) + "\n")
            counts["recurrence"][status] = counts["recurrence"].get(status, 0) + 1
        elif kind == "half":
            r = from_hex(retention)
            if not valid_retention(r):
                status, value, digits = "retention", "-", "-"
            elif r == 1.0:
                status, value, digits = "infinite_half_life", "-", "-"
            elif r == 0.0:
                status, value, digits = "ok", to_hex(0.0), "0"
            else:
                fine, coarse = half_life_decimal(r, 220), half_life_decimal(r, 160)
                if float(fine) != float(coarse):
                    sys.exit(f"half-life {name}: 160 and 220 digits round differently")
                if half_life_mpmath(r) != float(fine):
                    sys.exit(f"half-life {name}: decimal and mpmath round differently")
                with localcontext() as ctx:
                    ctx.prec = 50
                    shown = +fine
                if float(shown) != float(fine):
                    sys.exit(f"half-life {name}: 50 digits round differently")
                status, value, digits = "ok", to_hex(float(fine)), str(shown)
            halves.append(f"{name}\t{status}\t{value}\t{digits}\n")
            counts["half_life"][status] = counts["half_life"].get(status, 0) + 1
        elif kind == "batch":
            rs = values(retention)
            rows = [] if series == "none" else [values(row) for row in series.split(";")]
            if not rows:
                status = "no_rows"
            elif len(rows) != len(rs) or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
                status = "shape"
            else:
                status = next((s for s in (series_status(r, xs) for r, xs in zip(rs, rows)) if s), None)
            out = "-"
            if status is None:
                computed = [two_step(r, xs) for r, xs in zip(rs, rows)]
                if any(ys is None for ys in computed):
                    status = "overflow"
                else:
                    status, out = "ok", ";".join(joined(ys) for ys in computed)
            batches.append(f"{name}\t{status}\t{out}\n")
            counts["batch"][status] = counts["batch"].get(status, 0) + 1
        else:
            sys.exit(f"unknown input kind {kind!r}")

    written = {"recurrence.tsv": "".join(recurrence), "half_life.tsv": "".join(halves), "batch.tsv": "".join(batches)}
    for name, text in written.items():
        (DEST / name).write_text(text)

    def digest(path):
        data = path.read_bytes()
        return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    sealed = ("LICENSE-APACHE", "LICENSE-MIT", "README.md", "inputs.tsv", "limits.tsv", *written)
    manifest = {
        "schema": 1,
        "author": "Ulrik Øhrn Erlingsen",
        "licence": "MIT OR Apache-2.0",
        "origin": "Original synthetic inputs. inputs.tsv was written for these tests, with no generator or seed "
        "kept; limits.tsv is built by the generator from "
        "exact operations. Every key is computed from them by the generator with exact rational arithmetic and, "
        "for the half-life, 220-digit decimal and 800-bit mpmath logarithms. No output of the Rust crate is read.",
        "generator": {
            "path": "tools/reference/adstock/generate.py",
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "mpmath": mp.__version__,
            "mpmath_backend": mp.libmp.BACKEND,
        },
        "tolerances": {
            "two_step": "bit for bit",
            "lower_upper": "every returned value lies from lower to upper, which is the same as lying within the "
            "stated bound of the exact recurrence",
            "half_life": "4 units in the last place against the correctly rounded value",
        },
        "ok_periods": periods,
        "counts": counts,
        "files": {name: digest(DEST / name) for name in sealed},
    }
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    print(json.dumps({"counts": counts, "ok_periods": periods}, sort_keys=True))


if __name__ == "__main__":
    main()
