#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Slopes of the ETS likelihood at 50 digits, for the tables in tests/support/ets_checks.rs.

The mean cost is ln(2 pi S / n) / 2 + 1 / 2 with S the sum of squared one-step errors of the recursion of Hyndman, Koehler,
Snyder and Grose (2002). The slope by each coordinate is a central difference of S with a step of 1e-18, which is right to
more than 25 digits here. Nothing calls the crate.

FITS holds one short and one long history for each of the six forms. The coordinates are those where a fit ends. A fit on
another computer can end a few units further in the last digits, so the derivatives of the slopes are printed as well: a test
moves the expected slope to the fit's own coordinates with them. LIMITS holds points on the bounds of the coordinates.
Run it with Python 3 and mpmath 1.4.1; it takes under a minute.
"""

from mpmath import mp, mpf, nstr

mp.dps = 50
STEP = mpf(10) ** -18

MASK = (1 << 64) - 1


def history(seed, n, period, trend):
    """Whole numbers around 1000 whose level, trend and seasons wander."""
    state = seed

    def pick(k):
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & MASK
        v = state
        v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK
        return (v ^ (v >> 31)) % k

    def towards_zero(a, b):
        return a // b if a >= 0 else -(-a // b)

    level, slope, seasons, out = 1000, 0, [0] * max(period, 1), []
    for t in range(n):
        level += pick(3) - 1
        if trend:
            slope = towards_zero(slope * 7, 8) + 8 * (pick(3) - 1)
            level += towards_zero(slope, 16)
        if period:
            seasons[t % period] += pick(3) - 1
        out.append(level + seasons[t % max(period, 1)] + pick(9) - 4)
    return out


def squares(y, form, period, z):
    """The sum of squared errors, from a level of 1000 with no trend and no seasons."""
    z = list(z)

    def share(v):
        return mpf("1e-4") + (1 - mpf("2e-4")) * v

    alpha = share(z.pop(0))
    beta = alpha * share(z.pop(0)) if form[1] != "N" else mpf(0)
    gamma = (1 - alpha) * share(z.pop(0)) if form[-1] == "A" else mpf(0)
    phi = mpf("0.8") + mpf("0.18") * z.pop(0) if "d" in form else mpf(1)
    period = max(period, 1)
    level, trend, seasons, total = mpf(1000), mpf(0), [mpf(0)] * period, mpf(0)
    for t, value in enumerate(y):
        before = level + phi * trend
        error = value - before - seasons[t % period]
        level = before + alpha * error
        trend = phi * trend + beta * error
        seasons[t % period] += gamma * error
        total += error * error
    return total


def moved(z, *steps):
    z = list(z)
    for i, by in steps:
        z[i] += by
    return z


FITS = [
    ("ANN", 60, 0, 1, "0.23945672988891634"),
    ("AAN", 60, 0, 4, "0.20009984350685384 0.05422980880683523"),
    ("AAdN", 60, 0, 6, "0.2279208398401779 0.07137650532190243 0.8106151867174624"),
    ("ANA", 60, 4, 1, "0.1631853716367504 0.3550815351075463"),
    ("AAA", 60, 4, 2, "0.1331051695543547 0.04398073864535432 0.20711911900641206"),
    ("AAdA", 60, 4, 4, "0.13639146558622972 0.5429564756786769 0.18019665823470973 0.2735855945197312"),
    ("ANN", 1095, 0, 1, "0.27015674591064454"),
    ("AAN", 1095, 0, 1, "0.4283705077422947 0.002317290420654293"),
    ("AAdN", 1095, 0, 1, "0.40934448743894053 0.022330748906050454 0.9203435317943696"),
    ("ANA", 1095, 7, 1, "0.20790872834404917 0.2935786295187399"),
    ("AAA", 1095, 7, 1, "0.33224269110510535 0.0026961781327786904 0.325791697767139"),
    ("AAdA", 1095, 7, 1, "0.28489275196754593 0.06767382074498984 0.29871055550513137 0.6184584757863474"),
]
LIMITS = [
    ("ANN", 60, 0, 1, "0"),
    ("AAN", 60, 0, 4, "0.25 1"),
    ("AAdN", 60, 0, 6, "0 0.5 1"),
    ("ANA", 60, 4, 1, "0.5 0"),
    ("AAA", 60, 4, 2, "0.125 0 1"),
    ("AAdA", 60, 4, 4, "0.25 0 0 0"),
    ("ANN", 1095, 0, 1, "1"),
    ("AAN", 1095, 0, 1, "0 0"),
    ("AAdN", 1095, 0, 1, "0.5 0 0"),
    ("ANA", 1095, 7, 1, "0 1"),
    ("AAA", 1095, 7, 1, "0 0.5 0"),
    ("AAdA", 1095, 7, 1, "0.25 0.125 0 1"),
]

for name, cases in (("FITS", FITS), ("LIMITS", LIMITS)):
    print(name)
    for form, n, period, seed, z in cases:
        y = history(seed, n, period, form[1] != "N")
        # The computer's own number for each coordinate.
        z = [mpf(float(v)) for v in z.split()]
        k = range(len(z))
        s = squares(y, form, period, z)
        up = [squares(y, form, period, moved(z, (i, STEP))) for i in k]
        down = [squares(y, form, period, moved(z, (i, -STEP))) for i in k]
        slopes = [(up[i] - down[i]) / (4 * STEP * s) for i in k]
        row = [f'"{form}"', str(n), str(period), str(seed)]
        row.append("&[" + ", ".join(repr(float(v)) for v in z) + "]")
        row.append("&[" + ", ".join(nstr(v, 14) for v in slopes) + "]")
        if name == "FITS":
            # Row by row: the derivative of slope i by coordinate j. A wider step, for second differences.
            step, bends = mpf(10) ** -12, []
            for i in k:
                for j in k:
                    corners = [
                        squares(y, form, period, moved(z, (i, a * step), (j, b * step)))
                        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))
                    ]
                    second = (corners[0] - corners[1] - corners[2] + corners[3]) / (4 * step**2)
                    bends.append(second / (2 * s) - 2 * slopes[i] * slopes[j])
            row.append("&[" + ", ".join(nstr(v, 8) for v in bends) + "]")
        print("    (" + ", ".join(row) + "),")
