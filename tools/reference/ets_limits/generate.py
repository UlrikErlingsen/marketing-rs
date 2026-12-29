#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""ETS fits near a limit of their coefficients, at 40 digits.

The numbers in tests/ets_limits.rs come from here. The recursion is that of Hyndman, Koehler, Snyder and Grose (2002) with
known starting states. A root search on the slopes of the sum of squares finds the least one. A coefficient that lies on a
limit is held there, and the last lines show how the sum changes a little inwards from that limit. Nothing here calls the
crate. Run it with Python 3 and mpmath 1.4.1; it takes a few seconds.

The last three histories are daily counts of 100 with 110 every so many days. The sum of squares falls from the smallest
alpha into the allowed area, but turns up again after a very short way. For them the slope of the mean log likelihood by
the first coordinate at the smallest alpha is printed as well.
"""

from mpmath import findroot, log, mp, mpf, nstr, pi

mp.dps = 40


def with_quiet_months(sales):
    return [value for sale in sales for value in (sale, 20, 20)]


def with_pulses(days, every):
    return [110 if day % every == 0 else 100 for day in range(days)]


# Name, observations, period (None without seasons), damped trend, coordinates held at a limit, where the root search starts,
# starting level, and for the last three the trend and season shares at the smallest alpha.
CASES = [
    (
        "48 months, AAA",
        with_quiet_months([44, 31, 22, 33, 38, 36, 34, 32, 24, 34, 48, 35, 42, 21, 42, 28]),
        12,
        False,
        {},
        [0.02, 0.028, 0.70],
        20,
        None,
    ),
    (
        "60 months, AAdA",
        with_quiet_months(
            [22, 42, 29, 20, 35, 42, 34, 33, 48, 20, 34, 32, 36, 32, 42, 46, 22, 47, 20, 48]
        ),
        12,
        True,
        {1: 1},
        [0.003, 0.73, 0.78],
        20,
        None,
    ),
    (
        "12 quarters, AAA",
        [21, 20, 20, 21, 20, 21, 22, 29, 30, 29, 28, 30],
        4,
        False,
        {2: 1},
        [0.94, 0.056],
        20,
        None,
    ),
    (
        "365 days, a pulse every 24, AAN",
        with_pulses(365, 24),
        None,
        False,
        {2: 0},
        [0.0044148857, 0.0069713958],
        100,
        ["0.3737893449048193", "0"],
    ),
    (
        "180 days, a pulse every 30, AAA with period 7",
        with_pulses(180, 30),
        7,
        False,
        {2: 0},
        [0.0043893712, 0.0149452427],
        100,
        ["0.9661457742930442", "0"],
    ),
    (
        "730 days, a pulse every 30, AAA with period 12",
        with_pulses(730, 30),
        12,
        False,
        {},
        [0.0005242004, 0.0115341311, 0.0417055463],
        100,
        ["0.0729702806645742", "0.04206331801722708"],
    ),
]


def gains(z, damped):
    """alpha, beta, gamma and phi from coordinates between 0 and 1."""

    def share(value):
        return mpf("1e-4") + (1 - mpf("2e-4")) * value

    alpha = share(z[0])
    phi = mpf("0.8") + mpf("0.18") * z[3] if damped else mpf(1)
    return alpha, alpha * share(z[1]), (1 - alpha) * share(z[2]), phi


def run(values, period, damped, z, horizon=0, level=20):
    """The sum of squared errors and the forecasts, from a starting level with no trend and no seasons."""
    alpha, beta, gamma, phi = gains(z, damped)
    if period is None:
        period, gamma = 1, mpf(0)
    level, trend, seasons, total = mpf(level), mpf(0), [mpf(0)] * period, mpf(0)
    for t, value in enumerate(values):
        before = level + phi * trend
        error = value - before - seasons[t % period]
        level = before + alpha * error
        trend = phi * trend + beta * error
        seasons[t % period] += gamma * error
        total += error**2
    forecasts, power, climb = [], mpf(1), mpf(0)
    for h in range(horizon):
        power *= phi
        climb += power
        forecasts.append(level + climb * trend + seasons[(len(values) + h) % period])
    return total, forecasts


for name, values, period, damped, held, start, level, shares in CASES:
    size = 4 if damped else 3
    free = [i for i in range(size) if i not in held]

    def place(x):
        return [mpf(held[i]) if i in held else x[free.index(i)] for i in range(size)]

    def slopes(*x):
        step, out = mpf(10) ** -12, []
        for i in range(len(x)):
            up, down = list(x), list(x)
            up[i] += step
            down[i] -= step
            rise = run(values, period, damped, place(up), 0, level)[0]
            fall = run(values, period, damped, place(down), 0, level)[0]
            out.append((rise - fall) / (2 * step))
        return out

    z = place(list(findroot(slopes, [mpf(v) for v in start], tol=1e-25, maxsteps=50)))
    total, forecasts = run(values, period, damped, z, 3, level)
    n = len(values)
    print(name)
    print("  coordinates   ", [nstr(v, 14) for v in z])
    print("  sum of squares", nstr(total, 18))
    print("  log likelihood", nstr(-mpf(n) / 2 * (log(2 * pi * total / n) + 1), 18))
    print("  forecasts     ", [nstr(v, 14) for v in forecasts])
    if shares:
        at_limit = [mpf(0)] + [mpf(v) for v in shares]
        step = mpf(10) ** -15
        sums = [run(values, period, damped, [x] + at_limit[1:], 0, level)[0] for x in (step, -step, mpf(0))]
        print("  at the smallest alpha: sum", nstr(sums[2], 16), end=", ")
        print("slope of the mean log likelihood", nstr(-(sums[0] - sums[1]) / (4 * step * sums[2]), 12))
        if period is None:
            continue
    for i in held:
        for inwards in ("1e-6", "1e-3", "1e-2"):
            moved = list(z)
            moved[i] += mpf(inwards) if held[i] == 0 else -mpf(inwards)
            change = run(values, period, damped, moved, 0, level)[0] - total
            print(f"  coordinate {i} moved inwards by {inwards}: the sum rises by {nstr(change, 6)}")
