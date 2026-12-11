# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Two isolated local maxima of the exponential-gamma likelihood on three histories.

    python3 -B tools/reference/exponential_gamma_limit_forecasts/two_maxima.py

The histories `(20.465442291969055, active)`, `(9.003965405250508, cancelled)` and `(0.4842583164796052, cancelled)`,
with the weights `1`, `45` and `50`, and with the weights `0.01043731934984494`, `0.4689879568106183` and
`0.5201042943699438`. On the exact shares of the binary64 weights and times, at 50 digits: the profile
`l_p(alpha) = max_r l(r, alpha)` (at `r = D / sum s ln(1 + t / alpha)`, `D` the cancelled share) on a grid of
`z = ln(alpha / m)` from -12 to 12 in steps of 1/64, each strict local maximum of the grid refined by a root search
on `d l_p / dz` (the score `r SQ - SPc` in `ln alpha`), and at each refined point the score in both coordinates and
minus the Hessian (closed form: `H00 = -r SL`, `H01 = r SQ`, `H11 = -(r SQP + SQPc)`, with `SL = sum s ln(1 + t /
alpha)`, `SQ = sum s q`, `SQP = sum s q p`, `SPc` and `SQPc` the sums of `s p` and `s q p` over the cancellations,
`q = t / (alpha + t)`, `p = alpha / (alpha + t)`). Prints each local maximum with `r`, `alpha`, the mean log
likelihood per unit weight and the survival `S(100) = (1 + 100 / alpha)^-r`. Python and mpmath only; never calls the
crate.
"""
from fractions import Fraction

import mpmath as mp

mp.mp.dps = 50
TIMES = [20.465442291969055, 9.003965405250508, 0.4842583164796052]
CANCELLED = [False, True, True]


def analyse(weights):
    shares = [Fraction(w) / sum(Fraction(x) for x in weights) for w in weights]
    s = [mp.mpf(x.numerator) / x.denominator for x in shares]
    t = [mp.mpf(x) for x in TIMES]
    d = sum(si for si, c in zip(s, CANCELLED) if c)
    m = sum(si * ti for si, ti in zip(s, t))

    def sums(alpha):
        sl = sum(si * mp.log1p(ti / alpha) for si, ti in zip(s, t))
        q = [ti / (alpha + ti) for ti in t]
        p = [alpha / (alpha + ti) for ti in t]
        sq = sum(si * qi for si, qi in zip(s, q))
        sqp = sum(si * qi * pi for si, qi, pi in zip(s, q, p))
        spc = sum(si * pi for si, pi, c in zip(s, p, CANCELLED) if c)
        sqpc = sum(si * qi * pi for si, qi, pi, c in zip(s, q, p, CANCELLED) if c)
        return sl, sq, sqp, spc, sqpc

    def mean(r, alpha):
        return sum(si * ((mp.log(r) - mp.log(alpha) if c else 0) - (r + c) * mp.log1p(ti / alpha))
                   for si, ti, c in zip(s, t, CANCELLED))

    def profile(z):
        alpha = m * mp.exp(z)
        r = d / sums(alpha)[0]
        return mean(r, alpha)

    def score_z(z):
        alpha = m * mp.exp(z)
        sl, sq, _, spc, _ = sums(alpha)
        return (d / sl) * sq - spc

    grid = [mp.mpf(k) / 64 for k in range(-12 * 64, 12 * 64 + 1)]
    values = [profile(z) for z in grid]
    found = []
    for k in range(1, len(grid) - 1):
        if values[k] > values[k - 1] and values[k] > values[k + 1]:
            z = mp.findroot(score_z, (grid[k - 1], grid[k + 1]), solver="illinois")
            alpha = m * mp.exp(z)
            sl, sq, sqp, spc, sqpc = sums(alpha)
            r = d / sl
            g = (d - r * sl, r * sq - spc)
            h00, h01, h11 = -r * sl, r * sq, -(r * sqp + sqpc)
            definite = -h00 > 0 and h00 * h11 - h01 * h01 > 0
            found.append((mean(r, alpha), r, alpha, g, definite, mp.exp(-r * mp.log1p(100 / alpha))))
    print(f"weights {weights}: {len(found)} local maxima")
    for value, r, alpha, g, definite, s100 in found:
        print(f"  r = {mp.nstr(r, 8)}, alpha = {mp.nstr(alpha, 8)}, mean = {mp.nstr(value, 20)}, "
              f"score = ({mp.nstr(g[0], 3)}, {mp.nstr(g[1], 3)}), -H positive definite: {definite}, "
              f"S(100) = {mp.nstr(s100, 5)}")


if __name__ == "__main__":
    analyse([1.0, 45.0, 50.0])
    analyse([0.01043731934984494, 0.4689879568106183, 0.5201042943699438])
