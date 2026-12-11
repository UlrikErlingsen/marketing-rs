# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the limit models and the identification rule of an exponential-gamma fit.

Model: each customer's time to cancellation is exponential with its own rate, and the rates are gamma with shape `r`
and rate parameter `alpha` (Donald G. Morrison and David C. Schmittlein (1980), "Jobs, Strikes, and Wars: Probability
Models for Duration", Organizational Behavior and Human Performance 25(2), 224-251, DOI
10.1016/0030-5073(80)90065-3, equations (10) and (11) on page 231). A history `(t, d, w)` contributes
`d (ln r - ln alpha) - (r + d) ln(1 + t / alpha)` to the log likelihood, with `d = 1` for a cancellation at `t` and
`0` for a customer still active at `t`, as Marnik G. Dekimpe and Donald G. Morrison (1991), "A Modeling Framework for
Analyzing Retail Store Durations", Journal of Retailing 67(1), 68-92, Appendix B on page 91, state for completed and
uncompleted durations. Over shares `s_i` of the weights that sum to one the mean log likelihood is

    l(r, alpha) = D (ln r - ln alpha) - sum s_i (r + d_i) ln(1 + t_i / alpha),

with `D = sum s_i d_i` and `m = sum s_i t_i`. The limit models and the identification rule are derived in the README of
the key, `tests/fixtures/exponential_gamma_limits/README.md`. In short (derived there):

- no dropout, `S(t) = 1`: mean `0` when `D = 0`, minus infinity otherwise;
- common dropout, every customer with the same rate `lambda`: mean `D ln lambda - lambda m`, highest at
  `lambda = D / m`, where it is `D (ln D - ln m - 1)`;
- with no cancellation at `t = 0`, the supremum of `l` is the largest of an interior maximum and these two;
- with a cancellation at `t = 0` the supremum is infinite;
- every history's likelihood is unchanged along one direction of `(r, alpha)`, at every point, exactly when the
  counted histories other than active customers at `t = 0` are all of one kind `(t, d)` (with a positive mean time
  served, `t > 0`): then the data fix only `S(t)` or only the density `f(t)` at that time.

A history counts when its share, formed as the fit forms it in binary64 (each weight divided by the largest, then by
the total of those ratios, summed in order), is positive. That is the definition the fit uses; everything else here
is exact rational arithmetic on the inputs (each JSON float at its exact binary64 value) or mpmath.

Parts of each base's key, each with two routes:

1. Limit means. Route one: the closed forms above at 50 digits. Route two: the full model's mean `l`, which
   does not use the closed forms, at a point on the path to the limit, at 120 digits: common dropout at
   `alpha = c m`, `r = lambda alpha`, `lambda = D / m`; no dropout at `r = 1 / c`, `alpha = m`; for `c = 1e30` and
   `1e60`. Route two at `c = 1e60` must be within `1e-40 (1 + M)` of route one, `M = D (1 + |ln D| + |ln m|)` (or 1),
   and its distance to route one evaluated at 120 digits must fall by at least `1e20` from `c = 1e30` to `1e60`. Where `D > 0` no dropout is keyed as
   minus infinity, and route two must fall by more than `D ln(1e30) / 2` between the two values of `c` (for the family
   `rate_underflow`, whose `D` is 1e-300, at `c = 1e330` and `1e660`, by more than `D ln(1e330) / 2`). For the family
   `wall_underflow`, where `t / m` is 1e200 and the common-dropout path converges like `t / (c m)`, route two of the
   common-dropout mean is taken at `c = 1e230` and `1e260` in place of `1e30` and `1e60`, with the same bars.
2. The classification of the base, for a base with `D > 0`. Route one: the profile
   `l_p(alpha) = max_r l(r, alpha)`, with `r = D / sum s_i ln(1 + t_i / alpha)` in closed form, on the grid
   `ln(alpha / m) = -60, -60 + 1/16, ..., 60` at 50 digits, as its difference from the common-dropout mean written so
   that it keeps its relative precision at large `alpha` (`profile_gap`); each grid point higher than both
   neighbours is refined
   to a root of the profile's derivative (by the envelope theorem the derivative of `l` in `ln alpha` at that `r`)
   between the neighbours. Route two: `findroot` on both scores of `l` in `(ln r, ln alpha)` from a point near
   route one's. Both must agree on the mean within `1e-35 (1 + |l|)`, and the Hessian there must be negative
   definite. Label: "interior" when the highest local maximum exceeds the common-dropout mean by more than
   `1e-30 (1 + |l|)`; "limit" when no grid value reaches the common-dropout mean and the profile still rises at
   the right end of the grid; "unbounded" when `D0 > 0` (a cancellation at `t = 0`); otherwise "unlabelled". The
   sign quantity `Q = D m2 / (2 m) - mc` (`m2 = sum s t^2`, `mc = sum s d t`) is recorded; a base with `D0 = 0` and
   `Q > 0` must be "interior" (derived: `Q > 0` makes the profile exceed the limit at large `alpha`). The bases of
   the family `rate_underflow` (a cancelled share of 1e-300) are "not_classified": every mean there is of order
   1e-297, and the thresholds above are absolute at that scale; their `Q` is recorded and not tested. For the family
   `wall_underflow` this part runs at 320 digits, since `1 + S / m` in the profile's form cancels to about 1e-224.
3. The identification flags: `D > 0`, `D0 > 0` and the flat direction, from exact arithmetic over the
   counted histories. Numerical check at 50 digits: with `(tau, d)` the first kind (smallest positive time, active
   before cancelled), the points `(1, m)` and `(r2, 7 m)` lie on one level set of that kind's likelihood (`S(tau)`,
   with `r2 = ln(1 + tau / m) / ln(1 + tau / (7 m))`, or the density `f(tau)`, with `r2` from `findroot`); the mean
   at the two points must agree within `1e-45 (1 + |l|)` on a flat base and differ by more than `1e-10` on any other
   base.
4. The path of a cancellation at `t = 0`, for a base with `D0 > 0`: along `alpha = m e^-A`,
   `r = D / (P A + K)` (`P` the counted share with `t > 0`, `K = sum over t > 0 of s ln(t / m)`), route one is the
   full model's mean at 60 digits and route two the asymptote `D ln D - D ln(P A + K) - D ln m + D0 A - D - Kc`,
   `Kc = sum over cancellations with t > 0 of s ln(t / m)` (derived in the key's README; the remainder is
   below `(r + 1) e^-A m / t_min`). For `A >= 100` they must agree within `1e-40 (1 + |l|)`; route one must rise
   strictly from `A = 100` on, and at `A = 1e6` exceed the common-dropout mean and every local maximum found. Where
   a local maximum exists, the key records the largest `alpha` below it at which the profile climbs back to the
   local maximum's mean (bisection at 50 digits).
5. The wall of the search box, for a base with `D > 0`: at `alpha_w = m e^-12`, the lowest `alpha` of the
   fit's search, the mean maximised over `r`. Route one: the closed form `r_w = D / M_w`,
   `W = D (ln D - 1 - ln alpha_w - ln M_w) - C_w`, `M_w = sum s ln(1 + t / alpha_w)` and `C_w` the same sum over the
   cancellations, at 50 digits. Route two: the full model's mean `l(e^u, alpha_w)` maximised over `u = ln r` by
   golden-section search on [-800, 800] at 80 digits until the bracket is narrower than 1e-35 (`l` is strictly
   concave in `u`). They must agree within `1e-40 Mw`, `Mw = D (1 + |ln D| + |ln alpha_w| + |ln M_w|) + C_w`, and on
   `r_w` within `1e-30` relative. For a base with `D0 > 0` the key also records `W` less the best local maximum and
   less the common-dropout mean, at 50 digits.

The crate-facing numbers (`D`, `m`, the rate `D / m`, the common-dropout mean) are rounded to the nearest binary64
number from a 45-digit decimal string, and the script stops if the 40-digit string rounds differently (a value
within about 1e-40 of a rounding boundary). Inputs are synthetic: invented small bases, and draws built from Python's
`random.Random` with recorded seeds (dyadic uniforms), mpmath logarithms at 50 digits and exact rounding up to a grid
of 1/1024, so that no platform `ln` or `exp` enters an input. The exception is the family `whole_days`, drawn with
Python's `gammavariate`, `expovariate` and `uniform` (which use the platform's `ln` and `exp`) and rounded down to
whole periods; its rows are checked against SHA-256 values recorded in this script, and the script stops when they
differ. The base `pooled_weights` is read from
`tests/fixtures/exponential_gamma/inputs.json`, whose SHA-256 the manifest records. The script never calls the crate.

Run: python3 -B generate.py generate DIR, then python3 -B generate.py seal DIR. Neither replaces an existing file.
"""
import hashlib
import json
import math
import platform
import random
import sys
from fractions import Fraction as F
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[3]
OLD_KEY = ROOT / "tests/fixtures/exponential_gamma/inputs.json"
mp.mp.dps = 50


def refuse(path):
    if Path(path).exists():
        raise SystemExit(f"{path} exists; this script does not replace files")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mpq(q):
    return mp.mpf(q.numerator) / q.denominator


def nearest(x, label):
    """The binary64 number nearest to the mpf `x`, with a check against double rounding."""
    if x == 0:
        return 0.0
    a = float(mp.nstr(x, 45, strip_zeros=False, min_fixed=1, max_fixed=0))
    b = float(mp.nstr(x, 40, strip_zeros=False, min_fixed=1, max_fixed=0))
    if a != b:
        raise SystemExit(f"{label}: {x} lies too near a rounding boundary of binary64")
    return a


def text(x, digits=40):
    return mp.nstr(x, digits, strip_zeros=False, min_fixed=1, max_fixed=0)


# ---------------------------------------------------------------- bases


def grid_up(x, step=1024):
    """`x` (an mpf, positive) rounded up to a multiple of 1 / step, as an exact float."""
    k = int(mp.ceil(x * step))
    return float(F(max(k, 1), step))


def draw_common(seed, n, rate, window):
    """Exponential lifetimes with one common rate; each customer observed for a uniform time up to `window`
    (or without censoring when `window` is None)."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        life = -mp.log(mp.mpf(1) - mp.mpf(rng.random())) / rate
        t = grid_up(life)
        if window is None:
            rows.append((t, True, 1.0))
        else:
            seen = grid_up(mp.mpf(rng.random()) * window)
            rows.append((t, True, 1.0) if t <= seen else (seen, False, 1.0))
    return rows


def draw_gamma(seed, n, shape, rate, window):
    """Gamma rates of integer shape (a sum of `shape` exponentials with mean `rate`), exponential lifetimes."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        lam = sum(-mp.log(mp.mpf(1) - mp.mpf(rng.random())) for _ in range(shape)) * rate / shape
        life = -mp.log(mp.mpf(1) - mp.mpf(rng.random())) / lam
        t = grid_up(life)
        seen = grid_up(mp.mpf(rng.random()) * window)
        rows.append((t, True, 1.0) if t <= seen else (seen, False, 1.0))
    return rows


def whole_days(seed, n, shape, alpha, window):
    """Contract data in whole periods: each customer's rate is gamma with shape `shape` and rate parameter `alpha`,
    the lifetime is exponential with that rate, the customer joins at a uniform time in the window, and the time
    served is rounded down to whole periods, so that same-period cancellations fall at `t = 0`. Python's
    `gammavariate`, `expovariate` and `uniform` use the platform's `ln` and `exp`; the rows are checked against the
    SHA-256 recorded in `WHOLE_DAYS` before use."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        lam = rng.gammavariate(shape, 1.0 / alpha)
        life = rng.expovariate(lam) if lam > 0 else float("inf")
        join = rng.uniform(0, window)
        exposure = window - join
        t, cancelled = (life, True) if life <= exposure else (exposure, False)
        rows.append((float(math.floor(t)), cancelled, 1.0))
    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    if digest != WHOLE_DAYS[(seed, n, shape, alpha, window)]:
        raise SystemExit(f"whole_days {seed} {n}: the platform's random draws gave other rows ({digest})")
    return rows


# SHA-256 of `json.dumps(rows)` for each whole-period base, recorded at the first run (Linux x86-64, CPython 3.13).
WHOLE_DAYS = {
    (1, 50, 1.4, 10.0, 90.0): "653af20ec660923f937a10b31dc2048fce0c7a7357e809840810b3a0a60240d9",
    (3, 30, 0.7, 3.0, 60.0): "803f4a6785d10e05454f9cd3b2937bd7eb1d495e247d7687470e2c05c6b01243",
    (5, 200, 1e9, 1e10, 90.0): "9e072a32aeead3d13b859b7fea99144f549d5158bbd0767182a1f1e6178cd4c6",
}


def pooled_weights():
    data = json.loads(OLD_KEY.read_text(encoding="utf-8"))
    base = [f for f in data["fits"] if f["id"] == "pooled_weights"][0]
    return [(float(h["t"]), bool(h["cancelled"]), float(h["weight"])) for h in base["histories"]]


def bases():
    out = []

    def add(i, family, rows, note):
        out.append({"id": i, "family": family, "note": note, "rows": rows})

    a, c = False, True
    spread = [(1.0, a, 1.0), (2.0, a, 1.0), (3.5, a, 1.0), (7.0, a, 1.0), (12.0, a, 1.0)]
    add("no_cancel_spread", "no_cancellation", spread, "no cancellation, five times")
    add("no_cancel_one_time", "no_cancellation", [(4.0, a, 1.0), (4.0, a, 2.0), (4.0, a, 3.0), (0.0, a, 1.0)],
        "no cancellation, one positive time and an active customer at t = 0: the flat direction")
    add("no_cancel_single", "no_cancellation", [(2.0, a, 1.0)], "one active customer: the flat direction")
    add("no_cancel_zero_weights", "zero_weights",
        spread + [(2.0, c, 0.0), (0.0, c, 0.0), (9.0, a, 0.0)],
        "no counted cancellation: the cancellations have weight zero, one of them at t = 0")
    add("no_cancel_share_underflow", "zero_weights", [(3.0, a, 1.0), (5.0, a, 1.0), (2.0, c, 5e-324)],
        "the cancellation's share rounds to zero in binary64 (5e-324 / 2), so it is not counted")
    add("one_time_all_cancelled", "one_time", [(3.0, c, 1.0), (3.0, c, 2.0)], "all cancelled at one time")
    add("one_time_mixed", "one_time", [(2.5, c, 3.0), (2.5, a, 5.0), (0.0, a, 2.0)],
        "one positive time, cancelled and active, and an active customer at t = 0")
    add("one_time_single_cancel", "one_time", [(1.5, c, 1.0)], "a single cancellation")
    add("one_time_cancelled_t0_active", "one_time", [(3.0, c, 1.0), (3.0, c, 1.0), (0.0, a, 5.0)],
        "cancellations at one time and active customers at t = 0: the density at that time is all the data fix")
    add("two_times_cancelled", "distinct_times", [(1.0, c, 1.0), (4.0, c, 1.0)], "cancellations at two times")
    add("two_times_censored", "distinct_times", [(1.0, c, 2.0), (4.0, c, 1.0), (5.0, a, 3.0)],
        "cancellations at two times and active customers at a third")
    add("three_times_spread", "distinct_times",
        [(0.5, c, 1.0), (1.0, c, 1.0), (2.0, c, 1.0), (40.0, c, 1.0), (60.0, a, 2.0)],
        "cancellations spread over two orders of magnitude")
    add("two_times_zero_weight_t0", "zero_weights", [(1.0, c, 2.0), (4.0, c, 1.0), (5.0, a, 3.0), (0.0, c, 0.0)],
        "a cancellation at t = 0 with weight zero")
    add("t0_with_active", "cancellation_at_zero", [(0.0, c, 1.0), (1.0, a, 1.0)],
        "the smallest base with a cancellation at t = 0")
    add("t0_with_cancel", "cancellation_at_zero", [(0.0, c, 1.0), (1.0, c, 1.0)],
        "a cancellation at t = 0 and one at t = 1")
    add("t0_local_maximum", "cancellation_at_zero", [(0.0, c, 1.0), (1.0, c, 2.0), (5.0, c, 1.0)],
        "a cancellation at t = 0 with a local maximum")
    add("t0_pooled_weights", "cancellation_at_zero", pooled_weights(),
        "the data set pooled_weights of tests/fixtures/exponential_gamma: 101 of 3000 cancel at t = 0")
    add("unequal_weights", "weights", [(1.0, c, 1e-150), (4.0, c, 1.0), (5.0, a, 1e150), (2.0, c, 3e149)],
        "weights over three hundred orders of magnitude")
    add("fractional_weights", "weights", [(1.0, c, 0.3), (4.0, c, 0.7), (5.0, a, 0.1), (2.5, c, 1.9)],
        "fractional weights")
    add("large_times", "scale", [(t * 2.0 ** 600, d, w) for t, d, w in
                                 [(1.0, c, 2.0), (4.0, c, 1.0), (5.0, a, 3.0), (0.5, c, 1.0), (30.0, c, 1.0)]],
        "times near 4e180")
    add("small_times", "scale", [(t * 2.0 ** -600, d, w) for t, d, w in
                                 [(1.0, c, 2.0), (4.0, c, 1.0), (5.0, a, 3.0), (0.5, c, 1.0), (30.0, c, 1.0)]],
        "times near 2.4e-181")
    for k, (seed, n, window) in enumerate([(20261205, 40, None), (20261206, 40, None), (20261207, 60, 3),
                                           (20261208, 60, 3), (20261209, 120, None), (20261210, 120, 6),
                                           (20261211, 25, 2), (20261212, 200, 4)]):
        add(f"common_rate_{k}", "near_common_dropout", draw_common(seed, n, mp.mpf("0.5"), window),
            f"exponential lifetimes with one rate 0.5, seed {seed}, {n} customers, "
            + ("no censoring" if window is None else f"observed up to a uniform time below {window}"))
    for k, (seed, n, shape) in enumerate([(20261220, 60, 1), (20261221, 80, 2), (20261222, 150, 1),
                                          (20261223, 200, 3)]):
        add(f"gamma_rates_{k}", "interior", draw_gamma(seed, n, shape, mp.mpf("0.5"), 10),
            f"gamma rates of shape {shape} and mean 0.5, seed {seed}, {n} customers, observed up to a uniform "
            "time below 10")
    for i, (seed, n, shape, alpha, window, note) in enumerate([
            (1, 50, 1.4, 10.0, 90.0, "the wall of the box lies above the local maximum"),
            (3, 30, 0.7, 3.0, 60.0, "the wall of the box lies above the local maximum"),
            (5, 200, 1e9, 1e10, 90.0, "one common rate 0.1 within about 1e-4; no local maximum, and the "
                                      "common-dropout fit lies above the wall")]):
        add(f"whole_days_{i}", "whole_days", whole_days(seed, n, shape, alpha, window),
            f"whole periods: gamma rates of shape {shape} and rate parameter {alpha}, a window of {window:g}, "
            f"seed {seed}, {n} customers; {note}")
    add("rate_subnormal", "rate_underflow", [(1e10, a, 1.0), (1.0, c, 1e-300)],
        "D / m is about 1e-310: the common-dropout rate is a subnormal number")
    add("rate_zero", "rate_underflow", [(1e30, a, 1.0), (1.0, c, 1e-300)],
        "D / m is about 1e-330: the common-dropout rate rounds to zero")
    add("wall_product_underflow", "wall_underflow", [(0.0, c, 1.0), (1e-100, a, 1e-200)],
        "a cancellation at t = 0 and an active customer at t = 1e-100 with weight 1e-200: alpha_w is a normal "
        "number, about 6.1e-306, and alpha_w M_w, about 3e-503, rounds to zero in binary64")
    return out


# ---------------------------------------------------------------- the model at high precision


class Base:
    def __init__(self, rows):
        self.rows = rows
        largest = max(w for _, _, w in rows)
        relative = [w / largest for _, _, w in rows]
        total = 0.0
        for v in relative:
            total += v
        self.counted = [v / total > 0 for v in relative]
        exact_total = sum(F(w) for _, _, w in rows)
        self.items = [(F(t), d, F(w) / exact_total) for (t, d, w), k in zip(rows, self.counted) if k]
        self.D = sum(s for _, d, s in self.items if d)
        self.D0 = sum(s for t, d, s in self.items if d and t == 0)
        self.P = sum(s for t, _, s in self.items if t > 0)
        self.m = sum(s * t for t, _, s in self.items)
        self.m2 = sum(s * t * t for t, _, s in self.items)
        self.mc = sum(s * t for t, d, s in self.items if d)
        positive = {t for t, _, _ in self.items if t > 0}
        self.tmin = min(positive)
        # The kinds (t, d) of the counted histories, leaving out active customers at t = 0, which contribute nothing.
        self.kinds = sorted({(t, d) for t, d, _ in self.items if t > 0 or d})
        self.flat = len(self.kinds) == 1

    def mean(self, r, alpha):
        """The full model's mean log likelihood at (r, alpha), never the closed forms."""
        total = mp.mpf(0)
        for t, d, s in self.items:
            L = mp.log1p(mpq(t) / alpha)
            total += mpq(s) * ((mp.log(r) - mp.log(alpha) if d else 0) - (r + d) * L)
        return total

    def scores(self, r, alpha):
        gr = mp.mpf(0)
        ga = mp.mpf(0)
        for t, d, s in self.items:
            tt = mpq(t)
            gr += mpq(s) * (d - r * mp.log1p(tt / alpha))
            ga += mpq(s) * (-d + (r + d) * tt / (alpha + tt))
        return gr, ga

    def hessian(self, r, alpha):
        hrr = mp.mpf(0)
        hra = mp.mpf(0)
        haa = mp.mpf(0)
        for t, d, s in self.items:
            tt = mpq(t)
            U = tt / (alpha + tt)
            V = alpha / (alpha + tt)
            hrr += mpq(s) * (-r * mp.log1p(tt / alpha))
            hra += mpq(s) * (r * U)
            haa += mpq(s) * (-(r + d) * U * V)
        return hrr, hra, haa

    def profile_r(self, alpha):
        return mpq(self.D) / sum(mpq(s) * mp.log1p(mpq(t) / alpha) for t, _, s in self.items)

    def profile(self, alpha):
        return self.mean(self.profile_r(alpha), alpha)

    def profile_slope(self, alpha):
        return self.scores(self.profile_r(alpha), alpha)[1]

    def profile_gap(self, alpha):
        """`l_p(alpha)` less the common-dropout mean, in the form `-D ln(1 + S / m) - sum_c s ln(1 + t / alpha)` with
        `S = sum s (alpha ln(1 + t / alpha) - t)`, whose terms keep their relative precision as `alpha` grows (an
        algebraic rewrite of `l_p - D (ln D - ln m - 1)`; no other approximation)."""
        m = mpq(self.m)
        S = sum(mpq(s) * alpha_log_minus_t(mpq(t), alpha) for t, _, s in self.items)
        return -mpq(self.D) * mp.log1p(S / m) - sum(mpq(s) * mp.log1p(mpq(t) / alpha)
                                                     for t, d, s in self.items if d)


def alpha_log_minus_t(t, alpha):
    """`alpha ln(1 + t / alpha) - t`; for `x = t / alpha <= 1e-4` by its series `-t x sum_k (-x)^k / (k + 2)`,
    truncated where the next term is below `1e-64` of the first."""
    x = t / alpha
    if x > mp.mpf("1e-4"):
        return alpha * mp.log1p(x) - t
    total, term, k = mp.mpf(0), mp.mpf(1), 0
    while k == 0 or abs(term) > mp.mpf("1e-64"):
        total += term / (k + 2)
        term *= -x
        k += 1
    return -t * x * total


def common_closed(b):
    D, m = mpq(b.D), mpq(b.m)
    return D * (mp.log(D) - mp.log(m) - 1)


def magnitude(b):
    if b.D == 0:
        return mp.mpf(1)
    D, m = mpq(b.D), mpq(b.m)
    return D * (1 + abs(mp.log(D)) + abs(mp.log(m)))


def part_limits(b, worst, family):
    out = {}
    # The no-dropout path r = 1 / c falls like -D ln c only once D ln c outweighs r sum s L; with D = 1e-300 that
    # needs c far beyond 1e30.
    near, far_c = ("1e330", "1e660") if family == "rate_underflow" else ("1e30", "1e60")
    # The common-dropout path alpha = c m converges like t / (c m); with t / m = 1e200 it starts only beyond c = 1e200.
    common_c = ("1e230", "1e260") if family == "wall_underflow" else ("1e30", "1e60")
    M = magnitude(b)
    with mp.workdps(120):
        m = mpq(b.m)
        if b.D > 0:
            lam = mpq(b.D) / m
            route2 = {c: b.mean(lam * mp.mpf(c) * m, mp.mpf(c) * m) for c in common_c}
        fine = common_closed(b)
        far = {c: b.mean(1 / mp.mpf(c), m) for c in (near, far_c)}
    if b.D > 0:
        route1 = common_closed(b)
        d30, d60 = abs(route2[common_c[0]] - route1), abs(route2[common_c[1]] - route1)
        if not d60 <= mp.mpf("1e-40") * (1 + M):
            raise SystemExit(f"common dropout routes disagree: {d60}")
        with mp.workdps(120):
            f30, f60 = abs(route2[common_c[0]] - fine), abs(route2[common_c[1]] - fine)
        if not f60 * mp.mpf("1e20") <= f30:
            raise SystemExit(f"common dropout path does not converge at rate 1/c: {d30} {d60}")
        worst["common_dropout_route_gap"] = max(worst["common_dropout_route_gap"], d60 / (1 + M))
        drop = far[near] - far[far_c]
        if not drop > mpq(b.D) * mp.log(mp.mpf(near)) / 2:
            raise SystemExit("no dropout does not fall toward minus infinity")
        lam = mpq(b.D) / mpq(b.m)
        out["common_dropout"] = {"rate": nearest(lam, "rate"), "rate_text": text(lam),
                                 "mean": nearest(route1, "mean"), "mean_text": text(route1),
                                 f"route_gap_at_{common_c[1]}": text(d60, 5),
                                 f"route_gap_at_{common_c[0]}": text(d30, 5)}
        out["no_dropout"] = {"mean": "-inf", f"fall_from_{near}_to_{far_c}": text(drop, 10)}
    else:
        d30, d60 = abs(far["1e30"]), abs(far["1e60"])
        if not (d60 <= mp.mpf("1e-40") * 2 and d60 * mp.mpf("1e20") <= d30):
            raise SystemExit("no dropout routes disagree")
        worst["no_dropout_route_gap"] = max(worst["no_dropout_route_gap"], d60 / 2)
        out["common_dropout"] = None
        out["no_dropout"] = {"mean": 0.0, "route_gap_at_1e60": text(d60, 5), "route_gap_at_1e30": text(d30, 5)}
    out["magnitude"] = nearest(M, "magnitude")
    return out


def negative_definite(h):
    hrr, hra, haa = h
    return hrr < 0 and hrr * haa - hra * hra > 0


def part_profile(b, worst):
    """Local maxima of the profile on the grid, refined, with route two; the label of the base."""
    m = mpq(b.m)
    ys = [mp.mpf(k) / 16 for k in range(-960, 961)]
    values = [b.profile_gap(m * mp.exp(y)) for y in ys]
    limit = common_closed(b)
    maxima = []
    for k in range(1, len(ys) - 1):
        if values[k] > values[k - 1] and values[k] > values[k + 1]:
            lo, hi = ys[k - 1], ys[k + 1]
            y = mp.findroot(lambda v: b.profile_slope(m * mp.exp(v)), (lo, hi), solver="anderson")
            alpha = m * mp.exp(y)
            r = b.profile_r(alpha)
            l1 = b.mean(r, alpha)
            sol = mp.findroot(lambda u, v: b.scores(mp.exp(u), mp.exp(v)),
                              (mp.log(r) + mp.mpf("1e-3"), mp.log(alpha) - mp.mpf("1e-3")))
            r2, a2 = mp.exp(sol[0]), mp.exp(sol[1])
            l2 = b.mean(r2, a2)
            gap = abs(l1 - l2)
            if not gap <= mp.mpf("1e-35") * (1 + abs(l1)):
                raise SystemExit(f"{b}: profile and score routes disagree by {gap}")
            worst["interior_route_gap"] = max(worst["interior_route_gap"], gap / (1 + abs(l1)))
            if not negative_definite(b.hessian(r, alpha)):
                raise SystemExit("a local maximum of the profile without a negative definite Hessian")
            maxima.append({"r": nearest(r, "r"), "alpha": nearest(alpha, "alpha"),
                           "mean": nearest(l1, "mean"), "mean_text": text(l1),
                           "above_common_dropout": text(l1 - limit, 10), "_l": l1, "_alpha": alpha})
    rising = values[-1] > values[-2]
    best = max([x["_l"] for x in maxima], default=None)
    if b.D0 > 0:
        label = "unbounded"
    elif best is not None and best - limit > mp.mpf("1e-30") * (1 + abs(best)):
        label = "interior"
    elif max(values) < 0 and rising:
        label = "limit"
    else:
        label = "unlabelled"
    Q = mpq(b.D) * mpq(b.m2) / (2 * m) - mpq(b.mc)
    if b.D0 == 0 and Q > 0 and label != "interior":
        raise SystemExit("Q > 0 without an interior maximum")
    return label, Q, maxima, rising


def kind_log(t, d, r, alpha):
    """The log likelihood of one history of kind (t, d): ln S(t), or ln f(t) = ln r - ln(alpha + t) - r ln(1 + t / alpha)."""
    L = mp.log1p(t / alpha)
    return mp.log(r) - mp.log(alpha + t) - r * L if d else -r * L


def part_flat(b):
    """Two points of one level set of the likelihood of the first kind (smallest t > 0, active before cancelled, or
    the cancellation at t = 0 when no other kind exists): (1, m) and (r2, 7 m)."""
    m = mpq(b.m)
    t, d = b.kinds[0] if b.kinds[0][0] > 0 or len(b.kinds) == 1 else b.kinds[1]
    tau = mpq(t)
    r1, a1 = mp.mpf(1), m
    a2 = 7 * m
    r2 = mp.log1p(tau / a1) / mp.log1p(tau / a2)
    if d:
        level = kind_log(tau, 1, r1, a1)
        r2 = mp.findroot(lambda r: kind_log(tau, 1, r, a2) - level, r2)
        if not abs(kind_log(tau, 1, r2, a2) - level) <= mp.mpf("1e-48"):
            raise SystemExit("level set of the density not found")
    l1, l2 = b.mean(r1, a1), b.mean(r2, a2)
    gap = abs(l1 - l2)
    if b.flat and not gap <= mp.mpf("1e-45") * (1 + abs(l1)):
        raise SystemExit("flat base moves along the level set")
    if not b.flat and not gap > mp.mpf("1e-10"):
        raise SystemExit("base without the flat direction does not move along the level set")
    return text(gap, 5)


def part_t0(b, maxima, worst):
    m = mpq(b.m)
    D, D0, P = mpq(b.D), mpq(b.D0), mpq(b.P)
    K = sum(mpq(s) * mp.log(mpq(t) / m) for t, _, s in b.items if t > 0)
    Kc = sum(mpq(s) * mp.log(mpq(t) / m) for t, d, s in b.items if t > 0 and d)
    rows = []
    previous = None
    with mp.workdps(60):
        for A in (10, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 6):
            A = mp.mpf(A)
            alpha = m * mp.exp(-A)
            r = D / (P * A + K)
            one = b.mean(r, alpha)
            two = D * mp.log(D) - D * mp.log(P * A + K) - D * mp.log(m) + D0 * A - D - Kc
            gap = abs(one - two)
            if A >= 100:
                if not gap <= mp.mpf("1e-40") * (1 + abs(one)):
                    raise SystemExit(f"t = 0 path: routes disagree by {gap} at A = {A}")
                worst["t0_path_route_gap"] = max(worst["t0_path_route_gap"], gap / (1 + abs(one)))
                if previous is not None and not one > previous:
                    raise SystemExit("t = 0 path does not rise")
                previous = one
            rows.append({"A": int(A), "r": text(r, 20), "mean": text(one, 25), "asymptote_gap": text(gap, 5)})
    top = mp.mpf(rows[-1]["mean"])
    if not top > common_closed(b) or any(not top > x["_l"] for x in maxima):
        raise SystemExit("t = 0 path does not exceed the limit and the local maxima at A = 1e6")
    crossing = None
    if maxima:
        best = max(maxima, key=lambda x: x["_l"])
        level = best["_l"]
        hi = mp.log(best["_alpha"] / m)
        # The profile falls to the left of the local maximum before it rises without bound; find its lowest point
        # on the grid to the left, then bisect between there and the far left for the return to the level.
        ys = [hi - mp.mpf(k) / 2 for k in range(0, 2 * 4000)]
        low = None
        for y in ys:
            v = b.profile(m * mp.exp(y))
            if low is None or v < low[1]:
                low = (y, v)
            if v > level:
                break
        lo_y, hi_y = y, low[0]
        if not b.profile(m * mp.exp(lo_y)) > level:
            raise SystemExit("the profile does not return to the local maximum within ln(alpha / m) > -4000")
        for _ in range(200):
            mid = (lo_y + hi_y) / 2
            if b.profile(m * mp.exp(mid)) > level:
                lo_y = mid
            else:
                hi_y = mid
        crossing = {"ln_alpha_over_m": text(hi_y, 20), "alpha": text(m * mp.exp(hi_y), 10)}
    return rows, crossing


def wall_closed(b, digits):
    """Route one of the wall: `alpha_w = m e^-12`, `r_w = D / M_w` and
    `W = D (ln D - 1 - ln alpha_w - ln M_w) - C_w` (the closed form, derived in the key's README)."""
    with mp.workdps(digits):
        m, D = mpq(b.m), mpq(b.D)
        alpha = m * mp.exp(-12)
        M = sum(mpq(s) * mp.log1p(mpq(t) / alpha) for t, _, s in b.items)
        C = sum(mpq(s) * mp.log1p(mpq(t) / alpha) for t, d, s in b.items if d)
        W = D * (mp.log(D) - 1 - mp.log(alpha) - mp.log(M)) - C
        Mw = D * (1 + abs(mp.log(D)) + abs(mp.log(alpha)) + abs(mp.log(M))) + C
        return alpha, D / M, W, Mw


def wall_search(b):
    """Route two of the wall: the full model's mean `l(e^u, alpha_w)`, history by history, maximised over `u = ln r` by
    golden-section search on [-800, 800] at 80 digits until the bracket is narrower than 1e-35. It never uses the
    closed form; the mean is strictly concave in `u` at a fixed `alpha`."""
    with mp.workdps(80):
        alpha = mpq(b.m) * mp.exp(-12)
        f = lambda u: b.mean(mp.exp(u), alpha)
        lo, hi = mp.mpf(-800), mp.mpf(800)
        g = (mp.sqrt(5) - 1) / 2
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        f1, f2 = f(x1), f(x2)
        while hi - lo > mp.mpf("1e-35"):
            if f1 < f2:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + g * (hi - lo)
                f2 = f(x2)
            else:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - g * (hi - lo)
                f1 = f(x1)
        u = (lo + hi) / 2
        if not (u > -799 and u < 799):
            raise SystemExit("wall: the golden-section search ended near an end of its bracket")
        return mp.exp(u), f(u)


def part_wall(b, case, maxima, worst):
    """The wall of the search box (part 5), for a base with `D > 0`."""
    alpha, r1, W, Mw = wall_closed(b, 50)
    r2, W2 = wall_search(b)
    gap = abs(W - W2)
    if not gap <= mp.mpf("1e-40") * Mw:
        raise SystemExit(f"wall routes disagree by {gap}")
    rgap = abs(r1 - r2)
    if not rgap <= mp.mpf("1e-30") * r1:
        raise SystemExit(f"wall routes disagree on r by {rgap}")
    worst["wall_route_gap"] = max(worst["wall_route_gap"], gap / Mw)
    worst["wall_r_gap"] = max(worst["wall_r_gap"], rgap / r1)
    out = {"id": case["id"], "n": case["n"],
           "alpha": nearest(alpha, "wall alpha"), "r": nearest(r1, "wall r"), "r_text": text(r1),
           "mean": nearest(W, "wall mean"), "mean_text": text(W), "magnitude": nearest(Mw, "wall magnitude"),
           "r_inside_box": bool(mp.exp(-12) <= r1 <= mp.exp(12)),
           "route_gap": text(gap, 5), "r_route_gap": text(rgap, 5)}
    if b.D0 > 0:
        out["minus_common_dropout"] = text(W - common_closed(b), 20)
        if maxima:
            best = max(x["_l"] for x in maxima)
            out["minus_best_local_maximum"] = text(W - best, 20)
        else:
            out["minus_best_local_maximum"] = None
    return out


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json"):
        refuse(folder / name)
    worst = {"common_dropout_route_gap": mp.mpf(0), "no_dropout_route_gap": mp.mpf(0),
             "interior_route_gap": mp.mpf(0), "t0_path_route_gap": mp.mpf(0),
             "wall_route_gap": mp.mpf(0), "wall_r_gap": mp.mpf(0)}
    inputs, expected, walls = [], [], []
    for spec in bases():
        b = Base(spec["rows"])
        inputs.append({"id": spec["id"], "family": spec["family"], "note": spec["note"],
                       "histories": [{"t": t, "cancelled": d, "weight": w} for t, d, w in spec["rows"]]})
        case = {"id": spec["id"], "n": len(spec["rows"]),
                "counted": b.counted,
                "flags": {"counted_cancellation": b.D > 0, "cancellation_at_zero": b.D0 > 0, "flat": b.flat},
                "D": nearest(mpq(b.D), "D"), "m": nearest(mpq(b.m), "m")}
        case.update(part_limits(b, worst, spec["family"]))
        case["level_set_gap"] = part_flat(b)
        if b.D > 0 and spec["family"] == "rate_underflow":
            # Means of order D = 1e-300: the thresholds of part 2 are absolute at that scale, so the base is not
            # classified.
            case["label"] = "not_classified"
            case["Q"] = text(mpq(b.D) * mpq(b.m2) / (2 * mpq(b.m)) - mpq(b.mc), 20)
            walls.append(part_wall(b, case, [], worst))
        elif b.D > 0:
            # For the family wall_underflow, 1 + S / m in profile_gap is about 1e-224 to 1e-172: 320 digits.
            with mp.workdps(320 if spec["family"] == "wall_underflow" else mp.mp.dps):
                label, Q, maxima, rising = part_profile(b, worst)
            case["label"] = label
            case["Q"] = text(Q, 20)
            case["profile_rises_at_right_end"] = rising
            case["local_maxima"] = [{k: v for k, v in x.items() if not k.startswith("_")} for x in maxima]
            if b.D0 > 0:
                path, crossing = part_t0(b, maxima, worst)
                case["t0_path"] = path
                case["returns_to_local_maximum_below"] = crossing
            walls.append(part_wall(b, case, maxima, worst))
        else:
            case["label"] = "no_cancellation"
        expected.append(case)
        print(spec["id"], case["label"], case.get("Q", ""), len(case.get("local_maxima", [])), file=sys.stderr)
    tolerances = {
        "limit_mean": "8 (n + 4) 2^-53 magnitude, absolute",
        "rate": "8 (n + 4) 2^-53, relative; plus 2^-1074, absolute, when the rate is below 2^-1022",
        "no_dropout": "exact: 0.0 when D = 0, minus infinity otherwise",
        "flags": "exact",
        "wall_alpha": "(4 n + 17) 2^-53, relative",
        "wall_r": "4 (3 n + 11) 2^-53, relative",
        "wall_mean": "20 (n + 4) 2^-53 magnitude, absolute (the wall's own magnitude)",
    }
    summary = {"largest_route_gaps": {k: text(v, 5) for k, v in worst.items()},
               "labels": {lab: sum(1 for c in expected if c["label"] == lab)
                          for lab in sorted({c["label"] for c in expected})}}
    (folder / "inputs.json").write_text(json.dumps({"schema": 1, "bases": inputs}, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps({"schema": 1, "tolerances": tolerances, "summary": summary,
                                                      "cases": expected, "walls": walls}, indent=1) + "\n")
    print(json.dumps(summary), file=sys.stderr)


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema": 1,
        "data_origin": "Invented small bases and synthetic draws from recorded seeds; one data set read from "
                       "tests/fixtures/exponential_gamma/inputs.json. No customer data and no published numerical "
                       "observations.",
        "model": "Morrison and Schmittlein (1980), Organizational Behavior and Human Performance 25(2), 224-251, "
                 "DOI 10.1016/0030-5073(80)90065-3, equations (10) and (11) on page 231; Dekimpe and Morrison (1991), "
                 "Journal of Retailing 67(1), 68-92, Appendix B on page 91.",
        "generator": {"path": "tools/reference/exponential_gamma_limits/generate.py", "sha256": sha(__file__)},
        "inputs_from": {"path": "tests/fixtures/exponential_gamma/inputs.json", "sha256": sha(OLD_KEY)},
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__},
        "mpmath_backend": mp.libmp.BACKEND,
        "files": files,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("generate", "seal"):
        raise SystemExit(__doc__)
    (generate if sys.argv[1] == "generate" else seal)(sys.argv[2])
