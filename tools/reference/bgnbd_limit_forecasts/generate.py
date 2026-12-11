# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the forecasts of the BG/NBD limit models.

Model: Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy Way: An Alternative
to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098. A limit model replaces the gamma
law of the purchase rates by one common rate `mu` and/or the beta law of the dropout probabilities by one common
probability `m`, a polarized law (a share `m` of customers with `p = 1`, the rest with `p = 0`), `p = 0` ("never") or
`p = 1` ("immediate"); the module documentation of `bgnbd` defines the nine ("The limit models") and derives their
forecasts ("Forecasts at a model limit").

A case is one limit model with its parameters in the caller's unit, one history `(x, tx, T)` and one horizon `h`. The
key holds the three fields of the forecast: the probability that the customer is active at `T`, the expected purchases
in `(T, T + h]` if active, and their product.

Route one: the closed forms derived in the module documentation, at 60 digits. With `u = h / (alpha + T)`: `(r + x) u`
for gamma rates and no dropout (and polarized dropout with `x >= 1`); `(1 - (1 + m u)^-(r + x)) / m` for gamma rates and
a common probability; `(1 - m) r u + m (1 - (1 + u)^-r)` for gamma rates, polarized dropout and `x = 0`;
`1 - (1 + u)^-r` for immediate dropout and `x = 0`; the same with `e^(-mu h ...)` in place of the gamma factors for one
rate; and for one rate with beta dropout the limit of equation 10 of the source,
`(a + c - 1) / (a - 1) (1 - e^(-s) 1F1(c; a + c - 1; s))` with `s = mu h` and `c = b + x`, by mpmath's `hyp1f1` at 160
digits (at `a = 1` the mean of the values at `a (1 + 1e-25)` and `a (1 - 1e-25)`, whose error is of order 1e-50 because
the function is analytic in `a`). The probability of being active is `1 / (1 + e^d)` with `d` the sum of
`(r + x) ln((alpha + T) / (alpha + tx))` or `mu (T - tx)` and of `ln a - ln(b + x - 1)`, `ln(m / (1 - m))` (common, and
polarized with `x = 1`); it is one for `x = 0`, for no dropout and for polarized dropout with `x >= 2`, and zero for
immediate dropout with `x = 1`.

Route two, for the expected purchases if active: the posterior mean of the expected purchases of one customer, written
as an integral or a sum over the limit model's mixing law and not as a closed form. For gamma rates, a numerical
integral over the rate `lambda` of the gamma law with shape `r + x` and rate `alpha + T` (the law of the rate given that
the customer is active), of `lambda h`, `(1 - e^(-lambda m h)) / m`, `(1 - m) lambda h + m (1 - e^(-lambda h))` or
`1 - e^(-lambda h)`, by mpmath's `quad` at 60 digits with breakpoints around the mode. For one rate with beta dropout,
the sum over the number `N` of events of a Poisson process of rate `mu` in `(T, T + h]`: the customer makes the
`(n + 1)`-th of them while still active exactly when `N >= n + 1` and he did not leave at any of the `n` chances before,
so the expected purchases are the sum over `k >= 1` of `P(N = k)` times the sum over `n < k` of `(c)_n / (a + c)_n`, the
posterior mean of `(1 - p)^n`; summed at 60 digits from the mode outward until the remaining terms are below 1e-75 of
the sum. For one rate with the other dropout laws, `mu` times the integral over `(0, h)` of the probability of being
still active at `T + v`, the posterior mean of `e^(-mu p v)` (each purchase, at rate `mu`, ends the customer's life with
probability `p`): `1`, `e^(-mu m v)`, `(1 - m) + m e^(-mu v)` or `e^(-mu v)`, by `quad` with breakpoints at multiples of
the time scale of the dropout. Route two for the probability of being active: the full model's probability (the
reciprocal of the denominator of equation 10) at a point that tends to the limit as a concentration `C` grows (`r = C`,
`alpha = C / mu` for one rate; `a = m C`, `b = (1 - m) C` for a common probability; `a = m / C`, `b = (1 - m) / C` for a
polarized one; `a = 1 / C` with `b` fixed for no dropout; `b = 1 / C` with `a = 1` for immediate dropout), at two points
with 300 digits: the purchase part at `C = 10^60` and `10^80`, the dropout part at `C = 10^k` and `10^(k + 20)`, `k`
from 40 doubling until route two closes in (where one branch of the likelihood is far larger than the other, for example
`e^(mu (T - tx))` with `mu (T - tx)` in the trillions, the full model reaches the limit only once the dropout part's
`1 / C` is far smaller still, and mpmath's unbounded exponents reach it). The two routes must agree to 1e-30 relative
(route two of the probability must close in on route one between the two concentrations, or agree with it to 1e-45 at
both).

A path check, not a route: where it can be evaluated, equation 10 of the source for the full model's expected purchases
if active, with mpmath's `hyp2f1` at 120 digits, at the points of concentration `10^15` and `10^30` of the same paths
(for a common probability `m`, the dropout part at those concentrations divided by the smaller of `m` and `1 - m`); the
gap to route one must shrink, or be below 1e-35 at the second point (the precision `hyp2f1` keeps there), and be below
1e-20 relative at `10^30`. It is skipped where the beta shape `a` of the path lies within 1e-3 of 1 (equation 10 divides
by `a - 1`), where `mu h` or `(r + x) u` exceeds 1000, where `h / (alpha + T + h)` exceeds 1/2 (the series of `hyp2f1`
converges slowly with the large shapes of the paths), and where `hyp2f1` fails; the key records which cases it checked.

Refusals the key records: immediate dropout with `x >= 2` (the history has probability zero under the limit model) and
with `x = 1` (the probability of being active is zero, and the limit model does not fix the law of `p` given activity:
along the path `b -> 0` that law tends to a beta law with the free shape `a`); one rate with beta dropout when `mu h`,
as binary64 forms it, exceeds 65,536 (the crate's bound on the series).

The first baseline pair (`r = 0.243, alpha = 4.414, a = 0.793, b = 2.426`) gives the CDNOW BG/NBD estimates from Table 2,
p. 281 of Fader, Hardie and Lee (2005), Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098; all other
parameter sets are invented near the fits of ordinary, regular-buyer and low-dropout customer bases, and the corners
of the range the crate's fit can return. Each JSON float is used at its exact binary64 value. The script reads no Rust
code and no output of the crate.

    python3 tools/reference/bgnbd_limit_forecasts/generate.py generate DIR
    python3 tools/reference/bgnbd_limit_forecasts/generate.py seal DIR

"generate" writes inputs.json and expected.json; "seal" writes manifest.json with the SHA-256 of every other file in DIR
and of this script. Neither replaces an existing file."""

import hashlib
import json
import platform
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

WORKERS = 3
DIGITS = 60
PATH_DIGITS = 120
ACTIVE_DIGITS = 300
SERIES_LIMIT = 65536.0

FAMILIES = [
    ("gamma", "never"), ("gamma", "common"), ("gamma", "polarized"), ("gamma", "immediate"),
    ("common", "beta"), ("common", "never"), ("common", "common"), ("common", "polarized"), ("common", "immediate"),
]
# e^-12 and e^16 rounded to binary64, the corner of the crate's box for a and b.
EXP_M12 = 6.14421235332821e-06
EXP_16 = 8886110.520507872
PURCHASE = {
    "gamma": [[0.243, 4.414], [3.5, 20.0], [5e-06, 0.01], [8800000.0, 8800000.0], [0.05, 8800000.0]],
    "common": [0.25, 1.0 / 6.0, 3e-12, 1.4e12],
}
DROPOUT = {
    "beta": [[0.793, 2.426], [2.1, 14.0], [EXP_M12, EXP_16], [EXP_16, EXP_16], [1.0, 2.8], [1.0078125, 3.0],
             [0.05, 0.02], [2.0, EXP_M12]],
    "common": [0.12, 0.5, 6.9e-13, 0.97, 1.0 - 2.0 ** -40],
    "polarized": [0.3, 0.999, 1e-12, 0.5],
    "never": [None],
    "immediate": [None],
}
HISTORIES = [
    (0, 0.0, 1.0), (0, 0.0, 39.0), (1, 20.0, 39.0), (1, 0.0, 39.0), (1, 39.0, 39.0), (2, 8.0, 12.0),
    (5, 30.0, 40.0), (40, 50.0, 52.0), (200, 100.0, 104.0), (1000000, 51.75, 52.0), (2, 10.0, 4330.0),
    (3, 0.0, 2900.0),
]
HORIZONS = [0.0, 1e-09, 1.0, 13.0, 52.0, 104.0, 5200.0, 52000.0]


def exact(v):
    n, d = float(v).as_integer_ratio()
    return mp.mpf(n) / d


def cases():
    out = []
    for purchase, loss in FAMILIES:
        k = 0
        for pp in PURCHASE[purchase]:
            for lp in DROPOUT[loss]:
                for i, (x, tx, t) in enumerate(HISTORIES):
                    out.append({
                        "id": f"{purchase}/{loss}-{k}-{i}",
                        "purchase": {purchase: pp},
                        "dropout": loss if lp is None else {loss: lp},
                        "history": [x, tx, t],
                        "horizon": HORIZONS[(i + k) % len(HORIZONS)],
                    })
                k += 1
    # The bound of the series of one rate with beta dropout: rate * horizon exactly 65,536, which answers, and the
    # next binary64 horizon, which refuses.
    for j, horizon in enumerate((262144.0, 262144.00000000006)):
        out.append({"id": f"common/beta-bound-{j}", "purchase": {"common": 0.25}, "dropout": {"beta": [2.1, 14.0]},
                    "history": [2, 8.0, 12.0], "horizon": horizon})
    return out


def unpack(case):
    (purchase, pp), = case["purchase"].items()
    if isinstance(case["dropout"], str):
        loss, lp = case["dropout"], None
    else:
        (loss, lp), = case["dropout"].items()
    x, tx, t = case["history"]
    return purchase, pp, loss, lp, x, exact(tx), exact(t), exact(case["horizon"])


def refusal(case):
    purchase, pp, loss, lp, x, tx, t, h = unpack(case)
    if loss == "immediate" and x >= 2:
        return "impossible"
    if loss == "immediate" and x == 1:
        return "undetermined"
    if purchase == "common" and loss == "beta" and float(pp) * case["horizon"] > SERIES_LIMIT:
        # The crate forms mu h in binary64; Python's float product rounds the same way.
        return "series"
    return None


# ------------------------------------------------------------------------------------------------ route one


def log_odds(m):
    return mp.log(m) - mp.log1p(-m)


def active_one(purchase, pp, loss, lp, x, tx, t):
    if x == 0 or loss == "never" or (loss == "polarized" and x >= 2):
        return mp.mpf(1)
    if loss == "immediate":
        return mp.mpf(0)
    if purchase == "gamma":
        r, alpha = exact(pp[0]), exact(pp[1])
        d = (r + x) * mp.log((alpha + t) / (alpha + tx))
    else:
        d = exact(pp) * (t - tx)
    if loss == "beta":
        a, b = exact(lp[0]), exact(lp[1])
        d += mp.log(a) - mp.log(b + x - 1)
    else:
        d += log_odds(exact(lp))
    return 1 / (1 + mp.exp(d))


def conditional_one(purchase, pp, loss, lp, x, tx, t, h):
    if h == 0:
        return mp.mpf(0)
    if purchase == "gamma":
        r, alpha = exact(pp[0]), exact(pp[1])
        u = h / (alpha + t)
        rise = lambda q: -mp.expm1(-(r + x) * mp.log1p(q * u))  # 1 - (1 + q u)^-(r + x)
        if loss == "never" or (loss == "polarized" and x >= 1):
            return (r + x) * u
        if loss == "common":
            m = exact(lp)
            return rise(m) / m
        if loss == "polarized":
            m = exact(lp)
            return (1 - m) * r * u + m * rise(1)
        if loss == "immediate":
            return rise(1)
        raise ValueError(loss)
    mu = exact(pp)
    s = mu * h
    if loss == "never" or (loss == "polarized" and x >= 1):
        return s
    if loss == "common":
        m = exact(lp)
        return -mp.expm1(-s * m) / m
    if loss == "polarized":
        m = exact(lp)
        return (1 - m) * s - m * mp.expm1(-s)
    if loss == "immediate":
        return -mp.expm1(-s)
    a, c = exact(lp[0]), exact(lp[1]) + x

    def at(a):
        return (a + c - 1) / (a - 1) * (1 - mp.exp(-s) * mp.hyp1f1(c, a + c - 1, s))

    with mp.workdps(DIGITS + 100):
        if a == 1:
            e = mp.mpf("1e-25")
            return (at(a * (1 + e)) + at(a * (1 - e))) / 2
        return at(a)


# ------------------------------------------------------------------------------------------------ route two


def still_active(loss, lp, x, mu, v):
    """The probability that a customer of one rate `mu`, active at T, is still active at T + v: the posterior mean of
    `e^(-mu p v)`, since he leaves at rate `mu p` (each purchase, at rate `mu`, ends his life with probability `p`)."""
    if loss == "never" or (loss == "polarized" and x >= 1):
        return mp.mpf(1)
    if loss == "common":
        return mp.exp(-mu * exact(lp) * v)
    if loss == "polarized":
        m = exact(lp)
        return (1 - m) + m * mp.exp(-mu * v)
    if loss == "immediate":
        return mp.exp(-mu * v)
    raise ValueError(loss)


def rate_points(loss, lp, x, mu, h):
    """Breakpoints of the integral over (0, h) at multiples of the time scale of the dropout."""
    q = exact(lp) if loss == "common" else mp.mpf(1)
    scale = 1 / (mu * q)
    inner = {scale * mp.mpf(10) ** e for e in range(-3, 6)} | {scale * j for j in (2, 5, 20, 50, 200)}
    return [mp.mpf(0)] + sorted(v for v in inner if 0 < v < h) + [h]


def count_series(s, step):
    """The sum over k >= 1 of P(N = k) W_k for N ~ Poisson(s), with W_k = sum over n < k of the survival, where
    step(n) returns the survival at n; W is built incrementally. Starts at the mode with terms relative to it."""
    mode = int(mp.floor(s))
    # The survival sums up to the mode.
    total_w = mp.mpf(0)
    w_at = []
    for n in range(mode):
        total_w += step(n)
    # Upward from the mode: term t_k relative to P(N = mode), W_k = sum_{n<k}.
    log_mode = -s + mode * mp.log(s) - mp.loggamma(mode + 1) if s > 0 else mp.mpf(0)
    upper, lower = mp.mpf(0), mp.mpf(0)
    term, w, k = mp.mpf(1), total_w, mode
    while True:
        upper += term * w
        if k > s and term * (w + k) < mp.mpf(10) ** -75 * (upper + lower + mp.mpf(10) ** -300):
            break
        w += step(k)
        k += 1
        term = term * s / k
    term, w, k = mp.mpf(1), total_w, mode
    while k > 1:
        k -= 1
        term = term * (k + 1) / s
        w -= step(k)
        lower += term * w
        if term * w < mp.mpf(10) ** -75 * (upper + lower):
            break
    return (upper + lower) * mp.exp(log_mode)


def conditional_two(purchase, pp, loss, lp, x, tx, t, h):
    if h == 0:
        return mp.mpf(0)
    if purchase == "common":
        mu = exact(pp)
        if loss == "beta":
            a, c = exact(lp[0]), exact(lp[1]) + x
            cache = [mp.mpf(1)]

            def step(n):
                while len(cache) <= n:
                    j = len(cache) - 1
                    cache.append(cache[-1] * (c + j) / (a + c + j))
                return cache[n]

            return count_series(mu * h, step)
        return mu * mp.quad(lambda v: still_active(loss, lp, x, mu, v), rate_points(loss, lp, x, mu, h),
                            maxdegree=12)
    r, alpha = exact(pp[0]), exact(pp[1])
    shape, rate = r + x, alpha + t
    if loss == "never" or (loss == "polarized" and x >= 1):
        f = lambda lam: lam * h
    elif loss == "common":
        m = exact(lp)
        f = lambda lam: -mp.expm1(-lam * m * h) / m
    elif loss == "polarized":
        m = exact(lp)
        f = lambda lam: (1 - m) * lam * h - m * mp.expm1(-lam * h)
    else:
        f = lambda lam: -mp.expm1(-lam * h)
    log_norm = shape * mp.log(rate) - mp.loggamma(shape)

    def integrand(lam):
        if lam == 0:
            return mp.mpf(0)
        return mp.exp(log_norm + (shape - 1) * mp.log(lam) - rate * lam) * f(lam)

    mean = shape / rate
    sd = mp.sqrt(shape) / rate
    points = sorted({mp.mpf(0)} | {mean * mp.mpf(10) ** e for e in (-60, -40, -20, -10, -5, -2, -1)}
                    | {v for v in (mean + j * sd for j in (-60, -20, -8, -3, -1, 0, 1, 3, 8, 20, 60, 200)) if v > 0}
                    | {mean * 10, mean * 100})
    points.append(mp.inf)
    return mp.quad(integrand, points, maxdegree=12)


def path_point(purchase, pp, loss, lp, c, d=None):
    """(r, alpha, a, b) of the full model that tends to the limit point as c grows; the dropout part at concentration
    d when it is given, else at c."""
    d = c if d is None else d
    if purchase == "gamma":
        r, alpha = exact(pp[0]), exact(pp[1])
    else:
        r, alpha = c, c / exact(pp)
    if loss == "beta":
        a, b = exact(lp[0]), exact(lp[1])
    elif loss == "common":
        m = exact(lp)
        a, b = m * d, (1 - m) * d
    elif loss == "polarized":
        m = exact(lp)
        a, b = m / d, (1 - m) / d
    elif loss == "never":
        a, b = 1 / d, mp.mpf(2)
    else:
        a, b = mp.mpf(1), 1 / d
    return r, alpha, a, b


def full_active(r, alpha, a, b, x, tx, t):
    if x == 0:
        return mp.mpf(1)
    return 1 / (1 + a / (b + x - 1) * ((alpha + t) / (alpha + tx)) ** (r + x))


def full_conditional(r, alpha, a, b, x, t, h):
    """Equation 10 of the source without its denominator: the expected purchases if active."""
    z = h / (alpha + t + h)
    return (a + b + x - 1) / (a - 1) * (1 - ((alpha + t) / (alpha + t + h)) ** (r + x)
                                         * mp.hyp2f1(r + x, b + x, a + b + x - 1, z))


# ------------------------------------------------------------------------------------------------ the key


def relative(u, v):
    if u == v:
        return mp.mpf(0)
    return abs(u - v) / max(abs(u), abs(v))


def key(case):
    why = refusal(case)
    if why is not None:
        return {"id": case["id"], "refusal": why}
    purchase, pp, loss, lp, x, tx, t, h = unpack(case)
    mp.mp.dps = DIGITS
    p1 = active_one(purchase, pp, loss, lp, x, tx, t)
    e1 = conditional_one(purchase, pp, loss, lp, x, tx, t, h)
    e2 = conditional_two(purchase, pp, loss, lp, x, tx, t, h)
    gap_e = relative(e1, e2)
    if gap_e > mp.mpf("1e-30"):
        raise RuntimeError(f"{case}: the routes of the conditional mean differ by {gap_e}: {e1} {e2}")
    mp.mp.dps = ACTIVE_DIGITS
    p1_hi = active_one(purchase, pp, loss, lp, x, tx, t)
    k = 40
    while True:
        p2 = [full_active(*path_point(purchase, pp, loss, lp, mp.mpf(10) ** e, mp.mpf(10) ** f), x, tx, t)
              for e, f in ((60, k), (80, k + 20))]
        gaps = [relative(v, p1_hi) for v in p2]
        if (gaps[1] < gaps[0] or gaps[1] < mp.mpf("1e-45")) and gaps[1] < mp.mpf("1e-30"):
            break
        if k >= 10 ** 18:
            raise RuntimeError(f"{case}: route two of the probability does not close in: {gaps}")
        k *= 2
    # The path check of the conditional mean.
    path = None
    mp.mp.dps = PATH_DIGITS
    spread = min(exact(lp), 1 - exact(lp)) if loss == "common" else mp.mpf(1)
    r, alpha, a, b = path_point(purchase, pp, loss, lp, mp.mpf(10) ** 15, mp.mpf(10) ** 15 / spread)
    size = exact(pp) * h if purchase == "common" else (r + x) * h / (alpha + t)
    if h > 0 and abs(a - 1) > mp.mpf("1e-3") and size <= 1000 and h / (alpha + t + h) <= mp.mpf("0.5"):
        try:
            # A common probability m is approached with a = m C: the dropout concentration is divided by the smaller
            # of m and 1 - m, so that both beta shapes grow like C.
            spread = min(exact(lp), 1 - exact(lp)) if loss == "common" else mp.mpf(1)
            far = [relative(full_conditional(*path_point(purchase, pp, loss, lp, mp.mpf(10) ** e,
                                                         mp.mpf(10) ** e / spread), x, t, h), e1)
                   for e in (15, 30)]
        except (mp.libmp.NoConvergence, ZeroDivisionError, ValueError):
            far = None
        if far is not None:
            if not ((far[1] < far[0] or far[1] < mp.mpf("1e-35")) and far[1] < mp.mpf("1e-20")):
                raise RuntimeError(f"{case}: the full model's forecast does not close in on the limit: {far}")
            path = [mp.nstr(v, 3) for v in far]
    mp.mp.dps = DIGITS
    return {
        "id": case["id"],
        "probability_active": mp.nstr(p1, 30),
        "expected_if_active": mp.nstr(e1, 30),
        "expected_purchases": mp.nstr(p1 * e1, 30),
        "route_two_gap": mp.nstr(max(gap_e, gaps[1]), 3),
        "path_gaps": path,
    }


def refuse(path):
    if path.exists():
        raise SystemExit(f"{path} exists; this script does not replace a file")


def generate(folder):
    folder = Path(folder)
    for f in ("inputs.json", "expected.json"):
        refuse(folder / f)
    all_cases = cases()
    with Pool(WORKERS) as pool:
        keys = pool.map(key, all_cases, chunksize=4)
    checked = sum(1 for k in keys if k.get("path_gaps"))
    refusals = {}
    for k in keys:
        if "refusal" in k:
            refusals[k["refusal"]] = refusals.get(k["refusal"], 0) + 1
    inputs = {"schema": 1, "cases": all_cases}
    expected = {
        "schema": 1,
        "cases": keys,
        "counts": {"cases": len(keys), "answers": len(keys) - sum(refusals.values()), "refusals": refusals,
                   "path_checked": checked},
        "tolerances": {
            "probability_active": "16 u (1 + |G| + L) + 10 u relative, u = 2^-53, G the purchase part of the log "
                                  "odds of having left, L the sum of the absolute values of the logarithms in its "
                                  "dropout part",
            "expected_if_active": "24 u relative for a closed form; (7 K + 10 M + 4) u for one rate with beta dropout, "
                                  "K = s + 10 sqrt(s) + 10 and M = 20 sqrt(s) + 10 with s = rate * horizon",
            "expected_purchases": "the sum of the two bounds above plus 2 u",
            "below_normal": "1e-9 * 2^-1022 absolute where the key is below 2^-1022",
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")
    print(json.dumps(expected["counts"]))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema": 1,
        "data_origin": "The first baseline pair (r = 0.243, alpha = 4.414, a = 0.793, b = 2.426) gives the CDNOW BG/NBD estimates from Table 2, p. 281 of Fader, Hardie and Lee (2005), Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098; all other parameter sets, histories and horizons are invented; no customer data and no other published numerical observations.",
        "model": "Fader, Hardie and Lee (2005), Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.",
        "generator": {"path": "tools/reference/bgnbd_limit_forecasts/generate.py", "sha256": sha(__file__)},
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
