# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Answer key for the forecasts of the two limit models of the exponential-gamma fit.

The exponential-gamma model: each customer's time to cancellation is exponential with its own rate, and the rates are
gamma with shape `r` and rate parameter `alpha`, so that the survival is `S(t) = (1 + t / alpha)^-r`. Its fit keeps
one of two limit models where the likelihood rises toward it (derived in the crate's repository):

- no dropout, `S(t) = 1`: the limit as `r` falls to zero at a fixed `alpha`;
- common dropout, `S(t) = exp(-lambda t)` with one rate `lambda >= 0`: the limit as `r` and `alpha` grow with
  `r / alpha = lambda`. A rate of zero is the no-dropout law.

Each case is a limit model, a forecast and its binary64 arguments, all taken at their exact binary64 values. The
forecasts, with `lambda = 0` for no dropout:

| Forecast | `lambda > 0` | `lambda = 0` |
|---|---|---|
| `survival(t)` | `exp(-lambda t)` | `1` |
| `retention(t, h)` | `exp(-lambda h)` | `1` |
| `expected_lifetime(t)` | `1 / lambda` | unbounded |
| `median_lifetime(t)` | `ln 2 / lambda` | unbounded |
| `discounted_lifetime(t, delta)` | `1 / (lambda + delta)` | `1 / delta` |

Two routes:

1. the closed forms above at 60 significant digits (and at 120 for the fall test), stored to 50 digits;
2. the full model's forecast, never the closed form, at two points on the path to the limit model, at 120 digits:
   survival `(1 + t / alpha)^-r`, retention `((alpha + t) / (alpha + t + h))^r`, expected remaining lifetime
   `(alpha + t) / (r - 1)` (unbounded for `r <= 1`), median `(alpha + t) (2^(1/r) - 1)` with `expm1`, and the
   discounted remaining lifetime as the integral of `exp(-delta u) (1 + u / (alpha + t))^-r` over `u > 0` by
   `mp.quad`, with `u` scaled by `1 / (lambda + delta)`. The path: `r = K`, `alpha = K / lambda` for `lambda > 0`, and
   `r = 1 / K`, `alpha = 1` for `lambda = 0`, at `K1 = 1e40 (1 + q)^2` and `K2 = 1e40 K1`, `q = lambda (t + h)`.
   For survival and retention both routes add the decimal digits of `q` to their precision, since a relative
   accuracy in `exp(-x)` needs an absolute one in `x`.

For every case with a finite value route 2 at `K2` must lie within `1e-40` of route 1, relative, and its distance at
`K1` must exceed that at `K2` by at least `1e20`, unless both are below `1e-100` (exact agreement). For an unbounded
answer: the full model's `r = 1 / K` is below one (an unbounded mean by the model's own rule), and its median at `K1`
exceeds the largest binary64 number and grows to `K2`. The script stops when a check fails.

Labels: `in_range` when route 1 lies in `[2^-1022 (1 + 1e-12), MAX (1 - 1e-12)]`, `out_of_range` when it lies outside
`[2^-1022 (1 - 1e-12), MAX (1 + 1e-12)]`, and `near_threshold` otherwise (`MAX` the largest binary64 number). Cases
with an argument that the forecasts refuse record the expected error text.

The inputs are binary64 numbers written as decimal literals or powers of two; no platform function computes them.
The script never calls the crate.

Run: python3 -B generate.py generate DIR, then python3 -B generate.py seal DIR. Neither replaces an existing file.
"""
import hashlib
import json
import math
import platform
import struct
import sys
from pathlib import Path

import mpmath as mp

DIGITS = 50
LOW_DPS = 60
HIGH_DPS = 120
MAX = sys.float_info.max
TINY = 2.0 ** -1022
SUB = 2.0 ** -1074

TIME = "exponential-gamma times must be finite and nonnegative"
DISCOUNT = "the discount rate must be finite and positive"
INVALID = "The exponential-gamma limit model has a rate that is negative or not finite; no forecast is available."
RANGE = "The exponential-gamma calculation exceeds the finite numerical range."
UNBOUNDED = ("The exponential-gamma limit model gives an unbounded median remaining lifetime: no customer cancels; "
             "no forecast is available.")



def step(x, n):
    """The binary64 number `n` places above the nonnegative `x` (an exact operation on its bits)."""
    return struct.unpack("<d", struct.pack("<Q", struct.unpack("<Q", struct.pack("<d", x))[0] + n))[0]


# 2^-1024, a subnormal number: `1 / lambda` overflows at it and is just below the largest number one place above.
# `LN2_EDGE` is the subnormal number just below `ln 2 2^-1024`, about `ln 2 / MAX`, where `ln 2 / lambda` meets the
# largest number (an integer times `2^-1074`, exact).
EDGE = 2.0 ** -1024
mp.mp.dps = 50
LN2_EDGE = float(int(mp.floor(mp.log(2) * 2 ** 50))) * SUB
# Rates of the common-dropout model; `None` is the no-dropout model.
RATES = [None, 0.0, SUB, 1e-310, step(LN2_EDGE, -1), LN2_EDGE, step(LN2_EDGE, 1), step(EDGE, -1), EDGE,
         step(EDGE, 1), TINY, 1e-300, 1e-12, 1e-3, 0.1, 1 / 3, 1.0, 7.5, 1e6, 1e300, 4.5e307, MAX]
# 708.3964185322641 is `-ln(2^-1022)` rounded, where `exp(-t)` meets the smallest normal number.
TIMES = [0.0, -0.0, SUB, 1e-300, 1e-6, 0.5, 1.0, 3.0, 365.0, 708.0, 708.39, 708.3964185322641, 708.4, 745.2, 1e6,
         1e300, MAX]
RETENTION_TIMES = [0.0, 3.0, 1e300]
DELTAS = [SUB, 1e-310, step(EDGE, -1), EDGE, step(EDGE, 1), TINY, 1e-300, 1e-6, 0.0953101798043249, 1.0, 1e6, 1e300, MAX]
DISCOUNT_TIMES = [0.0, 1e300]
LIFETIME_TIMES = [0.0, 3.0, 1e300]
BAD_TIMES = [-1.0, -SUB, math.nan, math.inf, -math.inf]
BAD_DELTAS = [0.0, -0.0, -1.0, math.nan, math.inf, -math.inf]
BAD_RATES = [-1.0, -SUB, math.nan, math.inf]


def refuse(path):
    if Path(path).exists():
        raise SystemExit(f"{path} exists; this script does not replace files")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text(x, digits=DIGITS):
    return mp.nstr(x, digits, strip_zeros=False, min_fixed=1, max_fixed=0)


def number(x):
    """A binary64 number for JSON: its shortest decimal form, which reads back to the same bits, or a string for a
    value JSON lacks."""
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def closed(forecast, lam, t, h, delta):
    """Route 1 at the current precision: the value, or None for an unbounded one."""
    lam, t, h = mp.mpf(lam), mp.mpf(t), mp.mpf(h)
    if forecast == "survival":
        return mp.exp(-lam * t)
    if forecast == "retention":
        return mp.exp(-lam * h)
    if forecast == "expected_lifetime":
        return None if lam == 0 else 1 / lam
    if forecast == "median_lifetime":
        return None if lam == 0 else mp.log(2) / lam
    if forecast == "discounted_lifetime":
        return 1 / (lam + mp.mpf(delta))
    raise ValueError(forecast)


def full(forecast, lam, t, h, delta, k):
    """Route 2: the full model's forecast at the point of the path given by `k`, at the current precision."""
    lam, t, h, k = mp.mpf(lam), mp.mpf(t), mp.mpf(h), mp.mpf(k)
    if lam > 0:
        r, alpha = k, k / lam
    else:
        r, alpha = 1 / k, mp.mpf(1)
    w = alpha + t
    if forecast == "survival":
        return mp.exp(-r * mp.log1p(t / alpha))
    if forecast == "retention":
        return mp.exp(-r * mp.log1p(h / w))
    if forecast == "expected_lifetime":
        return None if r <= 1 else w / (r - 1)
    if forecast == "median_lifetime":
        return w * mp.expm1(mp.log(2) / r)
    if forecast == "discounted_lifetime":
        delta = mp.mpf(delta)
        s = 1 / (lam + delta)
        f = lambda v: mp.exp(-delta * s * v - r * mp.log1p(s * v / w))
        value, error = mp.quad(f, [0, 1, 4, 16, 64, 256, mp.inf], error=True)
        if error > mp.mpf(10) ** -105:
            raise SystemExit(f"quad error {error} for {(lam, t, delta, k)}")
        return s * value
    raise ValueError(forecast)


def label(v):
    if v >= TINY * (1 + mp.mpf("1e-12")) and v <= MAX * (1 - mp.mpf("1e-12")):
        return "in_range"
    if v < TINY * (1 - mp.mpf("1e-12")) or v > MAX * (1 + mp.mpf("1e-12")):
        return "out_of_range"
    return "near_threshold"


def cases():
    """Every case: (id, model, rate, forecast, t, h, delta)."""
    out = []

    def add(rate, forecast, t, h=0.0, delta=None):
        model = "no_dropout" if rate is None else "common_dropout"
        out.append((f"c{len(out):04d}", model, 0.0 if rate is None else rate, forecast, t, h, delta))

    for rate in RATES:
        for t in TIMES:
            add(rate, "survival", t)
        for t in RETENTION_TIMES:
            for h in TIMES:
                add(rate, "retention", t, h)
        for t in LIFETIME_TIMES:
            add(rate, "expected_lifetime", t)
            add(rate, "median_lifetime", t)
        for t in DISCOUNT_TIMES:
            for delta in DELTAS:
                add(rate, "discounted_lifetime", t, 0.0, delta)
    # Arguments that every forecast refuses, at both models.
    for rate in [None, 0.1]:
        for bad in BAD_TIMES:
            add(rate, "survival", bad)
            add(rate, "retention", bad, 1.0)
            add(rate, "retention", 1.0, bad)
            add(rate, "expected_lifetime", bad)
            add(rate, "median_lifetime", bad)
            add(rate, "discounted_lifetime", bad, 0.0, 0.1)
        for bad in BAD_DELTAS:
            add(rate, "discounted_lifetime", 1.0, 0.0, bad)
    # Rates that a fit never returns; the model is checked before the arguments.
    for rate in BAD_RATES:
        for forecast in ["survival", "retention", "expected_lifetime", "median_lifetime", "discounted_lifetime"]:
            add(rate, forecast, 1.0, 1.0, 0.1)
        add(rate, "survival", -1.0)
    return out


def argument_error(model, rate, forecast, t, h, delta):
    if model == "common_dropout" and not (math.isfinite(rate) and rate >= 0):
        return INVALID
    if not (math.isfinite(t) and t >= 0):
        return TIME
    if forecast == "retention" and not (math.isfinite(h) and h >= 0):
        return TIME
    if forecast == "discounted_lifetime" and not (math.isfinite(delta) and delta > 0):
        return DISCOUNT
    return None


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "expected.json"):
        refuse(folder / name)
    inputs, expected = [], []
    counts = {}
    worst_k2, weakest_fall = mp.mpf(0), None
    for cid, model, rate, forecast, t, h, delta in cases():
        case_in = {"id": cid, "model": model, "rate": number(rate), "rate_bits": f"{bits(rate):016x}",
                   "forecast": forecast, "t": number(t), "t_bits": f"{bits(t):016x}"}
        if forecast == "retention":
            case_in.update({"horizon": number(h), "horizon_bits": f"{bits(h):016x}"})
        if forecast == "discounted_lifetime":
            case_in.update({"delta": number(delta), "delta_bits": f"{bits(delta):016x}"})
        inputs.append(case_in)
        out = {"id": cid}
        error = argument_error(model, rate, forecast, t, h, delta)
        if error is not None:
            out.update({"kind": "error", "error": error})
            expected.append(out)
            counts["error"] = counts.get("error", 0) + 1
            continue
        lam = 0.0 if model == "no_dropout" else rate
        h_or_0 = h if forecast == "retention" else 0.0
        q = mp.mpf(lam) * (mp.mpf(t) + mp.mpf(h_or_0))
        # Survival and retention are `exp(-x)` with `x` up to `q`: a relative accuracy of `1e-120` in the value needs
        # an absolute one in `x`, so the precision rises by the digits of `q` there.
        extra = int(mp.log10(1 + q)) + 1 if forecast in ("survival", "retention") and q > 0 else 0
        mp.mp.dps = HIGH_DPS + extra
        k1 = mp.mpf(10) ** 40 * (1 + q) ** 2
        k2 = mp.mpf(10) ** 40 * k1
        if closed(forecast, lam, t, h, delta) is None:
            kind = "unbounded_mean" if forecast == "expected_lifetime" else "unbounded_median"
            # Route 2: the full model's r = 1 / K is below one, so its mean is unbounded; its median exceeds the
            # largest binary64 number at K1 and grows to K2 (in logarithms).
            if forecast == "expected_lifetime":
                if full(forecast, lam, t, h, delta, k1) is not None or full(forecast, lam, t, h, delta, k2) is not None:
                    raise SystemExit(f"{cid}: the full model's mean is bounded")
            else:
                log_median = [mp.log(mp.mpf(1) + t) + mp.log(2) * k + mp.log(-mp.expm1(-mp.log(2) * k))
                              for k in (k1, k2)]
                if not (log_median[0] > mp.log(MAX) and log_median[1] > log_median[0]):
                    raise SystemExit(f"{cid}: the full model's median is not unbounded on the path")
            out.update({"kind": kind, "error": UNBOUNDED if kind == "unbounded_median" else None})
            expected.append(out)
            counts[kind] = counts.get(kind, 0) + 1
            continue
        exact = closed(forecast, lam, t, h, delta)
        d1 = abs(full(forecast, lam, t, h, delta, k1) / exact - 1)
        d2 = abs(full(forecast, lam, t, h, delta, k2) / exact - 1)
        if not d2 <= mp.mpf("1e-40"):
            raise SystemExit(f"{cid}: route 2 at K2 is {d2} from route 1")
        exact_agreement = d1 < mp.mpf("1e-100") and d2 < mp.mpf("1e-100")
        if not exact_agreement and not d1 >= mp.mpf("1e20") * d2:
            raise SystemExit(f"{cid}: route 2 falls from {d1} to {d2} only")
        worst_k2 = max(worst_k2, d2)
        if not exact_agreement:
            fall = d1 / d2 if d2 > 0 else mp.inf
            weakest_fall = fall if weakest_fall is None else min(weakest_fall, fall)
        mp.mp.dps = LOW_DPS + extra
        value = closed(forecast, lam, t, h, delta)
        mp.mp.dps = LOW_DPS
        lab = label(value)
        out.update({"kind": "value", "label": lab, "value": text(value), "route2_distance_k1": text(d1, 5),
                    "route2_distance_k2": text(d2, 5)})
        expected.append(out)
        counts[lab] = counts.get(lab, 0) + 1
        print(cid, forecast, lab, file=sys.stderr)
    mp.mp.dps = LOW_DPS
    summary = {"cases": len(expected), "counts": dict(sorted(counts.items())),
               "largest_route2_distance_at_k2": text(worst_k2, 5),
               "smallest_fall_from_k1_to_k2": text(weakest_fall, 5)}
    tolerances = {
        "survival": "|crate - key| <= 2 (L + 2) 2^-53 key, L = -ln key; exactly 1 when lambda = 0",
        "retention": "|crate - key| <= 2 (L + 2) 2^-53 key, L = -ln key; exactly 1 when lambda = 0",
        "expected_lifetime": "|crate - key| <= 2 2^-53 key; None when unbounded",
        "median_lifetime": "|crate - key| <= 4 2^-53 key; the unbounded-median error when lambda = 0",
        "discounted_lifetime": "|crate - key| <= 2 2^-53 key when lambda = 0, 4 2^-53 key otherwise",
        "out_of_range": "the range error",
        "near_threshold": "either an answer within the bar or the range error",
        "routes": "route 2 at K2 within 1e-40 of route 1, relative, and falling by at least 1e20 from K1",
    }
    (folder / "inputs.json").write_text(json.dumps({"schema": 1, "cases": inputs}, indent=1) + "\n")
    (folder / "expected.json").write_text(json.dumps({"schema": 1, "tolerances": tolerances, "summary": summary,
                                                      "cases": expected}, indent=1) + "\n")
    print(json.dumps(summary), file=sys.stderr)


def seal(folder):
    folder = Path(folder)
    refuse(folder / "manifest.json")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(folder.iterdir())
             if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "schema": 1,
        "data_origin": "Invented binary64 inputs. No customer data and no published numerical observations.",
        "model": "The limit models of the exponential-gamma fit and the full model's forecasts, as derived in the "
                 "module documentation of exponential_gamma in the crate.",
        "generator": {"path": "tools/reference/exponential_gamma_limit_forecasts/generate.py",
                      "sha256": sha(__file__)},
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
