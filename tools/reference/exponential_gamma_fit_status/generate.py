# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Two synthetic customer bases on which the exponential-gamma likelihood rises toward common dropout along a ridge.

    python3 -B tools/reference/exponential_gamma_fit_status/generate.py OUT_DIR

Writes OUT_DIR/ridge_bases.json, the input of the test `tests/exponential_gamma_fit_status.rs`, and then
OUT_DIR/manifest.json with the size and SHA-256 of every other file in OUT_DIR (its README and licence files, written
by hand) and of this generator. No customer data: every customer is drawn from a recorded generator.

The recipe. A 64-bit xorshift generator (shifts 13, 7 and 17) with the seed 0x9E3779B97F4A7C15 gives uniform numbers
`u = ((x >> 11) + 1/2) / 2^53`; a standard normal number is `sqrt(-2 ln u1) cos(2 pi u2)`; a gamma number with shape
`k >= 1` is drawn by the method named after George Marsaglia and Wai Wan Tsang (2000), "A Simple Method for
Generating Gamma Variables", ACM Transactions on Mathematical Software 26(3), 363-372, DOI 10.1145/358407.358414 (not
opened).
This generator sets `d = k - 1/3` and `c = 1 / sqrt(9 d)`, draws a standard normal `x`, sets `v = (1 + c x)^3`, and
returns `d v` when `v > 0` and `ln u < x^2 / 2 + d - d v + d ln v`, and otherwise draws again; with shape `k < 1` it
returns the gamma number of shape `k + 1` times `u^(1/k)`.
Customer bases are drawn in a fixed sequence of designs: sizes 30, 100, 300, 1,000, 3,000 and 10,000; shapes `r`
0.3, 0.8, 2, 8, 50 and 1,000; yearly mean rates 0.05, 0.3 and 1.5; observation windows of 90, 365 and 1,095 days;
seven ways of recording times (continuous, whole days rounded up, whole days rounded down, whole weeks rounded up,
whole months of 30.4375 days rounded up and down, whole days rounded up and pooled); two bases per design below 3,000
customers and one from 3,000 on. A customer's rate is gamma with shape `r` divided by `alpha = 365 r / yearly`, so the
mean rate is `yearly` per 365 days; the lifetime is `-ln u / rate`; the customer is observed for `u window` days and
has cancelled when the lifetime is at most that. Every customer has weight 1.

The two bases kept here are the second base of the design (1,000 customers, `r = 2`, yearly 0.3, window 365, whole
days rounded up) and the base of the design (10,000 customers, `r = 50`, yearly 0.05, window 365, whole weeks rounded
up). The recipe uses the platform's `ln`, `cos`, `sqrt` and `pow` before the rounding to whole days or weeks, so the
generator records the SHA-256 of each base's rows and stops when a replay gives other rows; the file holds the rows
themselves, and the test reads them, not the recipe.

For each base the generator also records, with mpmath at 60 digits on the exact shares `1 / n` and the exact weighted
mean time served `m`, the values the test checks the fit against (derived here; the crate's repository states the
derivations with the fit's status rules): the cancelled share `D`, the common-dropout rate `D / m` and mean
`D (ln D - ln m - 1)` (the maximum of the exponential law's mean log likelihood), the sign quantity
`Q = D m2 / (2 m) - mc` (`m2` the mean squared time, `mc` the mean time of the cancellations; the mean log likelihood
maximised over `r` exceeds the common-dropout mean at large `alpha` when `Q > 0`), and the profile
`l_p(z) = D ln D - D - D ln(alpha M) - C` (the mean log likelihood maximised over `r`, at `r = D / M`, with
`alpha = m e^z`, `M = sum s ln(1 + t / alpha)` and `C` the same sum over the cancellations) at `z = 0, 3, 6, 9, 11,
11.999` and `12`, the upper wall of the fit's search box in `ln(alpha / m)`. It stops unless `Q < 0`, the profile rises
strictly from point to point, and every profile value lies below the common-dropout mean.
"""
import hashlib
import json
import math
import sys

import mpmath as mp
from pathlib import Path

MASK = (1 << 64) - 1
SEED = 0x9E3779B97F4A7C15
UNITS = ["continuous", "days_up", "days_down", "weeks_up", "months_up", "months_down", "days_up_pooled"]
KEPT = {
    (1000, 2.0, 0.3, 365.0, "days_up", 1): "days_1000",
    (10000, 50.0, 0.05, 365.0, "weeks_up", 0): "weeks_10000",
}
# SHA-256 of each kept base's rows, as "t,cancelled" lines joined by newlines (t as a whole number).
HASHES = {
    "days_1000": "db1fa967a30fd368b2ca82e4dfc4ec8dc554637f3a6620bb190a22adba95c369",
    "weeks_10000": "e8fa861125224184288639196c7bca73a8949a8c99fa8731ae002cef9fb39e37",
}


class Xorshift:
    def __init__(self, seed):
        self.x = seed

    def u(self):
        x = self.x
        x ^= (x << 13) & MASK
        x ^= x >> 7
        x ^= (x << 17) & MASK
        self.x = x
        return ((x >> 11) + 0.5) / 9007199254740992.0

    def normal(self):
        a = math.sqrt(-2.0 * math.log(self.u()))
        return a * math.cos(math.tau * self.u())

    def gamma(self, k):
        if k < 1.0:
            g = self.gamma(k + 1.0)
            return g * math.pow(self.u(), 1.0 / k)
        d = k - 1.0 / 3.0
        c = 1.0 / math.sqrt(9.0 * d)
        while True:
            x = self.normal()
            v = 1.0 + c * x
            v = v * v * v
            if v <= 0.0:
                continue
            if math.log(self.u()) < 0.5 * x * x + d - d * v + d * math.log(v):
                return d * v


def record(t, unit):
    if unit in ("days_up", "days_up_pooled"):
        return math.ceil(t)
    if unit == "days_down":
        return math.floor(t)
    if unit == "weeks_up":
        return math.ceil(t / 7.0)
    if unit == "months_up":
        return math.ceil(t / 30.4375)
    if unit == "months_down":
        return math.floor(t / 30.4375)
    return t


def rows_hash(rows):
    text = "\n".join(f"{t},{int(c)}" for t, c in rows)
    return hashlib.sha256(text.encode()).hexdigest()


def draw():
    rng = Xorshift(SEED)
    kept = {}
    for n in [30, 100, 300, 1000, 3000, 10000]:
        for r in [0.3, 0.8, 2.0, 8.0, 50.0, 1000.0]:
            for yearly in [0.05, 0.3, 1.5]:
                for window in [90.0, 365.0, 1095.0]:
                    for unit in UNITS:
                        for rep in range(1 if n >= 3000 else 2):
                            alpha = r * 365.0 / yearly
                            rows = []
                            for _ in range(n):
                                rate = rng.gamma(r) / alpha
                                life = -math.log(rng.u()) / rate
                                seen = rng.u() * window
                                t, cancelled = (life, True) if life <= seen else (seen, False)
                                rows.append((record(t, unit), cancelled))
                            name = KEPT.get((n, r, yearly, window, unit, rep))
                            if name:
                                kept[name] = rows
                                if len(kept) == len(KEPT):
                                    return kept
    raise SystemExit("the sequence ended before every kept base was drawn")


PROFILE_POINTS = ["0", "3", "6", "9", "11", "11.999", "12"]


def text(x):
    return mp.nstr(x, 40, min_fixed=0, max_fixed=0)


def exact_values(rows):
    """The common-dropout fit, Q and the profile at 60 digits, on shares 1 / n."""
    mp.mp.dps = 60
    n = len(rows)
    s = mp.mpf(1) / n
    times = [mp.mpf(t) for t, _ in rows]
    D = s * sum(1 for _, c in rows if c)
    m = s * sum(times)
    m2 = s * sum(t * t for t in times)
    mc = s * sum(t for t, (_, c) in zip(times, rows) if c)
    rate = D / m
    common = D * (mp.log(D) - mp.log(m) - 1)
    Q = D * m2 / (2 * m) - mc
    profile = []
    for z in PROFILE_POINTS:
        alpha = m * mp.exp(mp.mpf(z))
        logs = [mp.log1p(t / alpha) for t in times]
        M = s * sum(logs)
        C = s * sum(L for L, (_, c) in zip(logs, rows) if c)
        profile.append((z, D * (mp.log(D) - 1 - mp.log(alpha) - mp.log(M)) - C))
    if not Q < 0:
        raise SystemExit(f"Q = {Q} is not negative")
    if any(not a[1] < b[1] for a, b in zip(profile, profile[1:])):
        raise SystemExit("the profile does not rise")
    if not profile[-1][1] < common:
        raise SystemExit("the profile reaches the common-dropout mean")
    return {
        "D": text(D),
        "m": text(m),
        "common_dropout_rate": text(rate),
        "common_dropout_mean": text(common),
        "Q": text(Q),
        "profile": [{"z": z, "mean": text(v), "below_common_dropout": text(common - v)} for z, v in profile],
    }


def main():
    out = Path(sys.argv[1])
    kept = draw()
    bases = []
    for (n, r, yearly, window, unit, rep), name in KEPT.items():
        rows = kept[name]
        digest = rows_hash(rows)
        if HASHES[name] != digest:
            raise SystemExit(f"{name}: the replay gave other rows ({digest})")
        assert all(float(t).is_integer() and t >= 1 for t, _ in rows)
        bases.append({
            "id": name,
            "design": {"customers": n, "r": r, "yearly_rate": yearly, "window_days": window, "times": unit,
                       "base_of_design": rep + 1},
            "rows_sha256": digest,
            "exact": exact_values(rows),
            "customers": len(rows),
            "cancellations": sum(1 for _, c in rows if c),
            "t": [int(t) for t, _ in rows],
            "cancelled": "".join("1" if c else "0" for _, c in rows),
        })
    data = {
        "schema": 1,
        "note": "Synthetic bases from the recipe in tools/reference/exponential_gamma_fit_status/generate.py; every "
                "weight is 1 and t is in the base's own unit (days or weeks).",
        "bases": bases,
    }
    (out / "ridge_bases.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    for b in bases:
        print(b["id"], b["customers"], b["cancellations"], b["rows_sha256"])
    files = {}
    for path in sorted(out.iterdir()):
        if path.name != "manifest.json" and path.is_file():
            data_bytes = path.read_bytes()
            files[path.name] = {"bytes": len(data_bytes), "sha256": hashlib.sha256(data_bytes).hexdigest()}
    generator = Path(__file__).read_bytes()
    manifest = {
        "schema": 1,
        "data_origin": "Synthetic bases from a recorded generator. No customer data and no published observations.",
        "generator": {
            "path": "tools/reference/exponential_gamma_fit_status/generate.py",
            "sha256": hashlib.sha256(generator).hexdigest(),
        },
        "python": sys.version.split()[0],
        "packages": {"mpmath": mp.__version__},
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
