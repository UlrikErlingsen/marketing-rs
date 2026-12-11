#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Second route for tests/fixtures/bgnbd_synthetic_history/key.json. Reads only.

Usage: python3 -B tools/reference/bgnbd_synthetic_history/validate.py

generate.py integrates the active posterior in closed form with Decimal. This script evaluates equation 10 of
Fader, Hardie and Lee (2005), Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098, with mpmath's hyp2f1 at
80 digits, and the probability of being active from the same article, and requires every key value to agree to a
relative 1e-35. It also checks every hash of the manifest.
"""
import hashlib
import json
from pathlib import Path

import mpmath as mp

mp.mp.dps = 80
ROOT = Path(__file__).resolve().parents[3] / "tests/fixtures/bgnbd_synthetic_history"
key = json.loads((ROOT / "key.json").read_text())
manifest = json.loads((ROOT / "manifest.json").read_text())
for name, entry in manifest["files"].items():
    raw = (ROOT / name).read_bytes()
    if not (hashlib.sha256(raw).hexdigest() == entry["sha256"] and len(raw) == entry["bytes"]):
        raise AssertionError(name)
p, h = key["parameters"], key["history"]
r, alpha, a, b = (mp.mpf(p[k]) for k in ("r", "alpha", "a", "b"))
x, tx, t = h["x"], mp.mpf(h["tx"]), mp.mpf(h["t"])
alive = 1 / (1 + a / (b + x - 1) * ((alpha + t) / (alpha + tx)) ** (r + x))
worst, checks = mp.mpf(0), 0
for row in key["predictions"]:
    H = mp.mpf(row["horizon"])
    c = a + b + x - 1
    value = c / (a - 1) * (1 - ((alpha + t) / (alpha + t + H)) ** (r + x)
                           * mp.hyp2f1(r + x, b + x, c, H / (alpha + t + H)))
    for name, ours in (("probability_active", alive), ("expected_if_active", value),
                       ("expected_purchases", alive * value)):
        relative = abs(mp.mpf(row[name]) / ours - 1)
        if not relative < mp.mpf("1e-35"):
            raise AssertionError((row["horizon"], name, mp.nstr(relative, 5)))
        worst, checks = max(worst, relative), checks + 1
print(json.dumps({"status": "passed", "checks": checks, "largest_relative_difference": mp.nstr(worst, 3)}))
