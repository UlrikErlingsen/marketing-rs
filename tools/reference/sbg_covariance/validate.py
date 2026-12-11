#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Second route for tests/fixtures/sbg_covariance/key.json. Reads only.

Usage: python3 -B tools/reference/sbg_covariance/validate.py

generate.py fits the sBG model of Fader and Hardie (2007), Journal of Interactive Marketing 21(1), 76-90,
DOI 10.1002/dir.20074, with Decimal Newton steps and fixed-step central differences. This script fits it again with
mpmath at 60 digits: the likelihood is written with log-gamma functions (S(t) = B(a, b + t) / B(a, b) and
P(T = t) = B(a + 1, b + t - 1) / B(a, b)), its gradient and Hessian in (ln a, ln b) come from mpmath.diff, and the
root of the gradient from mpmath.findroot. It requires the shapes, the log likelihood and the inverse Hessian of the
key to agree to a relative 1e-25, and checks every hash of the manifest.
"""
import hashlib
import json
from pathlib import Path

import mpmath as mp

mp.mp.dps = 60
ROOT = Path(__file__).resolve().parents[3] / "tests/fixtures/sbg_covariance"
key = json.loads((ROOT / "key.json").read_text())
manifest = json.loads((ROOT / "manifest.json").read_text())
for name, entry in manifest["files"].items():
    raw = (ROOT / name).read_bytes()
    if not (hashlib.sha256(raw).hexdigest() == entry["sha256"] and len(raw) == entry["bytes"]):
        raise AssertionError(name)
s = key["survivors"]


def lbeta(p, q):
    return mp.loggamma(p) + mp.loggamma(q) - mp.loggamma(p + q)


def ll(u, v):
    a, b = mp.exp(u), mp.exp(v)
    base = lbeta(a, b)
    total = sum((s[t - 1] - s[t]) * (lbeta(a + 1, b + t - 1) - base) for t in range(1, len(s)))
    return total + s[-1] * (lbeta(a, b + len(s) - 1) - base)


def grad(u, v):
    return [mp.diff(lambda w: ll(w, v), u), mp.diff(lambda w: ll(u, w), v)]


u, v = mp.findroot(lambda u, v: grad(u, v), (mp.log(1.5), mp.log(3.5)))
huu = mp.diff(ll, (u, v), (2, 0))
hvv = mp.diff(ll, (u, v), (0, 2))
huv = mp.diff(ll, (u, v), (1, 1))
det = huu * hvv - huv ** 2
ours = [mp.exp(u), mp.exp(v), ll(u, v), -hvv / det, huv / det, -huu / det]
worst = max(abs(mp.mpf(k) / o - 1) for k, o in zip(key["estimates"], ours))
if not worst < mp.mpf("1e-25"):
    raise AssertionError(mp.nstr(worst, 5))
print(json.dumps({"status": "passed", "checks": len(ours), "largest_relative_difference": mp.nstr(worst, 3)}))
