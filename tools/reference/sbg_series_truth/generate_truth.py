#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Independent 200-digit truth generator for tests/fixtures/sbg_series_bits/keys.json.

Evaluates the shifted beta-geometric discounted lifetime (case (i), renewal = None)
and discounted expected residual lifetime (case (iii), renewal = n >= 1) from
Fader and Hardie (2007), "How to Project Customer Retention", Journal of Interactive
Marketing 21(1), 76-90, DOI 10.1002/dir.20074, and Fader and Hardie (2010),
"Customer-Base Valuation in a Contractual Setting: The Perils of Ignoring
Heterogeneity", Marketing Science 29(1), 85-93, DOI 10.1287/mksc.1080.0482:

  - d == 0:
      * renewal = None (alpha > 1): (alpha + beta - 1) / (alpha - 1)
      * renewal = n >= 1 (alpha > 1): (beta + n - 1) / (alpha - 1)
  - d > 0:
      * renewal = None: 2F1(1, beta; alpha + beta; z), z = 1 / (1 + d)
      * renewal = n >= 1: ((beta + n - 1) / (alpha + beta + n - 1))
                          * 2F1(1, beta + n; alpha + beta + n; z)

Every positive binary64 input bit pattern is converted via Fraction to its exact
rational value before arbitrary-precision evaluation with mpmath at 200 decimal digits,
and cross-checked at 300 decimal digits.
"""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import struct
import sys

import mpmath as mp


ROOT = Path(__file__).resolve().parents[3]
BITS_KEYS_PATH = ROOT / "tests" / "fixtures" / "sbg_series_bits" / "keys.json"
OUT_DIR = ROOT / "tests" / "fixtures" / "sbg_series_truth"
WORK_DPS = 200
CROSS_DPS = 300
OUT_DIGITS = 60


def hex_bits_to_float(hex_str: str) -> float:
    return struct.unpack(">d", bytes.fromhex(hex_str))[0]


def float_to_hex_bits(x: float) -> str:
    return struct.pack(">d", x).hex()


def exact_mpf_from_float(x: float) -> mp.mpf:
    frac = Fraction(x)
    return mp.mpf(frac.numerator) / mp.mpf(frac.denominator)


def eval_exact_series(alpha: float, beta: float, discount: float, renewal, dps: int) -> mp.mpf:
    mp.mp.dps = dps
    a = exact_mpf_from_float(alpha)
    b = exact_mpf_from_float(beta)
    d = exact_mpf_from_float(discount)
    if d == 0:
        if renewal is None:
            return (a + b - 1) / (a - 1)
        return (b + int(renewal) - 1) / (a - 1)
    z = mp.mpf(1) / (1 + d)
    if renewal is None:
        return mp.hyp2f1(1, b, a + b, z)
    n = int(renewal)
    return ((b + n - 1) / (a + b + n - 1)) * mp.hyp2f1(1, b + n, a + b + n, z)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate(bits_path: Path, out_dir: Path, generator_rel_path: str) -> None:
    bits_bytes = bits_path.read_bytes()
    bits_payload = json.loads(bits_bytes.decode("utf-8"))
    source_sha256 = sha256_bytes(bits_bytes)

    truth_cases = []
    max_cross_rel = mp.mpf(0)

    for case in bits_payload["cases"]:
        alpha = hex_bits_to_float(case["alpha_bits"])
        beta = hex_bits_to_float(case["beta_bits"])
        discount = hex_bits_to_float(case["discount_bits"])
        renewal = case["renewal"]

        entry = {
            "id": case["id"],
            "alpha_bits": case["alpha_bits"],
            "beta_bits": case["beta_bits"],
            "discount_bits": case["discount_bits"],
            "renewal": renewal,
            "relative_tolerance_bits": case["relative_tolerance_bits"],
            "max_terms": case["max_terms"],
        }

        if "refusal" in case["outcome"]:
            entry["outcome"] = {"refusal": case["outcome"]["refusal"]}
        else:
            v200 = eval_exact_series(alpha, beta, discount, renewal, WORK_DPS)
            v300 = eval_exact_series(alpha, beta, discount, renewal, CROSS_DPS)
            mp.mp.dps = CROSS_DPS
            cross_rel = abs(v200 - v300) / abs(v300)
            if cross_rel > mp.mpf("1e-120"):
                raise RuntimeError(
                    f"{case['id']}: 200-vs-300 digit discrepancy {mp.nstr(cross_rel, 10)}"
                )
            if cross_rel > max_cross_rel:
                max_cross_rel = cross_rel

            mp.mp.dps = WORK_DPS
            truth_f64 = float(v200)
            entry["outcome"] = {
                "truth": mp.nstr(v200, OUT_DIGITS),
                "truth_bits": float_to_hex_bits(truth_f64),
            }
        truth_cases.append(entry)

    payload = {
        "schema": 1,
        "function": "sbg::discounted_series",
        "method": "mpmath.hyp2f1 at 200 decimal digits from exact binary64 Rationals (cross-checked at 300 digits)",
        "source_key": "tests/fixtures/sbg_series_bits/keys.json",
        "source_sha256": source_sha256,
        "cases": truth_cases,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    keys_path = out_dir / "keys.json"
    keys_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    keys_path.write_bytes(keys_bytes)

    manifest = {
        "schema": 1,
        "data_origin": "Exact binary64 parameter inputs copied from tests/fixtures/sbg_series_bits/keys.json.",
        "model": "Fader and Hardie (2007), Journal of Interactive Marketing 21(1), 76-90; Fader and Hardie (2010), Marketing Science 29(1), 85-93.",
        "precision_digits": WORK_DPS,
        "cross_check_digits": CROSS_DPS,
        "cases": len(truth_cases),
        "answers": sum(1 for c in truth_cases if "truth_bits" in c["outcome"]),
        "refusals": sum(1 for c in truth_cases if "refusal" in c["outcome"]),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {"mpmath": mp.__version__},
        "files": {
            "keys.json": {
                "bytes": len(keys_bytes),
                "sha256": sha256_bytes(keys_bytes),
            }
        },
    }
    gen_path = ROOT / generator_rel_path
    if gen_path.exists():
        manifest["generator"] = {
            "path": generator_rel_path,
            "sha256": sha256_bytes(gen_path.read_bytes()),
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {len(truth_cases)} cases ({manifest['answers']} answers, {manifest['refusals']} refusals), "
        f"max 200-vs-300 rel diff = {mp.nstr(max_cross_rel, 6)}"
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        generate(Path(sys.argv[1]), Path(sys.argv[2]), "tools/reference/sbg_series_truth/generate_truth.py")
    else:
        generate(BITS_KEYS_PATH, OUT_DIR, "tools/reference/sbg_series_truth/generate_truth.py")
