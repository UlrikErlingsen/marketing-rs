#!/usr/bin/env python3
"""Write manifest.json for the exponential-gamma key: SHA-256 and byte size of every other file, the counts, and the
largest disagreement between routes that the generators reported on standard error.

Usage: python3 -B write_manifest.py KEY_FOLDER LOG_60 LOG_90 LARGE_LOG_60 LARGE_LOG_90 EXTRA_LOG_60 EXTRA_LOG_90
"""

import hashlib
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])


def last_json(path, key):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.startswith("{")]
    return [row for row in rows if key in row][-1]


expected = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
inputs = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
large = json.loads((folder / "large_shape.json").read_text(encoding="utf-8"))
extra = json.loads((folder / "extra.json").read_text(encoding="utf-8"))
files = {}
for path in sorted(folder.iterdir()):
    if path.name == "manifest.json" or not path.is_file():
        continue
    raw = path.read_bytes()
    files[path.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
manifest = {
    "licence": "The data in this folder were generated for this crate and are under MIT OR Apache-2.0; a third-party licence file here keeps its own terms.",
    "format": "exponential-gamma-reference-v1",
    "sources": {
        "stated": [
            "https://doi.org/10.1016/0030-5073(80)90065-3",
            "Journal of Retailing 67(1), 68-92 (1991), no DOI",
            "https://doi.org/10.2307/3213124",
        ],
        "derived_here": ["retention", "discounted_lifetime", "scaled_integral"],
    },
    "fixed_cases": len(expected["fixed"]),
    "fixed_answers": sum(1 for c in expected["fixed"] for v in c["answers"].values()),
    "median_refusals": sum(1 for c in expected["fixed"] if c["answers"]["median_lifetime"] is None),
    "unbounded_expected_lifetimes": sum(1 for c in expected["fixed"] if c["answers"]["expected_lifetime"] is None),
    "scaled_integral_cases": len(expected["scaled_integral"]),
    "large_shape_cases": len(large["cases"]),
    "median_shape_cases": len(extra["median_shape"]),
    "median_shape_refusals": sum(1 for c in extra["median_shape"] if c["median_lifetime"] is None),
    "ratio_overflow_cases": len(extra["ratio_overflow"]),
    "fits": len(expected["fits"]),
    "refusals": len(inputs["refusals"]),
    "fit_refusals": len(inputs["fit_refusals"]),
    "routes": {
        "expected.json": "route 1: numerical integration of the gamma mixture; route 2: closed forms, hyperu for the discounted lifetime and scaled_integral; both at 60 and 90 digits, identical bytes",
        "large_shape.json": "route A: numerical integration of the gamma mixture; route B: time integral of exp(-z v) (1 + v)^(-r); both at 60 and 90 digits, identical bytes; hyperu and expint not used",
        "extra.json": "median_shape: closed form and bisection on the conditional survival; ratio_overflow: numerical integration of the gamma mixture and closed forms; both at 60 and 90 digits, identical bytes",
        "validate.py": "third route at 80 digits: incomplete beta, its numerical derivative, beta function, secant root in logarithms, time integral, continued fraction, profile likelihood",
    },
    "single_route_cases": 0,
    "largest_route_disagreement": {
        "expected.json": {
            "60_digits": last_json(sys.argv[2], "largest_route_disagreement")["largest_route_disagreement"],
            "90_digits": last_json(sys.argv[3], "largest_route_disagreement")["largest_route_disagreement"],
        },
        "large_shape.json": {
            "60_digits": last_json(sys.argv[4], "largest_route_disagreement")["largest_route_disagreement"],
            "90_digits": last_json(sys.argv[5], "largest_route_disagreement")["largest_route_disagreement"],
        },
        "extra.json": {
            "60_digits": last_json(sys.argv[6], "largest_route_disagreement")["largest_route_disagreement"],
            "90_digits": last_json(sys.argv[7], "largest_route_disagreement")["largest_route_disagreement"],
        },
    },
    "native_calls_for_expected_answers": 0,
    "files": files,
}
(folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest())
