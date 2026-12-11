#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write manifest.json for the gamma-gamma precision key.

Usage: python3 -B write_manifest.py KEY_DIRECTORY

Records the SHA-256 and byte size of every other file in the directory, the
case counts and the largest disagreement between the two routes.
"""

import hashlib
import json
import platform
import sys
from pathlib import Path

import mpmath


def main():
    root = Path(sys.argv[1])
    files = {}
    for path in sorted(root.iterdir()):
        if path.name == "manifest.json" or not path.is_file():
            continue
        raw = path.read_bytes()
        files[path.name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
    expected = json.loads((root / "expected.json").read_text(encoding="utf-8"))
    fits = json.loads((root / "fits.json").read_text(encoding="utf-8"))
    statuses = [c["status"] for c in expected["cases"]]
    document = {
        "format": "gamma-gamma-precision-v1",
        "sources": [
            "Fader, Hardie and Lee (2005), Journal of Marketing Research 42(4), 415-430, "
            "https://doi.org/10.1509/jmkr.2005.42.4.415, equation (3), p. 419",
            "Fader and Hardie (2013), The Gamma-Gamma Model of Monetary Value, equations (1a) and (1b), "
            "https://www.brucehardie.com/notes/025/gamma_gamma.pdf",
        ],
        "counts": inputs["counts"],
        "finite_answers": statuses.count("finite"),
        "outside_binary64": statuses.count("outside_binary64"),
        "fits": sorted(fits["fits"]),
        "largest_route_disagreement": expected["largest_disagreement"],
        "tolerance": "|crate - key| <= 32 * 2^-53 * (1 + |l| + |ln m| + |ln v|)",
        "fit_tolerance": "log parameters within 1e-8; mean log likelihood within 1e-10 per history",
        "runtime": {"python": platform.python_version(), "mpmath": mpmath.__version__},
        "files": files,
    }
    with open(root / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
