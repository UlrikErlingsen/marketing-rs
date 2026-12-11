#!/usr/bin/env python3
"""Regenerate the two closed-form CLV bundles outside the checkout and compare them with the sealed copies.

Runs tests/fixtures/finite_horizon/generate.py and tests/fixtures/closed_clv_precision/generate.py into a
temporary folder and requires every file, and the external seal of closed_clv_precision, to equal the checkout's
bytes. It never changes a generator or writes into the checkout.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]

def main():
    records = []
    with tempfile.TemporaryDirectory(prefix="closed-clv-keys-") as directory:
        temp = Path(directory).resolve()
        if temp.is_relative_to(ROOT):
            raise RuntimeError("Generation must stay outside the checkout")
        fixtures = ROOT / "tests/fixtures"
        finite = temp / "finite_horizon"
        subprocess.run([sys.executable, "-B", str(fixtures / "finite_horizon/generate.py"),
                        "finite", str(finite)], check=True, capture_output=True, timeout=300)
        precision = temp / "closed_clv_precision"
        subprocess.run([sys.executable, "-B", str(fixtures / "closed_clv_precision/generate.py"), str(precision)],
                       check=True, capture_output=True, timeout=300)
        for name, generated in [("finite_horizon", finite), ("closed_clv_precision", precision)]:
            original = fixtures / name
            for file in sorted(original.iterdir()):
                if not file.is_file() or file.read_bytes() != (generated / file.name).read_bytes():
                    raise RuntimeError(f"Reproduction mismatch: {name}/{file.name}")
                records.append({"file": f"{name}/{file.name}",
                                "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
        if (fixtures / "closed_clv_precision.seal.json").read_bytes() != (temp / "closed_clv_precision.seal.json").read_bytes():
            raise RuntimeError("External precision seal differs")
    print(json.dumps({"files": records, "precision_seal_equal": True,
                      "checkout_answers_written": False}, indent=2))

if __name__ == "__main__":
    main()
