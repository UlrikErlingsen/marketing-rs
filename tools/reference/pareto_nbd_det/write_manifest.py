#!/usr/bin/env python3
"""Write manifest.json for the Pareto/NBD discounted-expected-transactions key.

Usage: python3 -B write_manifest.py KEY_FOLDER LOG_60 LOG_90

It records the SHA-256 and byte size of every other file, the counts, and the largest disagreement between the two
routes that the generator reported on standard error.
"""

import hashlib
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])


def last_json(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.startswith("{")]
    return [row for row in rows if "largest_route_disagreement" in row][-1]


inputs = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
expected = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
files = {}
for path in sorted(folder.iterdir()):
    if path.name == "manifest.json" or not path.is_file():
        continue
    raw = path.read_bytes()
    files[path.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
manifest = {
    "licence": "The data in this folder were generated for this crate and are under MIT OR Apache-2.0; a third-party licence file here keeps its own terms.",
    "format": "pareto-nbd-det-reference-v1",
    "source": "https://doi.org/10.1509/jmkr.2005.42.4.415",
    "stated_in": "equation (2), page 418; definition equations (A3) to (A5), page 428",
    "fixed_cases": len(expected["fixed"]),
    "refusals": len(inputs["refusals"]),
    "routes": {
        "expected.json": "route 1: posterior average of lambda / (mu + delta) for customers alive at T over the likelihood, by numerical integration over the rates and the dropout time; route 2: equation (2) with L from equation (A1) through hyp2f1 and Psi through the bracketed continued fraction (hyperu only where that does not converge); both at 60 and 90 digits, identical bytes",
        "validate.py": "third route at 80 digits: activity probability from the opposite branch of equation (A1) by analytic continuation, and exp(z) E_s(z) as a time integral",
    },
    "single_route_cases": 0,
    "largest_route_disagreement": {
        "60_digits": last_json(sys.argv[2])["largest_route_disagreement"],
        "90_digits": last_json(sys.argv[3])["largest_route_disagreement"],
    },
    "native_calls_for_expected_answers": 0,
    "files": files,
}
(folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest())
