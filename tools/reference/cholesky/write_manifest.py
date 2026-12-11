#!/usr/bin/env python3
"""Write manifest.json for the Cholesky key: SHA-256 and byte size of every other file in the key folder, the
counts, the routes and the largest disagreement between them that generate.py reported on standard error.

Usage: python3 -B write_manifest.py KEY_FOLDER LOG_60 LOG_90
"""

import hashlib
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])


def last_json(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.startswith("{")]
    return rows[-1]["largest_route_disagreement"]


key = json.loads((folder / "keys.json").read_text(encoding="utf-8"))
files = {}
for path in sorted(folder.iterdir()):
    if path.name == "manifest.json" or not path.is_file():
        continue
    raw = path.read_bytes()
    files[path.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
cases = key["cases"]
manifest = {
    "licence": "The data in this folder were generated for this crate and are under MIT OR Apache-2.0; a third-party licence file here keeps its own terms.",
    "format": "cholesky-reference-v1",
    "sources": {
        "algorithm": "N. J. Higham (2009), Cholesky factorization, WIREs Computational Statistics 1(2), 251-254, https://doi.org/10.1002/wics.18, section Computation (read in the author's eprint, MIMS EPrint 2008.116, 28 November 2008); loop order: J. Demmel (October 1989), LAPACK Working Note 14, Algorithm 2.1",
        "error_bound": "J. Demmel (October 1989), On Floating Point Errors in Cholesky, LAPACK Working Note 14, report UT-CS-89-87, Theorem 2.1 and the backward error in its proof, no DOI",
    },
    "limit": key["limit"],
    "cases": len(cases),
    "solutions": sum("x" in c for c in cases),
    "inverses": sum("inverse" in c for c in cases),
    "expect": {e: sum(c["expect"] == e for c in cases) for e in sorted({c["expect"] for c in cases})},
    "groups": {g: sum(c["group"] == g for c in cases) for g in sorted({c["group"] for c in cases})},
    "factor_refusals": len(key["factor_refusals"]),
    "solve_refusals": len(key["solve_refusals"]),
    "inverse_refusals": len(key["inverse_refusals"]),
    "routes": {
        "keys.json": "route 1: exact rational elimination on the binary64 inputs (Python integers); route 2: mpmath LU solve, inverse and Cholesky; both at 60 and 90 digits, identical bytes; every answer rounds to the same binary64 number by both routes",
        "kappa": "mpmath symmetric eigenvalues of the matrix scaled to a unit diagonal, checked against the Frobenius norm of the exact scaled inverse",
    },
    "single_route_cases": 0,
    "largest_route_disagreement": {"60_digits": last_json(sys.argv[2]), "90_digits": last_json(sys.argv[3])},
    "native_calls_for_expected_answers": 0,
    "files": files,
}
(folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest())
