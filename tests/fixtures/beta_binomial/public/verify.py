#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Verify the bundle's seal and every listed file using the standard library."""
import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


base = Path(__file__).resolve().parent
manifest = base / 'manifest.json'
seal = (base / 'SHA256SUMS').read_text().split()
require(seal[1] == 'manifest.json', 'Unexpected seal target')
require(hashlib.sha256(manifest.read_bytes()).hexdigest() == seal[0], 'Manifest seal mismatch')
data = json.loads(manifest.read_text())
expected = {row['path'] for row in data['files']}
actual = {p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file()}
require(actual == expected | {'manifest.json', 'SHA256SUMS'}, 'Unexpected or missing files')
for row in data['files']:
    p = base / row['path']
    require(
        p.is_relative_to(base) and '..' not in p.relative_to(base).parts,
        f"Invalid manifest path: {row['path']}",
    )
    raw = p.read_bytes()
    require(len(raw) == row['bytes'], f"File size mismatch: {row['path']}")
    require(
        hashlib.sha256(raw).hexdigest() == row['sha256'],
        f"File digest mismatch: {row['path']}",
    )
print(f"Verified {len(data['files'])} files and manifest seal {seal[0]}")
