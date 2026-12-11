#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Validate the sealed answer key in `tests/fixtures/bgbb_fit_budget` with the standard library.

Usage:
    python3 tools/reference/bgbb_fit_budget/validate.py [DIR]
    python3 -O tools/reference/bgbb_fit_budget/validate.py [DIR]

Checks manifest integrity (no symlinks, exact file set, exact byte counts and
SHA-256 digests, and matching generator digest) and input/expected structural
and high-precision summary invariants without using `assert`, so running under
`python3 -O` rejects any tampered copy identically.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import re
import sys

EXPECTED_SEED = 20261209
EXPECTED_GENERATOR_PATH = "tools/reference/bgbb_fit_budget/generate.py"
EXPECTED_BASE_COUNT = 6
PARAM_NAMES = ("alpha", "beta", "gamma", "delta")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_strict_json(path: Path) -> object:
    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for key, value in pairs:
            require(key not in out, f"Duplicate JSON key {key!r} in {path.name}")
            out[key] = value
        return out

    def reject_constant(token: str) -> object:
        raise ValueError(f"Non-standard JSON constant {token!r} in {path.name}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicates,
        parse_constant=reject_constant,
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_decimal(value: object, label: str) -> Decimal:
    require(isinstance(value, str), f"{label} must be a decimal string")
    try:
        dec = Decimal(value)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{label} is not a valid decimal: {value!r}") from exc
    require(dec.is_finite(), f"{label} must be finite")
    return dec


def validate_folder(folder: Path) -> tuple[int, int, int]:
    require(folder.exists() and folder.is_dir(), f"Fixture directory missing: {folder}")
    require(not folder.is_symlink(), f"Symlink fixture root refused: {folder}")
    resolved_root = folder.resolve()

    actual_files: set[str] = set()
    for entry in folder.iterdir():
        require(not entry.is_symlink(), f"Symlink entry refused: {entry.name}")
        require(entry.is_file(), f"Non-file entry refused: {entry.name}")
        rel = entry.resolve().relative_to(resolved_root)
        require(len(rel.parts) == 1 and ".." not in rel.parts, f"Invalid path: {entry}")
        actual_files.add(entry.name)

    manifest_path = folder / "manifest.json"
    require(manifest_path.is_file(), f"Missing manifest.json in {folder}")
    manifest = load_strict_json(manifest_path)
    require(isinstance(manifest, dict), "manifest.json must be a JSON object")
    require(manifest.get("schema") == 1, f"Unexpected manifest schema: {manifest.get('schema')!r}")

    generator = manifest.get("generator")
    require(isinstance(generator, dict), "manifest.generator must be an object")
    require(
        generator.get("path") == EXPECTED_GENERATOR_PATH,
        f"Unexpected generator path: {generator.get('path')!r}",
    )
    gen_sha = generator.get("sha256")
    require(isinstance(gen_sha, str) and HEX64_RE.fullmatch(gen_sha) is not None, "Invalid generator sha256")
    gen_script = Path(__file__).resolve().with_name("generate.py")
    require(gen_script.is_file(), f"Missing companion generator script: {gen_script}")
    actual_gen_sha = sha256_bytes(gen_script.read_bytes())
    require(
        actual_gen_sha == gen_sha,
        f"Generator sha256 mismatch: manifest={gen_sha} disk={actual_gen_sha}",
    )

    files = manifest.get("files")
    require(isinstance(files, dict) and len(files) > 0, "manifest.files must be a non-empty object")
    expected_set = set(files.keys()) | {"manifest.json"}
    require(
        actual_files == expected_set,
        f"File set mismatch: missing={sorted(expected_set - actual_files)} extra={sorted(actual_files - expected_set)}",
    )

    for name, entry in files.items():
        require(isinstance(entry, dict), f"manifest.files[{name!r}] must be an object")
        target = folder / name
        require(target.is_file() and not target.is_symlink(), f"Invalid target file: {name}")
        raw = target.read_bytes()
        exp_bytes = entry.get("bytes")
        exp_sha = entry.get("sha256")
        require(isinstance(exp_bytes, int) and not isinstance(exp_bytes, bool), f"Invalid byte count for {name}")
        require(isinstance(exp_sha, str) and HEX64_RE.fullmatch(exp_sha) is not None, f"Invalid sha256 for {name}")
        require(len(raw) == exp_bytes, f"Byte size mismatch for {name}: got {len(raw)}, expected {exp_bytes}")
        got_sha = sha256_bytes(raw)
        require(got_sha == exp_sha, f"SHA-256 mismatch for {name}: got {got_sha}, expected {exp_sha}")

    inputs = load_strict_json(folder / "inputs.json")
    expected = load_strict_json(folder / "expected.json")
    require(isinstance(inputs, dict), "inputs.json must be an object")
    require(isinstance(expected, dict), "expected.json must be an object")
    require(inputs.get("schema") == 1, f"Unexpected inputs schema: {inputs.get('schema')!r}")
    require(inputs.get("seed") == EXPECTED_SEED, f"Unexpected inputs seed: {inputs.get('seed')!r}")
    require(expected.get("schema") == 1, f"Unexpected expected schema: {expected.get('schema')!r}")

    in_bases = inputs.get("bases")
    ex_bases = expected.get("bases")
    require(isinstance(in_bases, list) and len(in_bases) == EXPECTED_BASE_COUNT, "Expected 6 input bases")
    require(isinstance(ex_bases, list) and len(ex_bases) == EXPECTED_BASE_COUNT, "Expected 6 expected bases")

    total_customers = 0
    with localcontext() as ctx:
        ctx.prec = 70
        for idx, (ib, eb) in enumerate(zip(in_bases, ex_bases)):
            require(isinstance(ib, dict) and isinstance(eb, dict), f"Base {idx} must be objects")
            base_id = ib.get("id")
            require(isinstance(base_id, str) and base_id == eb.get("id"), f"Base id mismatch at {idx}")
            histories = ib.get("histories")
            require(isinstance(histories, list) and len(histories) > 0, f"{base_id}: empty histories")
            distinct_seen: set[tuple[int, int, int]] = set()
            cust_sum = 0
            gap_sum = 0
            for r_idx, row in enumerate(histories):
                require(isinstance(row, list) and len(row) == 4, f"{base_id}[{r_idx}]: expected 4-tuple")
                require(
                    all(isinstance(v, int) and not isinstance(v, bool) for v in row),
                    f"{base_id}[{r_idx}]: non-integer history entry",
                )
                n, tx, x, w = row
                require(n >= 1 and 0 <= x <= tx <= n and w >= 1, f"{base_id}[{r_idx}]: invalid history {row}")
                triple = (n, tx, x)
                require(triple not in distinct_seen, f"{base_id}[{r_idx}]: duplicate history {triple}")
                distinct_seen.add(triple)
                cust_sum += w
                gap_sum += n - tx

            require(len(histories) == eb.get("distinct_histories"), f"{base_id}: distinct_histories mismatch")
            require(cust_sum == eb.get("total_customers"), f"{base_id}: total_customers mismatch")
            require(gap_sum == eb.get("sum_n_minus_tx"), f"{base_id}: sum_n_minus_tx mismatch")
            total_customers += cust_sum

            z_mle = eb.get("z_mle")
            params = eb.get("parameters")
            require(isinstance(z_mle, list) and len(z_mle) == 4, f"{base_id}: expected 4 z_mle entries")
            require(isinstance(params, dict) and set(params.keys()) == set(PARAM_NAMES), f"{base_id}: bad params")
            for name, z_raw in zip(PARAM_NAMES, z_mle):
                z_val = parse_decimal(z_raw, f"{base_id}.z_mle[{name}]")
                p_val = parse_decimal(params[name], f"{base_id}.parameters.{name}")
                require(p_val > 0, f"{base_id}.parameters.{name} must be positive")
                exp_z = z_val.exp()
                rel_p = abs(exp_z - p_val) / p_val
                require(rel_p < Decimal("1e-45"), f"{base_id}.{name}: exp(z_mle) != parameter (rel={rel_p})")

            mean_ll = parse_decimal(eb.get("mean_log_likelihood"), f"{base_id}.mean_log_likelihood")
            total_ll = parse_decimal(eb.get("total_log_likelihood"), f"{base_id}.total_log_likelihood")
            expected_tot = mean_ll * Decimal(cust_sum)
            rel_tot = abs(expected_tot - total_ll) / max(Decimal(1), abs(total_ll))
            require(rel_tot < Decimal("1e-45"), f"{base_id}: mean_ll * total_customers != total_ll")

            grad_inf = parse_decimal(eb.get("grad_inf_norm"), f"{base_id}.grad_inf_norm")
            require(grad_inf < Decimal("1e-25"), f"{base_id}: grad_inf_norm {grad_inf} >= 1e-25")
            max_eig = parse_decimal(eb.get("max_hessian_eig"), f"{base_id}.max_hessian_eig")
            require(max_eig < 0, f"{base_id}: max_hessian_eig {max_eig} >= 0")
            r2a = parse_decimal(eb.get("route2_direct_total_rel_diff"), f"{base_id}.route2_direct_total_rel_diff")
            require(r2a < Decimal("1e-45"), f"{base_id}: route2a rel diff {r2a} >= 1e-45")

            quad = eb.get("route2_quad_sample")
            require(isinstance(quad, dict), f"{base_id}: missing route2_quad_sample")
            r2b = parse_decimal(quad.get("rel_diff"), f"{base_id}.route2_quad_sample.rel_diff")
            require(r2b < Decimal("1e-25"), f"{base_id}: route2b rel diff {r2b} >= 1e-25")

    return len(files), len(in_bases), total_customers


def main(argv: list[str] | None = None) -> int:
    default_dir = Path(__file__).resolve().parents[3] / "tests/fixtures/bgbb_fit_budget"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=default_dir,
        help="Path to the sealed bgbb_fit_budget fixture folder",
    )
    args = parser.parse_args(argv)
    try:
        file_count, base_count, customers = validate_folder(args.folder)
    except ValueError as err:
        print(f"Validation failed: {err}", file=sys.stderr)
        return 1
    print(f"Verified {file_count} files across {base_count} bases ({customers} customers) in {args.folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
