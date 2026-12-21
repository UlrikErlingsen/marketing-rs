#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compile study.rs against the library of one checkout (with or without a gamma-gamma fit status).

    CARGO_TARGET_DIR=DIR python3 tools/reference/gamma_gamma_limit_forecasts/build.py CHECKOUT OUTPUT

Creates a temporary Cargo project depending on CHECKOUT by path, starts from CHECKOUT's Cargo.lock, builds
optimized and offline with CARGO_BUILD_JOBS jobs (4 when unset), and copies the binary to OUTPUT.
When CHECKOUT does not have `src/gamma_gamma/limit_forecast.rs`, builds with `--cfg before_fit_status`.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    checkout, output = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    before = not (checkout / "src/gamma_gamma/limit_forecast.rs").exists()
    with tempfile.TemporaryDirectory(prefix="gg-forecast-study-") as directory:
        root = Path(directory)
        (root / "src").mkdir()
        shutil.copyfile(HERE / "study.rs", root / "src/main.rs")
        shutil.copyfile(checkout / "Cargo.lock", root / "Cargo.lock")
        (root / "Cargo.toml").write_text(
            '[package]\nname = "gg-forecast-study"\nversion = "0.0.0"\nedition = "2024"\npublish = false\n'
            f'[workspace]\n[dependencies]\nmarketing = {{ path = {json.dumps(str(checkout))} }}\n'
        )
        env = dict(os.environ)
        if before:
            existing = env.get("RUSTFLAGS", "")
            env["RUSTFLAGS"] = (existing + " --cfg before_fit_status").strip()
        jobs = env.get("CARGO_BUILD_JOBS", "4")
        subprocess.run(
            ["cargo", "build", "--release", "--offline", "--jobs", jobs, "--manifest-path", str(root / "Cargo.toml")],
            cwd=HERE,
            check=True,
            env=env,
        )
        target = Path(env["CARGO_TARGET_DIR"])
        shutil.copyfile(target / "release/gg-forecast-study", output)
        output.chmod(0o755)


if __name__ == "__main__":
    main()
