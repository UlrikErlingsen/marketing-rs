# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compile forecast_measure.rs against the library of one checkout.

    CARGO_TARGET_DIR=DIR python3 tools/reference/exponential_gamma_limit_forecasts/build.py CHECKOUT OUTPUT

A temporary Cargo project that depends on CHECKOUT by path, starts from
CHECKOUT's Cargo.lock, is built optimized and offline with CARGO_BUILD_JOBS jobs (3 when unset), and the program is
copied to OUTPUT. DIR must be a build folder of its own for each CHECKOUT.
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
    checkout, output = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory(prefix="exponential-gamma-forecast-measure-") as directory:
        root = Path(directory)
        (root / "src").mkdir()
        shutil.copyfile(HERE / "forecast_measure.rs", root / "src/main.rs")
        shutil.copyfile(checkout / "Cargo.lock", root / "Cargo.lock")
        (root / "Cargo.toml").write_text(
            '[package]\nname = "exponential-gamma-forecast-measure"\nversion = "0.0.0"\nedition = "2024"\n'
            f'publish = false\n[workspace]\n[dependencies]\nmarketing = {{ path = {json.dumps(str(checkout))} }}\n'
        )
        jobs = os.environ.get("CARGO_BUILD_JOBS", "3")
        subprocess.run(
            ["cargo", "build", "--release", "--offline", "--jobs", jobs, "--manifest-path", str(root / "Cargo.toml")],
            cwd=HERE, check=True, env=os.environ,
        )
        target = Path(os.environ["CARGO_TARGET_DIR"])
        shutil.copyfile(target / "release/exponential-gamma-forecast-measure", output)
        output.chmod(0o755)


if __name__ == "__main__":
    main()
