# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Compile forecast_study.rs against the library of one checkout.

    CARGO_TARGET_DIR=DIR python3 tools/reference/bgnbd_limit_forecasts/build.py CHECKOUT OUTPUT

As tools/reference/bgnbd_limit_models/build.py, for forecast_study.rs: a temporary Cargo project that depends on
CHECKOUT by path, starts from CHECKOUT's Cargo.lock, is built optimized and offline with CARGO_BUILD_JOBS jobs (4 when
unset), and the program is copied to OUTPUT. DIR must be a build folder of its own for each CHECKOUT.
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
    with tempfile.TemporaryDirectory(prefix="bgnbd-forecast-study-") as directory:
        root = Path(directory)
        (root / "src").mkdir()
        shutil.copyfile(HERE / "forecast_study.rs", root / "src/main.rs")
        shutil.copyfile(checkout / "Cargo.lock", root / "Cargo.lock")
        (root / "Cargo.toml").write_text(
            '[package]\nname = "bgnbd-forecast-study"\nversion = "0.0.0"\nedition = "2024"\npublish = false\n'
            f'[workspace]\n[dependencies]\nmarketing = {{ path = {json.dumps(str(checkout))} }}\n'
        )
        jobs = os.environ.get("CARGO_BUILD_JOBS", "4")
        subprocess.run(
            ["cargo", "build", "--release", "--offline", "--jobs", jobs, "--manifest-path", str(root / "Cargo.toml")],
            cwd=HERE, check=True, env=os.environ,
        )
        target = Path(os.environ["CARGO_TARGET_DIR"])
        shutil.copyfile(target / "release/bgnbd-forecast-study", output)
        output.chmod(0o755)


if __name__ == "__main__":
    main()
