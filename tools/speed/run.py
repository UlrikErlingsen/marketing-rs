#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run the speed benchmark suite on the current commit and print per-case times."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SPEED_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPEED_DIR.parent.parent

MODULES = [
    "sbg",
    "bgnbd",
    "bgnbd_complaints",
    "pareto_nbd",
    "bgbb",
    "gamma_gamma",
    "exponential_gamma",
    "beta_binomial",
    "logistic",
    "ets",
    "tsb",
    "networks",
    "rfm",
    "adstock",
    "methods",
]


def default_target_dir() -> Path:
    env = os.environ.get("CARGO_TARGET_DIR")
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "marketing-speed-target"


def fmt_time(s: float) -> str:
    if s >= 1.0:
        return f"{s:.3f} s"
    if s >= 1e-3:
        return f"{s * 1e3:.3f} ms"
    if s >= 1e-6:
        return f"{s * 1e6:.3f} us"
    return f"{s * 1e9:.2f} ns"


def max_rel_diff(a: list[float], b: list[float]) -> float | None:
    if len(a) != len(b) or not a:
        return None
    worst = 0.0
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        denom = max(abs(x), abs(y), 1e-300)
        worst = max(worst, abs(x - y) / denom)
    return worst


def parity_label(base: dict, cur: dict) -> str:
    if base.get("status") != cur.get("status"):
        return f"STATUS({base.get('status')}->{cur.get('status')})"
    same_ll = base.get("ll_bits") == cur.get("ll_bits")
    same_p = base.get("params_bits") == cur.get("params_bits")
    same_ex = all(
        base.get(key) == cur.get(key)
        for key in ("extra", "distinct", "evaluations", "work_steps")
    )
    if same_ll and same_p and same_ex:
        return "bit-identical"
    parts = []
    if not same_ll and base.get("ll") is not None and cur.get("ll") is not None:
        d = abs(base["ll"] - cur["ll"]) / max(abs(base["ll"]), abs(cur["ll"]), 1e-300)
        parts.append(f"ll={d:.2e}")
    if not same_p:
        pd = max_rel_diff(base.get("params", []), cur.get("params", []))
        if pd is not None:
            parts.append(f"p={pd:.2e}")
        else:
            parts.append("p=diff")
    if not same_ex:
        parts.append("diagnostics differ")
    return " ".join(parts) if parts else "diff"


def build_runner(target_dir: Path, offline: bool) -> Path:
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    cmd = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "--manifest-path",
        str(SPEED_DIR / "Cargo.toml"),
    ]
    if offline:
        cmd.append("--offline")
    print("+", " ".join(cmd), file=sys.stderr, flush=True)
    subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)
    exe = "marketing-speed.exe" if os.name == "nt" else "marketing-speed"
    return target_dir / "release" / exe


def run_cases(
    binary: Path,
    modules: list[str],
    case_filter: str | None,
    repeats: int,
    out_path: Path,
) -> list[dict]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    with out_path.open("w", encoding="utf-8") as fh:
        for mod in modules:
            args = [str(binary), "--module", mod, "--repeats", str(repeats)]
            if case_filter:
                args.extend(["--case", case_filter])
            proc = subprocess.run(
                args,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                text=True,
                check=True,
            )
            for line in proc.stdout.splitlines():
                if not line.strip():
                    continue
                fh.write(line + "\n")
                records.append(json.loads(line))
            fh.flush()
    return records


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def print_table(records: list[dict], baseline: dict[tuple[str, str], dict] | None) -> None:
    if baseline:
        print(
            f"{'model':18} {'case':36} {'before':>11} {'current':>11} "
            f"{'ratio':>8} {'evals':>7} {'parity':22} {'status'}"
        )
        print("-" * 130)
        for rec in records:
            key = (rec["model"], rec["case"])
            base = baseline.get(key)
            ev = str(rec["evaluations"]) if rec["evaluations"] is not None else "-"
            if base:
                ratio = (
                    rec["median_s"] / base["median_s"]
                    if base["median_s"] > 0
                    else float("inf")
                )
                par = parity_label(base, rec)
                print(
                    f"{rec['model']:18} {rec['case']:36} {fmt_time(base['median_s']):>11} "
                    f"{fmt_time(rec['median_s']):>11} {ratio:7.2f}x {ev:>7} {par:22} {rec['status']}"
                )
            else:
                print(
                    f"{rec['model']:18} {rec['case']:36} {'-':>11} "
                    f"{fmt_time(rec['median_s']):>11} {'-':>8} {ev:>7} {'new':22} {rec['status']}"
                )
    else:
        print(
            f"{'model':18} {'case':36} {'median':>11} {'min':>11} {'max':>11} {'evals':>7} {'status'}"
        )
        print("-" * 112)
        for rec in records:
            ev = str(rec["evaluations"]) if rec["evaluations"] is not None else "-"
            print(
                f"{rec['model']:18} {rec['case']:36} {fmt_time(rec['median_s']):>11} "
                f"{fmt_time(rec['min_s']):>11} {fmt_time(rec['max_s']):>11} {ev:>7} {rec['status']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--module",
        default="all",
        help="Comma-separated module names or 'all' (default: all)",
    )
    parser.add_argument("--case", default=None, help="Run only one named case")
    parser.add_argument("--repeats", type=int, default=5, help="Repeats per case (default: 5)")
    parser.add_argument("--target-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Output JSONL path")
    parser.add_argument("--compare", type=Path, default=None, help="Baseline JSONL to compare against")
    parser.add_argument("--offline", action="store_true", help="Pass --offline to cargo build")
    parser.add_argument("--no-run", action="store_true", help="Print from existing --out without running")
    args = parser.parse_args()

    modules = MODULES if args.module == "all" else [m.strip() for m in args.module.split(",") if m.strip()]
    for m in modules:
        if m not in MODULES:
            raise SystemExit(f"unknown module {m!r}; expected one of: {', '.join(MODULES)}")

    target_dir = args.target_dir or default_target_dir()
    out_path = args.out or (target_dir / "speed-results" / "latest.jsonl")

    baseline = None
    if args.compare:
        if args.compare.resolve() == out_path.resolve() or (
            out_path.exists() and args.compare.samefile(out_path)
        ):
            parser.error("Use separate files for --out and --compare")
        baseline = {}
        for record in load_jsonl(args.compare):
            key = (record["model"], record["case"])
            if key in baseline:
                parser.error(f"Duplicate baseline result for {key}")
            baseline[key] = record

    if args.no_run:
        records = [
            row for row in load_jsonl(out_path)
            if row["model"] in modules and (args.case is None or row["case"] == args.case)
        ]
    else:
        binary = build_runner(target_dir, args.offline)
        records = run_cases(binary, modules, args.case, args.repeats, out_path)

    if not records:
        parser.error("No benchmark results")
    print_table(records, baseline)
    print(f"\nCases: {len(records)} | JSONL: {out_path}", file=sys.stderr)
    if baseline is not None:
        expected = {
            key for key in baseline
            if key[0] in modules and (args.case is None or key[1] == args.case)
        }
        keys = [(record["model"], record["case"]) for record in records]
        if set(keys) != expected or len(keys) != len(expected):
            parser.error("Missing, extra or duplicate benchmark results")
        if any(parity_label(baseline[key], row) != "bit-identical" for key, row in zip(keys, records)):
            raise SystemExit("Benchmark results differ from the baseline")


if __name__ == "__main__":
    main()
