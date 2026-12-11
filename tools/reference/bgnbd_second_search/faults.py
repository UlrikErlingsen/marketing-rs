# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Plant faults in the BG/NBD second search in `src/bgnbd.rs`, one at a time, and run its unit and integration tests.

    CARGO_TARGET_DIR=DIR python3 tools/reference/bgnbd_second_search/faults.py SCRATCH

SCRATCH is a scratch checkout (a `git worktree`) of the branch under test. This script applies one textual mutation
at a time to `src/bgnbd.rs`, runs the second-search unit tests and `tests/bgnbd_second_search.rs`, restores the file,
and prints which test(s) caught each fault.
"""
import os
import subprocess
import sys
from pathlib import Path

FAULTS = [
    (
        "second search disabled entirely",
        "    if identified {\n        limit_starts(fitted)\n    } else {",
        "    if false && identified {\n        limit_starts(fitted)\n    } else {",
    ),
    (
        "unidentified data searched too",
        "    if identified {\n        limit_starts(fitted)\n    } else {",
        "    if true {\n        limit_starts(fitted)\n    } else {",
    ),
    (
        "second end wins without margin",
        "    second < first - KEEP_MARGIN * (1. + first.abs())",
        "    second < first",
    ),
    (
        "second end wins when cost is higher",
        "    second < first - KEEP_MARGIN * (1. + first.abs())",
        "    second > first + KEEP_MARGIN * (1. + first.abs())",
    ),
    (
        "costs swapped in second_wins call",
        "if second_wins(other.cost, solution.cost) {",
        "if second_wins(solution.cost, other.cost) {",
    ),
    (
        "limit comparison not recomputed at other.x",
        "kept_limit(&fitted, &mut kernel, total, repeats, kept.scale, other.x);",
        "kept_limit(&fitted, &mut kernel, total, repeats, kept.scale, solution.x);",
    ),
    (
        "replacement guard replaces even when same limit stays",
        "if limit.is_none() || !same_limit(other_limit, limit) {",
        "if limit.is_none() || same_limit(other_limit, limit) {",
    ),
    (
        "replacement guard never replaces an interior fit",
        "if limit.is_none() || !same_limit(other_limit, limit) {",
        "if !same_limit(other_limit, limit) {",
    ),
    (
        "replacement guard compares with None instead of limit",
        "if limit.is_none() || !same_limit(other_limit, limit) {",
        "if limit.is_none() || !same_limit(other_limit, None) {",
    ),
    (
        "solution not replaced",
        "                solution = other;\n",
        "",
    ),
    (
        "limit not replaced",
        "                limit = other_limit;\n",
        "",
    ),
    (
        "parameters not replaced",
        "                parameters = Parameters::from_log(solution.x);\n                parameters.alpha *= kept.scale;\n",
        "",
    ),
    (
        "alpha not scaled back to caller unit",
        "                parameters = Parameters::from_log(solution.x);\n                parameters.alpha *= kept.scale;\n",
        "                parameters = Parameters::from_log(solution.x);\n",
    ),
    (
        "search_log_likelihood not replaced",
        "                search_log_likelihood =\n                    caller_total(solution.cost, total, repeats, kept.scale) * largest;\n",
        "",
    ),
    (
        "same_limit uses == on Point (fails on NaN coordinates)",
        "x.point.family == y.point.family && bits(x.point) == bits(y.point) && s == t",
        "x.point == y.point && s == t",
    ),
    (
        "same_limit drops family check",
        "x.point.family == y.point.family && bits(x.point) == bits(y.point) && s == t",
        "bits(x.point) == bits(y.point) && s == t",
    ),
    (
        "same_limit drops point bits check",
        "x.point.family == y.point.family && bits(x.point) == bits(y.point) && s == t",
        "x.point.family == y.point.family && s == t",
    ),
    (
        "same_limit drops total check",
        "x.point.family == y.point.family && bits(x.point) == bits(y.point) && s == t",
        "x.point.family == y.point.family && bits(x.point) == bits(y.point)",
    ),
    (
        "same_limit treats (None, None) as false",
        "        (None, None) => true,",
        "        (None, None) => false,",
    ),
    (
        "same_limit treats Some vs None as true",
        "        _ => false,\n    }\n}",
        "        _ => true,\n    }\n}",
    ),
    (
        "limit_starts depth 2 instead of 3",
        "    const DEPTH: f64 = 3.;",
        "    const DEPTH: f64 = 2.;",
    ),
    (
        "limit_starts polarized sign flipped to +DEPTH",
        "                    } else {\n                        -DEPTH\n                    };",
        "                    } else {\n                        DEPTH\n                    };",
    ),
    (
        "limit_starts Never uses -1 instead of -DEPTH",
        "                limits::Loss::Never => [-DEPTH, 0.],",
        "                limits::Loss::Never => [-1., 0.],",
    ),
    (
        "limit_starts Immediate uses -1 instead of -DEPTH",
        "                limits::Loss::Immediate => [0., -DEPTH],",
        "                limits::Loss::Immediate => [0., -1.],",
    ),
    (
        "limit_starts Common purchase uses +p.rates[0] instead of -p.rates[0]",
        "                limits::Purchase::Common => [DEPTH, DEPTH - p.rates[0]],",
        "                limits::Purchase::Common => [DEPTH, DEPTH + p.rates[0]],",
    ),
    (
        "limit_starts not clamped into SEARCH_BOX",
        "            [lr, la, lsa, lsb].map(clamp)",
        "            [lr, la, lsa, lsb]",
    ),
]


def run_tests(scratch):
    manifest = str(scratch / "Cargo.toml")
    tool_cwd = Path(__file__).resolve().parent
    for cmd in [
        ["cargo", "test", "--release", "--locked", "--manifest-path", manifest, "--lib", "second_search", "--", "--test-threads=1"],
        ["cargo", "test", "--release", "--locked", "--manifest-path", manifest, "--test", "bgnbd_second_search", "--", "--test-threads=1"],
    ]:
        run = subprocess.run(cmd, cwd=tool_cwd, env=os.environ, capture_output=True, text=True)
        failed = [
            line.split()[1]
            for line in run.stdout.splitlines()
            if line.startswith("test ") and line.endswith("FAILED")
        ]
        built = "test result" in run.stdout
        if failed or not built:
            return failed, built
    return [], True


def main():
    scratch = Path(sys.argv[1]).resolve()
    source = scratch / "src" / "bgnbd.rs"
    original = source.read_text()
    caught = 0
    try:
        for name, old, new in FAULTS:
            if original.count(old) != 1:
                print(f"NOT PLANTED ({original.count(old)} matches): {name}")
                continue
            source.write_text(original.replace(old, new))
            failed, built = run_tests(scratch)
            status = (
                "caught by " + ", ".join(failed)
                if failed
                else ("does not build" if not built else "NOT CAUGHT")
            )
            caught += bool(failed) or not built
            print(f"{name}: {status}", flush=True)
    finally:
        source.write_text(original)
    print(f"{caught} of {len(FAULTS)} faults caught")
    if caught != len(FAULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
