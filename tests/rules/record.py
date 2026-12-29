# SPDX-License-Identifier: MIT OR Apache-2.0
"""Check public paths against executed rules and reproduce docs/RULES.md."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess


def cargo(*args):
    return subprocess.check_output(["cargo", *args], text=True, encoding="utf-8")


def surface(root):
    # all.html lists the current public paths, even after a rename leaves old
    # pages in the build directory. Only collect inherent implementations.
    paths = re.findall(
        r'href="((?:\w+/)*(?:fn|struct|enum|union)\.\w+\.html)"',
        (root / "all.html").read_text(encoding="utf-8"),
    )
    result = set()
    for path in paths:
        page = Path(path)
        kind, name, _ = page.name.split(".")
        prefix = "::".join((*page.parent.parts, name))
        if kind == "fn":
            result.add(prefix)
        else:
            html = (root / page).read_text(encoding="utf-8")
            inherent = re.split(r'id="(?:trait|synthetic|blanket)-implementations"', html)[0]
            for method in re.findall(r'id="method\.(\w+)"', inherent):
                result.add(prefix + "::" + method)
    if not result:
        raise ValueError("No public paths found in rustdoc")
    return result


def inventory():
    paths = set()
    for features in ([], ["--features", "serde"]):
        output = cargo("doc", "--locked", "--no-deps", "--message-format=json", *features)
        pages = [Path(file) for obj in map(json.loads, output.splitlines())
                 if obj.get("target", {}).get("name") == "marketing"
                 for file in obj.get("filenames", []) if file.endswith("index.html")]
        if len(pages) != 1:
            raise ValueError(f"Expected one crate index, got {pages}")
        paths.update(surface(pages[0].parent))
    return paths


def rules():
    result = {}
    for file in sorted(Path("tests/rules").glob("*.rs")):
        source = file.read_text(encoding="utf-8")
        # Include local helpers shared by several tests. A registration
        # alone must not satisfy the check for a new function name.
        code = re.sub(r"//[^\n]*", "", source)
        symbols = set(re.findall(r"\b\w+\b", code))
        for match in re.finditer(
            r"^((?:/// .+\n)+)((?:// checks .+\n)+)#\[test\]\nfn (\w+)\(\) \{", source, re.M
        ):
            prose, checks, name = match.groups()
            claim = " ".join(line[4:] for line in prose.splitlines())
            methods = checks.replace("// checks ", "").split()
            if not claim.strip() or not methods or len(set(methods)) != len(methods):
                raise ValueError(f"Invalid rule in {file} for {name}")
            absent = [path for path in methods if path.split("::")[-1] not in symbols]
            if absent:
                raise ValueError(f"No reference in {file} to {absent}")
            result[f"{file.stem}::{name}"] = (claim, methods)
    return result


def compare(what, expected, actual):
    if expected != actual:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{what} missing {missing}, unexpected {extra}")


def not_covered(file):
    # One path per line. Lines starting with # are the notes at the top.
    lines = [line.strip() for line in file.read_text(encoding="utf-8").splitlines()]
    paths = [line for line in lines if line and not line.startswith("#")]
    if paths != sorted(set(paths)):
        raise ValueError(f"{file} must list each path once, in sorted order")
    return set(paths)


def check_paths(api, covered, listed, complete=False):
    both = sorted(covered & listed)
    if both:
        raise ValueError(f"In a rule and in not_covered.txt, remove from the list: {both}")
    unknown = sorted(listed - api)
    if unknown:
        raise ValueError(f"In not_covered.txt but not public: {unknown}")
    neither = sorted(api - covered - listed)
    if neither:
        raise ValueError(f"Public paths without a rule: {neither}")
    stale = sorted(covered - api)
    if stale:
        raise ValueError(f"In a rule but not public: {stale}")
    if complete and listed:
        raise ValueError(f"{len(listed)} public paths still have no rule: {sorted(listed)}")


def render(index, counts, listed=frozenset()):
    compare("Executed rules", set(index), set(counts))
    sections = {}
    for name, (claim, methods) in index.items():
        if counts[name] < 1:
            raise ValueError(f"Empty run for {name}")
        for module in sorted({path.split("::")[0] for path in methods}):
            names = [path for path in methods if path.startswith(module + "::")]
            sections.setdefault(module, []).append((name, claim, names))
    lines = [
        "# Rules over generated inputs", "",
        "See [Checks](CHECKS.md) for the source and comparison records, generator,",
        "tolerances and proof bounds. Counts below are completed ordinary cases per",
        "test. One case can check several methods. Shared tests appear under each",
        "module they exercise. The command after each rule runs that test alone.", "",
    ]
    for module, groups in sorted(sections.items()):
        lines.extend([f"## {module}", ""])
        for name, claim, methods in groups:
            file, test = name.split("::")
            lines.extend([
                f"**[{test}](../tests/rules/{file}.rs)** · {counts[name]:,} cases", "",
                claim, "",
                ", ".join(f"`{method}`" for method in methods), "",
                f"`cargo test --locked --test generated {name} -- --exact`", "",
            ])
    if listed:
        lines.extend([
            "## Functions without a generated rule", "",
            f"These {len(listed)} public functions and methods have no generated rule yet.",
            "None of the counts above includes them.", "",
        ])
        for module in sorted({path.split("::")[0] for path in listed}):
            names = sorted(path for path in listed if path.startswith(module + "::"))
            lines.extend([f"**{module}**", "", ", ".join(f"`{name}`" for name in names), ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--complete", action="store_true",
                        help="also fail while a public path has no rule")
    args = parser.parse_args()
    if "MARKETING_DEEP" in os.environ:
        parser.error("The record uses ordinary runs. Unset MARKETING_DEEP.")
    index = rules()
    api = inventory()
    listed = not_covered(Path("tests/rules/not_covered.txt"))
    check_paths(api, {m for _, paths in index.values() for m in paths}, listed, args.complete)
    output = cargo("test", "--locked", "--test", "generated", "--", "--nocapture", "--test-threads=1")
    counts = {name: int(n) for name, n in re.findall(r"RULE ([\w:]+) (\d+)", output)}
    record = render(index, counts, listed)
    doc = Path("docs/RULES.md")
    if args.write:
        doc.write_text(record, encoding="utf-8")
    elif doc.read_text(encoding="utf-8") != record:
        raise ValueError("Stale record. Run python3 tests/rules/record.py --write")
    print(f"{len(api)} public paths, {len(counts)} tests, {sum(counts.values())} cases, "
          f"{len(listed)} paths not covered")


if __name__ == "__main__":
    main()
