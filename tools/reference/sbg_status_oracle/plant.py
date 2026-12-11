# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""Plants wrong statuses into a copy of printed fits, to show that grade.py catches them (README.md, "Results").

    python3 plant.py FITS OUT

Changes, in this order of the lines of FITS, the first five fits of each kind below and writes every line to OUT:

1. an `InteriorMaximum` relabelled `AtModelLimit(CommonDropout)` with `p = 0.5`;
2. an `AtModelLimit(CommonDropout)` relabelled `InteriorMaximum`, its point unchanged;
3. an `InteriorMaximum` whose `alpha` is multiplied by 1.01;
4. an `AtModelLimit(PolarizedDropout)` relabelled `BoxLimited`;
5. an `AtModelLimit(CommonDropout)` whose `p` is multiplied by 1.01.

Each planted fit should be graded wrong. plant.py prints the kind and id of each fit it changed; README.md,
"Results", gives what grade.py reports on OUT.
"""
import re
import sys

KINDS = 5
PER_KIND = 5


def plant(text, kind):
    if kind == 0 and "status: InteriorMaximum" in text:
        return text.replace("status: InteriorMaximum", "status: AtModelLimit(CommonDropout)").replace(
            "limit_model: None", "limit_model: Some(Common { p: 0.5 })"
        )
    if kind == 1 and "status: AtModelLimit(CommonDropout)" in text:
        return re.sub(r"limit_model: Some\(Common \{ p: [^}]* \}\)", "limit_model: None", text).replace(
            "status: AtModelLimit(CommonDropout)", "status: InteriorMaximum"
        )
    if kind == 2 and "status: InteriorMaximum" in text:
        return re.sub(r"alpha: ([0-9.e+-]+)", lambda m: f"alpha: {float(m.group(1)) * 1.01!r}", text, count=1)
    if kind == 3 and "status: AtModelLimit(PolarizedDropout)" in text:
        return re.sub(r"limit_model: Some\(Polarized \{ share: [^}]* \}\)", "limit_model: None", text).replace(
            "status: AtModelLimit(PolarizedDropout)", "status: BoxLimited"
        )
    if kind == 4 and "status: AtModelLimit(CommonDropout)" in text:
        return re.sub(r"Common \{ p: ([0-9.e+-]+) \}", lambda m: f"Common {{ p: {float(m.group(1)) * 1.01!r} }}", text)
    return None


def main():
    src, out = sys.argv[1:3]
    done = [0] * KINDS
    changed = []
    lines = []
    with open(src) as fh:
        for line in fh:
            cid, text = line.rstrip("\n").split("\t", 1)
            for kind in range(KINDS):
                if done[kind] < PER_KIND:
                    new = plant(text, kind)
                    if new is not None:
                        text = new
                        done[kind] += 1
                        changed.append((kind + 1, cid))
                        break
            lines.append(f"{cid}\t{text}")
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for kind, cid in changed:
        print(kind, cid)


if __name__ == "__main__":
    main()
