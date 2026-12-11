# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 Ulrik Øhrn Erlingsen
"""More large bases of the generator of `tools/reference/bgnbd_two_starts/generate.py large`, from other seeds.

    python3 tools/reference/bgnbd_second_search/large_seeds.py OUT.tsv ROWS:COUNT...

For each `ROWS:COUNT`, COUNT bases of ROWS histories, each drawn customer by customer as `generate.py large` draws
the base of ROWS histories, but from the seeds `1000 ROWS + k` for `k = 1, ..., COUNT` (`generate.py large` uses
the seed ROWS), with ids `large-ROWS-sSEED`.

Original code and prose are MIT OR Apache-2.0.
"""
import importlib.util
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("two_starts_generate", HERE.parent / "bgnbd_two_starts" / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    g = load()
    named = []
    for item in sys.argv[2:]:
        rows, count = (int(v) for v in item.split(":"))
        for k in range(1, count + 1):
            seed = 1000 * rows + k
            rng = random.Random(seed)
            out = []
            while len(out) < rows:
                out.extend(g.base(rng))
            named.append((f"large-{rows:07d}-s{seed}", out[:rows]))
    g.write_tsv(sys.argv[1], named)


if __name__ == "__main__":
    main()
