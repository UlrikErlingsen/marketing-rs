# Synthetic co-occurrence network references

Ulrik Øhrn Erlingsen authored this generator and synthetic data under MIT OR Apache-2.0. Third-party notices retain their own licenses. The bundle contains no customer data or reference algorithm source.

The builder accepts prepared tokens without normalization. It deduplicates tokens within each post and adds one unit for each unordered pair of distinct tokens. Distinct duplicate-content records remain independent observations. Term frequency means post presence. Apply inclusive term-frequency filtering, inclusive edge-weight filtering, then the recorded isolate policy. Singleton tokens remain unless that policy removes them.

The bundle contains 14 construction cases, 35 frozen graphs, 435 heuristic runs and 348 RNG schedules. It includes 26 exhaustively checked graphs with at most eight vertices, a 36-vertex aggregation case, zero-edge cases and 14 descriptive invalid cases. Resolutions are `1/2`, `1` and `2`; Louvain seeds are `42` and `2`.

## Files

- `construction-input.json` and `construction-expected.json` contain generic post records, policies and exact counts.
- `graphs-input.json` and `graphs-expected.json` contain node and edge insertion order, adjacency order, fixed-partition Q, canonical heuristic partitions, greedy merge traces, Louvain levels and tiny-graph optima. Vertex IDs belong only to each fixture. Token mappings prescribe no library API.
- `random-schedules.json` contains shuffle schedules, RNG state hashes and available draw metadata.
- `invalid-cases.json` describes validation expectations with strict JSON and symbolic nonfinite inputs.
- `reference-source-hashes.json` and `manifest.json` record versions, source revisions, artifact hashes, settings, citations, licenses and file hashes.
- [METHODS.md](METHODS.md) explains exact arithmetic, order, ties, thresholds and limitations.

## Regeneration

Use CPython 3.13.5 with the already installed versions in `requirements.txt`. The frozen runtime used the macOS arm64 NumPy wheel and the standard NetworkX backend. From this directory:

```sh
PYTHONHASHSEED=0 python3.13 generator.py --out regenerated
python3.13 - <<'PY'
from pathlib import Path
for name in ["construction-input.json", "construction-expected.json", "graphs-input.json",
             "graphs-expected.json", "random-schedules.json", "invalid-cases.json", "statistics.json"]:
    assert Path(name).read_bytes() == (Path("regenerated") / name).read_bytes(), name
print("All generated files match byte for byte.")
PY
```

The generator refuses to overwrite existing answers and checks a 40 GiB disk floor. It reports peak process memory and remaining disk space outside the deterministic output. Two separate runs produced identical files. Since those runs the generator has changed in two places, and nothing was generated again: one `expectation` text, now `harness_rejects_empty_community_caller_must_declare_policy`, which was edited by hand to the same words in `invalid-cases.json`, and its copyright line, which now gives the author's full name. `tests/networks_golden.rs` checks counts, exact rational Q values, and the bundle's hashes.

`manifest.json` hashes every bundle file except itself and `SHA256SUMS`. `SHA256SUMS` hashes the manifest and bundle files, and `tests/networks_golden.rs` pins the SHA-256 of `SHA256SUMS`.

## Interpretation

Counts and fixed-partition rational Q are independent requirements. Compare floating Q with absolute tolerance `1e-12` and relative tolerance `0` for these small fixtures. The largest observed error across 1,206 comparisons was `2.220446049250313e-16`.

Pinned heuristic partitions characterize the named reference and settings. A native algorithm or RNG may choose a different ambiguous partition. python-louvain 0.16 has a resolution-dependent internal stopping-score inconsistency; the public Q fields always use the declared standard objective. Zero total edge weight gives no modularity value. These cases test small-input arithmetic rather than suitability rules or performance limits.

The original papers and pinned package sources are cited in [METHODS.md](METHODS.md) and the manifest.
