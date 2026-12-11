# Reference methods and limits

## Exact arithmetic and tolerance

For a declared partition, the exact rational objective is

```text
Q(gamma) = sum over communities c of [L_c/m - gamma * (K_c/(2*m))^2].
```

An internal edge contributes once to `L_c`. Its weight contributes to both endpoint degrees. `K_c` is the community's total weighted degree and `m` is the graph's total edge weight. The generator verifies this result with a separate exact ordered-pair formula, including diagonal null-model terms. It also compares NetworkX's floating result. JSON preserves rational numerators and denominators as integers.

The required graph has `ab=ac=bc=de=df=ef=2`, `cd=1`, degrees `4,4,5,5,4,4` and `m=13`. For the two triples, Q is `35/52` at gamma `1/2`, `11/26` at gamma `1`, and `-1/13` at gamma `2`. One community has Q `0` at gamma `1`.

Use exact comparisons for counts, orders and canonical partitions within a pinned reference run. For floating Q on these small fixtures, use absolute tolerance `1e-12` and relative tolerance `0`. The largest observed discrepancy across 1,206 recorded floating Q comparisons was `2.220446049250313e-16`. The absolute tolerance allows ordinary binary64 summation error and applies at zero as well. It is not a general guarantee for larger graphs, large dynamic ranges or arbitrary real weights. Do not widen it for a library implementation.

## Heuristic scope

NetworkX greedy uses weighted CNM with cutoff `1` and no forced community count. Equal heap priorities compare the ordered current community-key pair lexicographically; the selected first key merges into the second. Current keys persist through merges, so tie-breaking is not defined by the smallest original member of each group. The stopping check rejects negative gain and accepts zero gain. Its four-cycle trace therefore ends with one community and Q `0`. The source files and merge traces specify the reference more precisely than a claim of a universal greedy partition.

Both Louvain references run seeds `42` and `2` at resolutions `1/2`, `1` and `2`. NetworkX uses `random.Random`, threshold `1e-7` and no maximum level count. python-louvain uses NumPy `RandomState`, its internal threshold `1e-7`, no initial partition and no effective pass or level cap. All runs start with singleton communities. Strict positive move gains accept moves; the documented candidate iteration order resolves equal positive gains.

`random-schedules.json` records every observed shuffle input and output. NetworkX also records each `getrandbits` draw, including rejected bounded draws. Its node permutation repeats across sweeps at a level. python-louvain reshuffles node visits each pass and candidate community-weight pairs for each visit. It exposes no Python-level raw C draws, so only its complete shuffle schedule and state hashes are recorded. Observed schedules include attempted final levels. Instrumented and plain integer-seed reference outputs were checked for equality. The schedule is not an accepted-move log and does not prescribe a new algorithm or RNG.

python-louvain 0.16 uses `resolution*L/m - (K/(2*m))^2` for its internal stopping score, while node moves use the conventional gamma penalty. This differs away from resolution `1`. Each recorded level includes this internal score separately. The public `q` field always means the declared standard objective, evaluated independently for the returned partition. The package's public modularity function has no resolution argument, so it provides a second score check only at gamma `1`.

The four-cycle gives two seed-dependent pair partitions with Q `0`, as well as the full-community optimum. The ring of 12 triangles requires aggregation in both Louvain references. At gamma `1` and seed `42`, each reference goes from 12 to 7 communities, with exact Q `101/144`; their final memberships differ. The declared paired-triangle partition has a higher Q, `17/24`. Heuristics need not attain the optimum.

Fixed-partition Q, counts and graph construction are algorithm-independent requirements. Pinned heuristic partitions characterize those reference implementations only. A native implementation with its own deterministic algorithm or RNG can choose a different ambiguous partition. Global weight scaling preserves fixed-partition Q; the bundle tests integer factors and the exact binary fraction `1/4` without requiring heuristic partition invariance.

`invalid-cases.json` describes invalid inputs and zero-weight objectives. It does not claim the reference packages enforce a library's validation policy. Nonfinite inputs appear only as symbolic strings. Zero total edge weight has `q: null`, never a fabricated value. Empty-community handling and other API choices still need a declared library policy. Fixture sizes are arithmetic tests, not data-sufficiency rules, and the largest graph has 36 vertices. No performance or overflow-size test is included.

Co-occurrence does not establish meaning, sentiment, influence or causality. Copied posts and generic tokens can dominate a network. Modularity has a resolution limit, and a single Louvain partition is not a unique set of themes.

## Sources

- M. E. J. Newman and M. Girvan, 2004, "Finding and evaluating community structure in networks." [DOI 10.1103/PhysRevE.69.026113](https://doi.org/10.1103/PhysRevE.69.026113).
- A. Clauset, M. E. J. Newman and C. Moore, 2004, "Finding community structure in very large networks." [DOI 10.1103/PhysRevE.70.066111](https://doi.org/10.1103/PhysRevE.70.066111).
- V. D. Blondel, J.-L. Guillaume, R. Lambiotte and E. Lefebvre, 2008, "Fast unfolding of communities in large networks." [DOI 10.1088/1742-5468/2008/10/P10008](https://doi.org/10.1088/1742-5468/2008/10/P10008).
- [NetworkX generalized modularity documentation](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.quality.modularity.html), [greedy documentation](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.modularity_max.greedy_modularity_communities.html) and [Louvain documentation](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.louvain.louvain_communities.html).
- [python-louvain 0.16 source](https://github.com/taynaud/python-louvain/tree/e084d69569584423870e251ead602f537a62fd19). The frozen source, rather than later documentation, determines its settings and resolution behavior.
