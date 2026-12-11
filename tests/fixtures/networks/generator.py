#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright 2026 Ulrik Øhrn Erlingsen
"""Generate synthetic construction and community reference answers.

No implementation code is imported. Exact arithmetic uses the Python standard
library. Community selection calls the installed, unmodified reference packages.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
import hashlib
import importlib.metadata as metadata
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import random
import shutil
import sys

import community as pl
import networkx as nx
import numpy as np

VERSIONS = {"python": "3.13.5", "networkx": "3.7", "python-louvain": "0.16", "numpy": "2.1.3"}
GAMMAS = [F(1, 2), F(1), F(2)]
SEEDS = [42, 2]
ATOL = 1e-12


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def encoded(x):
    return (json.dumps(clean(x), ensure_ascii=False, allow_nan=False,
                       sort_keys=True, indent=2) + "\n").encode("utf-8")


def write_json(path, x):
    path.write_bytes(encoded(x))


def rational(x):
    x = F(x)
    return {"numerator": x.numerator, "denominator": x.denominator,
            "fraction": str(x), "float": float(x)}


def canonical(partition):
    return sorted(sorted(c) for c in partition)


def partition_valid(nodes, partition):
    flat = [n for c in partition for n in c]
    return all(c for c in partition) and len(flat) == len(set(flat)) and set(flat) == set(nodes)


def exact_q(nodes, edges, partition, gamma):
    """Independently sum internal weights and community degree totals."""
    require(partition_valid(nodes, partition), "Invalid partition")
    m = sum((F(w) for _, _, w in edges), F(0))
    if m == 0:
        return None, []
    degree = dict.fromkeys(nodes, F(0))
    membership = {n: i for i, c in enumerate(partition) for n in c}
    internal = [F(0) for _ in partition]
    for u, v, w in edges:
        w = F(w)
        degree[u] += w
        degree[v] += w
        if membership[u] == membership[v]:
            internal[membership[u]] += w
    terms = []
    q = F(0)
    for i, c in enumerate(partition):
        k = sum((degree[n] for n in c), F(0))
        term = internal[i] / m - gamma * (k / (2 * m)) ** 2
        terms.append({"community": sorted(c), "internal_weight_L": rational(internal[i]),
                      "degree_sum_K": rational(k), "contribution": rational(term)})
        q += term
    return q, terms


def matrix_q(nodes, edges, partition, gamma):
    """Separate ordered-pair form, including diagonal null-model terms."""
    degree = dict.fromkeys(nodes, F(0))
    adjacency = defaultdict(F)
    for u, v, w in edges:
        degree[u] += w
        degree[v] += w
        adjacency[u, v] += w
        adjacency[v, u] += w
    m2 = sum(degree.values(), F(0))
    return sum((adjacency[u, v] - gamma * degree[u] * degree[v] / m2
                for c in partition for u in c for v in c), F(0)) / m2


def score(graph, partition, gamma, include_terms=False):
    nodes, edges = graph["nodes"], graph["edges"]
    partition = canonical(partition)
    q, terms = exact_q(nodes, edges, partition, gamma)
    if q is None:
        return {"partition": partition, "q": None, "status": "undefined_zero_total_edge_weight"}
    require(q == matrix_q(nodes, edges, partition, gamma), "Exact formulations disagree")
    value = nx.community.modularity(as_nx(graph), [set(c) for c in partition],
                                    weight="weight", resolution=float(gamma), backend="networkx")
    require(abs(value - float(q)) <= ATOL, "NetworkX modularity disagrees with exact arithmetic")
    result = {"partition": partition, "q": rational(q), "networkx_q": value, "status": "ok"}
    if include_terms:
        result["community_terms"] = terms
    return result


def as_nx(graph):
    g = nx.Graph()
    g.add_nodes_from(graph["nodes"])
    g.add_weighted_edges_from((u, v, int(w) if F(w).denominator == 1 else float(w))
                             for u, v, w in graph["edges"])
    return g


class RecordedRandom(random.Random):
    """Observe public RNG operations without changing the reference algorithm."""
    def __init__(self, seed):
        self.shuffles = []
        self.draws = []
        super().__init__(seed)
        self.initial = digest(encoded(self.getstate()))

    def getrandbits(self, k):
        value = super().getrandbits(k)
        self.draws.append({"bits": k, "value": value})
        return value

    def shuffle(self, x):
        before = list(x)
        offset = len(self.draws)
        super().shuffle(x)
        self.shuffles.append({"before": before, "after": list(x),
                              "first_draw_index": offset, "draw_count": len(self.draws) - offset})

    def record(self):
        return {"type": "CPython random.Random MT19937", "initial_state_sha256": self.initial,
                "final_state_sha256": digest(encoded(self.getstate())),
                "getrandbits_draws": self.draws, "shuffles": self.shuffles,
                "schedule_semantics": "One shuffled node order per level, reused for every sweep at that level. Includes a final attempted level when the reference performs one."}


class RecordedState(np.random.RandomState):
    def __init__(self, seed):
        super().__init__(seed)
        self.shuffles = []
        self.initial = self.state_hash()

    def state_hash(self):
        algo, keys, pos, has_gauss, cached = self.get_state()
        return digest(encoded([algo, keys.tolist(), pos, has_gauss, cached]))

    def shuffle(self, x):
        before = clean(list(x))
        before_state = self.state_hash()
        super().shuffle(x)
        self.shuffles.append({"before": before, "after": clean(list(x)),
                              "state_before_sha256": before_state, "state_after_sha256": self.state_hash(),
                              "kind": "candidate_community_weight_pairs" if before and isinstance(before[0], list) else "node_visit_order"})

    def record(self):
        return {"type": "NumPy RandomState MT19937", "initial_state_sha256": self.initial,
                "final_state_sha256": self.state_hash(), "shuffles": self.shuffles,
                "draw_metadata": "C-level raw draws are not intercepted. Every shuffle input and output is recorded, including node visits and candidate ties. These permutations can be replayed sequentially with the pinned algorithm; they are not a log of accepted moves."}


def from_mapping(mapping):
    groups = defaultdict(list)
    for node, group in mapping.items():
        groups[group].append(node)
    return canonical(groups.values())


def fixed_partitions(graph):
    nodes = graph["nodes"]
    parts = {"singletons": [[n] for n in nodes], "one_community": [nodes] if nodes else [],
             "parity": [c for c in [[n for n in nodes if n % 2 == 0], [n for n in nodes if n % 2]] if c],
             "connected_components": canonical(nx.connected_components(as_nx(graph)))}
    parts.update(graph.get("declared_partitions", {}))
    return parts


def all_partitions(nodes):
    """Enumerate restricted growth partitions, unrelated to any heuristic."""
    if not nodes:
        yield []
        return
    head, *tail = nodes
    for p in all_partitions(tail):
        yield [[head]] + [c[:] for c in p]
        for i in range(len(p)):
            yield [([head] + c if j == i else c[:]) for j, c in enumerate(p)]


def optimal_tiny(graph):
    if not graph["edges"] or len(graph["nodes"]) > 8:
        return None
    # Cache exact contribution of every community, then exhaust all partitions.
    nodes = graph["nodes"]
    m = sum((F(w) for _, _, w in graph["edges"]), F(0))
    deg = Counter()
    for u, v, w in graph["edges"]:
        deg[u] += w
        deg[v] += w
    subset_scores = {}
    for size in range(1, len(nodes) + 1):
        for subset in itertools.combinations(nodes, size):
            s = set(subset)
            internal = sum((F(w) for u, v, w in graph["edges"] if u in s and v in s), F(0))
            k = sum((F(deg[n]) for n in s), F(0))
            subset_scores[tuple(subset)] = [internal / m - gamma * (k / (2 * m)) ** 2 for gamma in GAMMAS]
    best = [None] * len(GAMMAS)
    winners = [[] for _ in GAMMAS]
    count = 0
    for p in all_partitions(nodes):
        count += 1
        for j in range(len(GAMMAS)):
            q = sum((subset_scores[tuple(sorted(c))][j] for c in p), F(0))
            if best[j] is None or q > best[j]:
                best[j], winners[j] = q, [canonical(p)]
            elif q == best[j]:
                winners[j].append(canonical(p))
    return {"partitions_examined": count,
            "resolutions": [{"resolution": rational(g), "optimal_q": rational(q),
                             "maximizers": sorted(ps), "maximizer_count": len(ps)}
                            for g, q, ps in zip(GAMMAS, best, winners)]}


def heuristic_answers(graph):
    if not graph["edges"]:
        return {"status": "skipped_zero_total_edge_weight", "runs": []}, {}
    g = as_nx(graph)
    runs, schedules = [], {}
    for gamma in GAMMAS:
        name = str(gamma)
        gp = canonical(nx.community.greedy_modularity_communities(
            g, weight="weight", resolution=float(gamma), cutoff=1, best_n=None, backend="networkx"))
        from networkx.algorithms.community.modularity_max import _greedy_modularity_communities_generator
        observer = _greedy_modularity_communities_generator(g, weight="weight", resolution=float(gamma))
        observed = canonical(next(observer))
        merge_trace = [{"partition": observed, "accepted_gain": None}]
        next_rejected_gain = None
        while len(observed) > 1:
            try:
                gain = next(observer)
            except StopIteration:
                break
            if gain < 0:
                next_rejected_gain = gain
                break
            observed = canonical(next(observer))
            merge_trace.append({"partition": observed, "accepted_gain": gain})
        require(observed == gp, "Greedy trace differs from public API")
        runs.append({"algorithm": "networkx_greedy", "resolution": rational(gamma),
                     "merge_trace": merge_trace, "first_rejected_negative_gain": next_rejected_gain,
                     **score(graph, gp, gamma)})
        for seed in SEEDS:
            run_id = f"networkx_louvain_gamma_{name.replace('/', '_')}_seed_{seed}"
            rng = RecordedRandom(seed)
            levels = list(nx.community.louvain_partitions(g, weight="weight", resolution=float(gamma),
                                                         threshold=1e-7, seed=rng, backend="networkx"))
            baseline = list(nx.community.louvain_partitions(g, weight="weight", resolution=float(gamma),
                                                            threshold=1e-7, seed=seed, backend="networkx"))
            require([canonical(p) for p in levels] == [canonical(p) for p in baseline], "RNG observer changed NetworkX")
            final_api = nx.community.louvain_communities(g, weight="weight", resolution=float(gamma),
                                                         threshold=1e-7, max_level=None, seed=seed, backend="networkx")
            require(canonical(final_api) == canonical(levels[-1]), "NetworkX final API differs")
            schedules[run_id] = rng.record()
            runs.append({"algorithm": "networkx_louvain", "run_id": run_id, "seed": seed,
                         "resolution": rational(gamma), "levels": [score(graph, p, gamma) for p in levels],
                         **score(graph, levels[-1], gamma)})
            run_id = f"python_louvain_gamma_{name.replace('/', '_')}_seed_{seed}"
            state = RecordedState(seed)
            dendrogram = pl.generate_dendrogram(g, part_init=None, weight="weight", resolution=float(gamma),
                                                randomize=None, random_state=state)
            baseline = pl.generate_dendrogram(g, part_init=None, weight="weight", resolution=float(gamma),
                                               randomize=None, random_state=seed)
            require(dendrogram == baseline, "RNG observer changed python-louvain")
            partitions = [from_mapping(pl.partition_at_level(dendrogram, i)) for i in range(len(dendrogram))]
            best_api = pl.best_partition(g, partition=None, weight="weight", resolution=float(gamma),
                                         randomize=None, random_state=seed)
            require(from_mapping(best_api) == partitions[-1], "python-louvain final API differs")
            schedules[run_id] = state.record()
            levels_scored = []
            for p in partitions:
                result = score(graph, p, gamma)
                _, terms = exact_q(graph["nodes"], graph["edges"], p, gamma)
                m = sum((F(w) for _, _, w in graph["edges"]), F(0))
                # Record the package's distinct internal stopping score explicitly.
                stopping = sum((gamma * F(t["internal_weight_L"]["fraction"]) / m -
                                (F(t["degree_sum_K"]["fraction"]) / (2 * m)) ** 2 for t in terms), F(0))
                result["python_louvain_internal_stopping_score"] = rational(stopping)
                levels_scored.append(result)
            record = {"algorithm": "python_louvain", "run_id": run_id, "seed": seed,
                      "resolution": rational(gamma), "levels": levels_scored,
                      **score(graph, partitions[-1], gamma)}
            if gamma == 1:
                value = pl.modularity(best_api, g, weight="weight")
                require(abs(value - record["q"]["float"]) <= ATOL, "Second modularity oracle disagrees")
                record["python_louvain_modularity_gamma_1"] = value
            runs.append(record)
    return {"status": "ok", "runs": runs}, schedules


def build_posts(records, min_tf=1, min_edge_weight=1, retain_isolates=True):
    """Count post presence and unordered distinct pairs using sets and Counter."""
    tf, raw_counts, pairs = Counter(), Counter(), Counter()
    unique_posts = []
    for record in records:
        tokens = record["tokens"]
        raw_counts.update(tokens)
        unique = set(tokens)
        tf.update(unique)
        unique_posts.append(unique)
        pairs.update(itertools.combinations(sorted(unique), 2))
    retained = sorted(n for n in tf if tf[n] >= min_tf)
    retained_set = set(retained)
    edges = [(a, b, w) for (a, b), w in sorted(pairs.items())
             if a in retained_set and b in retained_set and w >= min_edge_weight]
    # A second, direct post-indicator sum verifies every retained weight.
    for a, b, w in edges:
        require(w == sum(a in p and b in p for p in unique_posts), "Pair count disagreement")
    if not retain_isolates:
        endpoints = {n for a, b, _ in edges for n in [a, b]}
        retained = [n for n in retained if n in endpoints]
    degree = dict.fromkeys(retained, 0)
    for a, b, w in edges:
        degree[a] += w
        degree[b] += w
    return {"post_count": len(records), "nonempty_post_count": sum(bool(p) for p in unique_posts),
            "raw_token_occurrence_count": sum(raw_counts.values()),
            "deduplicated_token_presence_count": sum(tf.values()),
            "distinct_content_set_count": len({tuple(sorted(p)) for p in unique_posts}),
            "term_frequency": dict(sorted(tf.items())), "raw_token_occurrences": dict(sorted(raw_counts.items())),
            "raw_pair_counts": [[a, b, w] for (a, b), w in sorted(pairs.items())],
            "nodes": retained, "edges": [list(e) for e in edges], "weighted_degrees": degree,
            "total_edge_weight_m": sum(w for _, _, w in edges),
            "node_count": len(retained), "edge_count": len(edges),
            "isolates": [n for n in retained if degree[n] == 0]}


def records(contents):
    return [{"post_id": f"p{i:03d}", "tokens": list(tokens)} for i, tokens in enumerate(contents)]


def construction_inputs():
    tiny = records([['a', 'b', 'c'], ['a', 'b', 'c'], ['d', 'e', 'f'], ['d', 'e', 'f'], ['c', 'd']])
    repeated = records([['a', 'a', 'b', 'b', 'c'], ['a', 'a', 'b', 'b', 'c'], ['b', 'c'],
                        ['c', 'd'], ['solo', 'solo'], [], ['e', 'f'], ['solo'], ['rare']])
    def case(name, posts, tf=1, edge=1, keep=True):
        return {"id": name, "records": posts,
                "policy": {"min_term_frequency": tf, "min_edge_weight": edge, "retain_isolates": keep}}
    return [case("tiny_two_triples", tiny), case("repeated_tokens_and_posts", repeated),
            case("posts_reversed", list(reversed(repeated))),
            case("tokens_reversed", [{**p, "tokens": list(reversed(p["tokens"]))} for p in repeated]),
            case("minimum_tf_2", repeated, tf=2), case("minimum_edge_2_keep", repeated, edge=2),
            case("both_filters_2_drop", repeated, tf=2, edge=2, keep=False),
            case("minimum_tf_99_empty", repeated, tf=99),
            case("minimum_edge_99_keep", repeated, edge=99),
            case("minimum_edge_99_drop", repeated, edge=99, keep=False),
            case("singletons_only", records([['x', 'x'], ['y'], ['x'], []])),
            case("empty_corpus", []), case("empty_posts", records([[], []])),
            case("prepared_tokens_unchanged", records([['tag', 'Tag', '#tag', 'é', 'e\u0301'],
                                                      ['tag', 'Tag', 'tag'], ['孤立']]))]


def graph_input(name, n, edges, declared=None, **extra):
    return {"id": name, "nodes": list(range(n)), "edges": [(a, b, F(w)) for a, b, w in edges],
            "declared_partitions": declared or {}, **extra}


def graph_inputs(built):
    graphs = []
    for case, result in built:
        tokens = result["nodes"]
        ids = {t: i for i, t in enumerate(tokens)}
        declared = {"two_triples": [[0, 1, 2], [3, 4, 5]]} if case["id"] == "tiny_two_triples" else {}
        graphs.append(graph_input("posts_" + case["id"], len(tokens),
                                  [(ids[a], ids[b], w) for a, b, w in result["edges"]], declared,
                                  token_by_fixture_vertex=tokens, construction_case=case["id"]))
    tiny = graphs[0]
    for suffix, factor in [("times_7", F(7)), ("times_quarter", F(1, 4)), ("times_million", F(1000000))]:
        graphs.append(graph_input("tiny_" + suffix, 6, [(a, b, w * factor) for a, b, w in tiny["edges"]],
                                  tiny["declared_partitions"], rescaling_of=tiny["id"], scale=str(factor)))
    cycle = [(0, 1, 1), (0, 3, 1), (1, 2, 1), (2, 3, 1)]
    pairs = {"pairs_01_23": [[0, 1], [2, 3]], "pairs_03_12": [[0, 3], [1, 2]],
             "alternating": [[0, 2], [1, 3]]}
    graphs += [graph_input("cycle4_prescribed_order", 4, cycle, pairs),
               graph_input("cycle4_reversed_edges", 4, list(reversed(cycle)), pairs),
               graph_input("one_edge", 2, [(0, 1, 1)]),
               graph_input("one_edge_and_isolates", 5, [(0, 1, 9)], {"isolate_joined": [[0, 1, 2], [3], [4]]}),
               graph_input("triangle", 3, [(a, b, 1) for a, b in itertools.combinations(range(3), 2)]),
               graph_input("clique5", 5, [(a, b, 1) for a, b in itertools.combinations(range(5), 2)]),
               graph_input("weighted_path5", 5, [(0, 1, 1), (1, 2, 7), (2, 3, 2), (3, 4, 11)]),
               graph_input("weighted_star7", 7, [(0, n, n) for n in range(1, 7)]),
               graph_input("weighted_disconnected8", 8, [(0, 1, 2), (0, 2, 3), (1, 2, 4), (3, 4, 7), (5, 6, 1)]),
               graph_input("two_cliques_bridge", 8, [(a, b, 2) for base in [0, 4]
                           for a, b in itertools.combinations(range(base, base + 4), 2)] + [(3, 4, 1)],
                           {"two_cliques": [list(range(4)), list(range(4, 8))]}),
               graph_input("ring12", 12, [(n, (n + 1) % 12, 1) for n in range(12)],
                           {"adjacent_pairs": [[n, n + 1] for n in range(0, 12, 2)]})]
    edges = []
    for c in range(12):
        edges.extend((a, b, 1) for a, b in itertools.combinations(range(3 * c, 3 * c + 3), 2))
        edges.append((3 * c + 2, 3 * ((c + 1) % 12), 1))
    graphs.append(graph_input("ring12_triangles_aggregation", 36, edges,
                              {"triangles": [list(range(3 * c, 3 * c + 3)) for c in range(12)],
                               "paired_triangles": [list(range(6 * c, 6 * c + 6)) for c in range(6)]}))
    edges = [(a, b, 3) for c in range(8) for a, b in itertools.combinations(range(4 * c, 4 * c + 4), 2)]
    edges += [(4 * c + 3, 4 * (c + 1), 4 if c % 2 == 0 else 1) for c in range(7)] + [(31, 0, 1)]
    graphs.append(graph_input("hierarchical_cliques32", 32, edges,
                              {"cliques": [list(range(4 * c, 4 * c + 4)) for c in range(8)],
                               "paired_cliques": [list(range(8 * c, 8 * c + 8)) for c in range(4)]}))
    for n, seed in [(5, 101), (6, 202), (7, 303), (8, 404)]:
        rng = random.Random(seed)
        draws, edges = [], []
        for a, b in itertools.combinations(range(n), 2):
            draw = rng.randrange(10)
            w = rng.randrange(1, 6) if draw < 5 else None
            draws.append({"pair": [a, b], "presence_draw_0_to_9": draw, "weight_draw_1_to_5": w})
            if w is not None:
                edges.append((a, b, w))
        graphs.append(graph_input(f"synthetic_random_n{n}_seed{seed}", n, edges,
                                  synthesis={"rng": "CPython random.Random MT19937", "seed": seed,
                                             "pair_order": "lexicographic", "presence": "randrange(10) < 5",
                                             "weight": "randrange(1,6) only when present", "draws": draws}))
    base = next(g for g in graphs if g["id"] == "synthetic_random_n6_seed202")
    graphs.append(graph_input("random6_times7", 6, [(a, b, w * 7) for a, b, w in base["edges"]],
                              rescaling_of=base["id"], scale="7"))
    return graphs


def frozen_graph(graph):
    g = as_nx(graph)
    require(not nx.number_of_selfloops(g), "Input self loop")
    require(len(graph["edges"]) == g.number_of_edges(), "Duplicate graph edge")
    degree = {n: sum((F(w) for a, b, w in graph["edges"] if n in (a, b)), F(0)) for n in graph["nodes"]}
    return {"id": graph["id"], "node_count": len(graph["nodes"]), "edge_count": len(graph["edges"]),
            "total_edge_weight_m": rational(sum((F(w) for _, _, w in graph["edges"]), F(0))),
            "weighted_degrees": [{"node": n, "degree": rational(degree[n])} for n in graph["nodes"]],
            "isolates": [n for n in graph["nodes"] if degree[n] == 0],
            "networkx_edge_iteration_order": [[u, v, rational(d['weight'])] for u, v, d in g.edges(data=True)],
            "adjacency_iteration_order": [{"node": n, "neighbors": list(g[n])} for n in g]}


def invalid_cases():
    return [
        {"id": "negative_weight", "input": {"nodes": [0, 1], "edges": [[0, 1, -1]]}, "expectation": "reject_negative_weight"},
        {"id": "nonfinite_nan", "symbolic_weight": "NaN", "expectation": "reject_nonfinite_weight"},
        {"id": "nonfinite_positive_infinity", "symbolic_weight": "+Infinity", "expectation": "reject_nonfinite_weight"},
        {"id": "nonfinite_negative_infinity", "symbolic_weight": "-Infinity", "expectation": "reject_nonfinite_weight"},
        {"id": "input_self_loop", "input": {"nodes": [0], "edges": [[0, 0, 1]]}, "expectation": "reject_or_exclude_by_declared_builder_policy_never_add_self_loop"},
        {"id": "partition_missing_node", "nodes": [0, 1, 2], "partition": [[0, 1]], "expectation": "reject_invalid_partition"},
        {"id": "partition_overlap", "nodes": [0, 1, 2], "partition": [[0, 1], [1, 2]], "expectation": "reject_invalid_partition"},
        {"id": "partition_unknown_node", "nodes": [0, 1], "partition": [[0], [1, 7]], "expectation": "reject_invalid_partition"},
        {"id": "partition_empty_community", "nodes": [0, 1], "partition": [[0, 1], []], "expectation": "harness_rejects_empty_community_caller_must_declare_policy"},
        {"id": "zero_total_weight", "input": {"nodes": [0, 1], "edges": [[0, 1, 0]]}, "expectation": "undefined_modularity_no_value"},
        {"id": "empty_graph", "input": {"nodes": [], "edges": []}, "expectation": "undefined_modularity_no_value"},
        {"id": "edgeless_graph", "input": {"nodes": [0, 1], "edges": []}, "expectation": "undefined_modularity_no_value"},
        {"id": "nonfinite_resolution", "symbolic_resolution": "NaN_or_Infinity", "expectation": "reject_nonfinite_resolution"},
        {"id": "overflow", "description": "An implementation with bounded integer counters must detect overflow before incrementing term or pair counts.", "expectation": "detect_overflow_or_use_exact_unbounded_arithmetic"}]


def make_outputs(out):
    out.mkdir(parents=True, exist_ok=True)
    cases = construction_inputs()
    built = [(c, build_posts(c["records"], c["policy"]["min_term_frequency"],
                             c["policy"]["min_edge_weight"], c["policy"]["retain_isolates"])) for c in cases]
    write_json(out / "construction-input.json", {"cases": cases})
    write_json(out / "construction-expected.json", {"cases": [{"id": c["id"], **r} for c, r in built]})
    require(built[0][1]["edge_count"] == 7 and built[0][1]["total_edge_weight_m"] == 13, "Tiny construction")
    for j in [2, 3]:
        a, b = dict(built[1][1]), dict(built[j][1])
        require(a == b, "Post/token permutation changed construction")
    graphs = graph_inputs(built)
    inputs = []
    outputs = []
    schedules = {}
    for graph in graphs:
        inputs.append({**{k: v for k, v in graph.items() if k != "edges"},
                       "edges": [[u, v, rational(w)] for u, v, w in graph["edges"]]})
        fixed = [{"name": name, "resolutions": [{"resolution": rational(gamma), **score(graph, p, gamma, True)} for gamma in GAMMAS]}
                 for name, p in fixed_partitions(graph).items()]
        heuristics, order = heuristic_answers(graph)
        schedules[graph["id"]] = order
        outputs.append({**frozen_graph(graph), "fixed_partitions": fixed, "heuristics": heuristics,
                        "brute_force": optimal_tiny(graph)})
    lookup = {g["id"]: g for g in graphs}
    tiny = lookup["posts_tiny_two_triples"]
    require([exact_q(tiny["nodes"], tiny["edges"], [[0, 1, 2], [3, 4, 5]], gamma)[0] for gamma in GAMMAS]
            == [F(35, 52), F(11, 26), F(-1, 13)], "Required rational references")
    require(exact_q(tiny["nodes"], tiny["edges"], [tiny["nodes"]], F(1))[0] == 0, "Full-community reference")
    cycle = next(o for o in outputs if o["id"] == "cycle4_prescribed_order")
    for r in cycle["heuristics"]["runs"]:
        if r["resolution"]["fraction"] != "1":
            continue
        require(r["q"]["fraction"] == "0", "Cycle modularity")
        if r["algorithm"] == "networkx_greedy":
            require(r["partition"] == [[0, 1, 2, 3]], "Cycle zero-gain merge")
        elif r["algorithm"] == "networkx_louvain":
            require(r["partition"] == ([[0, 3], [1, 2]] if r["seed"] == 42 else [[0, 1], [2, 3]]), "Cycle seed ambiguity")
    aggregation = next(o for o in outputs if o["id"] == "ring12_triangles_aggregation")
    for alg in ["networkx_louvain", "python_louvain"]:
        r = next(r for r in aggregation["heuristics"]["runs"] if r["algorithm"] == alg and r["seed"] == 42 and r["resolution"]["fraction"] == "1")
        require(len(r["levels"]) >= 2 and len(r["levels"][-1]["partition"]) < len(r["levels"][0]["partition"]), "Aggregation not exercised")
    # Scaling invariance is a mathematical check on fixed partitions, not a demand on heuristics.
    for graph in graphs:
        if "rescaling_of" in graph:
            base = lookup[graph["rescaling_of"]]
            for p in fixed_partitions(base).values():
                for gamma in GAMMAS:
                    require(exact_q(graph["nodes"], graph["edges"], p, gamma)[0] == exact_q(base["nodes"], base["edges"], p, gamma)[0], "Scaling changed fixed Q")
    invalid = invalid_cases()
    for case in invalid:
        if case["id"].startswith("partition_"):
            require(not partition_valid(case["nodes"], case["partition"]), "Invalid partition accepted")
    write_json(out / "graphs-input.json", {"graphs": inputs})
    write_json(out / "graphs-expected.json", {"graphs": outputs})
    write_json(out / "random-schedules.json", {"graphs": schedules})
    write_json(out / "invalid-cases.json", {"cases": invalid, "status": "descriptive_contract_cases_not_oracle_exception_tests"})
    statistics = {"construction_cases": len(cases), "frozen_graphs": len(graphs), "invalid_cases": len(invalid),
                  "graphs_with_edges": sum(bool(g["edges"]) for g in graphs),
                  "fixed_partition_resolution_checks": sum(len(o["fixed_partitions"]) * len(GAMMAS) for o in outputs),
                  "defined_fixed_partition_resolution_checks": sum(len(o["fixed_partitions"]) * len(GAMMAS) for o in outputs if o["edge_count"]),
                  "heuristic_runs": sum(len(o["heuristics"]["runs"]) for o in outputs),
                  "louvain_rng_schedules": sum(len(s) for s in schedules.values()),
                  "brute_force_graphs": sum(o["brute_force"] is not None for o in outputs),
                  "maximum_vertices": max(len(g["nodes"]) for g in graphs)}
    write_json(out / "statistics.json", statistics)
    return statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New, empty output directory")
    args = parser.parse_args()
    require(platform.python_version() == VERSIONS["python"], "Python version must match the frozen runtime")
    for name in ["networkx", "python-louvain", "numpy"]:
        require(metadata.version(name) == VERSIONS[name], f"Pinned version mismatch: {name}")
    require(os.environ.get("PYTHONHASHSEED") == "0", "Set PYTHONHASHSEED=0 before starting Python")
    require(not args.out.exists() or not any(args.out.iterdir()), "Refusing to overwrite existing output")
    require(shutil.disk_usage(args.out.parent).free >= 40 * 1024**3, "40 GiB disk floor")
    stats = make_outputs(args.out)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    print(json.dumps({"statistics": stats, "resource_monitor": {
        "peak_process_rss_bytes": peak_bytes,
        "disk_free_bytes_after": shutil.disk_usage(args.out).free}}, sort_keys=True))


if __name__ == "__main__":
    main()
