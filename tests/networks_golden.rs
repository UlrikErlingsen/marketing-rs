//! Sealed independent Python answers. Native heuristic choices have their own declared policy.
use marketing::networks::*;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/networks")
}
fn read(name: &str) -> Value {
    serde_json::from_slice(&fs::read(root().join(name)).unwrap()).unwrap()
}
fn array(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}
fn rational(v: &Value) -> BigRational {
    BigRational::new(
        v["numerator"].as_i64().unwrap().into(),
        v["denominator"].as_i64().unwrap().into(),
    )
}
fn number(v: &Value) -> f64 {
    rational(v).to_f64().unwrap()
}
fn partition(v: &Value) -> Partition {
    serde_json::from_value(v.clone()).unwrap()
}
fn graph(v: &Value) -> Graph {
    let nodes: Vec<u32> = serde_json::from_value(v["nodes"].clone()).unwrap();
    let edges: Vec<_> = array(&v["edges"])
        .iter()
        .map(|e| {
            Edge::new(
                e[0].as_u64().unwrap() as u32,
                e[1].as_u64().unwrap() as u32,
                number(&e[2]),
            )
        })
        .collect();
    Graph::new(&nodes, &edges).unwrap()
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12, "{a:.17} != {b:.17}");
}

#[test]
fn bundle_seal_and_every_file_are_unchanged() {
    let seal = fs::read(root().join("SHA256SUMS")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&seal)),
        "f74f6ef1d78bcfb8e68e9900027c1bf4d2012cfa62389b5a76b68b195f52bb80"
    );
    for line in std::str::from_utf8(&seal).unwrap().lines() {
        let (hash, path) = line.split_once("  ").unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(fs::read(root().join(path)).unwrap())),
            hash,
            "{path}"
        );
    }
    let manifest = read("manifest.json");
    for file in array(&manifest["files"]) {
        let bytes = fs::read(root().join(file["path"].as_str().unwrap())).unwrap();
        assert_eq!(bytes.len() as u64, file["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            file["sha256"].as_str().unwrap()
        );
    }
    assert_eq!(manifest["objective"]["tolerance"]["absolute"], 1e-12);
    assert_eq!(manifest["objective"]["tolerance"]["relative"], 0);
}

#[test]
fn all_fourteen_construction_cases() {
    let inputs = read("construction-input.json");
    let expected = read("construction-expected.json");
    assert_eq!(array(&inputs["cases"]).len(), 14);
    for (case, key) in array(&inputs["cases"])
        .iter()
        .zip(array(&expected["cases"]))
    {
        assert_eq!(case["id"], key["id"]);
        let posts: Vec<Vec<&str>> = array(&case["records"])
            .iter()
            .map(|r| {
                array(&r["tokens"])
                    .iter()
                    .map(|t| t.as_str().unwrap())
                    .collect()
            })
            .collect();
        let refs: Vec<_> = posts.iter().map(Vec::as_slice).collect();
        let settings = {
            let mut s = BuildSettings::default();
            s.min_term_posts = case["policy"]["min_term_frequency"].as_u64().unwrap();
            s.min_pair_posts = case["policy"]["min_edge_weight"].as_u64().unwrap();
            s.isolates = if case["policy"]["retain_isolates"].as_bool().unwrap() {
                Isolates::Retain
            } else {
                Isolates::Drop
            };
            s
        };
        let result = build(&refs, settings).unwrap();
        let tokens: Vec<_> = result
            .terms
            .iter()
            .map(|t| Value::String(t.token.clone()))
            .collect();
        assert_eq!(Value::Array(tokens), key["nodes"]);
        assert_eq!(result.coverage.supplied_posts as u64, key["post_count"]);
        assert_eq!(
            result.coverage.nonempty_posts as u64,
            key["nonempty_post_count"]
        );
        assert_eq!(result.coverage.retained_terms as u64, key["node_count"]);
        assert_eq!(result.coverage.retained_pairs as u64, key["edge_count"]);
        assert_eq!(
            result.coverage.observed_terms,
            key["term_frequency"].as_object().unwrap().len()
        );
        assert_eq!(
            result.coverage.observed_pairs,
            array(&key["raw_pair_counts"]).len()
        );
        let expansions: u64 = array(&key["raw_pair_counts"])
            .iter()
            .map(|p| p[2].as_u64().unwrap())
            .sum();
        assert_eq!(result.coverage.pair_expansions as u64, expansions);
        close(
            result.graph.total_weight(),
            key["total_edge_weight_m"].as_f64().unwrap(),
        );
        let by_id: BTreeMap<_, _> = result
            .terms
            .iter()
            .map(|t| (t.node, t.token.as_str()))
            .collect();
        let edges: Vec<_> = result
            .pairs
            .iter()
            .map(|p| serde_json::json!([by_id[&p.u], by_id[&p.v], p.post_count]))
            .collect();
        assert_eq!(Value::Array(edges), key["edges"]);
        for (i, t) in result.terms.iter().enumerate() {
            assert_eq!(
                t.post_count,
                key["term_frequency"][&t.token].as_u64().unwrap()
            );
            close(
                result.graph.degrees()[i],
                key["weighted_degrees"][&t.token].as_f64().unwrap(),
            );
        }
        // Oracle IDs are fixture-local. Compare tokens, never compact fixture IDs after filtering.
        let retained_terms = posts
            .iter()
            .filter(|post| post.iter().any(|t| by_id.values().any(|x| x == t)))
            .count();
        let retained_edges = posts
            .iter()
            .filter(|post| {
                result
                    .pairs
                    .iter()
                    .any(|p| post.contains(&by_id[&p.u]) && post.contains(&by_id[&p.v]))
            })
            .count();
        assert_eq!(result.coverage.retained_term_posts, retained_terms);
        assert_eq!(result.coverage.retained_edge_posts, retained_edges);
    }
}

#[test]
fn all_fixed_and_reference_run_objectives() {
    let inputs = read("graphs-input.json");
    let expected = read("graphs-expected.json");
    let (mut fixed, mut undefined, mut runs, mut levels, mut optima) = (0, 0, 0, 0, 0);
    assert_eq!(array(&inputs["graphs"]).len(), 35);
    for (input, key) in array(&inputs["graphs"])
        .iter()
        .zip(array(&expected["graphs"]))
    {
        assert_eq!(input["id"], key["id"]);
        let g = graph(input);
        assert_eq!(g.edges().len() as u64, key["edge_count"]);
        close(g.total_weight(), number(&key["total_edge_weight_m"]));
        for degree in array(&key["weighted_degrees"]) {
            let id = degree["node"].as_u64().unwrap() as u32;
            close(
                g.degrees()[g.nodes().binary_search(&id).unwrap()],
                number(&degree["degree"]),
            );
        }
        for p in array(&key["fixed_partitions"]) {
            for r in array(&p["resolutions"]) {
                let q = modularity(&g, &partition(&r["partition"]), number(&r["resolution"]));
                if r["q"].is_null() {
                    assert!(q.is_err());
                    undefined += 1;
                } else {
                    close(q.unwrap(), number(&r["q"]));
                    fixed += 1;
                }
            }
        }
        for r in array(&key["heuristics"]["runs"]) {
            let gamma = number(&r["resolution"]);
            close(
                modularity(&g, &partition(&r["partition"]), gamma).unwrap(),
                number(&r["q"]),
            );
            runs += 1;
            if let Some(l) = r["levels"].as_array() {
                for level in l {
                    close(
                        modularity(&g, &partition(&level["partition"]), gamma).unwrap(),
                        number(&level["q"]),
                    );
                    levels += 1;
                }
            }
        }
        if !key["brute_force"].is_null() {
            for r in array(&key["brute_force"]["resolutions"]) {
                for p in array(&r["maximizers"]) {
                    close(
                        modularity(&g, &partition(p), number(&r["resolution"])).unwrap(),
                        number(&r["optimal_q"]),
                    );
                }
                optima += 1;
            }
        }
    }
    assert_eq!(
        (fixed, undefined, runs, levels, optima),
        (399, 72, 435, 372, 78)
    );
}

// A deliberately slow independent greedy reference: scan every current pair each round,
// then rebuild all crossing weights. No production heap, adjacency or parent implementation.
fn scan_greedy(g: &Graph, gamma: f64) -> Partition {
    let mut groups: BTreeMap<u32, Vec<u32>> = g.nodes().iter().map(|&i| (i, vec![i])).collect();
    let mut crossing = BTreeMap::new();
    let mut totals: BTreeMap<u32, f64> = g.nodes().iter().map(|&i| (i, 0.)).collect();
    for e in g.edges() {
        let w = e.weight / g.total_weight();
        crossing.insert((e.u, e.v), w);
        *totals.get_mut(&e.u).unwrap() += w * 0.5;
        *totals.get_mut(&e.v).unwrap() += w * 0.5;
    }
    loop {
        let mut best = None;
        for (&(a, b), &w) in &crossing {
            let gain = w - (gamma * totals[&a]) * (2. * totals[&b]);
            if best.is_none_or(|(old, _, _)| gain > old) {
                best = Some((gain, a, b));
            }
        }
        let Some((gain, a, b)) = best else {
            break;
        };
        if gain < 0. {
            break;
        }
        let mut members = groups.remove(&b).unwrap();
        groups.get_mut(&a).unwrap().append(&mut members);
        let total = totals[&a] + totals[&b];
        totals.insert(a, total);
        totals.remove(&b);
        let mut next = BTreeMap::new();
        for ((u, v), w) in crossing {
            let u = if u == b { a } else { u };
            let v = if v == b { a } else { v };
            if u != v {
                *next.entry((u.min(v), u.max(v))).or_insert(0.) += w;
            }
        }
        crossing = next;
    }
    let mut result: Vec<_> = groups.into_values().collect();
    for g in &mut result {
        g.sort_unstable();
    }
    result.sort_unstable();
    result
}

// Exact raw-weight arithmetic is independent of normalized binary64 production arithmetic.
fn exact_q(input: &Value, p: &Partition, gamma: f64) -> f64 {
    let mut label = BTreeMap::new();
    for (c, g) in p.iter().enumerate() {
        for &node in g {
            assert!(label.insert(node, c).is_none());
        }
    }
    assert_eq!(label.len(), array(&input["nodes"]).len());
    let mut degree = vec![BigRational::from_integer(0.into()); p.len()];
    let mut internal = BigRational::from_integer(0.into());
    let mut m = internal.clone();
    for e in array(&input["edges"]) {
        let a = label[&(e[0].as_u64().unwrap() as u32)];
        let b = label[&(e[1].as_u64().unwrap() as u32)];
        let w = rational(&e[2]);
        m += &w;
        degree[a] += &w;
        degree[b] += &w;
        if a == b {
            internal += w;
        }
    }
    let gamma = BigRational::from_float(gamma).unwrap();
    let twice = &m * BigRational::from_integer(2.into());
    let mut q = internal / &m;
    for k in degree {
        let a = k / &twice;
        q -= &gamma * &a * &a;
    }
    q.to_f64().unwrap()
}

#[test]
fn native_heuristics_on_every_graph_and_resolution() {
    let inputs = read("graphs-input.json");
    let expected = read("graphs-expected.json");
    let (
        mut greedy_runs,
        mut shuffled_runs,
        mut ascending_runs,
        mut greedy_partition_matches,
        mut greedy_q_matches,
        mut louvain_partition_matches,
        mut louvain_q_matches,
    ) = (0, 0, 0, 0, 0, 0, 0);
    for (input, key) in array(&inputs["graphs"])
        .iter()
        .zip(array(&expected["graphs"]))
    {
        let g = graph(input);
        let (gp0, gq0, lp0, lq0) = (
            greedy_partition_matches,
            greedy_q_matches,
            louvain_partition_matches,
            louvain_q_matches,
        );
        if g.total_weight() == 0. {
            assert!(greedy(&g, Default::default()).is_err());
            assert!(louvain(&g, Default::default()).is_err());
            eprintln!(
                "SCOPE | {} | undefined | undefined | undefined | undefined |",
                input["id"].as_str().unwrap()
            );
            continue;
        }
        for gamma in [0.5, 1., 2.] {
            let actual = greedy(&g, {
                let mut s = GreedySettings::default();
                s.resolution = gamma;
                s
            })
            .unwrap();
            assert_eq!(
                actual.partition,
                scan_greedy(&g, gamma),
                "{} gamma {gamma}",
                input["id"]
            );
            close(actual.modularity, exact_q(input, &actual.partition, gamma));
            greedy_runs += 1;
            let reference = array(&key["heuristics"]["runs"])
                .iter()
                .find(|r| r["algorithm"] == "networkx_greedy" && number(&r["resolution"]) == gamma)
                .unwrap();
            greedy_partition_matches +=
                usize::from(actual.partition == partition(&reference["partition"]));
            greedy_q_matches +=
                usize::from((actual.modularity - number(&reference["q"])).abs() <= 1e-12);
            for order in [
                VisitOrder::Ascending,
                VisitOrder::Shuffled { seed: 42 },
                VisitOrder::Shuffled { seed: 2 },
            ] {
                let settings = {
                    let mut s = LouvainSettings::default();
                    s.resolution = gamma;
                    s.order = order;
                    s
                };
                let actual = louvain(&g, settings).unwrap();
                assert_eq!(actual, louvain(&g, settings).unwrap());
                close(actual.modularity, exact_q(input, &actual.partition, gamma));
                assert!(actual.partition.windows(2).all(|w| w[0] < w[1]));
                for group in &actual.partition {
                    assert!(group.windows(2).all(|w| w[0] < w[1]));
                }
                for l in &actual.levels {
                    close(l.modularity, exact_q(input, &l.partition, gamma));
                    close(l.normalized_weight, 1.);
                }
                for l in actual.levels.windows(2) {
                    close(l[0].modularity, l[1].starting_modularity);
                    assert!(l[1].modularity + 1e-12 >= l[0].modularity);
                }
                if !key["brute_force"].is_null() {
                    let optimum = array(&key["brute_force"]["resolutions"])
                        .iter()
                        .find(|r| number(&r["resolution"]) == gamma)
                        .unwrap();
                    assert!(actual.modularity <= number(&optimum["optimal_q"]) + 1e-12);
                    assert!(
                        greedy(&g, {
                            let mut s = GreedySettings::default();
                            s.resolution = gamma;
                            s
                        })
                        .unwrap()
                        .modularity
                            <= number(&optimum["optimal_q"]) + 1e-12
                    );
                }
                if let VisitOrder::Shuffled { seed } = order {
                    shuffled_runs += 1;
                    for reference in array(&key["heuristics"]["runs"])
                        .iter()
                        .filter(|r| r["seed"] == seed && number(&r["resolution"]) == gamma)
                    {
                        louvain_partition_matches +=
                            usize::from(actual.partition == partition(&reference["partition"]));
                        louvain_q_matches += usize::from(
                            (actual.modularity - number(&reference["q"])).abs() <= 1e-12,
                        );
                    }
                } else {
                    ascending_runs += 1;
                }
            }
        }
        eprintln!(
            "SCOPE | {} | {}/3 | {}/3 | {}/12 | {}/12 |",
            input["id"].as_str().unwrap(),
            greedy_partition_matches - gp0,
            greedy_q_matches - gq0,
            louvain_partition_matches - lp0,
            louvain_q_matches - lq0
        );
    }
    assert_eq!((greedy_runs, shuffled_runs, ascending_runs), (87, 174, 87));
    eprintln!(
        "All cases covered. Greedy versus NetworkX: partitions {greedy_partition_matches}/87, Q {greedy_q_matches}/87. Native Louvain versus BOTH Python references at matching numeric seed: partitions {louvain_partition_matches}/348, Q {louvain_q_matches}/348. These are characterization counts, not equivalence claims."
    );
}

#[test]
fn independent_ring_requires_aggregation() {
    let inputs = read("graphs-input.json");
    let input = array(&inputs["graphs"])
        .iter()
        .find(|g| g["id"] == "ring12_triangles_aggregation")
        .unwrap();
    let g = graph(input);
    for order in [
        VisitOrder::Ascending,
        VisitOrder::Shuffled { seed: 42 },
        VisitOrder::Shuffled { seed: 2 },
    ] {
        let result = louvain(&g, {
            let mut s = LouvainSettings::default();
            s.order = order;
            s
        })
        .unwrap();
        assert_eq!(result.levels[0].partition.len(), 12);
        assert!(result.levels.len() >= 3);
        assert!(result.levels[1].moves > 0);
        assert!(result.levels[1].modularity > result.levels[0].modularity + 1e-3);
        close(result.modularity, exact_q(input, &result.partition, 1.));
    }
}
