use marketing::networks::*;

fn graph() -> Graph {
    Graph::new(
        &[0, 1, 2, 3, 4, 5],
        &[
            Edge::new(0, 1, 2.),
            Edge::new(0, 2, 2.),
            Edge::new(1, 2, 2.),
            Edge::new(2, 3, 1.),
            Edge::new(3, 4, 2.),
            Edge::new(3, 5, 2.),
            Edge::new(4, 5, 2.),
        ],
    )
    .unwrap()
}

#[test]
fn exact_two_triples() {
    let g = graph();
    assert_eq!(g.total_weight(), 13.);
    assert_eq!(g.degrees(), &[4., 4., 5., 5., 4., 4.]);
    let p = vec![vec![0, 1, 2], vec![3, 4, 5]];
    for (gamma, q) in [(1., 11. / 26.), (0.5, 35. / 52.), (2., -1. / 13.)] {
        assert!((modularity(&g, &p, gamma).unwrap() - q).abs() < 1e-12);
    }
    assert_eq!(greedy(&g, GreedySettings::default()).unwrap().partition, p);
    assert_eq!(
        louvain(&g, LouvainSettings::default()).unwrap().partition,
        p
    );
}

#[test]
fn four_cycle_zero_gain_and_repeatability() {
    let g = Graph::new(
        &[0, 1, 2, 3],
        &[
            Edge::new(0, 1, 1.),
            Edge::new(0, 3, 1.),
            Edge::new(1, 2, 1.),
            Edge::new(2, 3, 1.),
        ],
    )
    .unwrap();
    assert_eq!(
        greedy(&g, GreedySettings::default()).unwrap().partition,
        vec![vec![0, 1, 2, 3]]
    );
    let a = louvain(&g, LouvainSettings::default()).unwrap();
    assert!(a.modularity.abs() < 1e-12);
    // First MT sweeps are [1,3,0,2] for 42 and [2,3,1,0] for 2.
    // Lowest-community score ties yield these native pairings, both with exact Q=0.
    assert_eq!(a.partition, vec![vec![0, 1], vec![2, 3]]);
    assert_eq!(
        louvain(&g, {
            let mut s = LouvainSettings::default();
            s.order = VisitOrder::Shuffled { seed: 2 };
            s
        })
        .unwrap()
        .partition,
        vec![vec![0, 3], vec![1, 2]]
    );
    assert_eq!(a, louvain(&g, LouvainSettings::default()).unwrap());
}

#[test]
fn louvain_can_leave_for_an_empty_singleton() {
    // m=18, degrees [5,8,5,18], gamma=3/2. The first ascending sweep forms
    // C={0,1,3}. On sweep two, node 0 sees only C among neighbor communities.
    // After removing 0, C has degree 26 and score
    // 5/18 - 3*(5/36)*(26/36)=-5/216. An empty singleton scores zero.
    let g = Graph::new(
        &[0, 1, 2, 3],
        &[
            Edge::new(0, 3, 5.),
            Edge::new(1, 3, 8.),
            Edge::new(2, 3, 5.),
        ],
    )
    .unwrap();
    let result = louvain(&g, {
        let mut s = LouvainSettings::default();
        s.resolution = 1.5;
        s.order = VisitOrder::Ascending;
        s
    })
    .unwrap();
    let expected = vec![vec![0], vec![1, 3], vec![2]];
    // Internal weights [0,8,0], community degrees [5,26,5]: exact Q=-19/48.
    let q =
        8. / 18. - 1.5 * ((5_f64 / 36.).powi(2) + (26_f64 / 36.).powi(2) + (5_f64 / 36.).powi(2));
    assert!((q + 19. / 48.).abs() < 1e-15);
    assert_eq!(result.partition, expected);
    assert_eq!(result.levels[0].partition, expected);
    assert!((result.modularity + 19. / 48.).abs() < 1e-12);
    assert!((modularity(&g, &expected, 1.5).unwrap() + 19. / 48.).abs() < 1e-12);
    // Without the empty destination, {0,1,3},{2} is stuck at Q=-181/432.
    let stuck_q = modularity(&g, &[vec![0, 1, 3], vec![2]], 1.5).unwrap();
    assert!((stuck_q + 181. / 432.).abs() < 1e-12);
    assert!((result.modularity - stuck_q - 5. / 216.).abs() < 1e-12);
}

#[test]
fn construction_counts_policy_filters_and_coverage() {
    let posts: &[&[&str]] = &[
        &["a", "b", "c", "a"],
        &["a", "b", "c"],
        &["d", "e", "f"],
        &["d", "e", "f"],
        &["c", "d"],
        &["z"],
        &[],
    ];
    let n = build(posts, BuildSettings::default()).unwrap();
    assert_eq!(n.graph.edges(), graph().edges());
    assert_eq!(n.graph.nodes(), &[0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(
        n.terms.iter().map(|t| t.post_count).collect::<Vec<_>>(),
        vec![2, 2, 3, 3, 2, 2, 1]
    );
    let c = &n.coverage;
    assert_eq!(
        [
            c.supplied_posts,
            c.nonempty_posts,
            c.retained_term_posts,
            c.retained_edge_posts,
            c.observed_terms,
            c.observed_pairs,
            c.pair_expansions,
            c.retained_terms,
            c.retained_pairs
        ],
        [7, 6, 6, 5, 7, 7, 13, 7, 7]
    );
    let reversed: Vec<_> = posts.iter().copied().rev().collect();
    assert_eq!(n, build(&reversed, BuildSettings::default()).unwrap());
    let filtered = build(posts, {
        let mut s = BuildSettings::default();
        s.min_term_posts = 3;
        s.min_pair_posts = 2;
        s.isolates = Isolates::Retain;
        s
    })
    .unwrap();
    assert_eq!(filtered.graph.nodes(), &[2, 3]);
    assert!(filtered.graph.edges().is_empty());
    assert_eq!(filtered.coverage.retained_edge_posts, 0);
    assert_eq!(filtered.coverage.retained_term_posts, 5);
    assert!(modularity(&filtered.graph, &[vec![2, 3]], 1.).is_err());
    assert!(
        build(posts, {
            let mut s = BuildSettings::default();
            s.isolates = Isolates::Drop;
            s.min_pair_posts = 9;
            s
        })
        .unwrap()
        .graph
        .nodes()
        .is_empty()
    );
    let singleton = build(&[&["a"]], BuildSettings::default()).unwrap();
    assert_eq!(singleton.graph.nodes(), &[0]);
    assert!(singleton.graph.edges().is_empty());
}

#[test]
fn input_validation_and_budgets() {
    for weight in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Graph::new(&[1, 2], &[Edge::new(1, 2, weight)]).is_err());
    }
    assert!(Graph::new(&[1, 1], &[]).is_err());
    assert!(Graph::new(&[1], &[Edge::new(1, 2, 1.)]).is_err());
    assert!(Graph::new(&[1], &[Edge::new(1, 1, 0.)]).is_err());
    assert!(Graph::new(&[1, 2], &[Edge::new(1, 2, 1.), Edge::new(2, 1, 1.)]).is_err());
    assert!(Graph::new(&[1, 2], &[Edge::new(1, 2, 0.), Edge::new(2, 1, 0.)]).is_err());
    assert!(Graph::new(&vec![0; MAX_NODES + 1], &[]).is_err());
    assert!(Graph::new(&[], &vec![Edge::new(0, 1, 1.); MAX_EDGES + 1]).is_err());
    assert!(
        Graph::new(
            &[0, 1, 2],
            &[Edge::new(0, 1, 1e308), Edge::new(0, 2, 1e308)]
        )
        .is_err()
    );
    assert!(
        Graph::new(
            &[0, 1, 2],
            &[Edge::new(0, 1, 1e-300), Edge::new(0, 2, 1e300)]
        )
        .is_err()
    );
    assert!(build(&[&[""]], BuildSettings::default()).is_err());
    assert!(
        build(&[&["a"]], {
            let mut s = BuildSettings::default();
            s.min_term_posts = 0;
            s
        })
        .is_err()
    );
    assert!(
        build(&[&["a"]], {
            let mut s = BuildSettings::default();
            s.min_pair_posts = 0;
            s
        })
        .is_err()
    );
    let huge = vec!["a"; MAX_TOKENS_PER_POST + 1];
    assert!(build(&[&huge], BuildSettings::default()).is_err());
    let terms: Vec<_> = (0..450).map(|i| format!("t{i}")).collect();
    let refs: Vec<_> = terms.iter().map(String::as_str).collect();
    assert!(build(&[&refs], BuildSettings::default()).is_err());
    let long = "x".repeat(MAX_TOKEN_BYTES + 1);
    assert!(build(&[&[&long]], BuildSettings::default()).is_err());
    let posts = vec![&[][..]; MAX_POSTS + 1];
    assert!(build(&posts, BuildSettings::default()).is_err());
}

#[test]
fn invalid_partitions_and_settings_refuse() {
    let g = graph();
    for p in [
        vec![],
        vec![vec![0, 1, 2, 3, 4]],
        vec![vec![0, 1, 2, 3, 4, 5, 5]],
        vec![vec![0, 1, 2, 3, 4, 8]],
        vec![vec![0, 1, 2, 3, 4, 5], vec![]],
    ] {
        assert!(modularity(&g, &p, 1.).is_err());
    }
    for gamma in [0., -1., f64::NAN, f64::INFINITY, 1e7] {
        assert!(modularity(&g, &[vec![0, 1, 2, 3, 4, 5]], gamma).is_err());
        assert!(
            greedy(&g, {
                let mut s = GreedySettings::default();
                s.resolution = gamma;
                s
            })
            .is_err()
        );
        assert!(
            louvain(&g, {
                let mut s = LouvainSettings::default();
                s.resolution = gamma;
                s
            })
            .is_err()
        );
    }
    for settings in [
        {
            let mut s = LouvainSettings::default();
            s.threshold = f64::NAN;
            s
        },
        {
            let mut s = LouvainSettings::default();
            s.threshold = -1.;
            s
        },
        {
            let mut s = LouvainSettings::default();
            s.threshold = 2.;
            s
        },
        {
            let mut s = LouvainSettings::default();
            s.max_levels = 0;
            s
        },
        {
            let mut s = LouvainSettings::default();
            s.max_passes = 0;
            s
        },
        {
            let mut s = LouvainSettings::default();
            s.max_levels = 1001;
            s
        },
        {
            let mut s = LouvainSettings::default();
            s.max_passes = 10001;
            s
        },
    ] {
        assert!(louvain(&g, settings).is_err());
    }
    assert!(
        louvain(&g, {
            let mut s = LouvainSettings::default();
            s.max_passes = 1;
            s
        })
        .unwrap_err()
        .to_string()
        .contains("pass limit")
    );
    assert!(
        louvain(&g, {
            let mut s = LouvainSettings::default();
            s.max_levels = 1;
            s
        })
        .unwrap_err()
        .to_string()
        .contains("level limit")
    );
}

#[test]
fn canonical_order_isolates_disconnected_and_zero_weight() {
    let g = Graph::new(
        &[99, 8, 4, 1, 7],
        &[
            Edge::new(8, 4, 2.),
            Edge::new(7, 1, 2.),
            Edge::new(1, 99, 0.),
        ],
    )
    .unwrap();
    assert_eq!(g.nodes(), &[1, 4, 7, 8, 99]);
    assert_eq!(g.edges(), &[Edge::new(1, 7, 2.), Edge::new(4, 8, 2.)]);
    assert_eq!(
        g.neighbors(7).unwrap(),
        &[Neighbor {
            node: 1,
            weight: 2.
        }]
    );
    assert!(g.neighbors(99).unwrap().is_empty());
    assert!(g.neighbors(0).is_none());
    let p = vec![vec![1, 7], vec![4, 8], vec![99]];
    assert_eq!(greedy(&g, Default::default()).unwrap().partition, p);
    assert_eq!(louvain(&g, Default::default()).unwrap().partition, p);
    assert_eq!(
        modularity(&g, &[vec![99], vec![8, 4], vec![7, 1]], 1.).unwrap(),
        0.5
    );
    for nodes in [&[][..], &[0][..]] {
        let empty = Graph::new(nodes, &[]).unwrap();
        assert!(greedy(&empty, Default::default()).is_err());
        assert!(louvain(&empty, Default::default()).is_err());
    }
}

#[test]
fn scale_invariance_without_degree_products() {
    let base = graph();
    let p = vec![vec![0, 1, 2], vec![3, 4, 5]];
    for scale in [1e-300, 1e-160, 1., 1e160, 1e300, 1e307] {
        let edges: Vec<_> = base
            .edges()
            .iter()
            .map(|e| Edge::new(e.u, e.v, e.weight * scale))
            .collect();
        let scaled = Graph::new(base.nodes(), &edges).unwrap();
        for gamma in [0.5, 1., 2.] {
            assert!(
                (modularity(&scaled, &p, gamma).unwrap() - modularity(&base, &p, gamma).unwrap())
                    .abs()
                    < 1e-12
            );
            let settings = {
                let mut s = LouvainSettings::default();
                s.resolution = gamma;
                s
            };
            assert_eq!(
                louvain(&scaled, settings).unwrap().partition,
                louvain(&base, settings).unwrap().partition
            );
            assert_eq!(
                greedy(&scaled, {
                    let mut s = GreedySettings::default();
                    s.resolution = gamma;
                    s
                })
                .unwrap()
                .partition,
                greedy(&base, {
                    let mut s = GreedySettings::default();
                    s.resolution = gamma;
                    s
                })
                .unwrap()
                .partition
            );
        }
    }
}

fn ring() -> Graph {
    let mut edges = Vec::new();
    for c in 0..20 {
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            edges.push(Edge::new(c * 3 + a, c * 3 + b, 2.));
        }
        edges.push(Edge::new(c * 3 + 2, ((c + 1) % 20) * 3, 1.));
    }
    Graph::new(&(0..60).collect::<Vec<_>>(), &edges).unwrap()
}
#[test]
fn aggregation_improves_and_preserves_loops_weight_and_q() {
    let g = ring();
    let settings = {
        let mut s = LouvainSettings::default();
        s.order = VisitOrder::Ascending;
        s
    };
    let r = louvain(&g, settings).unwrap();
    assert!(r.levels.len() >= 3, "{r:?}");
    assert_eq!(r.levels[0].partition.len(), 20);
    assert!(r.levels[1].moves > 0);
    assert!(r.levels[1].modularity > r.levels[0].modularity + 1e-3);
    for level in &r.levels {
        assert!((level.normalized_weight - 1.).abs() < 1e-12);
        assert!((modularity(&g, &level.partition, 1.).unwrap() - level.modularity).abs() < 1e-12);
    }
    for levels in r.levels.windows(2) {
        assert!(levels[1].input_nodes < levels[0].input_nodes);
        assert!((levels[1].starting_modularity - levels[0].modularity).abs() < 1e-12);
        assert!(levels[1].modularity + 1e-12 >= levels[0].modularity);
    }
    assert_eq!(r, louvain(&g, settings).unwrap());
    let shuffled = louvain(&g, Default::default()).unwrap();
    assert_eq!(shuffled, louvain(&g, Default::default()).unwrap());
    assert_ne!(shuffled.partition, r.partition);
}

#[test]
#[ignore = "realistic sparse timing; run optimized with --ignored --nocapture"]
fn realistic_sparse_timing() {
    let start = std::time::Instant::now();
    let mut edges = Vec::new();
    for block in 0..1000_u32 {
        for a in 0..10 {
            for b in a + 1..10 {
                edges.push(Edge::new(10 * block + a, 10 * block + b, 1.));
            }
        }
        edges.push(Edge::new(10 * block + 9, 10 * ((block + 1) % 1000), 0.1));
    }
    let g = Graph::new(&(0..10000).collect::<Vec<_>>(), &edges).unwrap();
    let greedy = greedy(&g, Default::default()).unwrap();
    let middle = start.elapsed();
    let louvain = louvain(&g, Default::default()).unwrap();
    eprintln!(
        "10000 nodes, {} edges; construction+greedy {:?}; Louvain {:?}, {} levels",
        g.edges().len(),
        middle,
        start.elapsed() - middle,
        louvain.levels.len()
    );
    assert!(greedy.modularity > 0.9);
    assert!(louvain.modularity > 0.9);
}

#[test]
fn resolution_reaches_local_and_greedy_deltas() {
    let g = graph();
    let singles: Vec<_> = g.nodes().iter().map(|&i| vec![i]).collect();
    let settings = {
        let mut s = LouvainSettings::default();
        s.resolution = 100.;
        s
    };
    assert_eq!(louvain(&g, settings).unwrap().partition, singles);
    assert_eq!(
        greedy(&g, {
            let mut s = GreedySettings::default();
            s.resolution = 100.;
            s
        })
        .unwrap()
        .partition,
        singles
    );
}

#[test]
fn canonical_input_order_pins_algorithm_replay() {
    let g = ring();
    let nodes: Vec<_> = g.nodes().iter().copied().rev().collect();
    let edges: Vec<_> = g
        .edges()
        .iter()
        .rev()
        .map(|e| Edge::new(e.v, e.u, e.weight))
        .collect();
    let reordered = Graph::new(&nodes, &edges).unwrap();
    assert_eq!(g, reordered);
    assert_eq!(
        louvain(&g, Default::default()).unwrap(),
        louvain(&reordered, Default::default()).unwrap()
    );
    assert_eq!(
        greedy(&g, Default::default()).unwrap(),
        greedy(&reordered, Default::default()).unwrap()
    );
}

/// Hundreds of thousands of equal weights, where the rounding of plain sums goes one way and drifts
/// by more than a level may lose.
#[test]
fn louvain_keeps_modularity_on_a_large_network() {
    let n = 800_u32;
    let edges: Vec<Edge> = (0..n)
        .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
        .map(|(a, b)| Edge::new(a, b, if a % 2 == b % 2 { 1. } else { 0.001 }))
        .collect();
    let g = Graph::new(&(0..n).collect::<Vec<_>>(), &edges).unwrap();
    let found = louvain(&g, LouvainSettings::default()).unwrap();
    let planted: Vec<Vec<u32>> = (0..2)
        .map(|k| (0..n).filter(|i| i % 2 == k).collect())
        .collect();
    assert_eq!(found.partition, planted);
    // Two groups of 400: inside weight 2 * 400 * 399 / 2, across weight 0.001 * 400^2.
    let (inside, across) = (159_600., 160.);
    assert!((found.modularity - (inside / (inside + across) - 0.5)).abs() < 1e-15);
}
