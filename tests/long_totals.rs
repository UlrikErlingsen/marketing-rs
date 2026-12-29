// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Compare long totals with integer counts, known centers and market shares.
use marketing::{allocation::*, clustering::*, conjoint::*, networks::*};

#[test]
fn recommended_profit_keeps_small_cells_before_and_after_a_large_one() {
    use marketing::targeting::rfm_cell_response;

    let names: Vec<_> = (0..128).map(|i| format!("cell{i}")).collect();
    let mut outcomes = vec![true; 256];
    outcomes.push(false);
    for large in ["a", "z"] {
        let mut segments: Vec<_> = names.iter().map(String::as_str).collect();
        segments.extend([large; 128]);
        segments.push("skip");
        let table = rfm_cell_response(&segments, &outcomes, 1., 18_001.07, 0.95).unwrap();
        assert_eq!(table.recommended_contacted, 256);
        // Multiplication by a power of two preserves the stored per-sale amount.
        assert_eq!(table.recommended_total_profit, 256. * 18_000.07);
    }
}

#[test]
fn reported_totals_keep_the_cents_at_either_end_of_the_plan() {
    let n = 524_288;
    let ch = ChannelSpec {
        curve: ResponseCurve::Hill {
            max: 2.,
            half_saturation: 1.,
            shape: 1.,
        },
        unit_margin: 1.,
        unit_cost: 18000.,
        min_effort: 1.,
        max_effort: Some(1.),
    };
    let mut channels = vec![ch; n];
    for c in &mut channels[n / 2..] {
        c.unit_cost = 18_000.07;
    }
    let required = (n / 2 * (1_800_000 + 1_800_007)) as f64 / 100.;
    for _ in 0..2 {
        let fit = optimize_profit(&channels).unwrap();
        let capped = optimize_fixed_budget(&channels, required + 1.).unwrap();
        assert!(optimize_fixed_budget(&channels, required - 0.05).is_err());
        assert_eq!(
            optimize_fixed_budget(&channels, required)
                .unwrap()
                .total_cost,
            required
        );
        for plan in [fit, capped] {
            assert_eq!(
                (
                    plan.total_cost,
                    plan.total_gross_margin,
                    plan.total_net_profit
                ),
                (required, n as f64, n as f64 - required)
            );
        }
        channels.reverse();
    }
}

#[test]
fn the_centroid_is_the_midpoint_and_both_halves_have_the_same_error() {
    let n = 262_144;
    let mut x = vec![[9e9]; n];
    x[n / 2..].fill([9e9 + 0.125]);
    for _ in 0..2 {
        let fit = kmeans(
            &x,
            &KMeansConfig {
                n_init: 1,
                ..KMeansConfig::new(1)
            },
        )
        .unwrap();
        assert_eq!((fit.centroids[0][0], fit.inertia), (9e9 + 0.0625, 1024.));
        x.reverse();
    }
}

#[test]
fn the_silhouette_mean_adds_the_signed_scores_before_rounding() {
    // The scores on the line are 2/3, 11/15, 2/3, 1/3, 0, 1/2, 2/3, 15/22 and 8/13.
    let mut x = [0., 1., 2., 3., 4., 5., 6., 7., 8.].map(|v| [v, 0.]);
    let mut labels = [0, 0, 0, 0, 1, 1, 1, 1, 1];
    for _ in 0..2 {
        assert_eq!(mean_silhouette(&x, &labels).unwrap(), 10433. / 19305.);
        x.reverse();
        labels.reverse();
    }
}

#[test]
fn the_less_frequent_choices_still_decide_contribution() {
    let n = 32_768;
    let mut y = vec![[5., 4.75, 5.]; n];
    y[n / 2..].fill([1., 1., 7.]);
    let opts = OptimizeOptions {
        allowed_levels: Some(vec![vec![0, 1]]),
        top_k: 2,
        ..Default::default()
    };
    for _ in 0..2 {
        let fit = fit_conjoint(&[3], &[[0], [1], [2]], &y, 0.).unwrap();
        let result = optimize_product(
            &fit,
            &[[2]],
            ShareRule::Logit { scale: 81f64.ln() },
            &ProductObjective::ExpectedContribution {
                base_margin: 0.,
                level_margins: vec![vec![5., 10., 0.]],
            },
            None,
            &opts,
        )
        .unwrap();
        let best = &result.top_designs[0];
        let truth = 1.25 + 5. / (1. + 81_f64.powi(6));
        assert_eq!(best.profile, [1]);
        assert!((best.objective_value - truth).abs() < 2e-14, "{best:?}");
        y.reverse();
    }
}

#[test]
fn low_weight_votes_count_in_both_share_calculations() {
    let n = 32_768;
    let mut y = vec![[9., 6., 5.]; n];
    y[n / 4..n / 2].fill([4., 1., 5.]);
    y[n / 2..].fill([4., 6., 5.]);
    let mut weights = vec![9e9; n];
    weights[n / 2..].fill(0.01);
    let opts = OptimizeOptions {
        allowed_levels: Some(vec![vec![0, 1]]),
        ..Default::default()
    };
    for _ in 0..2 {
        let fit = fit_conjoint(&[3], &[[0], [1], [2]], &y, 0.).unwrap();
        let result = optimize_product(
            &fit,
            &[[2]],
            ShareRule::FirstChoice,
            &ProductObjective::MarketShare,
            Some(&weights),
            &opts,
        )
        .unwrap();
        let share = simulate_shares(
            &fit,
            &[[2], [1]],
            ShareRule::FirstChoice,
            Some(&weights),
            None,
            None,
        )
        .unwrap()
        .shares[1];
        let truth = 450_000_000_001. / 900_000_000_001.;
        assert!((share - truth).abs() <= f64::EPSILON, "{share}");
        assert_eq!(result.top_designs[0].profile, [1]);
        assert_eq!(result.top_designs[0].market_share, share);
        weights.reverse();
        y.reverse();
    }
}

#[test]
fn the_hub_degree_counts_each_edge_once() {
    let n = 32_768_u32;
    let nodes: Vec<_> = (0..=n).collect();
    for swap in [false, true] {
        let edges: Vec<_> = (1..=n)
            .map(|i| Edge::new(0, i, if (i <= n / 2) ^ swap { 9e9 } else { 9e9 + 0.01 }))
            .collect();
        let g = Graph::new(&nodes, &edges).unwrap();
        // One exact addition, then multiplication by a power of two.
        let expected = (9e9 + (9e9 + 0.01)) * 16384.;
        assert_eq!((g.total_weight(), g.degrees()[0]), (expected, expected));
        let q = modularity(&g, std::slice::from_ref(&nodes), 1.).unwrap();
        assert!(q.abs() <= f64::EPSILON);
    }
}

#[test]
fn the_base_margin_survives_offsetting_adjustments() {
    let fit = fit_conjoint(
        &[2, 2],
        &[[0, 0], [0, 1], [1, 0], [1, 1]],
        &[[1., 2., 3., 4.]],
        0.,
    )
    .unwrap();
    let opts = OptimizeOptions {
        allowed_levels: Some(vec![vec![0], vec![0]]),
        ..Default::default()
    };
    let result = optimize_product(
        &fit,
        &[] as &[[usize; 2]],
        ShareRule::FirstChoice,
        &ProductObjective::ExpectedContribution {
            base_margin: 0.000_000_1,
            level_margins: vec![vec![9e9, 0.], vec![-9e9, 0.]],
        },
        None,
        &opts,
    )
    .unwrap();
    assert_eq!(result.top_designs[0].objective_value, 0.000_000_1);
}

#[test]
fn losses_and_gains_across_incumbents_cancel_before_rounding() {
    let tiny = 2.0_f64.powi(-56);
    let loss = source_of_volume(&[0.5, tiny, 0.], &[0., 0., 0.5, tiny]).unwrap();
    assert_eq!(loss.total_cannibalized_share, tiny);
}

#[test]
fn the_centroid_of_three_identical_points_is_the_point() {
    let fit = kmeans(
        &[[0.1]; 3],
        &KMeansConfig {
            n_init: 1,
            ..KMeansConfig::new(1)
        },
    )
    .unwrap();
    assert_eq!((fit.centroids[0][0], fit.inertia), (0.1, 0.0));
}

fn one_start(k: usize) -> KMeansConfig {
    KMeansConfig {
        k,
        n_init: 1,
        seed: 18,
        tol: 0.,
        max_iter: 20,
    }
}

#[test]
fn a_few_different_prices_decide_the_within_group_sum_of_squares() {
    let n = 500_000;
    for high in [9000.02, 9000.03] {
        let mut rows = vec![[9000.01]; n];
        rows.push([high]);
        // For n copies of x and one of y, the sum about the mean is n/(n+1) times (x-y)^2.
        let gap = high - 9000.01;
        let expected = gap * gap * n as f64 / (n + 1) as f64;
        for _ in 0..2 {
            let fit = kmeans(&rows, &one_start(1)).unwrap();
            assert_eq!(fit.centroids[0][0], 9000.01 + gap / (n + 1) as f64);
            assert!((fit.inertia - expected).abs() <= 1e-12 * expected);
            rows.reverse();
        }
    }

    let mut rows = vec![[9000.01]; n];
    rows.extend([[9000.02], [9000.]]);
    for _ in 0..2 {
        let fit = kmeans(&rows, &one_start(1)).unwrap();
        assert_eq!(fit.centroids[0][0], 9000.01);
        assert_eq!(fit.inertia, 2. * (9000.02_f64 - 9000.01).powi(2));
        rows.reverse();
    }
}

#[test]
fn an_identical_amount_contributes_no_inertia() {
    let mut rows = vec![[1_000_000.1, 10.]; 500_000];
    rows.push([1_000_000.1, 10.01]);
    let expected = (10.01_f64 - 10.).powi(2) * 500_000. / 500_001.;
    for _ in 0..2 {
        let fit = kmeans(&rows, &one_start(1)).unwrap();
        assert_eq!(fit.centroids[0][0], 1_000_000.1);
        assert!((fit.inertia - expected).abs() <= 1e-12 * expected);
        rows.reverse();
    }
}

#[test]
fn a_constant_feature_cannot_move_prices_to_another_group() {
    // The full price file needs over four billion pairs for its silhouette.
    // The smaller file also puts the middle price strictly below the midpoint
    // of the two centers, no matter which two distinct prices start the fit.
    let mut cases = vec![(5_000, 1_000, 9_000_000_000.10, [1., 1.00035, 1.001])];
    if !cfg!(debug_assertions) {
        cases.push((90_000, 2_000, 9_000_000_000.03, [10., 10.01, 10.03]));
    }
    for (n, m, common, [low, middle, high]) in cases {
        let mut rows = vec![[common, low]; n];
        rows.extend([[common, middle]; 200]);
        rows.extend(std::iter::repeat_n([common, high], m));
        let gap = middle - low;
        let center = low + gap * 200. / (n + 200) as f64;
        let expected = gap * gap * 200. * n as f64 / (n + 200) as f64;
        for _ in 0..2 {
            let fit = kmeans(&rows, &one_start(2)).unwrap();
            assert!(fit.converged);
            assert_eq!(fit.centroids, [[common, center], [common, high]]);
            assert!(
                rows.iter()
                    .zip(&fit.labels)
                    .all(|(r, &c)| c == usize::from(r[1] == high))
            );
            assert!((fit.inertia - expected).abs() <= 1e-12 * expected);
            rows.reverse();
        }
    }
}

#[test]
fn identical_coordinates_are_preserved_even_if_their_sum_overflows() {
    let x = 1.3e308;
    let fit = kmeans(&[[x]; 3], &one_start(1)).unwrap();
    assert_eq!((fit.centroids[0][0], fit.inertia), (x, 0.));
}

#[test]
fn a_finite_pooled_intercept_survives_an_overflowing_sum() {
    let x = 1.3e308;
    let fit = fit_conjoint(&[2], &[[0], [1]], &[[x; 2]; 3], 0.).unwrap();
    assert_eq!(fit.pooled_intercept, x);
}

#[test]
fn the_efforts_fit_the_budget_when_the_search_underprices_the_plan() {
    let n = 32_768;
    let fixed = ChannelSpec {
        curve: ResponseCurve::Hill {
            max: 2.,
            half_saturation: 1.,
            shape: 1.,
        },
        unit_margin: 1.,
        unit_cost: 18_000.03,
        min_effort: 1.,
        max_effort: Some(1.),
    };
    let mut channels = vec![fixed; n];
    channels.push(ChannelSpec {
        unit_margin: 10.,
        unit_cost: 1.,
        min_effort: 0.,
        ..fixed
    });
    // The fixed count is a power of two. Its cost needs no rounding.
    let base = n as f64 * fixed.unit_cost;
    let budget = base + 0.99975;
    for flexible in [n, 0] {
        let fit = optimize_fixed_budget(&channels, budget).unwrap();
        assert_eq!(fit.costs[flexible], fit.efforts[flexible]);
        assert!(fit.efforts[flexible] <= budget - base);
        assert!(fit.efforts[flexible] > 0.9997);
        assert_eq!(fit.total_cost, base + fit.costs[flexible]);
        channels.reverse();
    }
}

#[test]
fn the_bass_fit_measures_variation_before_scaling_sales() {
    // All but one period have the same sales. The total sum of squares is
    // (n - 1)/n times the square of that one difference, for any fitted curve.
    let n = 1024;
    let mut sales = vec![1_000_000_f64; n];
    sales[n - 1] += 0.0001;
    let ss = (sales[n - 1] - sales[0]).powi(2) * (n - 1) as f64 / n as f64;
    for _ in 0..2 {
        let fit = marketing::bass::fit(&sales).unwrap();
        let unexplained = fit.sse / ss;
        assert!(((1. - fit.r_squared) / unexplained - 1.).abs() < 1e-12);
        sales.reverse();
    }
}

#[test]
fn a_refilled_cluster_and_a_better_restart_use_the_new_memberships() {
    let points = [
        [1., 4.],
        [3., 4.],
        [4., 2.],
        [9., 6.],
        [5., 0.],
        [9., 4.],
        [1., 2.],
        [8., 4.],
        [0., 7.],
        [4., 2.],
        [9., 7.],
        [8., 6.],
    ];
    // The first start at (9,7), (8,4) and (5,0) loses the middle group.
    // The farthest row (0,7) moves into it. Sum the integer coordinates
    // in the new groups of 1, 6 and 5, then divide by those counts.
    let fit = kmeans(&points, &one_start(3)).unwrap();
    assert_eq!(
        fit.centroids,
        [[0., 7.], [3., 14. / 6.], [43. / 5., 27. / 5.]]
    );
    assert!((fit.inertia - 506. / 15.).abs() < 1e-13);
    // The next start forms groups of 2, 5 and 5 with a lower sum of squares.
    let fit = kmeans(
        &points,
        &KMeansConfig {
            n_init: 3,
            ..one_start(3)
        },
    )
    .unwrap();
    assert_eq!(
        fit.centroids,
        [[0.5, 5.5], [17. / 5., 2.], [43. / 5., 27. / 5.]]
    );
    assert!((fit.inertia - 153. / 5.).abs() < 1e-13);
}

#[test]
fn the_better_start_can_have_the_same_reported_inertia() {
    // Four at each of three prices and a distant group of 100 at distance 1
    // from its center. Joining two prices costs twice their squared gap.
    let high = 2.0_f64.next_up();
    let mut rows = [[0., 0.], [1., 0.], [high, 0.]].repeat(4);
    rows.extend([[1e6, 1.], [1e6, -1.]].repeat(50));
    let fit = |n_init| {
        kmeans(
            &rows,
            &KMeansConfig {
                n_init,
                seed: 3840,
                ..one_start(3)
            },
        )
        .unwrap()
    };
    let first = fit(1);
    let best = fit(2);
    // 100 + 2*(high - 1)^2 rounds to 102, as does 100 + 2*1^2.
    assert_eq!((first.inertia, best.inertia), (102., 102.));
    assert_eq!(first.centroids[0][0], 0.);
    assert_eq!(best.centroids[0][0], 0.5);
}
