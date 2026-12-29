// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The shares that the documentation gives for small, noisy or repeated data. Every test draws samples without an
//! effect, or with a known value, and counts how often an interval or a p-value misses at a level of 5%.

use marketing::bundling::{
    BundlingStrategy, ReservationProfile, UnitCosts, compare_bundling_strategies,
};
use marketing::clustering::{KMeansConfig, cut_tree, kmeans, mean_silhouette, ward_linkage};
use marketing::conjoint::{
    OptimizeOptions, ProductObjective, ShareRule, fit_conjoint, optimize_product,
};
use marketing::driver::driver_regression;
use marketing::forecast_accuracy::{RollingComparisonInput, rolling_seasonal_naive_comparison};
use marketing::funnel::{SurvivalObs, kaplan_meier, log_rank_test};
use marketing::networks::{Edge, Graph, GreedySettings, LouvainSettings, greedy, louvain};
use marketing::panel::{
    PanelData, PanelObservation, fixed_effects, hausman_test_panel, pooled_ols, random_effects,
};
use marketing::pricing::{
    BidDeal, BidResponseFitInput, CrossDemandInput, fit_bid_response, gabor_granger_from_counts,
    linear_cross_demand_fit, linear_demand_fit,
};
use marketing::reach::{MciPeriod, fit_huff, fit_mci};
use marketing::recommend::{
    IpsRankingInput, LoggedRankingObservation, ips_ranking_evaluation, mine_pair_rules,
};
use marketing::risk::{CvarInput, cvar};
use marketing::targeting::{
    CartConfig, SplitCriterion, auroc_and_gini, fit_classification_tree, rfm_cell_response,
    targeting_profit_curve,
};
use marketing::{bass, measure};
use statrs::distribution::{ContinuousCDF, StudentsT};

struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }

    fn waiting(&mut self) -> f64 {
        -self.uniform().ln()
    }

    /// Normal numbers with this correlation between one and the next.
    fn series(&mut self, n: usize, correlation: f64) -> Vec<f64> {
        let mut value = self.normal();
        let new = (1.0 - correlation * correlation).sqrt();
        (0..n)
            .map(|_| {
                value = correlation * value + new * self.normal();
                value
            })
            .collect()
    }
}

/// The distance in standard errors that a Student t with these degrees of freedom exceeds in 5% of samples.
fn limit(df: usize) -> f64 {
    let law = StudentsT::new(0.0, 1.0, df as f64).unwrap();
    law.inverse_cdf(0.975)
}

/// The share of samples for which `f` is true, in percent, is `percent` within half a point for its rounding and
/// three standard errors of the simulation. There are enough samples to notice an error of two in a hundred, and
/// 4,000 at least.
#[track_caller]
fn share(percent: f64, mut f: impl FnMut() -> bool) {
    let spread = percent * (100.0 - percent);
    let samples = (4.0 * spread).max(4_000.0) as u32;
    let hits: u32 = (0..samples).map(|_| u32::from(f())).sum();
    let found = 100.0 * f64::from(hits) / f64::from(samples);
    let room = 0.5 + 3.0 * (spread / f64::from(samples)).sqrt();
    assert!((found - percent).abs() < room, "{found}, not {percent}");
}

/// Stores over eight weeks. The first `treated` get a predictor after four weeks that has no effect. Every store has
/// its own level and its own change halfway.
fn stores(g: &mut Random, treated: usize, all: usize) -> (PanelData, PanelData) {
    let mut rows = Vec::new();
    for id in 0..all {
        let (level, change) = (5.0 * g.normal(), g.normal());
        for week in 0..8 {
            let post = week >= 4;
            let y = 100.0 + level + if post { change } else { 0.0 } + 0.5 * g.normal();
            let flag = |b: bool| if b { 1.0 } else { 0.0 };
            rows.push(PanelObservation {
                entity_id: id,
                y,
                x: vec![flag(post), flag(post && id < treated), flag(id < treated)],
            });
        }
    }
    let within = rows.iter().cloned().map(|mut row| {
        row.x.pop();
        row
    });
    let within = PanelData::new(within.collect()).unwrap();
    (within, PanelData::new(rows).unwrap())
}

#[test]
fn few_entities_carry_a_predictor() {
    let g = &mut Random(9);
    // The clustered error has 20 stores less one, and the classical one 160 rows less 20 stores and two slopes.
    let (limit, own_limit) = (limit(19), limit(138));
    for (treated, clustered) in [(1, 66.0), (2, 26.0), (5, 9.0), (10, 6.0)] {
        share(clustered, || {
            let fit = fixed_effects(&stores(g, treated, 20).0).unwrap();
            fit.clustered_t_stats[1].abs() > limit
        });
    }
    for treated in [2, 10] {
        share(35.0, || {
            let fit = fixed_effects(&stores(g, treated, 20).0).unwrap();
            assert_eq!(fit.df, 138);
            fit.t_stats[1].abs() > own_limit
        });
    }
    share(26.0, || {
        pooled_ols(&stores(g, 2, 20).1).unwrap().clustered_t_stats[2].abs() > limit
    });
    share(26.0, || {
        random_effects(&stores(g, 2, 20).0)
            .unwrap()
            .clustered_t_stats[2]
            .abs()
            > limit
    });
}

#[test]
fn the_hausman_test_with_few_entities() {
    let g = &mut Random(4);
    for (entities, percent) in [(10, 8.0), (30, 6.0), (80, 5.0)] {
        for campaign in [false, true] {
            share(percent, || {
                let mut rows = Vec::new();
                for entity_id in 0..entities {
                    let level = g.normal();
                    rows.extend((0..5).map(|t| {
                        // The campaign runs in the same periods everywhere, so it adds no degree of freedom.
                        let own = g.normal();
                        let shared = campaign.then_some(f64::from(t % 2));
                        PanelObservation {
                            entity_id,
                            y: level + g.normal(),
                            x: std::iter::once(own).chain(shared).collect(),
                        }
                    }));
                }
                let test = hausman_test_panel(&PanelData::new(rows).unwrap()).unwrap();
                assert_eq!(test.df, 1);
                test.p_value < 0.05
            });
        }
    }
}

#[test]
fn stores_with_an_appeal_of_their_own() {
    let g = &mut Random(10);
    for (origins, n, own, percent) in [(10, 4, 0.0, 5.0), (10, 4, 0.3, 52.0), (50, 5, 0.3, 77.0)] {
        share(percent, || {
            let size: Vec<f64> = (0..n).map(|_| (5.0 + 0.5 * g.normal()).exp()).collect();
            let appeal: Vec<f64> = (0..n).map(|_| own * g.normal()).collect();
            let (mut distances, mut shares) = (Vec::new(), Vec::new());
            for _ in 0..origins {
                let far: Vec<f64> = (0..n).map(|_| (1.0 + 0.5 * g.normal()).exp()).collect();
                let pull: Vec<f64> = (0..n)
                    .map(|j| size[j] / far[j] * (appeal[j] + 0.2 * g.normal()).exp())
                    .collect();
                let all: f64 = pull.iter().sum();
                shares.push(pull.iter().map(|v| v / all).collect::<Vec<_>>());
                distances.push(far);
            }
            let fit = fit_huff(&size, &distances, &shares).unwrap();
            (fit.alpha - 1.0).abs() > limit(fit.df) * fit.alpha_se
        });
    }
}

#[test]
fn weeks_that_are_like_the_week_before() {
    let g = &mut Random(12);
    for (weeks, correlation, percent) in [(10, 0.0, 5.0), (10, 0.7, 15.0), (100, 0.7, 24.0)] {
        share(percent, || {
            let prices: Vec<_> = (0..3).map(|_| g.series(weeks, correlation)).collect();
            let sales: Vec<_> = (0..3).map(|_| g.series(weeks, correlation)).collect();
            let periods: Vec<_> = (0..weeks)
                .map(|t| {
                    let pull: Vec<f64> = sales.iter().map(|s| (0.2 * s[t]).exp()).collect();
                    let all: f64 = pull.iter().sum();
                    let price = prices.iter().map(|p| vec![(0.1 * p[t]).exp()]);
                    MciPeriod::new(pull.iter().map(|v| v / all).collect(), price.collect())
                })
                .collect();
            let fit = fit_mci(&periods).unwrap();
            fit.beta[0].abs() > limit(fit.df) * fit.beta_se[0]
        });
    }
}

#[test]
fn prices_without_an_effect() {
    let g = &mut Random(13);
    let columns = |g: &mut Random, n: usize, correlation: f64| {
        let prices = g.series(n, correlation);
        let prices: Vec<f64> = prices.iter().map(|v| 10.0 + v.clamp(-3.0, 3.0)).collect();
        let sales = g.series(n, correlation);
        let sales: Vec<f64> = sales.iter().map(|v| 100.0 * (0.1 * v).exp()).collect();
        (prices, sales)
    };
    for (n, correlation, percent) in [
        (10, 0.0, 5.0),
        (10, 0.5, 9.0),
        (30, 0.5, 12.0),
        (100, 0.5, 12.0),
    ] {
        share(percent, || {
            let (prices, sales) = columns(g, n, correlation);
            linear_demand_fit(&prices, &sales).unwrap().slope_p_value < 0.05
        });
    }
    // The sign of the slope alone decides whether there is a best price.
    share(50.0, || {
        let (prices, sales) = columns(g, 30, 0.0);
        let fit = linear_demand_fit(&prices, &sales).unwrap();
        fit.profit_maximizing_price(5.0).is_ok()
    });
    share(50.0, || {
        let prices: Vec<f64> = (0..30).map(|_| 8.0 + (5.0 * g.uniform()).floor()).collect();
        let won: Vec<bool> = (0..30).map(|_| g.uniform() < 0.5).collect();
        let fit = fit_bid_response(&BidResponseFitInput {
            prices: &prices,
            covariates: &[],
            won: &won,
        });
        fit.unwrap()
            .optimal_bid(&BidDeal {
                unit_cost: 6.0,
                quantity: 1.0,
                covariates: &[],
            })
            .is_ok()
    });
    // Three products have nine slopes.
    share(36.0, || {
        let products: Vec<_> = (0..3).map(|_| columns(g, 30, 0.0)).collect();
        let prices: Vec<&[f64]> = products.iter().map(|(p, _)| &p[..]).collect();
        let quantities: Vec<&[f64]> = products.iter().map(|(_, q)| &q[..]).collect();
        let fit = linear_cross_demand_fit(&CrossDemandInput {
            prices: &prices,
            quantities: &quantities,
        });
        fit.unwrap().p_values.iter().flatten().any(|p| *p < 0.05)
    });
}

#[test]
fn ranking_losses_of_few_queries() {
    let g = &mut Random(5);
    for (queries, percent) in [(10, 24.0), (30, 11.0), (100, 7.0)] {
        share(percent, || {
            let mut rows = Vec::new();
            for query_id in 0..queries {
                for place in 1..=5 {
                    let propensity = 1.0 / f64::from(place);
                    rows.push(LoggedRankingObservation {
                        query_id,
                        clicked: g.uniform() < 0.2 * propensity,
                        loss: f64::from(place),
                        propensity,
                    });
                }
            }
            let e = ips_ranking_evaluation(&IpsRankingInput {
                observations: &rows,
                propensity_clip_floor: None,
            })
            .unwrap();
            // A fifth of 1 + 2 + 3 + 4 + 5. A sample without a standard error has no interval, and counts.
            let error = e.query_standard_error.unwrap_or(0.0);
            (e.ips_loss - 3.0).abs() > 1.96 * error
        });
    }
}

/// Queries with one and the same loss have no spread, which says nothing about how far the average is off.
#[test]
fn equal_query_losses_have_no_standard_error() {
    for clicked in [false, true] {
        for queries in [2, 10] {
            let rows: Vec<_> = (0..queries)
                .map(|query_id| LoggedRankingObservation {
                    query_id,
                    clicked,
                    loss: 2.0,
                    propensity: 0.3,
                })
                .collect();
            let e = ips_ranking_evaluation(&IpsRankingInput {
                observations: &rows,
                propensity_clip_floor: None,
            })
            .unwrap();
            assert_eq!(e.query_standard_error, None);
            assert_eq!(e.ips_loss, if clicked { 2.0 / 0.3 } else { 0.0 });
        }
    }
}

#[test]
fn rules_between_unrelated_items() {
    let g = &mut Random(6);
    let (mut rules, mut below) = (0, 0);
    for _ in 0..200 {
        let baskets: Vec<Vec<_>> = (0..100)
            .map(|_| (0..20).filter(|_| g.uniform() < 0.2).collect())
            .collect();
        let found = mine_pair_rules(&baskets, 20, 0.02, 0.1, 1.2).unwrap();
        rules += found.len();
        let p = found.iter().map(|r| r.metrics.fisher_p_value);
        below += p.filter(|p| *p < 0.05).count();
    }
    let (rules, below) = (rules as f64 / 200.0, below as f64 / 200.0);
    assert!((rules - 114.0).abs() < 5.0, "{rules}");
    assert!((below - 11.0).abs() < 1.5, "{below}");
}

#[test]
fn segments_and_scores_that_do_not_pay() {
    let g = &mut Random(7);
    // One in 25 buys. A contact costs 1 and a buyer brings 20, so that every contact loses 0.2 on average.
    let samples = 400;
    let names: Vec<String> = (0..20).map(|cell| cell.to_string()).collect();
    let (mut flagged, mut promised) = (0, 0.0);
    for _ in 0..samples {
        let segments: Vec<&str> = (0..600).map(|i| &names[i / 30][..]).collect();
        let bought: Vec<bool> = (0..600).map(|_| g.uniform() < 0.04).collect();
        let t = rfm_cell_response(&segments, &bought, 1.0, 20.0, 0.95).unwrap();
        flagged += t.cells.iter().filter(|cell| cell.should_target).count();
        promised += t.recommended_total_profit;
    }
    let flagged = flagged as f64 / f64::from(samples);
    let promised = promised / f64::from(samples);
    // About 7 of the 20 segments, and a profit of about 130 where the true one is -0.2 for each of 7 times 30.
    assert!((flagged - 6.8).abs() < 0.5, "{flagged}");
    assert!((promised - 130.0).abs() < 12.0, "{promised}");

    share(79.0, || {
        let scores: Vec<f64> = (0..1000).map(|_| g.uniform()).collect();
        let bought: Vec<bool> = (0..1000).map(|_| g.uniform() < 0.04).collect();
        let curve = targeting_profit_curve(&scores, &bought, 1.0, 20.0).unwrap();
        curve.empirical_optimal.realized_profit > 0.0
    });
}

#[test]
fn a_tree_of_chance() {
    let g = &mut Random(8);
    for (rows, expected) in [(100, 0.79), (1000, 0.58)] {
        let mut sum = 0.0;
        for _ in 0..40 {
            let features: Vec<Vec<f64>> = (0..rows)
                .map(|_| (0..5).map(|_| g.uniform()).collect())
                .collect();
            let bought: Vec<bool> = (0..rows).map(|_| g.uniform() < 0.3).collect();
            let features: Vec<&[f64]> = features.iter().map(|row| &row[..]).collect();
            let config = CartConfig {
                max_depth: 3,
                min_samples_split: 2,
                min_samples_leaf: 5,
                min_impurity_decrease: 0.0,
                criterion: SplitCriterion::Gini,
            };
            let tree = fit_classification_tree(&features, &bought, &config).unwrap();
            assert!(tree.nodes.len() > 1);
            let scores = tree.predict_probabilities(&features).unwrap();
            sum += auroc_and_gini(&scores, &bought).unwrap().auroc;
        }
        assert!((sum / 40.0 - expected).abs() < 0.03, "{}", sum / 40.0);
    }
}

#[test]
fn survival_of_small_groups() {
    let g = &mut Random(2);
    // A third of the customers leave the study before the event.
    let group = |g: &mut Random, n: usize| -> Vec<SurvivalObs> {
        (0..n)
            .map(|_| {
                let (event, left) = (g.waiting(), 2.0 * g.waiting());
                SurvivalObs::new(event.min(left), event <= left)
            })
            .collect()
    };
    // At the true median, the samples in which somebody had the event by then.
    let mut at_median = |n: usize, wald: bool| loop {
        let curve = kaplan_meier(&group(g, n), 0.95).unwrap();
        let steps = curve.steps.iter();
        let before = steps.take_while(|s| s.time <= std::f64::consts::LN_2);
        let Some(step) = before.last() else { continue };
        if wald {
            break (step.survival - 0.5).abs() > 1.96 * step.std_error;
        } else if let Some(ci) = step.ci {
            break ci.lower > 0.5 || ci.upper < 0.5;
        }
    };
    share(12.0, || at_median(10, true));
    share(3.0, || at_median(10, false));
    share(5.0, || at_median(100, false));
    let g = &mut Random(3);
    for (a, b, percent) in [(4, 4, 7.0), (10, 10, 6.0), (5, 50, 7.0)] {
        share(percent, || {
            let test = loop {
                if let Ok(test) = log_rank_test(&group(g, a), &group(g, b)) {
                    break test;
                }
            };
            test.p_value < 0.05
        });
    }
}

#[test]
fn a_market_seen_for_few_periods() {
    let g = &mut Random(11);
    let truth = bass::BassParams::new(0.02, 0.4, 10_000.0).unwrap();
    for (periods, percent) in [(6, 11.0), (8, 9.0)] {
        share(percent, || {
            loop {
                let sales: Vec<f64> = (1..=periods)
                    .map(|k| truth.incremental(k).unwrap() * (1.0 + 0.05 * g.normal()))
                    .collect();
                let Ok(fit) = bass::fit(&sales) else { continue };
                let Some(error) = fit.std_errors else {
                    continue;
                };
                break (fit.params.m - 10_000.0).abs() > limit(periods - 3) * error.m;
            }
        });
    }
}

#[test]
fn sphericity_with_few_respondents() {
    let g = &mut Random(14);
    for (people, percent) in [(6, 13.0), (10, 6.0), (30, 5.0)] {
        share(percent, || {
            loop {
                let answers: Vec<Vec<f64>> = (0..people)
                    .map(|_| (0..5).map(|_| 1.0 + (5.0 * g.uniform()).floor()).collect())
                    .collect();
                if let Ok(test) = measure::factor_adequacy(&answers) {
                    break test.bartlett_p_value < 0.05;
                }
            }
        });
    }
}

#[test]
fn the_worst_losses_of_a_short_list() {
    let g = &mut Random(16);
    // The true value for these losses is 8.56.
    for (n, expected) in [(10, 5.6), (100, 8.35)] {
        let mut sum = 0.0;
        for _ in 0..4000 {
            let losses: Vec<f64> = (0..n).map(|_| g.normal().exp()).collect();
            let r = cvar(&CvarInput {
                losses: &losses,
                confidence_level: 0.95,
            })
            .unwrap();
            if n == 10 {
                let largest = losses.iter().copied().fold(0.0, f64::max);
                assert!((r.cvar - largest).abs() <= 1e-12 * largest);
            }
            sum += r.cvar;
        }
        assert!((sum / 4000.0 - expected).abs() < 0.4, "{}", sum / 4000.0);
    }
}

#[test]
fn clusters_in_one_cloud() {
    let g = &mut Random(17);
    let mut sum = 0.0;
    for seed in 0..30 {
        let points: Vec<[f64; 2]> = (0..300).map(|_| [g.normal(), g.normal()]).collect();
        let mut config = KMeansConfig::new(3);
        config.seed = seed;
        sum += kmeans(&points, &config).unwrap().silhouette.unwrap();
    }
    assert!((sum / 30.0 - 0.34).abs() < 0.02, "{}", sum / 30.0);
}

/// "A method that picks always picks something" in the crate documentation: groups and winners in data without any.
#[test]
fn methods_that_always_pick() {
    let g = &mut Random(18);
    let nodes: Vec<u32> = (0..24).collect();
    share(100.0, || {
        let pairs = nodes.iter().flat_map(|u| (u + 1..24).map(|v| (*u, v)));
        let joined = pairs.filter(|_| g.uniform() < 0.2);
        let edges: Vec<Edge> = joined.map(|(u, v)| Edge::new(u, v, 1.0)).collect();
        let graph = Graph::new(&nodes, &edges).unwrap();
        let one = greedy(&graph, GreedySettings::default()).unwrap();
        let two = louvain(&graph, LouvainSettings::default()).unwrap();
        one.partition.len().min(two.partition.len()) > 1 && one.modularity.min(two.modularity) > 0.1
    });
    share(100.0, || {
        let points: Vec<[f64; 2]> = (0..40).map(|_| [g.normal(), g.normal()]).collect();
        let labels = cut_tree(&ward_linkage(&points).unwrap(), 40, 3).unwrap();
        mean_silhouette(&points, &labels).unwrap() > 0.0
    });
    // Six or more of ten origins.
    share(38.0, || {
        let (series, forecasts) = (g.series(15, 0.0), g.series(10, 0.0));
        let input = RollingComparisonInput {
            series: &series,
            model_forecasts: &forecasts,
            initial_window: 5,
            horizon: 1,
            seasonal_period: 1,
        };
        let r = rolling_seasonal_naive_comparison(&input).unwrap();
        r.percent_better > 50.0
    });
    // Six for every person asked, at each price.
    let (samples, mut best, mut promised) = (20_000, [0; 3], 0.0);
    for _ in 0..samples {
        let buyers = [0.6, 0.4, 0.3].map(|p| (0..30).filter(|_| g.uniform() < p).count());
        let r = gabor_granger_from_counts(&[10.0, 15.0, 20.0], &buyers, &[30; 3], None).unwrap();
        best[r.revenue_maximizing_index] += 1;
        promised += r.max_expected_revenue / f64::from(samples);
    }
    for (n, percent) in best.into_iter().zip([33.0, 33.0, 34.0]) {
        let found = 100.0 * f64::from(n) / f64::from(samples);
        assert!((found - percent).abs() < 1.5, "{found}, not {percent}");
    }
    assert!((promised - 7.13).abs() < 0.04, "{promised}");
    // Nobody prefers a design, so that any one gets half of the market from the other.
    share(26.0, || {
        let ratings: Vec<Vec<f64>> = (0..10)
            .map(|_| (0..4).map(|_| 1.0 + (5.0 * g.uniform()).floor()).collect())
            .collect();
        let fit = fit_conjoint(&[2, 2], &[[0, 0], [0, 1], [1, 0], [1, 1]], &ratings, 0.1).unwrap();
        let best = optimize_product(
            &fit,
            &[[0, 0]],
            ShareRule::Logit { scale: 1.0 },
            &ProductObjective::MarketShare,
            None,
            &OptimizeOptions::default(),
        );
        best.unwrap().top_designs[0].market_share > 0.6
    });
    // Each product is worth 10 to everybody and costs 1.
    share(93.0, || {
        let mut told = || 10.0 + g.normal();
        let buyers: Vec<_> = (0..10)
            .map(|_| ReservationProfile::additive(told(), told()))
            .collect();
        let r = compare_bundling_strategies(&buyers, UnitCosts::additive(1.0, 1.0)).unwrap();
        r.optimal_strategy != BundlingStrategy::PureComponents
    });
}

/// Two answers on a scale of 1 to 5 without any relation, in every possible sample. Samples in which one of them never
/// changes have no line and do not count.
#[test]
fn exact_lines_by_chance() {
    for (rows, lines, samples) in [
        (3, 1_512, 14_400),
        (4, 5_008, 384_400),
        (5, 17_400, 9_734_400),
    ] {
        let columns: Vec<Vec<i32>> = (0..5_i32.pow(rows))
            .map(|k| (0..rows).map(|i| 1 + k / 5_i32.pow(i) % 5).collect())
            .filter(|c: &Vec<i32>| c.iter().any(|v| *v != c[0]))
            .collect();
        assert_eq!(columns.len().pow(2), samples);
        let mut found = 0;
        for x in &columns {
            let other = x.iter().position(|v| *v != x[0]).unwrap();
            for y in &columns {
                let [run, rise] = [x, y].map(|c| c[other] - c[0]);
                let line = (x.iter().zip(y)).all(|(a, b)| (b - y[0]) * run == rise * (a - x[0]));
                found += usize::from(line);
                if rows == 3 {
                    // Such a line, and nothing else, gets a p-value of zero.
                    let x: Vec<_> = x.iter().map(|v| [f64::from(*v)]).collect();
                    let y: Vec<_> = y.iter().map(|v| f64::from(*v)).collect();
                    let fit = driver_regression(&x, &y).unwrap();
                    assert_eq!(
                        (fit.p_values[0] == 0.0, fit.std_errors[0] == 0.0),
                        (line, line)
                    );
                }
            }
        }
        assert_eq!(found, lines);
    }
}
