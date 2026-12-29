// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::unchanged::*;
use super::*;
use std::fmt::Debug;

/// A call and the same question asked in steps.
struct Pairs<'a>(&'a Failures);

impl Pairs<'_> {
    fn same<T: Debug, U: Debug>(
        &self,
        name: &str,
        call: Result<T, marketing::Error>,
        steps: Result<U, marketing::Error>,
    ) {
        self.0.line(name, || {
            Answer::shown(call).differs(&Answer::shown(steps), 1e-9, 0.)
        });
    }
}

/// One call gives the answer, or the refusal, of the public steps that it stands for.
// checks clustering::StandardizedData::transform clustering::kmeans clustering::mean_silhouette
// checks clustering::silhouette_samples clustering::standardize clv::constant_margin_value
// checks clv::infinite_multiple clv_extended::clv_elasticities clv_extended::growing_margin_clv
// checks clv_prep::RfmInputs::score driver::driver_regression driver::johnson_relative_weights
// checks driver::johnson_relative_weights_from_correlations driver::shapley_r_squared
// checks driver::shapley_r_squared_from_correlations experiment::difference_in_differences
// checks experiment::welch_anova experiment::welch_t_test experiment::wilson_interval funnel::conversion_funnel
// checks funnel::wilson_interval markov::clv_horizon markov::customer_equity markov::customer_equity_markov
// checks markov::estimate_transition_matrix panel::fixed_effects panel::hausman_test panel::hausman_test_panel
// checks panel::random_effects pricing::gabor_granger pricing::gabor_granger_from_counts projections::npv
// checks projections::payback_period projections::profitability_index projections::unit_economics
// checks reach::duplication_of_purchase reach::huff_trade_area recommend::evaluate_rule
// checks recommend::mine_pair_rules rfm::scores risk::cvar risk::weighted_cvar tracking::nps_from_counts
// checks tracking::nps_from_scores tracking::weighted_mean tracking::weighted_proportion
// checks conformal::aci_step conformal::aci_trajectory decision::binomial_evsi decision::evsi
// checks decision::optimal_test_sample_size experiment::msprt_normal_step experiment::msprt_normal_trajectory
// checks markov::estimate_transition_matrix_from_pairs pricing::ConstantElasticityFit::optimal_price
// checks pricing::constant_elasticity_fit pricing::lerner_optimal_price risk::weighted_exceedance_curve
#[test]
fn one_call_and_its_steps() {
    let failures = Failures::default();
    generated(400, 20_000, |g| {
        let pairs = Pairs(&failures);
        let n = 2 + g.n(12) as usize;
        let list = |g: &mut Draw, n: usize, low: i64, span: u32| -> Vec<f64> {
            cents(g, n, low, span)
                .iter()
                .map(|&v| v as f64 / 100.)
                .collect()
        };
        {
            use marketing::risk::*;
            let losses = list(g, n, -500, 2_000);
            let level = g.rate();
            pairs.same(
                "risk::weighted_cvar",
                weighted_cvar(&WeightedCvarInput {
                    losses: &losses,
                    weights: &vec![0.1; n],
                    confidence_level: level,
                })
                .map(|r| (r.var, r.cvar, r.tail_excess)),
                cvar(&CvarInput {
                    losses: &losses,
                    confidence_level: level,
                })
                .map(|r| (r.var, r.cvar, r.tail_excess)),
            );
        }
        {
            use marketing::experiment::*;
            let (a, b) = (list(g, n, 0, 900), list(g, n + 1, 0, 900));
            // Without variance in one group the weights of the analysis of variance have no value.
            if [&a, &b].iter().all(|v| v.iter().any(|x| x != &v[0])) {
                pairs.same(
                    "experiment::welch_anova",
                    welch_anova(&[&a, &b]).map(|r| (r.f_statistic, r.df2, r.p_value)),
                    welch_t_test(&a, &b, 0.9).map(|r| (r.t_statistic.powi(2), r.df, r.p_value)),
                );
            }
            let rows: Vec<DidObservation> = (0..4)
                .flat_map(|cell| {
                    [&a, &b][cell / 2].iter().map(move |&y| DidObservation {
                        outcome: y + (cell % 2) as f64,
                        treated: cell / 2 == 1,
                        post: cell % 2 == 1,
                        cluster_id: None,
                    })
                })
                .collect();
            pairs.same(
                "experiment::difference_in_differences",
                difference_in_differences(&rows, DidSeMethod::Hc2, 0.9)
                    .map(|r| (r.control_change, r.treated_change)),
                if [&a, &b].iter().all(|v| v.iter().all(|x| x == &v[0])) {
                    difference_in_differences(&rows, DidSeMethod::Hc3, 0.9).map(|_| (1., 1.))
                } else {
                    Ok((1., 1.))
                },
            );
            let (asked, yes) = (1 + u64::from(g.n(50)), u64::from(g.n(50)));
            pairs.same(
                "funnel::wilson_interval",
                marketing::funnel::wilson_interval(yes, asked, 0.9).map(|r| (r.lower, r.upper)),
                wilson_interval(yes, asked, 0.9).map(|r| (r.lower, r.upper)),
            );
            pairs.same(
                "funnel::conversion_funnel",
                marketing::funnel::conversion_funnel(&[asked, yes.min(asked)], 0.9)
                    .map(|r| r.steps[0].step_ci.map(|r| (r.lower, r.upper))),
                wilson_interval(yes.min(asked), asked, 0.9).map(|r| Some((r.lower, r.upper))),
            );
        }
        {
            use marketing::tracking::*;
            let marks: Vec<u8> = (0..n).map(|_| g.n(11) as u8).collect();
            let count = |f: fn(u8) -> bool| marks.iter().filter(|&&m| f(m)).count() as f64;
            let told =
                |r: NpsSummary| (r.nps, r.standard_error, r.ci_lower, r.effective_sample_size);
            pairs.same(
                "tracking::nps_from_scores",
                nps_from_scores(&marks, None, 0.9).map(told),
                nps_from_counts(
                    count(|m| m > 8),
                    count(|m| m == 7 || m == 8),
                    count(|m| m < 7),
                    0.9,
                )
                .map(told),
            );
            let values = list(g, n, 0, 900);
            pairs.same(
                "tracking::weighted_mean",
                weighted_mean(&values, None, 0.9),
                weighted_mean(&values, Some(&vec![0.3; n]), 0.9),
            );
            let yes = flags(g, n);
            pairs.same(
                "tracking::weighted_proportion",
                weighted_proportion(&yes, None, 0.9),
                weighted_proportion(&yes, Some(&vec![0.3; n]), 0.9),
            );
        }
        {
            use marketing::driver::*;
            let n = n + 3;
            let (a, b, y) = (list(g, n, 0, 900), list(g, n, 0, 900), list(g, n, 0, 900));
            let x: Vec<[f64; 2]> = a.iter().zip(&b).map(|(&a, &b)| [a, b]).collect();
            let one: Vec<[f64; 1]> = a.iter().map(|&a| [a]).collect();
            if let (Ok(xy), Ok(xx)) = (driver_regression(&x, &y), driver_regression(&one, &b)) {
                let (r, xy) = (xx.zero_order_correlations[0], xy.zero_order_correlations);
                let xx = [[1., r], [r, 1.]];
                // Dependent drivers and drivers without any effect are seen in the data only.
                if r.abs() < 0.999 && xy.iter().any(|r| r.abs() > 1e-6) {
                    pairs.same(
                        "driver::johnson_relative_weights",
                        johnson_relative_weights(&x, &y),
                        johnson_relative_weights_from_correlations(&xx, &xy),
                    );
                    pairs.same(
                        "driver::shapley_r_squared",
                        shapley_r_squared(&x, &y),
                        shapley_r_squared_from_correlations(&xx, &xy),
                    );
                }
            }
        }
        {
            use marketing::reach::*;
            use marketing::recommend::*;
            let bought: Vec<Vec<bool>> = (0..n)
                .map(|_| (0..3).map(|_| g.n(3) == 0).collect())
                .collect();
            let both = |i: usize, j: usize| bought.iter().filter(|r| r[i] && r[j]).count() as u64;
            let counts: Vec<Vec<u64>> = (0..3)
                .map(|i| (0..3).map(|j| both(i, j)).collect())
                .collect();
            pairs.same(
                "reach::duplication_of_purchase",
                duplication_of_purchase(&bought),
                duplication_of_purchase_from_counts(n as u64, &counts),
            );
            let baskets: Vec<Vec<ItemId>> = bought
                .iter()
                .map(|r| (0..3).filter(|&i| r[i]).map(|i| i as ItemId).collect())
                .collect();
            if both(0, 1) > 0 {
                let found = mine_pair_rules(&baskets, 3, 0., 0., 0.).map(|r| {
                    r.into_iter()
                        .find(|r| (r.antecedent, r.consequent) == (0, 1))
                        .unwrap()
                        .metrics
                });
                pairs.same(
                    "recommend::mine_pair_rules",
                    found,
                    evaluate_rule(n as u64, both(0, 0), both(1, 1), both(0, 1)),
                );
            }
            let far: Vec<Vec<f64>> = (0..n).map(|_| list(g, 3, 1, 900)).collect();
            let size = list(g, 3, 1, 900);
            let people = list(g, n, 0, 900);
            let steps = huff_probabilities(&size, &far, 1., 2.).map(|p| {
                (0..3)
                    .map(|j| p.iter().zip(&people).map(|(p, d)| p[j] * d).sum::<f64>())
                    .collect::<Vec<_>>()
            });
            pairs.same(
                "reach::huff_trade_area",
                huff_trade_area(&size, &far, &people, 1., 2.).map(|r| r.expected_demand),
                steps,
            );
        }
        {
            use marketing::clustering::*;
            let x: Vec<Vec<f64>> = (0..n).map(|_| list(g, 2, 0, 900)).collect();
            let k = 1 + g.n(3.min(n as u32)) as usize;
            if let Ok(r) = kmeans(&x, &KMeansConfig::new(k)) {
                pairs.same(
                    "clustering::kmeans",
                    Ok(r.silhouette),
                    Ok(mean_silhouette(&x, &r.labels).ok()),
                );
                pairs.same(
                    "clustering::mean_silhouette",
                    mean_silhouette(&x, &r.labels),
                    silhouette_samples(&x, &r.labels).map(|s| s.iter().sum::<f64>() / n as f64),
                );
            }
            pairs.same(
                "clustering::standardize",
                standardize(&x).map(|s| s.data),
                standardize(&x).and_then(|s| s.transform(&x)),
            );
        }
        {
            use marketing::{clv, clv_extended::*, markov, projections::*};
            let (margin, keep, rate) = (
                g.amount(),
                f64::from(g.n(101)) / 100.,
                f64::from(g.n(30)) / 100.,
            );
            let spec = GrowingMarginSpec {
                initial_margin: margin,
                retention: keep,
                growth_rate: 0.,
                discount_rate: rate,
                retention_cost: 0.,
                acquisition_cost: 0.,
                timing: Timing::EndOfPeriod,
                horizon: None,
            };
            pairs.same(
                "clv::constant_margin_value",
                clv::constant_margin_value(margin, keep, rate),
                clv::infinite_multiple(keep, rate).map(|m| m * margin),
            );
            pairs.same(
                "clv_extended::growing_margin_clv",
                growing_margin_clv(&spec).map(|r| r.gross_clv),
                clv::constant_margin_value(margin, keep, rate),
            );
            if keep > 0. {
                pairs.same(
                    "clv_extended::clv_elasticities",
                    clv_elasticities(&GrowingMarginSpec {
                        horizon: Some(5),
                        ..spec
                    })
                    .map(|r| r.net_clv),
                    growing_margin_clv(&GrowingMarginSpec {
                        horizon: Some(5),
                        ..spec
                    })
                    .map(|r| r.net_clv),
                );
            }
            let mut flows = list(g, n, -300, 900);
            flows[0] = -g.amount() / 10.;
            pairs.same(
                "projections::profitability_index",
                profitability_index(&flows, rate),
                npv(&flows, rate).map(|v| 1. + v / -flows[0]),
            );
            let plan = CohortPlan {
                acquisition_period: 0,
                initial_customers: 1.,
                cac_per_customer: g.amount(),
                revenue_per_active: margin,
                variable_cost_rate: 0.25,
                retention_cost_per_active: 0.,
                revenue_growth_rate: 0.,
                survival: SurvivalModel::ConstantRetention(keep),
            };
            let own: Vec<f64> = (0..=n)
                .map(|t| {
                    0.75 * margin * keep.powi(t as i32)
                        - if t == 0 { plan.cac_per_customer } else { 0. }
                })
                .collect();
            pairs.same(
                "projections::unit_economics",
                unit_economics(&plan, n, rate, 1)
                    .map(|r| (r.net_ltv, r.cac_payback_periods_undiscounted.is_some())),
                npv(&own, rate).and_then(|v| Ok((v, payback_period(&own, None)?.is_some()))),
            );
            let states = 2;
            let counts = [
                [1 + u64::from(g.n(9)), u64::from(g.n(9))],
                [u64::from(g.n(9)), 1 + u64::from(g.n(9))],
            ];
            let pay = list(g, states, -300, 900);
            let cohorts: Vec<_> = (0..2)
                .map(|s| markov::CohortAcquisition {
                    period: s,
                    count: f64::from(g.n(9)),
                    acquisition_cost: g.amount() / 10.,
                    value: markov::CohortValue::State(s),
                })
                .collect();
            let p = markov::estimate_transition_matrix(&counts).unwrap();
            pairs.same(
                "markov::customer_equity_markov",
                markov::customer_equity_markov(
                    &p,
                    &pay,
                    rate,
                    Some(4),
                    markov::Timing::EndOfPeriod,
                    &cohorts,
                )
                .map(|r| (r.total_equity, r.cohorts)),
                markov::clv_horizon(&p, &pay, rate, 4, markov::Timing::EndOfPeriod)
                    .and_then(|v| markov::customer_equity(&cohorts, rate, Some(&v)))
                    .map(|r| (r.total_equity, r.cohorts)),
            );
        }
        {
            use marketing::panel::*;
            let rows: Vec<(usize, f64, Vec<f64>)> = (0..3 * n)
                .map(|i| (i % n, f64::from(g.n(900)), vec![f64::from(g.n(9))]))
                .collect();
            let d = PanelData::from_tuples(&rows).unwrap();
            pairs.same(
                "panel::hausman_test_panel",
                hausman_test_panel(&d),
                fixed_effects(&d)
                    .and_then(|f| random_effects(&d).and_then(|r| hausman_test(&f, &r))),
            );
        }
        {
            use marketing::clv_prep::*;
            use marketing::rfm::{Scoring, scores};
            let rows: Vec<Transaction> = (0..n)
                .map(|_| Transaction::new(u64::from(g.n(5)), i64::from(g.n(90)), g.amount()))
                .collect();
            let table = prepare_rfm_inputs(&rows, &RfmConfig::new(100)).unwrap();
            let (r, f, m) = table.to_columns();
            pairs.same(
                "clv_prep::RfmInputs::score",
                table.score(3, Scoring::Nested),
                scores(&r, &f, &m, 3, Scoring::Nested),
            );
        }
        {
            use marketing::pricing::*;
            let prices: Vec<f64> = (1..=n).map(|i| i as f64 * 0.7).collect();
            let buyers: Vec<usize> = (0..n).map(|_| g.n(41) as usize).collect();
            let shares: Vec<f64> = buyers.iter().map(|&b| b as f64 / 40.).collect();
            pairs.same(
                "pricing::gabor_granger_from_counts",
                gabor_granger_from_counts(&prices, &buyers, &vec![40; n], Some(1.1)),
                gabor_granger(&prices, &shares, Some(1.1)),
            );
        }
        {
            use marketing::conformal::*;
            use marketing::decision::*;
            use marketing::experiment::*;
            // A sequential test read off at its last day, and the same test done on that day alone.
            let sold = list(g, n, 0, 900);
            let (null_mean, variance, mixing_variance, alpha) = (4., 6., 0.5, 0.05);
            let mean = sold.iter().sum::<f64>() / n as f64;
            pairs.same(
                "experiment::msprt_normal_trajectory",
                msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
                    observations: &sold,
                    null_mean,
                    variance,
                    mixing_variance,
                    alpha,
                })
                .map(|r| r.steps[n - 1].log_likelihood_ratio),
                msprt_normal_step(&MsprtNormalStepInput {
                    sample_mean: mean,
                    sample_size: n,
                    null_mean,
                    variance,
                    mixing_variance,
                    alpha,
                })
                .map(|r| r.log_likelihood_ratio),
            );
            let missed = flags(g, n);
            let steps = missed.iter().try_fold(0.1, |alpha_t, &missed| {
                aci_step(&AciStepInput {
                    alpha_t,
                    target_alpha: 0.1,
                    gamma: 0.05,
                    missed,
                })
                .map(|r| r.next_alpha)
            });
            pairs.same(
                "conformal::aci_trajectory",
                aci_trajectory(&AciTrajectoryInput {
                    initial_alpha: 0.1,
                    target_alpha: 0.1,
                    gamma: 0.05,
                    missed_history: &missed,
                })
                .map(|r| r.final_alpha),
                steps,
            );
            // Asking one person is a signal with two values. The best number of people is judged by the same gain.
            let payoffs = vec![list(g, 2, -500, 2_000), list(g, 2, -500, 2_000)];
            let problem = DecisionProblem::new(vec![0.25, 0.75], payoffs).unwrap();
            let buys = [g.rate(), g.rate()];
            let likes = buys.map(|p| vec![1. - p, p]);
            pairs.same(
                "decision::binomial_evsi",
                binomial_evsi(&problem, &buys, 1, 0.1).map(|r| (r.evsi, r.engs)),
                evsi(&problem, &likes, 0.1).map(|r| (r.evsi, r.engs)),
            );
            if let Ok(best) = optimal_test_sample_size(&problem, &buys, 0.1, 0.01, 12) {
                let size = best.optimal_sample_size;
                if size > 0 {
                    pairs.same(
                        "decision::optimal_test_sample_size",
                        Ok(best.engs),
                        binomial_evsi(&problem, &buys, size, 0.1 + 0.01 * f64::from(size))
                            .map(|r| r.engs),
                    );
                }
            }
        }
        {
            use marketing::markov::*;
            let moves: Vec<(usize, usize)> =
                (0..n).map(|_| (g.n(3) as usize, g.n(3) as usize)).collect();
            let mut counts = vec![vec![0_u64; 3]; 3];
            moves.iter().for_each(|&(a, b)| counts[a][b] += 1);
            pairs.same(
                "markov::estimate_transition_matrix_from_pairs",
                estimate_transition_matrix_from_pairs(3, &moves),
                estimate_transition_matrix(&counts),
            );
        }
        {
            use marketing::risk::*;
            let (losses, weights) = (list(g, n, -500, 2_000), list(g, n, 1, 90));
            let level = g.rate();
            pairs.same(
                "risk::weighted_exceedance_curve",
                weighted_exceedance_curve(&WeightedExceedanceInput {
                    losses: &losses,
                    weights: Some(&weights),
                    quantiles: &[level],
                })
                .map(|r| r[0].loss),
                weighted_cvar(&WeightedCvarInput {
                    losses: &losses,
                    weights: &weights,
                    confidence_level: level,
                })
                .map(|r| r.var),
            );
            use marketing::pricing::*;
            let prices = list(g, n + 2, 100, 900);
            let sold = list(g, n + 2, 100, 900);
            if let Ok(fit) = constant_elasticity_fit(&prices, &sold) {
                let cost = g.amount();
                pairs.same(
                    "pricing::ConstantElasticityFit::optimal_price",
                    fit.optimal_price(cost),
                    lerner_optimal_price(cost, fit.elasticity),
                );
            }
        }
    });
    failures.none();
}

/// Two sides that change places give the same distance with the other sign, the same evidence and the same refusal.
/// A yes and a no that change places give the other share.
// checks experiment::two_proportion_test experiment::welch_t_test funnel::log_rank_test
// checks sensitivity::e_value_risk_ratio sensitivity::e_value_risk_ratio_ci tracking::compare_nps_waves
// checks tracking::compare_waves_mean tracking::compare_waves_proportion tracking::nps_from_counts
// checks tracking::randomized_response_prevalence
#[test]
fn sides_that_change_places() {
    let failures = Failures::default();
    generated(400, 20_000, |g| {
        let pairs = Pairs(&failures);
        {
            use marketing::experiment::*;
            use marketing::funnel::*;
            let (a, b) = (1 + u64::from(g.n(90)), 1 + u64::from(g.n(90)));
            let (x, y) = (u64::from(g.n(a as u32 + 1)), u64::from(g.n(b as u32 + 1)));
            let test = |x, a, y, b, side: f64| {
                two_proportion_test(x, a, y, b, 0.9).map(move |r| {
                    (
                        r.difference * side,
                        r.z_statistic * side,
                        r.p_value,
                        r.g_statistic,
                        r.pooled_rate,
                    )
                })
            };
            pairs.same(
                "experiment::two_proportion_test",
                test(x, a, y, b, 1.),
                test(y, b, x, a, -1.),
            );
            let n = 2 + g.n(12) as usize;
            let (one, two) = (cents(g, n, 0, 900), cents(g, n + 1, 0, 900));
            let typed = |v: &[i64]| -> Vec<f64> { v.iter().map(|&v| v as f64 / 100.).collect() };
            let test = |a: &[i64], b: &[i64], side: f64| {
                welch_t_test(&typed(a), &typed(b), 0.9)
                    .map(move |r| (r.difference * side, r.t_statistic * side, r.df, r.p_value))
            };
            pairs.same(
                "experiment::welch_t_test",
                test(&one, &two, 1.),
                test(&two, &one, -1.),
            );
            let seen = |v: &[i64]| -> Vec<SurvivalObs> {
                v.iter()
                    .map(|&t| SurvivalObs::new(t as f64 / 100., t % 3 > 0))
                    .collect()
            };
            let test = |a: &[i64], b: &[i64], side: f64| {
                log_rank_test(&seen(a), &seen(b))
                    .map(move |r| (r.statistic, r.z_statistic * side, r.p_value, r.variance))
            };
            pairs.same(
                "funnel::log_rank_test",
                test(&one, &two, 1.),
                test(&two, &one, -1.),
            );
        }
        {
            use marketing::tracking::*;
            let told = |r: Result<WaveComparison, marketing::Error>, side: f64| {
                r.map(|r| {
                    (
                        r.difference * side,
                        r.standard_error,
                        r.z_statistic * side,
                        r.p_value,
                    )
                })
            };
            let [p, q] = [0; 2].map(|_| f64::from(g.n(101)) / 100.);
            let share = |p, q| compare_waves_proportion(p, 100., q, 80., 0.25, 0.5, 0.9);
            let back = compare_waves_proportion(q, 80., p, 100., 0.25, 0.5, 0.9);
            pairs.same(
                "tracking::compare_waves_proportion",
                told(share(p, q), 1.),
                told(back, -1.),
            );
            let (s, t) = (f64::from(g.n(9)), f64::from(g.n(9)));
            pairs.same(
                "tracking::compare_waves_mean",
                told(compare_waves_mean(p, s, 40., q, t, 50., 0.25, 0.5, 0.9), 1.),
                told(
                    compare_waves_mean(q, t, 50., p, s, 40., 0.25, 0.5, 0.9),
                    -1.,
                ),
            );
            let counts = [0; 6].map(|_| f64::from(g.n(9)));
            if let (Ok(a), Ok(b)) = (
                nps_from_counts(counts[0], counts[1], counts[2], 0.9),
                nps_from_counts(counts[3], counts[4], counts[5], 0.9),
            ) {
                pairs.same(
                    "tracking::compare_nps_waves",
                    told(compare_nps_waves(&a, &b, 0.25, 0.5, 0.9), 1.),
                    told(compare_nps_waves(&b, &a, 0.25, 0.5, 0.9), -1.),
                );
            }
            let (yes, all) = (g.n(41) as usize, 40);
            let p = [0.125, 0.25, 0.75, 0.5][g.n(4) as usize];
            let ask = |yes_count, p| {
                randomized_response_prevalence(&RandomizedResponseInput {
                    yes_count,
                    total_count: all,
                    design: RandomizedResponseDesign::Mirrored { p },
                    confidence_level: 0.9,
                })
                .map(|r| {
                    (
                        r.prevalence_unconstrained,
                        r.prevalence_mle,
                        r.in_bounds,
                        r.standard_error,
                    )
                })
            };
            pairs.same(
                "tracking::randomized_response_prevalence",
                ask(yes, p),
                ask(all - yes, 1. - p),
            );
        }
        {
            use marketing::sensitivity::*;
            // Ratios whose inverse is exact.
            let powers = [0; 3].map(|_| g.n(9) as i32 - 4);
            let ratio = |k: i32| 2f64.powi(k);
            pairs.same(
                "sensitivity::e_value_risk_ratio",
                e_value_risk_ratio(ratio(powers[0])).map(|r| r.e_value),
                e_value_risk_ratio(ratio(-powers[0])).map(|r| r.e_value),
            );
            let mut powers = powers;
            powers.sort();
            let [low, mid, high] = powers;
            let test = |mid, low, high| {
                e_value_risk_ratio_ci(&EValueCiInput {
                    risk_ratio: ratio(mid),
                    ci_lower: ratio(low),
                    ci_upper: ratio(high),
                })
                .map(|r| (r.point_e_value, r.ci_e_value, r.ci_includes_null))
            };
            pairs.same(
                "sensitivity::e_value_risk_ratio_ci",
                test(mid, low, high),
                test(-mid, -high, -low),
            );
        }
    });
    failures.none();
}

/// At break-even an amount is exactly zero, one cent more is a gain and one cent less is a loss, for amounts in cents
/// and in dollars. A ratio to an amount that is zero is refused or left out, and never huge.
// checks clv_extended::clv_elasticities clv_extended::growing_margin_clv clv_extended::schedule_clv
// checks costing::tdabc_pool customer_equity::return_on_marketing decision::prior_analysis
// checks experiment::incremental_roas markov::customer_equity pricing::evaluate_bid_grid pricing::gabor_granger
// checks projections::irr projections::npv projections::payback_period projections::profitability_index
// checks projections::project_cohorts projections::unit_economics targeting::budgeted_uplift_knapsack
#[test]
fn break_even_to_the_cent() {
    let failures = Failures::default();
    generated(400, 20_000, |g| {
        // `n` payments that add up to `total` cents.
        let n = 2 + g.n(6) as usize;
        let mut parts: Vec<i64> = (0..n).map(|_| 1 + i64::from(g.n(9_000))).collect();
        let total: i64 = parts.iter().sum();
        shuffle(g, &mut parts);
        let people = 1 + i64::from(g.n(60));
        for (unit, extra) in [1., 100.]
            .into_iter()
            .flat_map(|u| [-1, 0, 1].map(|e| (u, e)))
        {
            let kr = |v: i64| v as f64 / unit;
            // A sum can miss zero by its own rounding, far below a cent.
            let sign = |v: f64| if v.abs() < 1e-9 { 0 } else { v.signum() as i64 };
            let check = |name: &str, found: String, expected: String| {
                failures.line(name, || {
                    (found != expected)
                        .then(|| format!("n {n}, {found} BUT {expected}: {parts:?} {extra} {unit}"))
                });
            };
            let mut flows = vec![-kr(total)];
            flows.extend(parts.iter().map(|&v| kr(v)));
            flows[n] = kr(parts[n - 1] + extra);
            {
                use marketing::projections::*;
                check(
                    "projections::npv",
                    format!("{:?}", npv(&flows, 0.).map(sign)),
                    format!("{:?}", Ok::<_, ()>(extra)),
                );
                check(
                    "projections::payback_period",
                    format!(
                        "{:?}",
                        payback_period(&flows, None)
                            .map(|p| p.map(|p| ((p - n as f64).abs() < 1e-9, p > (n - 1) as f64)))
                    ),
                    format!(
                        "{:?}",
                        Ok::<_, ()>((extra >= 0).then_some((extra == 0, true)))
                    ),
                );
                check(
                    "projections::payback_period at a rate of zero",
                    format!(
                        "{:?}",
                        payback_period(&flows, Some(0.)).map(|p| p.is_some())
                    ),
                    format!("{:?}", Ok::<_, ()>(extra >= 0)),
                );
                check(
                    "projections::profitability_index",
                    format!(
                        "{:?}",
                        profitability_index(&flows, 0.).map(|p| sign(p - 1.))
                    ),
                    format!("{:?}", Ok::<_, ()>(extra)),
                );
                check(
                    "projections::irr",
                    format!(
                        "{:?}",
                        irr(&flows).map(|r| if r.abs() < 1e-12 { 0 } else { sign(r) })
                    ),
                    format!("{:?}", Ok::<_, ()>(extra)),
                );
                let plan = CohortPlan {
                    acquisition_period: 0,
                    initial_customers: people as f64,
                    cac_per_customer: kr(3 * parts[0] - extra),
                    revenue_per_active: kr(2 * parts[0]),
                    variable_cost_rate: 0.5,
                    retention_cost_per_active: 0.,
                    revenue_growth_rate: 0.,
                    survival: SurvivalModel::ConstantRetention(1.),
                };
                check(
                    "projections::project_cohorts",
                    format!(
                        "{:?}",
                        project_cohorts(std::slice::from_ref(&plan), &ProjectionConfig::new(2, 0.))
                            .map(|r| (
                                sign(r.total_free_cash_flow),
                                sign(r.periods[2].cumulative_cash_flow)
                            ))
                    ),
                    format!("{:?}", Ok::<_, ()>((extra, extra))),
                );
                check(
                    "projections::unit_economics",
                    format!(
                        "{:?}",
                        unit_economics(&plan, 2, 0., 1).map(|r| (
                            sign(r.net_ltv),
                            r.cac_payback_periods_undiscounted.is_some(),
                            r.cac_payback_periods_discounted.is_some()
                        ))
                    ),
                    format!("{:?}", Ok::<_, ()>((extra, extra >= 0, extra >= 0))),
                );
            }
            {
                use marketing::clv_extended::*;
                let spec = GrowingMarginSpec {
                    initial_margin: kr(parts[0]),
                    retention: 1.,
                    growth_rate: 0.,
                    discount_rate: 0.,
                    retention_cost: 0.,
                    acquisition_cost: kr(3 * parts[0] - extra),
                    timing: Timing::BeginningOfPeriod,
                    horizon: Some(3),
                };
                check(
                    "clv_extended::growing_margin_clv",
                    format!("{:?}", growing_margin_clv(&spec).map(|r| sign(r.net_clv))),
                    format!("{:?}", Ok::<_, ()>(extra)),
                );
                check(
                    "clv_extended::clv_elasticities",
                    format!(
                        "{:?}",
                        clv_elasticities(&spec)
                            .map(|r| (sign(r.net_clv), sign(r.margin_elasticity)))
                            .ok()
                    ),
                    format!("{:?}", (extra != 0).then_some((extra, extra))),
                );
                let periods: Vec<PeriodSpec> = parts
                    .iter()
                    .map(|&v| PeriodSpec {
                        margin: kr(v),
                        retention: 1.,
                        retention_cost: 0.,
                        discount_rate: 0.,
                    })
                    .collect();
                check(
                    "clv_extended::schedule_clv",
                    format!(
                        "{:?}",
                        schedule_clv(
                            &periods,
                            kr(total - extra),
                            Timing::BeginningOfPeriod,
                            TerminalRule::None
                        )
                        .map(|r| sign(r.net_clv))
                    ),
                    format!("{:?}", Ok::<_, ()>(extra)),
                );
            }
            {
                use marketing::markov::*;
                let cohorts: Vec<CohortAcquisition> = parts
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| CohortAcquisition {
                        period: i,
                        count: people as f64,
                        acquisition_cost: kr(if i == 0 { total - extra } else { 0 }),
                        value: CohortValue::DirectClv(kr(v)),
                    })
                    .collect();
                check(
                    "markov::customer_equity",
                    format!(
                        "{:?}",
                        customer_equity(&cohorts, 0., None).map(|r| (
                            sign(r.total_equity),
                            r.elasticities.clv_elasticity.map(sign)
                        ))
                    ),
                    format!("{:?}", Ok::<_, ()>((extra, (extra != 0).then_some(extra)))),
                );
            }
            {
                use marketing::customer_equity::return_on_marketing;
                check(
                    "customer_equity::return_on_marketing",
                    format!(
                        "{:?}",
                        return_on_marketing(
                            kr(parts[0]),
                            kr(parts[0] + parts[1] + extra),
                            kr(parts[1])
                        )
                        .map(|r| (sign(r.net_value_created), sign(r.romi)))
                    ),
                    format!("{:?}", Ok::<_, ()>((extra, extra))),
                );
            }
            {
                use marketing::costing::*;
                let cases: Vec<TdabcCase> = parts
                    .iter()
                    .map(|&v| TdabcCase {
                        base_time: kr(v),
                        driver_counts: &[],
                    })
                    .collect();
                check(
                    "costing::tdabc_pool",
                    format!(
                        "{:?}",
                        tdabc_pool(&TdabcPoolInput {
                            supplied_cost: 100.,
                            practical_capacity: kr(total + extra),
                            driver_unit_times: &[],
                            cases: &cases
                        })
                        .map(|r| (
                            sign(r.unused_capacity),
                            sign(r.unused_capacity_cost),
                            r.over_capacity
                        ))
                    ),
                    format!("{:?}", Ok::<_, ()>((extra, extra, extra < 0))),
                );
            }
            {
                use marketing::experiment::*;
                // Both arms sell the same, or one customer pays a cent more.
                let own: Vec<f64> = parts.iter().map(|&v| kr(v)).collect();
                let mut other = own.clone();
                other.rotate_left(1);
                other[0] = kr(parts[1] + extra);
                let spend = vec![1.; n];
                check(
                    "experiment::incremental_roas",
                    format!(
                        "{:?}",
                        incremental_roas(&IncrementalRoasInput {
                            control_outcomes: &own,
                            control_spend: &vec![0.; n],
                            treatment_outcomes: &other,
                            treatment_spend: &spend,
                            contribution_margin: None
                        })
                        .map(|r| (
                            sign(r.incremental_outcome),
                            sign(r.iroas),
                            r.break_even_margin.is_some()
                        ))
                    ),
                    format!("{:?}", Ok::<_, ()>((extra, extra, extra > 0))),
                );
            }
            {
                use marketing::pricing::*;
                check(
                    "pricing::gabor_granger",
                    format!(
                        "{:?}",
                        gabor_granger(
                            &[kr(parts[0]), kr(parts[0] + 100)],
                            &[0., 0.7],
                            Some(kr(parts[0] + 100 - extra))
                        )
                        .map(|r| r.points[1].expected_profit.map(sign))
                    ),
                    format!("{:?}", Ok::<_, ()>(Some(extra))),
                );
                check(
                    "pricing::evaluate_bid_grid",
                    format!(
                        "{:?}",
                        evaluate_bid_grid(&BidGridInput {
                            base_logit: 1.,
                            price_slope: -1e-3,
                            unit_cost: kr(parts[0] + 100 - extra),
                            quantity: 3.,
                            candidate_prices: &[kr(parts[0] + 100)]
                        })
                        .map(|r| (sign(r[0].unit_margin), sign(r[0].expected_contribution)))
                    ),
                    format!("{:?}", Ok::<_, ()>((extra, extra))),
                );
            }
            {
                use marketing::decision::*;
                let r = prior_analysis(&DecisionProblem {
                    priors: vec![1.],
                    payoffs: vec![vec![kr(parts[0] + extra)], vec![kr(parts[0])]],
                });
                check(
                    "decision::prior_analysis",
                    format!("{:?}", r.map(|r| r.optimal_action)),
                    format!("{:?}", Ok::<_, ()>(usize::from(extra < 0))),
                );
            }
            {
                use marketing::targeting::*;
                let r = budgeted_uplift_knapsack(&UpliftKnapsackInput {
                    uplifts: &[kr(extra)],
                    costs: &[1],
                    budget: 1,
                });
                check(
                    "targeting::budgeted_uplift_knapsack",
                    format!("{:?}", r.map(|r| r.selected)),
                    format!("{:?}", Ok::<_, ()>(vec![extra > 0])),
                );
            }
        }
    });
    failures.none();
}

/// A result that can be saved, or copied where the crate is built without that feature.
trait Saved: Debug + Sized {
    fn read_back(&self) -> Self;
}

#[cfg(feature = "serde")]
impl<T: Debug + serde::Serialize + serde::de::DeserializeOwned> Saved for T {
    fn read_back(&self) -> Self {
        serde_json::from_str(&serde_json::to_string(self).unwrap()).unwrap()
    }
}

#[cfg(not(feature = "serde"))]
impl<T: Debug + Clone> Saved for T {
    fn read_back(&self) -> Self {
        self.clone()
    }
}

/// A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.
// checks allocation::ChannelSpec::validate allocation::ResponseCurve::derivative
// checks allocation::ResponseCurve::elasticity allocation::ResponseCurve::evaluate
// checks allocation::ResponseCurve::validate allocation::calibrate_exponential allocation::optimize_profit
// checks bass::BassFit::forecast bass::BassFit::forecast_next bass::BassParams::cumulative
// checks bass::BassParams::cumulative_at_peak bass::BassParams::incremental bass::BassParams::peak_rate
// checks bass::BassParams::peak_time bass::BassParams::rate bass::fit changepoint::PeltResult::fitted_means
// checks changepoint::PeltResult::mean_jumps changepoint::PeltResult::residuals
// checks changepoint::PeltResult::rms_residual changepoint::PeltResult::series_len changepoint::pelt_segment
// checks clustering::StandardizedData::transform clustering::classify_nearest_centroid clustering::cut_tree
// checks clustering::kmeans clustering::mean_silhouette clustering::standardize clustering::ward_linkage
// checks conjoint::ConjointFit::pooled_utility conjoint::ConjointFit::respondent_utilities
// checks conjoint::RespondentPartWorths::utility conjoint::fit_conjoint conjoint::optimize_product
// checks conjoint::simulate_shares customer_equity::CeilingCurve::calibrate
// checks customer_equity::CeilingCurve::derivative customer_equity::CeilingCurve::probability
// checks customer_equity::CeilingCurve::spend_for_probability customer_equity::CeilingCurve::validate
// checks customer_equity::optimal_acquisition_spend
// checks discrete_choice::ConditionalLogitFit::marginal_wtp
// checks discrete_choice::ConditionalLogitFit::predict_shares
// checks discrete_choice::ConditionalLogitFit::predict_task_probabilities
// checks discrete_choice::fit_conditional_logit funnel::CompetingRisksResult::cif_at
// checks funnel::CompetingRisksResult::overall_survival_at funnel::KaplanMeierResult::cumulative_hazard_at
// checks funnel::KaplanMeierResult::rmst funnel::KaplanMeierResult::survival_at funnel::competing_risks_cif
// checks funnel::kaplan_meier
// checks logistic::classify
// checks logistic::firth_profile_lr logistic::fit_firth logistic::prepare
// checks markov::TransitionMatrix::absorbing_states markov::TransitionMatrix::entries
// checks markov::TransitionMatrix::get markov::TransitionMatrix::row markov::TransitionMatrix::states
// checks markov::TransitionMatrix::validate markov::clv_infinite markov::estimate_transition_matrix
// checks markov::stationary_distribution measure::EfaResult::factor_scores measure::exploratory_factor_analysis
// checks measure::factor_scores panel::PooledOlsEstimate::intercept
// checks panel::PooledOlsEstimate::slope_clustered_covariance panel::PooledOlsEstimate::slope_covariance
// checks panel::PooledOlsEstimate::slopes panel::RandomEffectsEstimate::intercept
// checks panel::RandomEffectsEstimate::slope_clustered_covariance
// checks panel::RandomEffectsEstimate::slope_covariance panel::RandomEffectsEstimate::slopes
// checks panel::fixed_effects panel::hausman_test panel::pooled_ols panel::random_effects
// checks positioning::PreferenceMap::predict_positions positioning::PreferenceVector::predict
// checks positioning::fit_preference_vectors pricing::BidResponseFit::expected_contribution
// checks pricing::BidResponseFit::optimal_bid pricing::BidResponseFit::predict_win_probabilities
// checks pricing::BidResponseFit::win_probability pricing::ConstantElasticityFit::optimal_price
// checks pricing::ConstantElasticityFit::predict_quantity pricing::CrossPriceElasticity::elasticity
// checks pricing::CrossPriceElasticity::own_elasticities pricing::LinearCrossDemandFit::predict_quantities
// checks pricing::LinearDemandFit::point_elasticity pricing::LinearDemandFit::predict_quantity
// checks pricing::LinearDemandFit::profit_maximizing_price pricing::LinearDemandFit::revenue_maximizing_price
// checks pricing::constant_elasticity_fit pricing::cross_price_elasticity pricing::fit_bid_response
// checks pricing::linear_cross_demand_fit pricing::linear_demand_fit reach::MciFit::elasticities_at
// checks reach::MciFit::predict reach::fit_mci recommend::ItemSimilarityMatrix::common_count
// checks recommend::ItemSimilarityMatrix::get recommend::ItemSimilarityMatrix::row
// checks recommend::item_similarity_matrix recommend::score_items_for_user
// checks stockout::AvailabilityMnlFit::predict_regime_shares stockout::AvailabilityMnlFit::predict_shares
// checks stockout::AvailabilityMnlFit::single_stockout_impacts
// checks stockout::LatentStockoutFit::predict_period_demand stockout::fit_availability_mnl
// checks stockout::fit_latent_stockout targeting::CartTree::predict_probabilities
// checks targeting::fit_classification_tree tracking::compare_nps_waves tracking::nps_from_counts
// checks tracking::nps_from_scores
// checks bgcnbdk::BgCnbdKFit::expected_purchases bgcnbdk::BgCnbdKFit::expected_purchases_if_active
// checks bgcnbdk::BgCnbdKFit::log_likelihood_on bgcnbdk::BgCnbdKFit::p_alive bgcnbdk::fit
// checks clv_prep::BgBbResult::to_bgbb_histories clv_prep::BgBbResult::to_gamma_gamma_histories
// checks clv_prep::CbsSplitSummary::to_bgcnbdk_histories clv_prep::CbsSplitSummary::to_bgnbd_histories
// checks clv_prep::CbsSplitSummary::to_gamma_gamma_histories clv_prep::CbsSplitSummary::to_pareto_nbd_histories
// checks clv_prep::CbsSummary::to_bgcnbdk_histories clv_prep::CbsSummary::to_bgnbd_histories
// checks clv_prep::CbsSummary::to_gamma_gamma_histories clv_prep::CbsSummary::to_pareto_nbd_histories
// checks clv_prep::RfmInputs::score clv_prep::RfmInputs::to_columns clv_prep::SbgCohort::cohort_size
// checks clv_prep::SbgCohort::fit clv_prep::SbgCohort::observed_periods clv_prep::SbgCohort::retention_rates
// checks clv_prep::SbgCohort::survival_rates clv_prep::prepare_bgbb_summaries clv_prep::prepare_cbs
// checks clv_prep::prepare_cbs_split clv_prep::prepare_rfm_inputs clv_prep::prepare_sbg_cohort
// checks rfm::RfmScore::segment rfm::RfmScore::total rfm::scores sbg::MeanPolarizationFit::duration_probability
// checks sbg::MeanPolarizationFit::expected_lifetime sbg::MeanPolarizationFit::retention
// checks sbg::MeanPolarizationFit::survival sbg::fit_mean_polarization
#[test]
fn results_read_back() {
    let failures = Failures::default();
    generated(100, 5_000, |g| {
        fn same<T: Saved, E>(
            failures: &Failures,
            name: &str,
            value: Result<T, E>,
            tell: impl Fn(&T) -> String,
        ) {
            if let Ok(first) = value {
                failures.line(name, || super::ranges::outside(&first));
                failures.line(name, || {
                    let tell = |v: &T| format!("{v:?} {}", tell(v));
                    let (a, b) = (tell(&first), tell(&first.read_back()));
                    (a != b).then(|| format!("{a} BUT {b}"))
                });
            }
        }
        let n = 6 + g.n(10) as usize;
        let list = |g: &mut Draw, n: usize, low: i64, span: u32| -> Vec<f64> {
            cents(g, n, low, span)
                .iter()
                .map(|&v| v as f64 / 100.)
                .collect()
        };
        let (a, b, y) = (list(g, n, 1, 900), list(g, n, 1, 900), list(g, n, 1, 900));
        let x: Vec<Vec<f64>> = a.iter().zip(&b).map(|(&a, &b)| vec![a, b]).collect();
        let at = g.amount() / 100.;
        {
            use marketing::allocation::*;
            same(
                &failures,
                "allocation::ResponseCurve",
                calibrate_exponential(1., at, 5., 9.),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.validate(),
                            v.evaluate(3.),
                            v.derivative(3.),
                            v.elasticity(3.)
                        )
                    )
                },
            );
            same(
                &failures,
                "allocation::ChannelSpec",
                Ok::<_, ()>(ChannelSpec {
                    curve: ResponseCurve::Hill {
                        max: 9.,
                        half_saturation: at,
                        shape: 1.5,
                    },
                    unit_cost: 0.1,
                    unit_margin: 0.7,
                    min_effort: 0.,
                    max_effort: None,
                }),
                |v| {
                    format!(
                        "{:?}",
                        (v.validate(), optimize_profit(std::slice::from_ref(v)))
                    )
                },
            );
        }
        {
            use marketing::changepoint::*;
            same(
                &failures,
                "changepoint::PeltResult",
                pelt_segment(&PeltInput {
                    series: &y,
                    cost: PeltCost::QuadraticMean,
                    penalty: at,
                    min_segment_len: 1,
                }),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.series_len(),
                            v.fitted_means(),
                            v.residuals(&y),
                            v.rms_residual(&y),
                            v.mean_jumps()
                        )
                    )
                },
            );
        }
        {
            use marketing::clustering::*;
            same(
                &failures,
                "clustering::StandardizedData",
                standardize(&x),
                |v| format!("{:?}", v.transform(&x)),
            );
            same(&failures, "clustering::MergeStep", ward_linkage(&x), |v| {
                format!("{:?}", cut_tree(v, n, 2))
            });
            same(
                &failures,
                "clustering::KMeansResult",
                kmeans(&x, &KMeansConfig::new(2)),
                |v| {
                    format!(
                        "{:?}",
                        (
                            classify_nearest_centroid(&x, &v.centroids),
                            mean_silhouette(&x, &v.labels)
                        )
                    )
                },
            );
        }
        {
            use marketing::clv_prep::*;
            use marketing::rfm::Scoring;
            let rows: Vec<Transaction> = (0..3 * n)
                .map(|_| Transaction::new(u64::from(g.n(5)), i64::from(g.n(90)), g.amount()))
                .collect();
            let config = CbsConfig::new(70, TimeUnit::Weeks).unwrap();
            same(
                &failures,
                "clv_prep::CbsSummary",
                prepare_cbs(&rows, &config),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.to_bgnbd_histories(),
                            v.to_pareto_nbd_histories(),
                            v.to_bgcnbdk_histories(),
                            v.to_gamma_gamma_histories()
                        )
                    )
                },
            );
            same(
                &failures,
                "clv_prep::CbsSplitSummary",
                prepare_cbs_split(&rows, &config.with_holdout_end(95)),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.to_bgnbd_histories(),
                            v.to_pareto_nbd_histories(),
                            v.to_bgcnbdk_histories(),
                            v.to_gamma_gamma_histories()
                        )
                    )
                },
            );
            same(
                &failures,
                "clv_prep::RfmInputs",
                prepare_rfm_inputs(&rows, &RfmConfig::new(100)),
                |v| format!("{:?}", (v.to_columns(), v.score(3, Scoring::Nested))),
            );
            same(
                &failures,
                "clv_prep::BgBbResult",
                prepare_bgbb_summaries(&rows, &BgBbConfig::uniform(0, 15, 6).unwrap()),
                |v| {
                    format!(
                        "{:?}",
                        (v.to_bgbb_histories(), v.to_gamma_gamma_histories())
                    )
                },
            );
            let rows: Vec<Subscription> = (0..n)
                .map(|i| {
                    Subscription::new(
                        i as i64,
                        (i % 3 > 0).then(|| i as i64 + 20 + i64::from(g.n(200))),
                    )
                    .unwrap()
                })
                .collect();
            same(
                &failures,
                "clv_prep::SbgCohort",
                prepare_sbg_cohort(&rows, 150, 30.),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.cohort_size(),
                            v.observed_periods(),
                            v.survival_rates(),
                            v.retention_rates(),
                            v.fit()
                        )
                    )
                },
            );
        }
        {
            use marketing::conjoint::*;
            let profiles = [[0, 0], [0, 1], [1, 0], [1, 1], [0, 0], [1, 1]];
            same(
                &failures,
                "conjoint::ConjointFit",
                fit_conjoint(&[2, 2], &profiles, &[&y[..6], &a[..6]], 0.),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.pooled_utility(&[1, 0]),
                            v.respondent_utilities(&[1, 0]),
                            v.respondents[0].utility(&[0, 1]),
                            simulate_shares(
                                v,
                                &profiles[..4],
                                ShareRule::FirstChoice,
                                None,
                                None,
                                None
                            ),
                            optimize_product(
                                v,
                                &profiles[..1],
                                ShareRule::Btl,
                                &ProductObjective::MarketShare,
                                None,
                                &OptimizeOptions::default()
                            )
                        )
                    )
                },
            );
        }
        {
            use marketing::markov::*;
            let counts: Vec<Vec<u64>> = (0..3)
                .map(|_| (0..3).map(|_| u64::from(g.n(9))).collect())
                .collect();
            same(
                &failures,
                "markov::TransitionMatrix",
                estimate_transition_matrix(&counts),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.validate(),
                            v.states(),
                            v.entries(),
                            v.get(1, 2),
                            v.row(1),
                            v.absorbing_states(),
                            stationary_distribution(v),
                            clv_infinite(v, &a[..3], 0.1, Timing::EndOfPeriod)
                        )
                    )
                },
            );
        }
        {
            use marketing::customer_equity::*;
            same(
                &failures,
                "customer_equity::CeilingCurve",
                CeilingCurve::calibrate(0.9, at, 0.3),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.validate(),
                            v.probability(at),
                            v.derivative(at),
                            v.spend_for_probability(0.31),
                            optimal_acquisition_spend(v, 100.)
                        )
                    )
                },
            );
        }
        {
            use marketing::discrete_choice::*;
            let tasks: Vec<ChoiceTask> = (0..n / 2)
                .map(|t| ChoiceTask {
                    alternatives: x[2 * t..2 * t + 2]
                        .iter()
                        .map(|r| ChoiceAlternative {
                            features: r.clone(),
                            chosen_count: f64::from(1 + g.n(9)),
                        })
                        .collect(),
                })
                .collect();
            same(
                &failures,
                "discrete_choice::ConditionalLogitFit",
                fit_conditional_logit(&tasks),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.predict_shares(&[&x[0], &x[1]]),
                            v.marginal_wtp(WtpIndices {
                                feature_index: 0,
                                price_index: 1
                            }),
                            v.predict_task_probabilities(&tasks[0])
                        )
                    )
                },
            );
        }
        {
            use marketing::funnel::*;
            let rows: Vec<SurvivalObs> = y
                .iter()
                .map(|&t| SurvivalObs::new(t, g.n(2) == 0))
                .collect();
            same(
                &failures,
                "funnel::KaplanMeierResult",
                kaplan_meier(&rows, 0.9),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.survival_at(y[0]),
                            v.cumulative_hazard_at(y[0]),
                            v.rmst(y[0])
                        )
                    )
                },
            );
            let rows: Vec<CompetingRiskObs> = y
                .iter()
                .map(|&time| CompetingRiskObs {
                    time,
                    cause: [None, Some(0), Some(1)][g.n(3) as usize],
                })
                .collect();
            same(
                &failures,
                "funnel::CompetingRisksResult",
                competing_risks_cif(&CompetingRisksInput {
                    observations: &rows,
                    n_causes: 2,
                }),
                |v| format!("{:?}", (v.cif_at(1, y[0]), v.overall_survival_at(y[0]))),
            );
        }
        {
            use marketing::logistic::*;
            let columns: Vec<Vec<Option<f64>>> = [&a, &b]
                .iter()
                .map(|c| c.iter().map(|&v| Some(v)).collect())
                .collect();
            let columns = [
                Column {
                    name: "a",
                    data: Data::Numeric(&columns[0]),
                },
                Column {
                    name: "b",
                    data: Data::Numeric(&columns[1]),
                },
            ];
            let yes: Vec<_> = (0..n).map(|_| Some(g.n(2) == 0)).collect();
            if let Ok(ready) = prepare(&columns, &yes) {
                same(&failures, "logistic::FirthFit", fit_firth(&ready), |v| {
                    format!(
                        "{:?}",
                        (
                            firth_profile_lr(&ready, v, 1),
                            classify(&v.predictions, 0.5)
                        )
                    )
                });
            }
        }
        {
            use marketing::measure::*;
            same(
                &failures,
                "measure::EfaResult",
                exploratory_factor_analysis(
                    &x,
                    &EfaConfig::new(1, ExtractionMethod::PrincipalComponents, Rotation::Varimax),
                ),
                |v| format!("{:?}", (v.factor_scores(&x), factor_scores(v, &x))),
            );
            use marketing::positioning::*;
            same(
                &failures,
                "positioning::PreferenceMap",
                fit_preference_vectors(&x, &[&y]),
                |v| {
                    format!(
                        "{:?}",
                        (v.predict_positions(&x), v.vectors[0].predict(&x[0]))
                    )
                },
            );
        }
        {
            use marketing::panel::*;
            let rows: Vec<(usize, f64, Vec<f64>)> =
                (0..n).map(|i| (i % 3, y[i], vec![a[i]])).collect();
            let data = PanelData::from_tuples(&rows).unwrap();
            same(
                &failures,
                "panel::PooledOlsEstimate",
                pooled_ols(&data),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.intercept(),
                            v.slopes(),
                            v.slope_covariance(),
                            v.slope_clustered_covariance()
                        )
                    )
                },
            );
            let random = random_effects(&data);
            if let Ok(random) = &random {
                same(
                    &failures,
                    "panel::FixedEffectsEstimate",
                    fixed_effects(&data),
                    |v| format!("{:?}", hausman_test(v, &random.read_back())),
                );
            }
            same(&failures, "panel::RandomEffectsEstimate", random, |v| {
                format!(
                    "{:?}",
                    (
                        v.intercept(),
                        v.slopes(),
                        v.slope_covariance(),
                        v.slope_clustered_covariance()
                    )
                )
            });
        }
        {
            use marketing::pricing::*;
            same(
                &failures,
                "pricing::LinearDemandFit",
                linear_demand_fit(&a, &y),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.predict_quantity(at),
                            v.point_elasticity(at),
                            v.revenue_maximizing_price(),
                            v.profit_maximizing_price(at)
                        )
                    )
                },
            );
            same(
                &failures,
                "pricing::ConstantElasticityFit",
                constant_elasticity_fit(&a, &y),
                |v| format!("{:?}", (v.predict_quantity(at), v.optimal_price(at))),
            );
            same(
                &failures,
                "pricing::CrossPriceElasticity",
                cross_price_elasticity(&x, &x),
                |v| format!("{:?}", (v.own_elasticities(), v.elasticity(0, 1))),
            );
            let (refs, sold) = ([&a[..], &b[..]], [&y[..], &a[..]]);
            same(
                &failures,
                "pricing::LinearCrossDemandFit",
                linear_cross_demand_fit(&CrossDemandInput {
                    prices: &refs,
                    quantities: &sold,
                }),
                |v| format!("{:?}", v.predict_quantities(&x[0])),
            );
            let won: Vec<bool> = (0..n).map(|_| g.n(2) == 0).collect();
            same(
                &failures,
                "pricing::BidResponseFit",
                fit_bid_response(&BidResponseFitInput {
                    prices: &a,
                    covariates: &[],
                    won: &won,
                }),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.win_probability(at, &[]),
                            v.expected_contribution(&BidQuote {
                                price: at,
                                unit_cost: 0.1,
                                quantity: 2.,
                                covariates: &[]
                            }),
                            v.optimal_bid(&BidDeal {
                                unit_cost: at,
                                quantity: 2.,
                                covariates: &[]
                            }),
                            v.predict_win_probabilities(&a, &[])
                        )
                    )
                },
            );
        }
        {
            use marketing::reach::*;
            let periods: Vec<MciPeriod> = (0..n)
                .map(|i| {
                    let s = a[i] / (a[i] + b[i]);
                    MciPeriod::new(vec![s, 1. - s], vec![vec![y[i]], vec![b[i]]])
                })
                .collect();
            same(&failures, "reach::MciFit", fit_mci(&periods), |v| {
                format!(
                    "{:?}",
                    (v.predict(&[[at], [1.]]), v.elasticities_at(&[0.3, 0.7]))
                )
            });
        }
        {
            use marketing::recommend::*;
            let stars: Vec<Vec<(ItemId, f64)>> = (0..n)
                .map(|i| {
                    (0..3)
                        .filter(|j| (i + j) % 4 > 0)
                        .map(|j| (j as ItemId, f64::from(1 + g.n(5))))
                        .collect()
                })
                .collect();
            same(
                &failures,
                "recommend::ItemSimilarityMatrix",
                item_similarity_matrix(&stars, 3, SimilarityMetric::AdjustedCosine, 1.),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.get(0, 1),
                            v.common_count(0, 1),
                            v.row(1),
                            score_items_for_user(&stars[1], v, 2, false)
                        )
                    )
                },
            );
        }
        {
            use marketing::stockout::*;
            let rows: Vec<AvailabilityRegime> = (0..3)
                .map(|i| AvailabilityRegime {
                    available: vec![true, i != 1],
                    sales: vec![
                        f64::from(1 + g.n(50)),
                        if i == 1 { 0. } else { f64::from(1 + g.n(50)) },
                    ],
                    outside_sales: f64::from(1 + g.n(50)),
                })
                .collect();
            same(
                &failures,
                "stockout::AvailabilityMnlFit",
                fit_availability_mnl(&rows),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.predict_shares(&[true, false]),
                            v.predict_regime_shares(&rows),
                            v.single_stockout_impacts()
                        )
                    )
                },
            );
            let rows: Vec<LatentStockoutPeriod> = (0..n)
                .map(|i| LatentStockoutPeriod {
                    arrivals: 9,
                    focal_stock: 2 + i % 3,
                    focal_sales: 1 + g.n(2) as usize,
                    substitute_sales: g.n(4) as usize,
                })
                .collect();
            same(
                &failures,
                "stockout::LatentStockoutFit",
                fit_latent_stockout(&rows),
                |v| format!("{:?}", v.predict_period_demand(&rows)),
            );
        }
        {
            use marketing::rfm::{Scoring, scores};
            same(
                &failures,
                "rfm::RfmScore",
                scores(&a, &b, &y, 3, Scoring::Independent),
                |v| {
                    format!(
                        "{:?}",
                        v.iter()
                            .map(|s| (s.total(), s.segment()))
                            .collect::<Vec<_>>()
                    )
                },
            );
            let left: Vec<u64> = (0..4).map(|t| 400 - 90 * t - u64::from(g.n(60))).collect();
            same(
                &failures,
                "sbg::MeanPolarizationFit",
                marketing::sbg::fit_mean_polarization(&left),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.duration_probability(2),
                            v.expected_lifetime(),
                            v.retention(2),
                            v.survival(3)
                        )
                    )
                },
            );
        }
        {
            use marketing::targeting::*;
            let rows: Vec<&[f64]> = x.iter().map(|r| &r[..]).collect();
            let yes: Vec<bool> = (0..n).map(|_| g.n(2) == 0).collect();
            same(
                &failures,
                "targeting::ClassificationTree",
                fit_classification_tree(&rows, &yes, &CartConfig::default()),
                |v| format!("{:?}", v.predict_probabilities(&rows)),
            );
            use marketing::tracking::*;
            let marks: Vec<u8> = (0..n).map(|_| g.n(11) as u8).collect();
            let other = nps_from_counts(3., 2., 4., 0.9).unwrap();
            same(
                &failures,
                "tracking::NpsSummary",
                nps_from_scores(&marks, Some(&a), 0.9),
                |v| format!("{:?}", compare_nps_waves(v, &other, 0.1, 0.2, 0.9)),
            );
        }
        {
            use marketing::bass::*;
            same(&failures, "bass::BassFit", fit(&y), |v| {
                format!(
                    "{:?}",
                    (
                        v.forecast(2, 3),
                        v.forecast_next(3),
                        v.params.cumulative(at),
                        v.params.rate(at),
                        v.params.incremental(2),
                        v.params.peak_time(),
                        v.params.peak_rate(),
                        v.params.cumulative_at_peak()
                    )
                )
            });
            use marketing::bgcnbdk;
            let rows: Vec<_> = (0..n)
                .map(|i| {
                    bgcnbdk::CustomerHistory::new(
                        i as u32 % 4,
                        if i % 4 == 0 { 0. } else { a[i] },
                        a[i] + b[i],
                    )
                    .unwrap()
                })
                .collect();
            same(
                &failures,
                "bgcnbdk::BgCnbdKFit",
                bgcnbdk::fit(&rows, 2),
                |v| {
                    format!(
                        "{:?}",
                        (
                            v.p_alive(2, 3., 9.),
                            v.expected_purchases(2, 3., 9., at),
                            v.expected_purchases_if_active(2, 3., 9., at),
                            v.log_likelihood_on(&rows)
                        )
                    )
                },
            );
        }
    });
    failures.none();
}
