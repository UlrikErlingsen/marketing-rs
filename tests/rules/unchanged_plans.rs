// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::unchanged::*;
use super::*;

/// Geo tests and staggered starts.
fn tests<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::changepoint::*;
    use marketing::experiment::*;
    use marketing::geo_experiment::*;
    let mut all = vec![];
    let (before, after) = (3 + g.n(10) as usize, 1 + g.n(4) as usize);
    let weeks = before + after;
    let season = cents(g, weeks, 0, 300);
    let level = |g: &mut Draw| -> Vec<i64> {
        let own = i64::from(g.n(500)) + 200;
        (0..weeks)
            .map(|t| own + season[t] + i64::from(g.n(60)))
            .collect()
    };
    {
        let (a, b) = (level(g), level(g));
        let cost = 100 + i64::from(g.n(500));
        all.push(subject(
            "geo_experiment::time_based_regression",
            1,
            "sdb",
            move |c| {
                let side = |v: &[i64]| -> Vec<f64> { v.iter().map(|&v| c.m(v)).collect() };
                Answer::shown(
                    time_based_regression(&TimeBasedRegressionInput {
                        pre_control: &side(&a[..before]),
                        pre_treated: &side(&b[..before]),
                        post_control: &side(&a[before..]),
                        post_treated: &side(&b[before..]),
                        confidence_level: 0.9,
                        incremental_cost: Some(c.d(cost)),
                    })
                    .map(|r| {
                        (
                            ("slope", r.slope),
                            ("effects", r.pointwise_effects),
                            ("scale", r.cumulative_scale),
                            ("r2", r.pre_r_squared),
                            ("steps", r.cumulative_trajectory),
                            ("sd", r.residual_std),
                        )
                    }),
                )
            },
        ));
    }
    {
        let donors = 1 + g.n(6) as usize;
        let mut rows: Vec<Vec<i64>> = (0..donors).map(|_| level(g)).collect();
        if g.n(3) == 0 && donors > 1 {
            rows[1] = rows[0].clone();
        }
        let treated = level(g);
        let split = move |c: &Change, rows: &[Vec<i64>]| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
            let whole: Vec<Vec<f64>> = rows
                .iter()
                .map(|r| r.iter().map(|&v| c.m(v)).collect())
                .collect();
            (
                whole.iter().map(|r| r[..before].to_vec()).collect(),
                whole.iter().map(|r| r[before..].to_vec()).collect(),
            )
        };
        fn slices(rows: &[Vec<f64>]) -> Vec<&[f64]> {
            rows.iter().map(|r| &r[..]).collect()
        }
        {
            let (rows, treated) = (rows.clone(), treated.clone());
            all.push(search(
                subject(
                    "geo_experiment::synthetic_control",
                    donors,
                    "osdb",
                    move |c| {
                        let (pre, post) = split(c, &c.rows(&rows));
                        let (tpre, tpost) = split(c, std::slice::from_ref(&treated));
                        Answer::shown(
                            synthetic_control(&SyntheticControlInput {
                                treated_pre: &tpre[0],
                                donors_pre: &slices(&pre),
                                predictor_weights: None,
                                treated_post: &tpost[0],
                                donors_post: &slices(&post),
                            })
                            .map(|r| (("effects", r.post_effects), ("rmse", r.pre_rmse))),
                        )
                    },
                ),
                1e-5,
            ));
        }
        {
            let (rows, treated) = (rows.clone(), treated.clone());
            all.push(search(
                subject(
                    "geo_experiment::augmented_synthetic_control",
                    donors,
                    "os",
                    move |c| {
                        let (pre, post) = split(c, &c.rows(&rows));
                        let (tpre, tpost) = split(c, std::slice::from_ref(&treated));
                        Answer::shown(
                            augmented_synthetic_control(&AugmentedScmInput {
                                treated_pre: &tpre[0],
                                donors_pre: &slices(&pre),
                                treated_post: &tpost[0],
                                donors_post: &slices(&post),
                                ridge_lambda: 50.,
                            })
                            .map(|r| (("effects", r.post_effects), ("rmse", r.pre_rmse_augmented))),
                        )
                    },
                ),
                1e-5,
            ));
        }
        all.push(search(
            subject("geo_experiment::synthetic_did", donors, "oib", move |c| {
                let whole: Vec<Vec<f64>> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| r.iter().map(|&v| c.m(v)).collect())
                    .collect();
                let treated: Vec<Vec<f64>> = [&treated]
                    .iter()
                    .map(|r| r.iter().map(|&v| c.m(v)).collect())
                    .collect();
                Answer::shown(
                    synthetic_did(&SdidInput {
                        control_outcomes: &slices(&whole),
                        treated_outcomes: &slices(&treated),
                        pre_periods: before,
                    })
                    .map(|r| {
                        (
                            ("estimate", r.estimate),
                            ("did", r.unweighted_did),
                            ("sigma", r.sigma_hat),
                            ("dynamic", r.dynamic_post_effects),
                        )
                    }),
                )
            }),
            1e-5,
        ));
    }
    {
        // Each unit is seen in all periods and starts in one of them or never.
        let (units, periods) = (4 + g.n(8) as usize, 3 + g.n(3) as usize);
        let start: Vec<Option<i64>> = (0..units)
            .map(|u| {
                if u == 0 {
                    None
                } else {
                    [None, Some(1), Some(2)][g.n(3) as usize]
                }
            })
            .collect();
        let n = units * periods;
        let y = cents(g, n, 0, 900);
        all.push(subject(
            "experiment::callaway_santanna_att",
            n,
            "osdb",
            move |c| {
                let rows: Vec<_> = c
                    .order
                    .iter()
                    .zip(c.col(&y))
                    .map(|(&i, outcome)| StaggeredObservation {
                        unit_id: (i / periods) as u64,
                        period: (i % periods) as i64,
                        outcome,
                        cohort: start[i / periods],
                    })
                    .collect();
                let r = [
                    StaggeredControlGroup::NeverTreated,
                    StaggeredControlGroup::NotYetTreated,
                ]
                .map(|group| {
                    callaway_santanna_att(&rows, group).map(|mut r| {
                        r.group_time_effects
                            .iter_mut()
                            .for_each(|e| (e.treated_change, e.control_change) = (e.att, 0.));
                        r
                    })
                });
                Answer::shown(Ok((r, sun_abraham_event_study(&rows))))
            },
        ));
    }
    {
        let n = 1 + g.n(30) as usize;
        let y = cents(g, n, 0, 900);
        let null = i64::from(g.n(900));
        all.push(subject(
            "experiment::msprt_normal_trajectory",
            1,
            "sdb",
            move |c| {
                let y: Vec<f64> = y.iter().map(|&v| c.m(v)).collect();
                let u = c.unit.size() * c.unit.size();
                let level = c.m(null);
                let one = msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
                    observations: &y,
                    null_mean: level,
                    variance: 40_000. * u,
                    mixing_variance: 900. * u,
                    alpha: 0.05,
                });
                let two = msprt_two_sample_trajectory(&MsprtTwoSampleInput {
                    control: &y[..n / 2 + 1],
                    treatment: &y[..n / 2 + 1],
                    null_diff: 0.,
                    variance: 40_000. * u,
                    mixing_variance: 900. * u,
                    alpha: 0.05,
                });
                let cs = normal_mixture_confidence_sequence(&NormalMixtureCsInput {
                    observations: &y,
                    sub_gaussian_scale: 200. * c.unit.size(),
                    rho: 9_000. * u,
                    alpha: 0.05,
                });
                let bounded = bounded_confidence_sequence(&BoundedCsInput {
                    observations: &y,
                    lower_bound: c.m(0),
                    upper_bound: c.m(900),
                    rho: 9_000. * u,
                    alpha: 0.05,
                });
                Answer::shown(one.map(|r| {
                    (
                        r.first_rejection_step,
                        r.final_p_value,
                        r.steps
                            .iter()
                            .map(|s| ("mean", s.sample_mean - level))
                            .collect::<Vec<_>>(),
                        ("low", r.final_ci_lower.max(-1e300) - level),
                        two.map(|t| (t.first_rejection_step, ("p", t.final_p_value))),
                        cs.map(|r| ("cs", r.final_ci_lower - level, r.final_ci_upper - level)),
                        bounded.map(|r| {
                            (
                                "bounded",
                                r.final_ci_lower - level,
                                r.final_ci_upper - level,
                            )
                        }),
                    )
                }))
            },
        ));
    }
    {
        let n = 2 + g.n(40) as usize;
        let mut y = cents(g, n, 0, 90);
        let jump = g.n(n as u32) as usize;
        y[jump..].iter_mut().for_each(|v| *v += 200);
        let penalty = 1 + i64::from(g.n(9_000));
        all.push(subject("changepoint::pelt_segment", 1, "ib", move |c| {
            let y: Vec<f64> = y.iter().map(|&v| c.m(v)).collect();
            let u = c.unit.size() * c.unit.size();
            let r = [
                (PeltCost::QuadraticMean, penalty as f64 * u + 0.37 * u, 1),
                (PeltCost::GaussianMeanVar, 6.1, 2),
            ]
            .map(|(cost, penalty, least)| {
                pelt_segment(&PeltInput {
                    series: &y,
                    cost,
                    penalty,
                    min_segment_len: least,
                })
                .map(|r| {
                    (
                        r.changepoints.clone(),
                        r.mean_jumps()
                            .iter()
                            .map(|j| ("jump", j.delta))
                            .collect::<Vec<_>>(),
                        r.segments
                            .iter()
                            .map(|s| ("variance", s.variance))
                            .collect::<Vec<_>>(),
                    )
                })
            });
            Answer::shown(Ok(r))
        }));
    }
    all
}

/// Money plans, budgets, costs and prices.
fn money<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::allocation::*;
    use marketing::attribution::*;
    use marketing::costing::*;
    use marketing::price_index::*;
    use marketing::projections::*;
    use marketing::{clv, clv_extended, cost_metrics, customer_equity, ets, markov, pricing, tsb};
    let mut all = vec![];
    {
        let n = 2 + g.n(10) as usize;
        let mut flows = cents(g, n, -300, 900);
        flows[0] = -1 - i64::from(g.n(1_500));
        let rate = f64::from(g.n(30)) / 100.;
        all.push(subject("projections::payback_period", 1, "db", move |c| {
            let v: Vec<f64> = flows.iter().map(|&v| c.d(v)).collect();
            Answer::shown(npv(&v, rate).map(|value| {
                (
                    value,
                    ("irr", irr(&v)),
                    ("pay", payback_period(&v, None)),
                    ("discounted", payback_period(&v, Some(rate))),
                    ("index", profitability_index(&v, rate)),
                    ("bracket", irr_in_bracket(&v, 0., 9.)),
                )
            }))
        }));
    }
    {
        let n = 1 + g.n(4) as usize;
        let horizon = 2 + g.n(6) as usize;
        let rows: Vec<[i64; 5]> = (0..n)
            .map(|_| {
                [
                    i64::from(g.n(horizon as u32)),
                    1 + i64::from(g.n(500)),
                    i64::from(g.n(9_000)),
                    i64::from(g.n(6_000)),
                    i64::from(g.n(500)),
                ]
            })
            .collect();
        let keep = f64::from(g.n(101)) / 100.;
        let tax = f64::from(g.n(40)) / 100.;
        let fixed = i64::from(g.n(90_000));
        all.push(subject(
            "projections::project_cohorts",
            n,
            "odb",
            move |c| {
                let plans: Vec<CohortPlan> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| CohortPlan {
                        acquisition_period: r[0] as usize,
                        initial_customers: r[1] as f64,
                        cac_per_customer: c.d(r[2]),
                        revenue_per_active: c.d(r[3]),
                        variable_cost_rate: 0.4,
                        retention_cost_per_active: c.d(r[4]),
                        revenue_growth_rate: 0.,
                        survival: SurvivalModel::ConstantRetention(keep),
                    })
                    .collect();
                let mut config = ProjectionConfig::new(horizon, 0.1);
                config.tax_rate = tax;
                config.fixed_overhead_per_period = c.d(fixed);
                Answer::shown(project_cohorts(&plans, &config))
            },
        ));
    }
    {
        let states = 2 + g.n(3) as usize;
        let counts: Vec<Vec<u64>> = (0..states)
            .map(|_| (0..states).map(|_| u64::from(g.n(20))).collect())
            .collect();
        let pay = cents(g, states, -300, 900);
        let n = 1 + g.n(4) as usize;
        let rows: Vec<[i64; 4]> = (0..n)
            .map(|_| {
                [
                    i64::from(g.n(4)),
                    i64::from(g.n(500)),
                    i64::from(g.n(500)),
                    i64::from(g.n(states as u32)),
                ]
            })
            .collect();
        all.push(subject(
            "markov::customer_equity_markov",
            n,
            "odb",
            move |c| {
                let pay: Vec<f64> = pay.iter().map(|&v| c.d(v)).collect();
                Answer::shown(markov::estimate_transition_matrix(&counts).map(|p| {
                    let cohorts: Vec<_> = c
                        .rows(&rows)
                        .iter()
                        .map(|r| markov::CohortAcquisition {
                            period: r[0] as usize,
                            count: r[1] as f64,
                            acquisition_cost: c.d(r[2]),
                            value: markov::CohortValue::State(r[3] as usize),
                        })
                        .collect();
                    markov::customer_equity_markov(
                        &p,
                        &pay,
                        0.1,
                        Some(6),
                        markov::Timing::EndOfPeriod,
                        &cohorts,
                    )
                    .map(|mut r| {
                        r.cohorts = c.back(&r.cohorts);
                        r
                    })
                }))
            },
        ));
        // The same customers with their states named in another order.
        let counts: Vec<Vec<u64>> = (0..states)
            .map(|_| (0..states).map(|_| u64::from(g.n(4))).collect())
            .collect();
        all.push(subject(
            "markov::stationary_distribution",
            states,
            "o",
            move |c| {
                let rows: Vec<Vec<u64>> = c
                    .order
                    .iter()
                    .map(|&i| c.order.iter().map(|&j| counts[i][j]).collect())
                    .collect();
                Answer::shown(markov::estimate_transition_matrix(&rows).map(|p| {
                    markov::stationary_distribution(&p).map(|r| {
                        (
                            ("share", c.back(&r.distribution)),
                            r.transient_count,
                            r.absorbing_states.len(),
                        )
                    })
                }))
            },
        ));
    }
    {
        let (margin, cost, paid) = (
            i64::from(g.n(900)),
            i64::from(g.n(90)),
            i64::from(g.n(2_000)),
        );
        let (keep, rate, growth) = (
            g.rate(),
            f64::from(g.n(20)) / 100.,
            f64::from(g.n(5)) / 100.,
        );
        let years = [None, Some(0), Some(1), Some(7)][g.n(4) as usize];
        all.push(subject(
            "clv_extended::clv_elasticities",
            1,
            "db",
            move |c| {
                let spec = clv_extended::GrowingMarginSpec {
                    initial_margin: c.d(margin),
                    retention: keep,
                    growth_rate: growth,
                    discount_rate: rate,
                    retention_cost: c.d(cost),
                    acquisition_cost: c.d(paid),
                    timing: clv_extended::Timing::EndOfPeriod,
                    horizon: years,
                };
                let periods = vec![
                    clv_extended::PeriodSpec {
                        margin: c.d(margin),
                        retention: keep,
                        retention_cost: c.d(cost),
                        discount_rate: rate
                    };
                    3
                ];
                Answer::shown(Ok((
                    clv_extended::growing_margin_clv(&spec),
                    clv_extended::clv_elasticities(&spec),
                    clv_extended::schedule_clv(
                        &periods,
                        c.d(paid),
                        clv_extended::Timing::BeginningOfPeriod,
                        clv_extended::TerminalRule::None,
                    ),
                    clv::constant_margin_value(c.d(margin), keep, rate).map(|v| ("constant", v)),
                )))
            },
        ));
    }
    {
        let curve = |g: &mut Draw| (i64::from(10 + g.n(80)), 1 + i64::from(g.n(9)));
        let (a, r) = (curve(g), curve(g));
        let (first, margin, budget) = (
            i64::from(g.n(90_000)),
            i64::from(g.n(90_000)),
            i64::from(g.n(9_000_000)),
        );
        let spends = [i64::from(g.n(9_000)), i64::from(g.n(9_000))];
        all.push(search(
            subject(
                "customer_equity::optimize_constrained_budget",
                1,
                "db",
                move |c| {
                    use customer_equity::*;
                    let curve = |(top, rate): (i64, i64)| {
                        CeilingCurve::new(top as f64 / 100., rate as f64 / 1_000. / c.unit.size())
                            .unwrap()
                    };
                    let spec = CustomerEquitySpec {
                        acquisition: curve(a),
                        retention: curve(r),
                        initial_margin: c.d(first),
                        recurring_margin: c.d(margin),
                        discount_rate: 0.1,
                        horizon: Horizon::Finite(5),
                        retention_cost_timing: RetentionCostTiming::IncurredOnRetained,
                    };
                    Answer::shown(Ok((
                        optimize_constrained_budget(&spec, 1_000., 200., c.d(budget))
                            .map(|r| (r.budget_binding, ("equity", r.total_customer_equity))),
                        optimize_unconstrained(&spec)
                            .map(|r| ("best", r.optimal_equity_per_prospect)),
                        evaluate_prospect_equity(&spec, c.d(spends[0]), c.d(spends[1])),
                        diagnose_allocation_imbalance(
                            &spec,
                            1_000.,
                            200.,
                            c.d(spends[0]),
                            c.d(spends[1]),
                        )
                        .map(|r| {
                            (
                                ("now", r.current_total_equity),
                                ("same", r.same_budget_optimal_equity),
                            )
                        }),
                        return_on_marketing(c.d(first), c.d(margin), c.d(spends[0])),
                    )))
                },
            ),
            1e-6,
        ));
    }
    {
        let n = 1 + g.n(4) as usize;
        let rows: Vec<[i64; 4]> = (0..n)
            .map(|_| {
                [
                    100 + i64::from(g.n(900)),
                    5 + i64::from(g.n(80)),
                    5 + i64::from(g.n(20)),
                    1 + i64::from(g.n(900)),
                ]
            })
            .collect();
        let budget = i64::from(g.n(40_000));
        all.push(search(
            subject("allocation::optimize_fixed_budget", n, "odb", move |c| {
                let channels: Vec<ChannelSpec> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| ChannelSpec {
                        curve: ResponseCurve::Hill {
                            max: r[0] as f64,
                            half_saturation: r[1] as f64,
                            shape: 1.,
                        },
                        unit_cost: c.d(r[2] * 10),
                        unit_margin: c.d(r[3]),
                        min_effort: 0.,
                        max_effort: Some(200.),
                    })
                    .collect();
                let r = [
                    optimize_profit(&channels),
                    optimize_fixed_budget(&channels, c.d(budget)),
                ];
                // Equal channels can share effort in any way when their curves are straight, which these are not.
                Answer::shown(Ok(r.map(|r| {
                    r.map(|r| {
                        (
                            (
                                "effort",
                                c.back(
                                    &r.efforts
                                        .iter()
                                        .map(|e| (e * 1e4).round() / 1e4)
                                        .collect::<Vec<_>>(),
                                ),
                            ),
                            ("profit", r.total_net_profit),
                            ("cost", r.total_cost),
                        )
                    })
                })))
            }),
            1e-4,
        ));
    }
    {
        let n = 1 + g.n(12) as usize;
        let times = cents(g, n, 0, 50);
        let counts: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![f64::from(g.n(5)), f64::from(g.n(3))])
            .collect();
        let capacity = 1 + i64::from(g.n(50 * n as u32));
        let supplied = i64::from(g.n(90_000));
        all.push(subject("costing::tdabc_pool", n, "odbwv", move |c| {
            let (times, counts) = (c.wcol(&times), c.rows(&counts));
            let cases: Vec<TdabcCase> = times
                .iter()
                .zip(&counts)
                .map(|(&base_time, d)| TdabcCase {
                    base_time,
                    driver_counts: d,
                })
                .collect();
            Answer::shown(
                tdabc_pool(&TdabcPoolInput {
                    supplied_cost: c.d(supplied),
                    practical_capacity: c.w(capacity),
                    driver_unit_times: &[c.w(3), c.w(7)],
                    cases: &cases,
                })
                .map(|mut r| {
                    r.cases = c.back(&r.cases);
                    r
                }),
            )
        }));
    }
    {
        let n = 1 + g.n(20) as usize;
        let rows: Vec<[Option<(i64, i64)>; 2]> = (0..n)
            .map(|_| {
                [0; 2].map(|_| (g.n(5) > 0).then(|| (1 + i64::from(g.n(900)), i64::from(g.n(90)))))
            })
            .collect();
        all.push(subject(
            "price_index::bilateral_indexes",
            n,
            "odbwv",
            move |c| {
                let at = |v: Option<(i64, i64)>| {
                    v.map(|(p, q)| PeriodObservation {
                        price: c.d(p),
                        quantity: c.w(q),
                    })
                };
                let rows: Vec<_> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| MatchedProduct {
                        base: at(r[0]),
                        current: at(r[1]),
                    })
                    .collect();
                Answer::shown(bilateral_indexes(&rows))
            },
        ));
    }
    {
        let n = 1 + g.n(20) as usize;
        let journeys: Vec<(Vec<ChannelId>, bool, i64, Vec<i64>)> = (0..n)
            .map(|_| {
                let steps = 1 + g.n(4) as usize;
                let mut at = 0;
                (
                    (0..steps).map(|_| g.n(3) as ChannelId).collect(),
                    g.n(3) > 0,
                    i64::from(g.n(900)),
                    (0..steps)
                        .map(|_| {
                            at += i64::from(g.n(9));
                            at
                        })
                        .collect(),
                )
            })
            .collect();
        all.push(subject("attribution::time_decay", n, "ocdbwv", move |c| {
            let k = (c.order.len() / n) as f64;
            let rows: Vec<Journey> = c
                .rows(&journeys)
                .into_iter()
                .map(|(ch, yes, v, t)| {
                    Journey::with_timestamps(ch, yes, c.d(v), t.iter().map(|&t| c.w(t)).collect())
                })
                .collect();
            let of = |r: Result<AttributionResult, marketing::Error>| {
                r.map(|r| {
                    (
                        (
                            "credit",
                            r.channel_credits.iter().map(|v| v / k).collect::<Vec<_>>(),
                        ),
                        ("part", r.channel_shares),
                    )
                })
            };
            Answer::shown(Ok((
                [
                    first_touch(&rows, 3),
                    last_touch(&rows, 3),
                    linear(&rows, 3),
                    position_based(&rows, 3, 0.4, 0.4),
                    time_decay(&rows, 3, c.w(7)),
                    shapley_from_journeys(&rows, 3),
                ]
                .map(of),
                markov_attribution(&rows, 3, 1).map(|r| {
                    (
                        ("removal", r.removal_effects),
                        ("shares", r.channel_shares),
                        ("base", r.baseline_conversion_rate),
                    )
                }),
            )))
        }));
    }
    {
        let (cost, count) = (i64::from(g.n(900)), i64::from(g.n(9)));
        all.push(subject("cost_metrics::safe_ratio", 1, "db", move |c| {
            let (a, b) = (c.d(cost), count as f64);
            Answer::shown(Ok((
                ("cpm", cost_metrics::cpm(a, b)),
                ("cpc", cost_metrics::cpc(a, b)),
                ("redeem", cost_metrics::cost_per_redemption(a, b)),
                ("roas", cost_metrics::roas(a, c.d(count))),
                ("ratio", cost_metrics::safe_ratio(a, c.d(count), 100.)),
            )))
        }));
    }
    {
        let (cost, slope) = (i64::from(g.n(900)), 1 + i64::from(g.n(9)));
        let base = f64::from(g.n(80)) / 10. - 4.;
        let asked = cents(g, 4, 1, 3_000);
        all.push(subject("pricing::optimal_bid_price", 1, "db", move |c| {
            use pricing::*;
            let u = c.unit.size();
            let slope = -(slope as f64) / 512. / u;
            let ask: Vec<f64> = asked.iter().map(|&v| c.d(v)).collect();
            Answer::shown(Ok((
                optimal_bid_price(&OptimalBidInput {
                    base_logit: base,
                    price_slope: slope,
                    unit_cost: c.d(cost),
                    quantity: 3.,
                }),
                evaluate_bid_grid(&BidGridInput {
                    base_logit: base,
                    price_slope: slope,
                    unit_cost: c.d(cost),
                    quantity: 3.,
                    candidate_prices: &ask,
                }),
                ("lerner", lerner_optimal_price(c.d(cost), -1. + slope * u)),
                bertrand_linear_equilibrium(&BertrandEquilibriumInput {
                    intercepts: &[900., 700.],
                    slopes: &[-2. / u, 0.5 / u, 0.25 / u, -1. / u],
                    marginal_costs: &[c.d(cost), c.d(100)],
                    ownership: &[1., 0., 0., 1.],
                }),
            )))
        }));
    }
    {
        let n = 2 + g.n(20) as usize;
        let y = cents(g, n, 0, 90);
        all.push(subject("tsb::filter", 1, "db", move |c| {
            let y: Vec<f64> = y.iter().map(|&v| c.d(v)).collect();
            let model = ets::Model {
                trend: ets::Trend::Additive,
                seasonal_period: None,
            };
            let set = ets::Parameters {
                alpha: 0.3,
                beta: Some(0.1),
                gamma: None,
                phi: None,
            };
            let start = ets::State {
                level: c.d(20),
                trend: Some(c.d(1)),
                seasons: vec![],
                phase: 0,
            };
            Answer::shown(Ok((
                tsb::filter(
                    tsb::Parameters::new(0.2, 0.1).unwrap(),
                    &y,
                    tsb::OutputBudget::new(1 << 20, 1_000),
                )
                .map(|r| r.steps),
                ets::filter(&y, model, set, &start).map(|r| {
                    (
                        ("fitted", r.fitted().to_vec()),
                        ("sse", r.sse()),
                        ("next", r.forecast(3)),
                    )
                }),
            )))
        }));
    }
    all
}

/// Baskets, networks, histories and other lists that are counted.
fn lists<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::clv_prep::*;
    use marketing::networks::*;
    use marketing::reach::*;
    use marketing::recommend::*;
    use marketing::targeting::*;
    let mut all = vec![];
    let n = 1 + g.n(40) as usize;
    let baskets: Vec<Vec<usize>> = (0..n)
        .map(|_| (0..g.n(4)).map(|_| g.n(5) as usize).collect())
        .collect();
    {
        let baskets: Vec<Vec<ItemId>> = baskets
            .iter()
            .map(|b| b.iter().map(|&i| i as ItemId).collect())
            .collect();
        let (support, confidence) = (f64::from(g.n(40)) / 100., f64::from(g.n(80)) / 100.);
        let lift = f64::from(g.n(20)) / 10.;
        all.push(subject("recommend::mine_pair_rules", n, "oc", move |c| {
            let k = c.order.len() / n;
            let rows = c.rows(&baskets);
            let config = AprioriConfig {
                min_support: support,
                min_confidence: confidence,
                ..Default::default()
            };
            Answer::shown(Ok((
                mine_pair_rules(&rows, 5, support, confidence, lift).map(|r| {
                    r.iter()
                        .map(|r| {
                            (
                                r.antecedent,
                                r.consequent,
                                r.metrics.count_ab / k as u64,
                                r.metrics.lift,
                            )
                        })
                        .collect::<Vec<_>>()
                }),
                mine_itemset_rules(&rows, &config).map(|r| {
                    (
                        r.frequent_itemsets
                            .iter()
                            .map(|f| (f.items.clone(), f.count / k))
                            .collect::<Vec<_>>(),
                        r.rules
                            .iter()
                            .map(|r| (r.antecedent.clone(), r.consequent.clone(), r.lift))
                            .collect::<Vec<_>>(),
                    )
                }),
            )))
        }));
    }
    {
        let bought: Vec<Vec<bool>> = baskets
            .iter()
            .map(|b| (0..5).map(|i| b.contains(&i)).collect())
            .collect();
        all.push(subject(
            "reach::duplication_of_purchase",
            n,
            "oc",
            move |c| {
                Answer::shown(duplication_of_purchase(&c.rows(&bought)).map(|r| {
                    (
                        r.penetrations,
                        r.duplication_coefficient,
                        r.expected_duplication,
                        r.diversion_ratios,
                    )
                }))
            },
        ));
    }
    {
        let stars: Vec<Vec<(ItemId, i64)>> = (0..n)
            .map(|_| {
                (0..5)
                    .map(|i| (i as ItemId, 1 + i64::from(g.n(5))))
                    .filter(|&(i, v)| (i as i64 + v) % 3 > 0)
                    .collect()
            })
            .collect();
        let metric = [
            SimilarityMetric::Jaccard,
            SimilarityMetric::Cosine,
            SimilarityMetric::AdjustedCosine,
        ][g.n(3) as usize];
        all.push(subject(
            "recommend::item_similarity_matrix",
            n,
            "odb",
            move |c| {
                let rows: Vec<Vec<(ItemId, f64)>> = c
                    .rows(&stars)
                    .iter()
                    .map(|r| r.iter().map(|&(i, v)| (i, c.d(v))).collect())
                    .collect();
                Answer::shown(item_similarity_matrix(&rows, 5, metric, 1.))
            },
        ));
    }
    {
        let words = ["ad", "buy", "cat", "deal", "end"];
        let posts: Vec<Vec<&str>> = baskets
            .iter()
            .map(|b| b.iter().map(|&i| words[i]).collect())
            .collect();
        let mut settings = BuildSettings::default();
        settings.min_term_posts = 1 + u64::from(g.n(2));
        settings.min_pair_posts = 1 + u64::from(g.n(2));
        all.push(subject("networks::build", n, "o", move |c| {
            let rows = c.rows(&posts);
            let rows: Vec<&[&str]> = rows.iter().map(|r| &r[..]).collect();
            Answer::shown(build(&rows, settings).map(|r| {
                let found = greedy(&r.graph, GreedySettings::default());
                let steps = louvain(&r.graph, LouvainSettings::default());
                (r, found, steps)
            }))
        }));
        let m = 1 + g.n(8) as usize;
        let edges: Vec<(u32, u32, i64)> = (0..m)
            .map(|i| {
                (
                    i as u32 % 4,
                    4 + g.n(3) + (i as u32 / 4) * 3,
                    1 + i64::from(g.n(9)),
                )
            })
            .collect();
        all.push(subject("networks::modularity", m, "ob", move |c| {
            let edges: Vec<Edge> = c
                .rows(&edges)
                .iter()
                .map(|&(u, v, w)| Edge::new(u, v, c.d(w)))
                .collect();
            let nodes: Vec<u32> = (0..13).collect();
            Answer::shown(Graph::new(&nodes, &edges).map(|graph| {
                (
                    ("total", graph.total_weight()),
                    modularity(&graph, &[(0..5).collect(), (5..13).collect()], 1.)
                        .map(|m| ("modularity", m)),
                    greedy(&graph, GreedySettings::default()),
                    louvain(&graph, LouvainSettings::default())
                        .map(|r| (r.partition, r.modularity)),
                )
            }))
        }));
    }
    {
        let rows: Vec<(u64, i64, i64)> = (0..n)
            .map(|_| {
                (
                    u64::from(g.n(6)),
                    i64::from(g.n(400)),
                    i64::from(g.n(900)) - 40,
                )
            })
            .collect();
        let policy = [
            NegativeAmountPolicy::NetWithinBucket,
            NegativeAmountPolicy::KeepSigned,
        ][g.n(2) as usize];
        let window = 1 + i64::from(g.n(10));
        all.push(subject("clv_prep::prepare_cbs", n, "odb", move |c| {
            let rows: Vec<Transaction> = c
                .rows(&rows)
                .iter()
                .map(|&(id, day, v)| Transaction::new(id, day, c.d(v)))
                .collect();
            let config = CbsConfig::new(250, TimeUnit::Weeks)
                .unwrap()
                .with_negative_amount_policy(policy)
                .with_aggregation_window_days(window)
                .with_zero_tenure_policy(ZeroTenurePolicy::Keep);
            let held = config.with_holdout_end(380);
            let mut rfm = RfmConfig::new(400).with_negative_amount_policy(policy);
            rfm.aggregation_window_days = window;
            let slots = BgBbConfig::uniform(0, 50, 7)
                .unwrap()
                .with_negative_amount_policy(policy);
            Answer::shown(Ok((
                prepare_cbs(&rows, &config),
                prepare_cbs_split(&rows, &held),
                assess_cbs_regularity(&rows, &config),
                prepare_rfm_inputs(&rows, &rfm)
                    .map(|r| (r.score(3, marketing::rfm::Scoring::Independent), r)),
                prepare_bgbb_summaries(&rows, &slots),
            )))
        }));
        let rows: Vec<(i64, Option<i64>)> = (0..n)
            .map(|_| {
                let s = i64::from(g.n(90));
                (s, (g.n(3) > 0).then(|| s + i64::from(g.n(300))))
            })
            .collect();
        all.push(subject(
            "clv_prep::prepare_sbg_cohort_matrix",
            n,
            "o",
            move |c| {
                let rows: Vec<Subscription> = c
                    .rows(&rows)
                    .iter()
                    .map(|&(s, e)| Subscription::new(s, e).unwrap())
                    .collect();
                Answer::shown(Ok((
                    prepare_sbg_cohort(&rows, 300, 30.),
                    prepare_sbg_cohort_matrix(&rows, 300, 30., CohortGrouping::CalendarMonth),
                )))
            },
        ));
    }
    {
        let rows: Vec<(u64, bool, i64, i64)> = (0..n)
            .map(|_| {
                (
                    u64::from(g.n(5)),
                    g.n(2) == 0,
                    i64::from(g.n(90)),
                    1 + i64::from(g.n(100)),
                )
            })
            .collect();
        {
            let rows = rows.clone();
            all.push(subject(
                "recommend::ips_ranking_evaluation",
                n,
                "odb",
                move |c| {
                    let rows: Vec<_> = c
                        .rows(&rows)
                        .iter()
                        .map(|&(query_id, clicked, l, p)| LoggedRankingObservation {
                            query_id,
                            clicked,
                            loss: c.d(l),
                            propensity: p as f64 / 100.,
                        })
                        .collect();
                    Answer::shown(
                        ips_ranking_evaluation(&IpsRankingInput {
                            observations: &rows,
                            propensity_clip_floor: Some(0.1),
                        })
                        .map(|mut r| {
                            r.weighted_contributions = c.back(&r.weighted_contributions);
                            r
                        }),
                    )
                },
            ));
        }
        all.push(subject(
            "targeting::evaluate_policy_ope",
            n,
            "osdb",
            move |c| {
                let rows: Vec<_> = c
                    .rows(&rows)
                    .iter()
                    .map(|&(a, same, y, p)| OpeObservation {
                        logged_action: a as usize,
                        policy_action: if same { a as usize } else { 9 },
                        propensity: p as f64 / 100.,
                        outcome: c.m(y),
                        predicted_logged_outcome: Some(c.m(y / 2)),
                        predicted_policy_outcome: Some(c.m(y / 2 + 1)),
                    })
                    .collect();
                Answer::shown(
                    evaluate_policy_ope(&PolicyOpeInput {
                        observations: &rows,
                        confidence_level: Some(0.9),
                    })
                    .map(|r| {
                        // The inverse-propensity mean has no level of its own.
                        (
                            r.matched_count,
                            r.effective_sample_size,
                            ("dr", r.dr_value, r.dr_ci_lower),
                            ("dm", r.dm_value),
                            ("dr error", r.dr_standard_error),
                        )
                    }),
                )
            },
        ));
    }
    all
}

/// Functions of a few numbers, and fits to one series.
fn few_numbers<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::*;
    let mut all = vec![];
    {
        let n = 4 + g.n(10) as usize;
        let sold: Vec<i64> = (0..n as i64)
            .map(|t| 100 + 40 * t * (n as i64 - t) + i64::from(g.n(60)))
            .collect();
        all.push(search(
            subject("bass::fit", 1, "db", move |c| {
                let y: Vec<f64> = sold.iter().map(|&v| c.d(v)).collect();
                Answer::shown(bass::fit(&y).map(|r| {
                    (
                        ("m", r.params.m),
                        ("share", r.r_squared),
                        ("fitted", r.fitted),
                        // Its documentation says that the unit can change the convergence.
                    )
                }))
            }),
            1e-5,
        ));
    }
    {
        let v: [i64; 6] = [
            i64::from(g.n(400)),
            1 + i64::from(g.n(90)),
            i64::from(g.n(900)),
            100 + i64::from(g.n(200)),
            i64::from(g.n(1_200)),
            i64::from(g.n(1_500)),
        ];
        all.push(subject(
            "allocation::calibrate_adbudg",
            1,
            "dbw",
            move |c| {
                use allocation::*;
                let curve = |r: Result<ResponseCurve, Error>| {
                    r.map(|r| match r {
                        ResponseCurve::Adbudg {
                            shape,
                            half_saturation,
                            ..
                        } => (
                            ("shape", shape),
                            (
                                "log half",
                                half_saturation.ln() - shape * c.weight.size().ln(),
                            ),
                        ),
                        ResponseCurve::Hill {
                            shape,
                            half_saturation,
                            ..
                        } => (
                            ("shape", shape),
                            ("log half", half_saturation.ln() - c.weight.size().ln()),
                        ),
                        ResponseCurve::Exponential { rate, .. } => {
                            (("shape", rate * c.weight.size()), ("log half", 0.))
                        }
                        _ => unreachable!(),
                    })
                };
                let points = [(c.w(v[1]), c.d(v[2])), (c.w(v[3]), c.d(v[4]))];
                Answer::shown(Ok([
                    curve(calibrate_adbudg(
                        c.d(v[0]),
                        points[0].0,
                        points[0].1,
                        points[1].0,
                        points[1].1,
                        c.d(v[5]),
                    )),
                    curve(calibrate_hill(
                        points[0].0,
                        points[0].1,
                        points[1].0,
                        points[1].1,
                        c.d(v[5]),
                    )),
                    curve(calibrate_exponential(
                        c.d(v[0]),
                        points[0].0,
                        points[0].1,
                        c.d(v[5]),
                    )),
                ]))
            },
        ));
    }
    {
        let v = cents(g, 3, 0, 300);
        all.push(subject("tracking::nps_from_counts", 1, "w", move |c| {
            use tracking::*;
            Answer::shown(
                nps_from_counts(c.w(v[0]), c.w(v[1]), c.w(v[2]), 0.9)
                    .map(|r| (("nps", r.nps), ("share", r.promoter_share))),
            )
        }));
    }
    {
        let v = cents(g, 4, 0, 900);
        all.push(subject(
            "tracking::compare_waves_mean",
            1,
            "sdb",
            move |c| {
                Answer::shown(
                    tracking::compare_waves_mean(
                        c.m(v[0]),
                        c.d(v[1]),
                        40.,
                        c.m(v[2]),
                        c.d(v[3]),
                        50.,
                        0.25,
                        0.5,
                        0.9,
                    )
                    .map(|mut r| {
                        (r.wave1_estimate, r.wave2_estimate) = (0., 0.);
                        r
                    }),
                )
            },
        ));
    }
    {
        let v = cents(g, 6, 0, 900);
        all.push(subject(
            "experiment::sample_size_means",
            1,
            "db",
            move |c| {
                use experiment::*;
                Answer::shown(Ok((
                    sample_size_means(c.d(v[0]), c.d(v[1]), 0.05, 0.8, 1.),
                    (
                        "effect",
                        minimum_detectable_effect_means(c.d(v[0]), 40, 60, 0.05, 0.8),
                    ),
                )))
            },
        ));
        let v = cents(g, 5, 0, 300);
        all.push(subject("stockout::stockout_diversion", 1, "w", move |c| {
            use stockout::*;
            Answer::shown(stockout_diversion(&StockoutDiversionInput {
                full_focal_sales: c.w(v[0]),
                full_substitute_sales: c.w(v[1]),
                full_visits: c.w(700),
                outage_substitute_sales: c.w(v[2]),
                outage_visits: c.w(500),
            }))
        }));
    }
    {
        let n = 1 + g.n(4) as usize;
        let rows: Vec<[i64; 3]> = (0..n)
            .map(|_| [i64::from(g.n(40)), i64::from(g.n(900)), i64::from(g.n(900))])
            .collect();
        all.push(subject(
            "discrete_choice::evaluate_price_tiers",
            n,
            "odb",
            move |c| {
                use discrete_choice::*;
                let tiers: Vec<TierSpec> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| TierSpec {
                        utility: r[0] as f64 / 8. - 2.,
                        price: c.d(r[1]),
                        unit_cost: c.d(r[2]),
                    })
                    .collect();
                Answer::shown(
                    evaluate_price_tiers(&PriceTiersInput {
                        tiers: &tiers,
                        outside_utility: Some(0.),
                    })
                    .map(|r| {
                        (
                            ("shares", c.back(&r.tier_shares)),
                            ("revenue", r.expected_revenue),
                            ("profit", r.expected_contribution),
                            ("each", c.back(&r.tier_contributions)),
                        )
                    }),
                )
            },
        ));
    }
    {
        let n = 1 + g.n(12) as usize;
        let shares = cents(g, n, 0, 101);
        let line = i64::from(g.n(101));
        all.push(subject("logistic::classify", n, "oc", move |c| {
            let p: Vec<Option<f64>> = c
                .rows(&shares)
                .iter()
                .map(|&v| (v != 7).then_some(v as f64 / 100.))
                .collect();
            Answer::shown(logistic::classify(&p, line as f64 / 100.).map(|r| c.back(&r)))
        }));
    }
    {
        let v = cents(g, 8, 0, 900);
        all.push(subject(
            "attribution::shapley_attribution",
            1,
            "db",
            move |c| {
                let mut worth: Vec<f64> = v.iter().map(|&v| c.d(v)).collect();
                worth[0] = 0.;
                Answer::shown(attribution::shapley_attribution(&worth, 3))
            },
        ));
    }
    {
        let v = cents(g, 3, 0, 900);
        let p = sbg::Parameters {
            alpha: 0.5 + g.rate(),
            beta: 1. + g.rate(),
        };
        all.push(subject("clv_extended::sbg_clv", 1, "db", move |c| {
            use clv_extended::*;
            Answer::shown(Ok((
                sbg_clv(
                    p,
                    0.1,
                    SbgValuationPoint::BeforeAcquisition,
                    c.d(v[0]),
                    c.d(v[1]),
                    c.d(v[2]),
                )
                .map(|r| (("gross", r.gross_clv), ("net", r.net_clv))),
                sbg_cohort_value(p, 0.1, 100., c.d(v[0]), c.d(v[1]), c.d(v[2]))
                    .map(|r| ("total", r.total_net_value)),
                sbg_cohort_cashflows(
                    p,
                    0.1,
                    100.,
                    &[SbgPeriodSpec {
                        margin: c.d(v[0]),
                        retention_cost: c.d(v[1]),
                    }; 3],
                    c.d(v[2]),
                )
                .map(|r| ("finite", r.finite_net_value)),
            )))
        }));
    }
    {
        let n = 1 + g.n(20) as usize;
        let paid = cents(g, n, 0, 900);
        all.push(subject("adstock::geometric_adstock", 1, "db", move |c| {
            let v: Vec<f64> = paid.iter().map(|&v| c.d(v)).collect();
            Answer::shown(adstock::geometric_adstock(&v, 0.5))
        }));
    }
    all
}

/// Fits, choices and counts of the other modules.
fn others<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::*;
    let mut all = vec![];
    {
        // Sales that flatten out within the data, so that the best curve lies inside the search.
        let n = 8 + g.n(9) as usize;
        let spend: Vec<i64> = (0..n as i64).map(|i| 25 * i + i64::from(g.n(25))).collect();
        let sales: Vec<i64> = spend
            .iter()
            .map(|&s| 9_000 * s * s / (9_000 + s * s) + i64::from(g.n(90)))
            .collect();
        all.push(search(
            subject(
                "allocation::calibrate_hill_least_squares",
                n,
                "odbw",
                move |c| {
                    use allocation::*;
                    let points: Vec<(f64, f64)> =
                        c.wcol(&spend).into_iter().zip(c.dcol(&sales)).collect();
                    let at = c.w(120);
                    Answer::shown(Ok((
                        calibrate_hill_least_squares(&points)
                            .map(|r| ("hill", r.evaluate(at).unwrap())),
                        calibrate_adbudg_least_squares(&points)
                            .map(|r| ("adbudg", r.evaluate(at).unwrap())),
                    )))
                },
            ),
            1e-4,
        ));
    }
    {
        let n = 1 + g.n(30) as usize;
        let marks = cents(g, n, -300, 700);
        let line = i64::from(g.n(700)) - 300;
        let importance = cents(g, n, 0, 60);
        let cut = i64::from(g.n(60));
        all.push(subject(
            "driver::IpaThresholds::explicit",
            n,
            "osdbw",
            move |c| {
                use driver::*;
                let r = importance_performance(
                    &c.wcol(&importance),
                    &c.col(&marks),
                    &IpaThresholds::explicit(c.w(cut), c.m(line)),
                );
                Answer::shown(
                    r.map(|r| c.back(&r.drivers.iter().map(|d| d.quadrant).collect::<Vec<_>>())),
                )
            },
        ));
    }
    {
        let (states, n) = (3, size(g, 1));
        let moves: Vec<(usize, usize)> =
            (0..n).map(|_| (g.n(3) as usize, g.n(3) as usize)).collect();
        all.push(subject(
            "markov::estimate_transition_matrix_from_pairs",
            n,
            "oc",
            move |c| {
                Answer::shown(markov::estimate_transition_matrix_from_pairs(
                    states,
                    &c.rows(&moves),
                ))
            },
        ));
    }
    {
        let n = 1 + g.n(12) as usize;
        let edges: Vec<(u32, u32, i64)> = (0..n as u32)
            .map(|i| (i % 4, 4 + i, 1 + i64::from(g.n(900))))
            .collect();
        all.push(subject("networks::Graph::degrees", n, "odb", move |c| {
            let edges: Vec<_> = c
                .rows(&edges)
                .iter()
                .map(|&(u, v, w)| networks::Edge::new(u, v, c.d(w)))
                .collect();
            let nodes: Vec<u32> = (0..17).collect();
            Answer::shown(networks::Graph::new(&nodes, &edges).map(|r| {
                (
                    ("degrees", r.degrees().to_vec()),
                    ("edge", r.neighbors(0).unwrap().to_vec()),
                )
            }))
        }));
    }
    {
        let n = 2 + g.n(20) as usize;
        let rows: Vec<(usize, i64)> = (0..n)
            .map(|_| (g.n(4) as usize, i64::from(g.n(900))))
            .collect();
        all.push(subject(
            "panel::PanelData::entity_counts",
            n,
            "o",
            move |c| {
                let rows: Vec<(usize, f64, Vec<f64>)> = c
                    .rows(&rows)
                    .iter()
                    .map(|&(id, v)| (id, c.d(v), vec![c.d(v)]))
                    .collect();
                Answer::shown(panel::PanelData::from_tuples(&rows).map(|r| {
                    let mut each: Vec<_> = r.entity_ids().iter().zip(r.entity_counts()).collect();
                    each.sort();
                    (format!("{each:?}"), r.is_balanced(), r.n_entities())
                }))
            },
        ));
    }
    {
        let n = 1 + g.n(4) as usize;
        let (prices, sold) = (cents(g, n, 1_000, 5_000), cents(g, n, 1, 900));
        let slopes: Vec<i64> = (0..n * n)
            .map(|k| {
                if k % (n + 1) == 0 {
                    -400 - i64::from(g.n(300))
                } else {
                    i64::from(g.n(90))
                }
            })
            .collect();
        let owner = cents(g, n, 0, 3);
        all.push(subject(
            "pricing::bertrand_implied_marginal_costs",
            n,
            "osb",
            move |c| {
                use pricing::*;
                // A slope is units sold for each unit of money.
                let slopes: Vec<f64> = c
                    .order
                    .iter()
                    .flat_map(|&i| c.order.iter().map(move |&j| (i, j)))
                    .map(|(i, j)| slopes[i * n + j] as f64 / 100. / c.unit.size())
                    .collect();
                let own: Vec<f64> = c
                    .order
                    .iter()
                    .flat_map(|&i| c.order.iter().map(move |&j| (i, j)))
                    .map(|(i, j)| f64::from(owner[i] == owner[j]))
                    .collect();
                let sold: Vec<f64> = c.rows(&sold).iter().map(|&v| v as f64).collect();
                Answer::shown(
                    bertrand_implied_marginal_costs(&BertrandImpliedCostsInput {
                        prices: &c.col(&prices),
                        quantities: &sold,
                        slopes: &slopes,
                        ownership: &own,
                    })
                    .map(|r| ("costs", c.back(&r.marginal_costs))),
                )
            },
        ));
    }
    {
        let n = 1 + g.n(6) as usize;
        let (level, marks) = (cents(g, n, -20, 40), cents(g, n, 1, 900));
        all.push(subject("reach::predict_mci", n, "ob", move |c| {
            let level: Vec<f64> = c.rows(&level).iter().map(|&v| v as f64 / 8.).collect();
            let marks: Vec<[f64; 1]> = c.dcol(&marks).into_iter().map(|v| [v]).collect();
            Answer::shown(
                reach::predict_mci(&level, &[1.5], &marks).map(|r| ("shares", c.back(&r))),
            )
        }));
    }
    {
        let n = 3 + g.n(8) as usize;
        let past: Vec<(usize, i64)> = (0..n).map(|i| (i, 1 + i64::from(g.n(5)))).collect();
        let stars: Vec<Vec<(usize, f64)>> = (0..9)
            .map(|_| {
                (0..n)
                    .map(|i| (i, f64::from(g.n(6))))
                    .filter(|r| r.1 > 0.)
                    .collect()
            })
            .collect();
        let near = 1 + g.n(4) as usize;
        all.push(subject(
            "recommend::score_items_for_user",
            n,
            "ob",
            move |c| {
                use recommend::*;
                let table =
                    item_similarity_matrix(&stars, n, SimilarityMetric::Cosine, 1.).unwrap();
                let past: Vec<_> = c.rows(&past).iter().map(|&(i, v)| (i, c.d(v))).collect();
                Answer::shown(score_items_for_user(&past, &table, near, false).map(|r| {
                    r.iter()
                        .map(|r| (r.item, ("score", r.score), r.neighbor_count))
                        .collect::<Vec<_>>()
                }))
            },
        ));
    }
    {
        let n = 1 + g.n(20) as usize;
        let sold: Vec<i64> = cents(g, n, 0, 90)
            .iter()
            .map(|&v| if v % 2 == 0 { 0 } else { v })
            .collect();
        all.push(subject("tsb::filter_from_state", 1, "db", move |c| {
            let y: Vec<f64> = sold.iter().map(|&v| c.d(v)).collect();
            let start =
                tsb::State::from_known(tsb::Parameters::new(0.2, 0.1).unwrap(), c.d(30), 0.4)
                    .unwrap();
            Answer::shown(
                tsb::filter_from_state(start, &y, tsb::OutputBudget::new(1 << 20, 1_000))
                    .map(|r| r.steps),
            )
        }));
    }
    {
        let n = 10 + g.n(20) as usize;
        let sold: Vec<i64> = (0..n).map(|_| 1_000 + i64::from(g.n(200))).collect();
        // Beside a level far above the spread the fit is refused, as documented for its score check.
        all.push(search(
            subject("ets::fit_smoothing", 1, "db", move |c| {
                let y: Vec<f64> = sold.iter().map(|&v| c.m(v)).collect();
                let model = ets::Model {
                    trend: ets::Trend::None,
                    seasonal_period: None,
                };
                let start = ets::State {
                    level: c.m(1_000),
                    trend: None,
                    seasons: vec![],
                    phase: 0,
                };
                Answer::shown(
                    ets::fit_smoothing(&y, model, &start, Default::default())
                        .map(|r| (("sse", r.filter().sse()), ("next", r.forecast(1)))),
                )
            }),
            1e-5,
        ));
    }
    {
        let v = cents(g, 4, 1, 900);
        let (cap, asked) = (40 + i64::from(g.n(50)), 1 + i64::from(g.n(39)));
        all.push(subject(
            "customer_equity::optimal_retention_spend",
            1,
            "b",
            move |c| {
                use customer_equity::*;
                let curve = CeilingCurve::calibrate_with_floor(
                    0.,
                    cap as f64 / 100.,
                    c.d(v[0]),
                    asked as f64 / 100.,
                );
                Answer::shown(curve.map(|r| {
                    let keep = optimal_retention_spend(
                        &r,
                        c.d(v[1]),
                        0.1,
                        Horizon::Infinite,
                        RetentionCostTiming::IncurredBeforeRenewal,
                    );
                    (keep, ("win", optimal_acquisition_spend(&r, c.d(v[1]))))
                }))
            },
        ));
        let v = cents(g, 2, 0, 900);
        all.push(subject(
            "targeting::minimum_profitable_probability",
            1,
            "db",
            move |c| {
                Answer::shown(Ok((
                    targeting::minimum_profitable_probability(c.d(v[0]), c.d(v[1])),
                    cost_metrics::cost_per_redemption(c.d(v[0]), 40.).map(|v| ("each", v)),
                )))
            },
        ));
    }
    {
        let n = 2 + g.n(20) as usize;
        let missed = flags(g, n);
        all.push(subject("conformal::aci_trajectory", n, "o", move |c| {
            // The order of the days sets the path, not the counts.
            use conformal::*;
            Answer::shown(
                aci_trajectory(&AciTrajectoryInput {
                    initial_alpha: 0.5,
                    target_alpha: 0.5,
                    gamma: 1. / 1024.,
                    missed_history: &c.rows(&missed),
                })
                .map(|r| (r.missed_count, ("final", r.final_alpha), r.interior_steps)),
            )
        }));
        let runs: Vec<Vec<usize>> = (0..n)
            .map(|_| vec![g.n(2) as usize, g.n(3) as usize])
            .collect();
        all.push(subject(
            "conjoint::effects_design_matrix",
            n,
            "oc",
            move |c| {
                Answer::shown(
                    conjoint::effects_design_matrix(&[2, 3], &c.rows(&runs))
                        .map(|r| ("rows", c.back(&r))),
                )
            },
        ));
    }
    all
}

/// Purchase models fitted to customers in another order.
fn customers<'a>(g: &mut Draw) -> Vec<Subject<'a>> {
    use marketing::{
        bgbb, bgcnbdk, bgnbd, bgnbd_complaints, exponential_gamma, gamma_gamma, pareto_nbd,
    };
    let mut all = vec![];
    let n = 5 + g.n(60) as usize;
    let rows: Vec<[i64; 4]> = (0..n)
        .map(|_| {
            let x = i64::from(g.n(6).saturating_sub(1));
            let t = 200 + i64::from(g.n(200));
            [
                x,
                if x == 0 { 0 } else { x + i64::from(g.n(150)) },
                t,
                500 + i64::from(g.n(5_000)),
            ]
        })
        .collect();
    {
        let rows = rows.clone();
        all.push(search(
            subject("bgnbd::fit", n, "o", move |c| {
                let h: Vec<_> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| bgnbd::History::new(r[0] as u32, r[1] as f64 / 7., r[2] as f64 / 7.))
                    .collect();
                Answer::shown(bgnbd::fit(&h).map(|f| {
                    (
                        f.status(),
                        ("ll", f.log_likelihood()),
                        f.predict(h[0], 10.).is_ok(),
                    )
                }))
            }),
            1e-6,
        ));
    }
    {
        let rows = rows.clone();
        all.push(search(
            subject("gamma_gamma::fit", n, "odb", move |c| {
                let h: Vec<_> = c
                    .rows(&rows)
                    .iter()
                    .filter(|r| r[0] > 0)
                    .map(|r| gamma_gamma::History::new(r[0] as u32, c.d(r[3])))
                    .collect();
                Answer::shown(gamma_gamma::fit(&h).map(|f| {
                    (
                        f.status(),
                        f.population_mean().map(|m| (("mean", m.mean), m.warning)),
                    )
                }))
            }),
            1e-4,
        ));
    }
    {
        let rows = rows.clone();
        all.push(search(
            subject("exponential_gamma::fit", n, "o", move |c| {
                let h: Vec<_> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| exponential_gamma::History::new(r[2] as f64, r[0] > 1))
                    .collect();
                Answer::shown(
                    exponential_gamma::fit(&h).map(|f| (f.status(), ("ll", f.log_likelihood()))),
                )
            }),
            1e-6,
        ));
    }
    {
        let rows = rows.clone();
        all.push(search(
            subject("bgcnbdk::fit", n, "o", move |c| {
                let h: Vec<_> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| {
                        bgcnbdk::CustomerHistory::new(
                            r[0] as u32,
                            r[1] as f64 / 7.,
                            r[2] as f64 / 7.,
                        )
                        .unwrap()
                    })
                    .collect();
                Answer::shown(bgcnbdk::fit(&h, 2).map(|f| ("ll", f.log_likelihood)))
            }),
            1e-5,
        ));
    }
    {
        let rows = rows.clone();
        all.push(search(
            subject("bgnbd_complaints::fit", n, "o", move |c| {
                let h: Vec<_> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| {
                        let x = r[0] as u32;
                        bgnbd_complaints::ComplaintHistory::new(
                            x,
                            0,
                            u32::from(r[3] % 3 == 0).min(x),
                            r[3] % 3 == 0 && x > 0,
                            r[1] as f64 / 7.,
                            r[2] as f64 / 7.,
                        )
                        .unwrap()
                    })
                    .collect();
                Answer::shown(bgnbd_complaints::fit(&h).map(|f| ("ll", f.log_likelihood)))
            }),
            1e-4,
        ));
    }
    {
        let rows = rows.clone();
        all.push(search(
            subject("bgnbd_complaints::fit_mbgnbd", n, "o", move |c| {
                let h: Vec<_> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| {
                        bgnbd_complaints::MbgNbdHistory::new(
                            r[0] as u32,
                            r[1] as f64 / 7.,
                            r[2] as f64 / 7.,
                        )
                        .unwrap()
                    })
                    .collect();
                Answer::shown(bgnbd_complaints::fit_mbgnbd(&h).map(|f| ("ll", f.log_likelihood)))
            }),
            1e-5,
        ));
    }
    {
        let rows = rows.clone();
        all.push(search(
            subject("pareto_nbd::fit", n, "o", move |c| {
                let h: Vec<_> = c
                    .rows(&rows)
                    .iter()
                    .map(|r| {
                        pareto_nbd::History::new(r[0] as u32, r[1] as f64 / 7., r[2] as f64 / 7.)
                    })
                    .collect();
                Answer::shown(pareto_nbd::fit(&h).map(|f| (f.status(), ("ll", f.log_likelihood()))))
            }),
            1e-6,
        ));
    }
    {
        let rows = rows.clone();
        all.push(search(
            subject("bgcnbdk::fit_selecting_k", n, "o", move |c| {
                // Equal gaps, which the sum of their logarithms describes in full.
                let rows = c.rows(&rows);
                let h: Vec<_> = rows
                    .iter()
                    .map(|r| {
                        bgcnbdk::CustomerHistory::new(
                            r[0] as u32,
                            r[1] as f64 / 8.,
                            r[2] as f64 / 8.,
                        )
                        .unwrap()
                    })
                    .collect();
                let gaps: Vec<f64> = rows
                    .iter()
                    .map(|r| {
                        if r[0] == 0 {
                            0.
                        } else {
                            r[0] as f64 * (r[1] as f64 / 8. / r[0] as f64).ln()
                        }
                    })
                    .collect();
                Answer::shown(
                    bgcnbdk::fit_selecting_k(&h, &[1, 2, 3], &gaps)
                        .map(|f| (f.params.k, ("ll", f.log_likelihood))),
                )
            }),
            1e-5,
        ));
    }
    all.push(search(
        subject("bgbb::fit", n, "oc", move |c| {
            let h: Vec<_> = c
                .rows(&rows)
                .iter()
                .map(|r| {
                    bgbb::History::new(
                        6,
                        if r[0] == 0 {
                            0
                        } else {
                            (r[0] + r[1] % 2) as u32
                        },
                        r[0] as u32,
                    )
                })
                .collect();
            let k = (c.order.len() / n) as f64;
            Answer::shown(bgbb::fit(&h).map(|f| {
                (
                    f.status(),
                    ("ll", f.log_likelihood() / k),
                    f.distinct_histories(),
                )
            }))
        }),
        1e-6,
    ));
    all
}

/// The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group,
/// network or refusal.
// checks allocation::ResponseCurve::evaluate allocation::calibrate_adbudg_least_squares
// checks allocation::calibrate_hill_least_squares allocation::optimize_fixed_budget allocation::optimize_profit
// checks attribution::first_touch attribution::last_touch attribution::linear attribution::markov_attribution
// checks attribution::position_based attribution::shapley_from_journeys attribution::time_decay
// checks clv_prep::assess_cbs_regularity clv_prep::prepare_bgbb_summaries clv_prep::prepare_cbs
// checks clv_prep::prepare_cbs_split clv_prep::prepare_rfm_inputs clv_prep::prepare_sbg_cohort
// checks clv_prep::prepare_sbg_cohort_matrix conformal::aci_trajectory conjoint::effects_design_matrix
// checks costing::tdabc_pool discrete_choice::evaluate_price_tiers driver::importance_performance
// checks experiment::callaway_santanna_att experiment::sun_abraham_event_study
// checks geo_experiment::augmented_synthetic_control geo_experiment::synthetic_control
// checks geo_experiment::synthetic_did logistic::classify
// checks markov::customer_equity_markov markov::estimate_transition_matrix
// checks markov::estimate_transition_matrix_from_pairs markov::stationary_distribution networks::Graph::degrees
// checks networks::Graph::neighbors networks::Graph::total_weight networks::build networks::greedy
// checks networks::louvain networks::modularity panel::PanelData::entity_counts panel::PanelData::entity_ids
// checks panel::PanelData::is_balanced panel::PanelData::n_entities price_index::bilateral_indexes
// checks pricing::bertrand_implied_marginal_costs projections::project_cohorts reach::duplication_of_purchase
// checks reach::predict_mci recommend::ips_ranking_evaluation recommend::item_similarity_matrix
// checks recommend::mine_itemset_rules recommend::mine_pair_rules recommend::score_items_for_user
// checks targeting::evaluate_policy_ope
#[test]
fn order() {
    every_order(&[tests, money, lists, few_numbers, others], 120);
}

/// Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times
/// 1,024: the same choices, counts and refusals, and amounts in the new unit.
// checks adstock::geometric_adstock allocation::ResponseCurve::evaluate allocation::calibrate_adbudg
// checks allocation::calibrate_adbudg_least_squares allocation::calibrate_exponential
// checks allocation::calibrate_hill allocation::calibrate_hill_least_squares allocation::optimize_fixed_budget
// checks allocation::optimize_profit attribution::first_touch attribution::last_touch attribution::linear
// checks attribution::markov_attribution attribution::position_based attribution::shapley_attribution
// checks attribution::shapley_from_journeys attribution::time_decay bass::fit
// checks changepoint::PeltResult::mean_jumps changepoint::pelt_segment clv::constant_margin_value
// checks clv_extended::clv_elasticities clv_extended::growing_margin_clv clv_extended::sbg_clv
// checks clv_extended::sbg_cohort_cashflows clv_extended::sbg_cohort_value clv_extended::schedule_clv
// checks clv_prep::assess_cbs_regularity clv_prep::prepare_bgbb_summaries clv_prep::prepare_cbs
// checks clv_prep::prepare_cbs_split clv_prep::prepare_rfm_inputs cost_metrics::cost_per_redemption
// checks cost_metrics::cpc cost_metrics::cpm cost_metrics::roas cost_metrics::safe_ratio costing::tdabc_pool
// checks customer_equity::CeilingCurve::calibrate_with_floor customer_equity::diagnose_allocation_imbalance
// checks customer_equity::evaluate_prospect_equity customer_equity::optimal_acquisition_spend
// checks customer_equity::optimal_retention_spend
// checks customer_equity::optimize_constrained_budget customer_equity::optimize_unconstrained
// checks customer_equity::return_on_marketing discrete_choice::evaluate_price_tiers
// checks driver::importance_performance ets::Filter::forecast ets::Fit::forecast ets::filter ets::fit_smoothing
// checks experiment::bounded_confidence_sequence experiment::callaway_santanna_att
// checks experiment::minimum_detectable_effect_means experiment::msprt_normal_trajectory
// checks experiment::msprt_two_sample_trajectory experiment::normal_mixture_confidence_sequence
// checks experiment::sample_size_means experiment::sun_abraham_event_study geo_experiment::synthetic_control
// checks geo_experiment::synthetic_did geo_experiment::time_based_regression
// checks markov::customer_equity_markov markov::estimate_transition_matrix networks::Graph::degrees
// checks networks::Graph::neighbors networks::Graph::total_weight networks::greedy networks::louvain
// checks networks::modularity price_index::bilateral_indexes pricing::bertrand_implied_marginal_costs
// checks pricing::bertrand_linear_equilibrium pricing::evaluate_bid_grid pricing::lerner_optimal_price
// checks pricing::optimal_bid_price projections::irr projections::irr_in_bracket projections::npv
// checks projections::payback_period projections::profitability_index projections::project_cohorts
// checks reach::predict_mci recommend::ips_ranking_evaluation recommend::item_similarity_matrix
// checks recommend::score_items_for_user stockout::stockout_diversion targeting::evaluate_policy_ope
// checks targeting::minimum_profitable_probability tracking::compare_waves_mean tracking::nps_from_counts
// checks tsb::State::forecast tsb::filter tsb::filter_from_state
#[test]
fn units() {
    every_unit(&[tests, money, lists, few_numbers, others], 120);
}

/// The same amount added to both sides of a comparison, to a whole series or to every price changes no effect,
/// change point, test or choice.
// checks changepoint::PeltResult::mean_jumps changepoint::pelt_segment driver::importance_performance
// checks experiment::bounded_confidence_sequence experiment::callaway_santanna_att
// checks experiment::msprt_normal_trajectory experiment::msprt_two_sample_trajectory
// checks experiment::normal_mixture_confidence_sequence experiment::sun_abraham_event_study
// checks geo_experiment::augmented_synthetic_control geo_experiment::synthetic_control
// checks geo_experiment::synthetic_did geo_experiment::time_based_regression
// checks pricing::bertrand_implied_marginal_costs targeting::evaluate_policy_ope tracking::compare_waves_mean
#[test]
fn level() {
    every_level(&[tests, lists, few_numbers, others], 120);
}

/// The order of the customers changes neither the best likelihood nor the status of a purchase model fitted to
/// them.
// checks bgbb::Fit::distinct_histories bgbb::Fit::log_likelihood bgbb::Fit::status bgbb::fit bgcnbdk::fit
// checks bgcnbdk::fit_selecting_k bgnbd::Fit::log_likelihood bgnbd::Fit::predict bgnbd::Fit::status
// checks bgnbd::Predictor::predict bgnbd::fit bgnbd_complaints::fit bgnbd_complaints::fit_mbgnbd
// checks exponential_gamma::Fit::log_likelihood exponential_gamma::Fit::status exponential_gamma::fit
// checks gamma_gamma::Fit::population_mean gamma_gamma::Fit::status gamma_gamma::fit
// checks pareto_nbd::Fit::log_likelihood pareto_nbd::Fit::status pareto_nbd::fit
#[test]
fn fits() {
    // `converged` of the two larger models is left out: its documentation says that it can change with the order.
    every_order(&[customers], 3);
}

/// Customers whose ages are given in days, weeks or years get the same status and the same forecast.
// checks bgcnbdk::BgCnbdKFit::expected_purchases bgcnbdk::fit bgnbd::Fit::predict bgnbd::Fit::status bgnbd::fit
// checks exponential_gamma::Fit::status exponential_gamma::Fit::survival exponential_gamma::fit
// checks gamma_gamma::Fit::population_mean gamma_gamma::Fit::status gamma_gamma::fit pareto_nbd::Fit::predict
// checks pareto_nbd::Fit::status pareto_nbd::fit
#[test]
fn time_units() {
    use marketing::{bgcnbdk, bgnbd, exponential_gamma, gamma_gamma, pareto_nbd};
    let failures = Failures::default();
    generated(4, 200, |g| {
        // Customers with their own rates of buying and leaving, in whole days.
        let rows: Vec<(u32, f64, f64)> = (0..20 + g.n(100))
            .map(|_| {
                let end = f64::from(200 + g.n(400));
                let (gap, leaves) = (-50. / g.rate().ln().min(-0.01), 0.4 * g.rate());
                let (mut day, mut count, mut last) = (0., 0, 0.);
                loop {
                    day += (-g.rate().ln() * gap).ceil().max(1.);
                    if day > end {
                        break;
                    }
                    (count, last) = (count + 1, day);
                    if g.rate() < leaves {
                        break;
                    }
                }
                (count, last, end)
            })
            .collect();
        for (name, days) in [("weeks", 7.), ("years", 365.25)] {
            // A search ends within its own tolerance.
            let same = |model: &str, fit: &dyn Fn(f64) -> Answer| {
                failures.line(&format!("{model} in {name}"), || {
                    fit(1.).differs(&fit(days), 1e-3, 0.)
                });
            };
            same("bgnbd::fit", &|d| {
                let h: Vec<_> = rows
                    .iter()
                    .map(|r| bgnbd::History::new(r.0, r.1 / d, r.2 / d))
                    .collect();
                Answer::shown(bgnbd::fit(&h).map(|f| {
                    (
                        f.status(),
                        f.predict(h[0], 100. / d)
                            .map(|p| p.prediction.expected_purchases),
                    )
                }))
            });
            same("pareto_nbd::fit", &|d| {
                let h: Vec<_> = rows
                    .iter()
                    .map(|r| pareto_nbd::History::new(r.0, r.1 / d, r.2 / d))
                    .collect();
                Answer::shown(pareto_nbd::fit(&h).map(|f| {
                    (
                        f.status(),
                        f.predict(h[0], 100. / d)
                            .map(|p| p.value.expected_purchases),
                    )
                }))
            });
            same("exponential_gamma::fit", &|d| {
                let h: Vec<_> = rows
                    .iter()
                    .map(|r| exponential_gamma::History::new(r.2 / d, r.0 > 1))
                    .collect();
                Answer::shown(
                    exponential_gamma::fit(&h)
                        .map(|f| (f.status(), f.survival(100. / d).map(|p| p.value))),
                )
            });
            same("bgcnbdk::fit", &|d| {
                let h: Vec<_> = rows
                    .iter()
                    .map(|r| bgcnbdk::CustomerHistory::new(r.0, r.1 / d, r.2 / d).unwrap())
                    .collect();
                let (x, last, end) = rows[0];
                Answer::shown(bgcnbdk::fit(&h, 1).map(|f| {
                    (
                        f.converged,
                        f.expected_purchases(x, last / d, end / d, 100. / d),
                    )
                }))
            });
            same("gamma_gamma::fit", &|d| {
                let h: Vec<_> = rows
                    .iter()
                    .map(|r| gamma_gamma::History::new(r.0 + 1, r.2 / d))
                    .collect();
                Answer::shown(
                    gamma_gamma::fit(&h)
                        .map(|f| (f.status(), f.population_mean().map(|m| m.mean * d))),
                )
            });
        }
    });
    failures.none();
}

/// A curve whose best floor or ceiling lies beyond the search is refused in every order of the points and in every unit.
// checks allocation::calibrate_adbudg_least_squares allocation::calibrate_hill_least_squares
#[test]
fn a_ceiling_beyond_the_search() {
    use marketing::allocation::*;
    // The sum of squares falls all the way to the end of the search.
    let mut points = [(30., 227.), (56., 306.), (250., 599.), (256., 613.)];
    assert!(calibrate_adbudg_least_squares(&points).is_err());
    points.reverse();
    assert!(calibrate_adbudg_least_squares(&points).is_err());
    let points = [(8., 122.), (13., 135.), (267., 514.), (332., 563.)];
    assert!(calibrate_hill_least_squares(&points.map(|(x, y)| (x / 100., y / 100.))).is_err());
    assert!(calibrate_hill_least_squares(&points).is_err());
    super::report(4);
}

/// A customer who paid 0.40 and got 0.10 back is ranked with one who paid 0.30, as in cents.
// checks clv_prep::prepare_rfm_inputs
#[test]
fn ranks_after_a_refund() {
    use marketing::{clv_prep::*, rfm::Scoring};
    let bands = |paid: i64, back: i64, unit: f64| {
        let amount = |v: i64| v as f64 / unit;
        let rows = [(1, paid), (1, -back), (2, paid - back)];
        let rows = rows.map(|(id, v)| Transaction::new(id, 5, amount(v)));
        let mut config =
            RfmConfig::new(10).with_negative_amount_policy(NegativeAmountPolicy::KeepSigned);
        let sum = prepare_rfm_inputs(&rows, &config).unwrap();
        assert_eq!(sum.customers[0].monetary, sum.customers[1].monetary);
        config.monetary_aggregation = RfmMonetaryAggregation::Mean;
        let mean = prepare_rfm_inputs(&rows, &config).unwrap();
        assert_eq!(mean.customers[0].monetary, amount(paid - back));
        (
            sum.score(2, Scoring::Independent),
            mean.score(2, Scoring::Independent),
        )
    };
    for (paid, back) in [(40, 10), (30, 10), (1_990, 1_880), (100_010, 100_000)] {
        assert_eq!(bands(paid, back, 100.), bands(paid, back, 1.));
    }
    super::report(4);
}
