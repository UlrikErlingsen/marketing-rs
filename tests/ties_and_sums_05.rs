// SPDX-License-Identifier: MIT OR Apache-2.0
//! The numbers as stored decide ranks, groups, counts, limits and choices, however close two of them are.
//! Typed decimals add up to what they give on paper, and a cent stays a cent beside a number of 1.7e12.
//! Every limit that a function reports is applied to the numbers as they are stored.

#[path = "support/drawn.rs"]
mod drawn;

use drawn::{Draw, difference};
use marketing::allocation::*;
use marketing::attribution::*;
use marketing::bass::estimate_trial_potential;
use marketing::bundling::*;
use marketing::clv_extended::{GrowingMarginSpec, Timing as Paid, clv_elasticities};
use marketing::clv_prep::*;
use marketing::conformal::*;
use marketing::costing::*;
use marketing::decision::*;
use marketing::driver::*;
use marketing::experiment::*;
use marketing::forecast_accuracy::*;
use marketing::funnel::*;
use marketing::geo_experiment::*;
use marketing::markov::*;
use marketing::pricing::*;
use marketing::projections::*;
use marketing::rfm::{Scoring, scores};
use marketing::risk::*;
use marketing::stockout::*;
use marketing::targeting::*;
use marketing::tracking::*;
use std::fmt::Debug;

/// A time stamp in milliseconds, far above the numbers beside it.
const FAR: f64 = 1.7e12 + 0.25;
/// A million, and a cent more.
const M: [f64; 2] = [1e6, 1e6 + 0.01];
/// 1.50 on paper, calculated in two ways. The second is stored as 1.5000000000000142.
const CALCULATED: [f64; 2] = [9.95 - 8.45, 128.02 - 126.52];
/// Above this a whole number is stored only when it is even.
const WHOLE: f64 = 9_007_199_254_740_992.;

#[test]
fn times_a_cent_apart_are_two_times() {
    let times = [M[0], M[1], FAR, FAR];
    let rows = times.map(|t| SurvivalObs::new(t, true));
    assert_eq!(kaplan_meier(&rows, 0.95).unwrap().steps.len(), 3);
    let causes = times.map(|time| CompetingRiskObs {
        time,
        cause: Some(0),
    });
    let curve = competing_risks_cif(&CompetingRisksInput {
        observations: &causes,
        n_causes: 1,
    });
    assert_eq!(curve.unwrap().steps.len(), 3);
    // Every customer of one group leaves a cent before those of the other.
    let [early, late] = M.map(|t| [SurvivalObs::new(t, true); 4]);
    assert!(log_rank_test(&early, &late).unwrap().p_value < 0.05);
}

#[test]
fn scores_a_step_apart_are_ranked() {
    let bought = [false, true, true, true];
    for low_high in [M, [0.3, 0.300_000_01]] {
        let ranked = [low_high[0], low_high[1], low_high[1], FAR];
        assert_eq!(auroc_and_gini(&ranked, &bought).unwrap().auroc, 1.);
        let lift = lift_table(&ranked, &bought, 4).unwrap();
        assert_eq!(lift.bins[3].response_rate, 0.);
        let bands = scores(&[1.; 4], &[1.; 4], &ranked, 5, Scoring::Independent).unwrap();
        let bands: Vec<_> = bands.iter().map(|b| b.m.unwrap()).collect();
        assert!(bands[0] > bands[1] && bands[1] >= bands[3], "{bands:?}");
    }
    let losses = [M[0], M[0], M[0], M[1]];
    let r = weighted_cvar(&WeightedCvarInput {
        losses: &losses,
        weights: &[1.; 4],
        confidence_level: 0.75,
    });
    let r = r.unwrap();
    assert_eq!((r.var, r.var_upper), (M[0], M[1]));
}

/// The nodes of a tree of one level, and what it predicts for the rows it was fitted on.
fn tree(rows: &[[f64; 2]], bought: &[bool]) -> (CartTree, Vec<f64>) {
    let rows: Vec<&[f64]> = rows.iter().map(|r| &r[..]).collect();
    let config = CartConfig {
        max_depth: 1,
        min_samples_split: 2,
        min_samples_leaf: 1,
        ..CartConfig::default()
    };
    let tree = fit_classification_tree(&rows, bought, &config).unwrap();
    let predicted = tree.predict_probabilities(&rows).unwrap();
    (tree, predicted)
}

#[test]
fn a_tree_puts_every_row_on_the_side_where_it_was_counted() {
    let rows = [[FAR, M[0]], [FAR, M[1]], [FAR, M[1]]];
    assert_eq!(tree(&rows, &[false, true, true]).1, [0., 1., 1.]);

    // Numbers that differ in their last digits. The threshold leaves every row on the side where the fit counted it.
    for start in [0.1, 1. / 3., 14.7, 777.7, 1e6 / 3.] {
        for gap in [1.1e-12, 1.3e-12, 2e-12, 1e-9] {
            let group = |from: f64| [0., 3e-13, 9e-13].map(|share| from * (1. + share));
            let (low, high) = (group(start), group(start * (1. + gap)));
            let mut rows: Vec<_> = low.iter().chain(&high).map(|&v| [v, FAR]).collect();
            let all: Vec<bool> = (0..6).map(|i| i >= 3).collect();
            let (fitted, predicted) = tree(&rows, &all);
            let CartNode::Split {
                left, threshold, ..
            } = fitted.nodes[0]
            else {
                panic!("no split for {start} and {gap}");
            };
            let CartNode::Leaf {
                n_obs,
                n_positive,
                probability,
                ..
            } = fitted.nodes[left]
            else {
                panic!("two levels");
            };
            let below: Vec<usize> = (0..6).filter(|&i| rows[i][0] <= threshold).collect();
            assert_eq!(below.len(), n_obs, "{start} {gap}");
            assert_eq!(below.iter().filter(|&&i| all[i]).count(), n_positive);
            assert!(below.iter().all(|&i| predicted[i] == probability));
            // The same in any order of the rows.
            rows.reverse();
            let turned: Vec<bool> = all.iter().rev().copied().collect();
            let mut back = tree(&rows, &turned).1;
            back.reverse();
            assert_eq!(back, predicted, "{start} {gap}");
        }
    }
}

#[test]
fn a_split_has_to_explain_what_is_asked_for() {
    // Ten yes and ten no. The split into 6 of 10 and 4 of 10 takes 0.02 off the impurity.
    let bought: Vec<bool> = (0..20)
        .map(|i| if i < 10 { i < 6 } else { i < 14 })
        .collect();
    let rows: Vec<[f64; 1]> = (0..20).map(|i| [f64::from(i / 10)]).collect();
    let rows: Vec<&[f64]> = rows.iter().map(|r| &r[..]).collect();
    for (least, nodes) in [(0.02, 3), (0.020_000_01, 1), (0.019, 3)] {
        let config = CartConfig {
            max_depth: 1,
            min_samples_leaf: 1,
            min_samples_split: 2,
            min_impurity_decrease: least,
            criterion: SplitCriterion::Gini,
        };
        let tree = fit_classification_tree(&rows, &bought, &config).unwrap();
        assert_eq!(tree.nodes.len(), nodes, "{least}");
    }
}

#[test]
fn a_cent_beside_a_return_of_a_million_is_a_purchase() {
    // An order of a cent on the day of a purchase and a return of a million, typed, and with a discount of 1.50.
    let discounts = [0., 114.7 - 113.2];
    for off in discounts {
        let list = 1_000_000.;
        let day = [
            (0, 20.),
            (40, list - off),
            (40, 0.01),
            (40, off - list),
            (70, 5.),
            (80, FAR),
        ];
        let bought = day.map(|(day, amount)| Transaction::new(7, day, amount));
        for policy in [
            NegativeAmountPolicy::NetWithinBucket,
            NegativeAmountPolicy::KeepSigned,
        ] {
            let config = CbsConfig::new(100, TimeUnit::Weeks).unwrap();
            let config = config.with_negative_amount_policy(policy);
            let found = prepare_cbs(&bought, &config).unwrap();
            assert_eq!(
                (found.customers[0].x, found.cancelled_buckets_excluded),
                (3, 0)
            );
            // The repeat spend is the cent alone when nothing else follows.
            let found = prepare_cbs(&bought[..4], &config).unwrap();
            let mean = found.customers[0].monetary_mean.unwrap();
            assert!((mean - 0.01).abs() < 1e-9, "{mean}");
            assert_eq!(found.to_gamma_gamma_histories().len(), 1);
        }
    }
    // Other days and customers do not widen the margin of a day.
    let bought = [
        (1, 0, 5.),
        (1, 9, 114.7 - 100.),
        (1, 9, -14.69),
        (1, 30, FAR),
        (2, 0, FAR),
    ];
    let bought = bought.map(|(who, day, amount)| Transaction::new(who, day, amount));
    let config = CbsConfig::new(100, TimeUnit::Weeks)
        .unwrap()
        .with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket);
    assert_eq!(prepare_cbs(&bought, &config).unwrap().customers[0].x, 2);
}

#[test]
fn a_cent_decides_when_it_is_real() {
    // Cash flows that miss the balance by a cent, and those that meet it.
    let paid = |last: f64| payback_period(&[-M[1], M[0], last], None).unwrap();
    assert_eq!((paid(0.01), paid(0.0)), (Some(2.), None));
    assert_eq!(payback_period(&[-FAR, 1.7e12, 0.24], None).unwrap(), None);

    // Expected payoffs with even odds.
    let best = |sure: f64| {
        let payoffs = vec![vec![M[0], FAR], vec![sure, FAR]];
        let problem = DecisionProblem::new(vec![0.5, 0.5], payoffs).unwrap();
        prior_analysis(&problem).unwrap().optimal_action
    };
    assert_eq!((best(M[1]), best(M[0])), (1, 0));

    // The least cost of two channels, and a cent more or less.
    let channel = |min_effort| ChannelSpec {
        curve: ResponseCurve::Hill {
            max: 100.,
            half_saturation: 10.,
            shape: 1.5,
        },
        unit_cost: 0.01,
        unit_margin: 1.,
        min_effort,
        max_effort: None,
    };
    let channels = [channel(1e8), channel(70.)];
    let least = 1_000_000.7;
    let efforts = |budget| optimize_fixed_budget(&channels, budget).map(|r| r.efforts);
    assert_eq!(efforts(least).unwrap(), [1e8, 70.]);
    assert!(efforts(least - 0.01).is_err());
    assert_ne!(efforts(least + 0.01).unwrap(), [1e8, 70.]);

    // A cost a cent below the price where demand ends.
    let fit = linear_demand_fit(&[1., 2., 3.], &[9., 8., 7.]).unwrap();
    let fit = LinearDemandFit {
        intercept: 1e6,
        slope: -1.,
        ..fit
    };
    assert!(fit.profit_maximizing_price(1e6).is_err());
    assert!(fit.profit_maximizing_price(999_999.99).unwrap() < 1e6);

    // A customer who is worth a cent more than the acquisition cost.
    let customer = |acquisition_cost| {
        clv_elasticities(&GrowingMarginSpec {
            initial_margin: M[0],
            retention: 0.,
            growth_rate: 0.,
            discount_rate: 0.,
            retention_cost: 0.,
            acquisition_cost,
            timing: Paid::BeginningOfPeriod,
            horizon: Some(1),
        })
    };
    assert!(customer(M[0]).is_err());
    assert!(customer(999_999.99).is_ok());
    let cohort = |cost: f64| CohortAcquisition {
        period: 0,
        count: 1.,
        acquisition_cost: cost,
        value: CohortValue::DirectClv(M[1]),
    };
    let equity = |cost| customer_equity(&[cohort(cost)], 0., None).unwrap();
    assert!((equity(M[0]).total_equity - 0.01).abs() < 1e-9);
    assert_eq!(equity(M[1]).total_equity, 0.);

    // Times that miss the capacity by a hundredth.
    let pool = |capacity| {
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 1e6,
            practical_capacity: capacity,
            driver_unit_times: &[0.01],
            cases: &[TdabcCase {
                base_time: M[0],
                driver_counts: &[1.],
            }],
        })
        .unwrap()
        .unused_capacity_cost
    };
    assert_eq!(pool(M[1]), 0.);
    assert!(pool(M[1] + 0.01) > 0.);
}

#[test]
fn a_step_in_a_sample_is_an_effect() {
    let roas = |treated: &[f64]| {
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[M[0], M[0], FAR],
            control_spend: &[1., 2., 3.],
            treatment_outcomes: treated,
            treatment_spend: &[4., 5., 6.],
            contribution_margin: None,
        })
        .unwrap()
        .incremental_outcome
    };
    assert_eq!(roas(&[M[0], M[0], FAR]), 0.);
    assert!(roas(&[M[1], M[1], FAR]) > 0.006);

    let audit = |outcomes: &[f64]| {
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[M[0], M[1], FAR],
            labeled_outcomes: outcomes,
            unlabeled_predictions: &[4., 4.],
            confidence_level: 0.95,
        })
        .unwrap()
        .rectifier_variance
    };
    assert_eq!(audit(&[M[0] - 0.5, M[1] - 0.5, FAR - 0.5]), 0.);
    assert!(audit(&[M[0], M[0], FAR]) > 1e-6);

    // Half of each of the first two donors, and a cent beside that in one period.
    let ratio = |off: f64| {
        let donors: [&[f64]; 3] = [&[1e6, 30.2, 8.4], &[2e6, 10.4, 9.6], &[4e6, 90.1, 5.5]];
        let r = synthetic_control(&SyntheticControlInput {
            treated_pre: &[1.5e6, 20.3 + off, 9.],
            donors_pre: &donors,
            predictor_weights: None,
            treated_post: &[12.],
            donors_post: &[&[3.], &[4.], &[5.]],
        });
        r.unwrap().post_pre_rmse_ratio
    };
    assert_eq!(ratio(0.), None);
    assert!(ratio(0.01).is_some());

    let better = |model: f64| {
        rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &[5., M[1], M[0], M[1]],
            model_forecasts: &[model],
            initial_window: 3,
            horizon: 1,
            seasonal_period: 1,
        })
        .unwrap()
        .percent_better
    };
    // The benchmark misses by a cent. So does a forecast of two cents, and a forecast of one does not.
    assert_eq!((better(1e6 + 0.02), better(M[1])), (0., 100.));
}

#[test]
fn a_score_a_step_from_the_mean_is_on_its_side() {
    let quadrant = |scores: [f64; 3]| {
        let map = importance_performance(&scores, &[1.; 3], &IpaThresholds::default()).unwrap();
        map.drivers[0].quadrant
    };
    // The mean is 0.2 on paper, and a last typed digit above it.
    assert_eq!(quadrant([0.2, 0.1, 0.3]), IpaQuadrant::KeepUpGoodWork);
    let above = quadrant([0.2, 0.1, 0.300_001]);
    assert_eq!(above, IpaQuadrant::PossibleOverkill);
    assert_eq!(
        quadrant([1e6, 999_999.99, M[1]]),
        IpaQuadrant::KeepUpGoodWork
    );
    let above = quadrant([1e6, 1e6, M[1]]);
    assert_eq!(above, IpaQuadrant::PossibleOverkill);
}

#[test]
fn a_level_a_step_from_its_limit_is_inside() {
    let next = |alpha_t: f64| {
        aci_step(&AciStepInput {
            alpha_t,
            target_alpha: 0.1,
            gamma: 0.05,
            missed: true,
        })
        .unwrap()
    };
    let zero = next(0.045);
    assert_eq!(
        (zero.next_alpha, zero.next_regime),
        (0., AciRegime::CoverAll)
    );
    assert_eq!(next(0.045_000_000_1).next_regime, AciRegime::Interior);
    assert!(next(0.044_999_999_9).next_alpha < 0.);
    // Up from 0.9 in twenty steps of 0.005 and on. The level reaches 1 on paper and stays a step above it.
    let run = aci_trajectory(&AciTrajectoryInput {
        initial_alpha: 0.9,
        target_alpha: 0.1,
        gamma: 0.05,
        missed_history: &[false; 21],
    })
    .unwrap();
    assert_eq!((run.levels[20], run.empty_set_steps), (1., 1));
    assert!(run.levels[19] < 1. && run.levels[21] > 1.);

    let interval = |pred_upper: f64| {
        let r = cqr_interval(&CqrInput {
            cal_lower: &[M[0]; 19],
            cal_upper: &[1e6 + 0.6; 19],
            cal_y: &[1e6 + 0.3; 19],
            pred_lower: 14.1,
            pred_upper,
            alpha: 0.1,
        });
        let r = r.unwrap();
        r.upper - r.lower
    };
    // The correction takes 0.3 off each side.
    assert!(interval(14.7) >= 0. && interval(14.7) < 1e-9);
    assert!((interval(14.71) - 0.01).abs() < 1e-9);
    assert!((interval(14.69) + 0.01).abs() < 1e-9);
}

#[test]
fn a_bundle_price_is_reached_on_paper_or_not_at_all() {
    let buys = |profile, price| {
        let costs = UnitCosts::additive(0., 0.);
        let r = evaluate_bundling(&[profile], costs, PriceMenu::pure_bundling(price)).unwrap();
        (r.choices[0], r.consumer_surplus)
    };
    let both = ReservationProfile::additive(0.7, 0.1);
    assert!(both.effective_bundle_value() < 0.8);
    assert_eq!(buys(both, 0.8), (ConsumerChoice::Bundle, 0.));
    for price in [0.8_f64.next_up(), 0.81, 0.800_001] {
        assert_eq!(buys(both, price).0, ConsumerChoice::None, "{price}");
    }
    // A bundle value that the caller gives is compared as stored.
    let given = ReservationProfile::with_bundle_value(0.7, 0.1, 0.8_f64.next_down(), 1.);
    assert_eq!(buys(given, 0.8).0, ConsumerChoice::None);
}

/// Six levels in cents, each once as typed and four times calculated, which often differs from it in the last digits.
/// The order is drawn.
struct Limits {
    stored: Vec<f64>,
    yes: Vec<bool>,
}

fn limits() -> impl Iterator<Item = Limits> {
    let mut state = 20_261_224_u64;
    let mut draw = move |n: u64| {
        state =
            (state.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    (0..300).map(move |_| {
        let levels: Vec<f64> = (0..6).map(|i| (2 + 15 * i + draw(14)) as f64).collect();
        let mut rows = vec![];
        for level in levels {
            let typed = level / 100.;
            for i in 0..5 {
                let far = draw(999) as f64;
                let stored = if i == 0 {
                    typed
                } else {
                    (far + level) / 100. - far / 100.
                };
                rows.push((draw(1 << 20), stored, draw(2) == 0));
            }
        }
        rows.sort_by_key(|row| row.0);
        rows[0].2 = true;
        Limits {
            stored: rows.iter().map(|r| r.1).collect(),
            yes: rows.iter().map(|r| r.2).collect(),
        }
    })
}

fn count(values: &[f64], is: impl Fn(f64) -> bool) -> usize {
    values.iter().filter(|&&v| is(v)).count()
}

#[test]
fn a_reported_score_selects_the_reported_rows() {
    for Limits { stored, yes } in limits() {
        let at_least = |limit: f64| count(&stored, |v| v >= limit);
        let above = |limit: f64| count(&stored, |v| v > limit);
        let curve = targeting_profit_curve(&stored, &yes, 1., 2.5).unwrap();
        for p in &curve.points {
            assert_eq!(at_least(p.threshold), p.cumulative_contacted);
        }
        for cut in [curve.theoretical_cutoff, curve.empirical_optimal] {
            assert_eq!(cut.threshold.map_or(0, at_least), cut.contacted);
        }
        let arm: Vec<bool> = (0..stored.len()).map(|i| i % 2 == 0).collect();
        // Six bins of five rows end where the levels end. Four and seven part a level.
        for n_bins in [1, 4, 6, 7] {
            let lift = lift_table(&stored, &yes, n_bins).unwrap();
            let qini = qini_curve(&stored, &arm, &yes, n_bins).unwrap();
            for point in &qini.points {
                assert_eq!(at_least(point.score), point.targeted);
            }
            let bins = lift
                .bins
                .iter()
                .map(|b| (b.count, b.min_score, b.max_score));
            let of_qini = qini
                .bins
                .iter()
                .map(|b| (b.count, b.min_score, b.max_score));
            assert!(bins.clone().eq(of_qini));
            let mut before = 0;
            for (rows, lowest, highest) in bins {
                assert!(above(highest) <= before, "{highest}");
                assert!(at_least(lowest) >= before + rows, "{lowest}");
                before += rows;
                if n_bins == 1 || n_bins == 6 {
                    assert_eq!((above(highest), at_least(lowest)), (before - rows, before));
                }
            }
        }
    }
}

#[test]
fn a_curve_answers_at_every_stored_time() {
    for Limits { stored, yes } in limits() {
        let latest = stored.iter().copied().fold(0., f64::max);
        let rows = stored.iter().zip(&yes);
        let curve: Vec<_> = rows.map(|(&t, &e)| SurvivalObs::new(t, e)).collect();
        let curve = kaplan_meier(&curve, 0.95).unwrap();
        let rows = stored.iter().zip(&yes).enumerate();
        let causes: Vec<_> = rows
            .map(|(i, (&time, &e))| CompetingRiskObs {
                time,
                cause: e.then_some(i % 2),
            })
            .collect();
        let risks = competing_risks_cif(&CompetingRisksInput {
            observations: &causes,
            n_causes: 2,
        })
        .unwrap();
        assert_eq!((curve.max_time, risks.max_time), (latest, latest));
        for &t in &stored {
            // The share that is left after every event up to the time, counted from the rows.
            let mut left = 1.;
            let mut seen: Vec<f64> = vec![];
            for (&at, &e) in stored.iter().zip(&yes) {
                if e && at <= t && !seen.contains(&at) {
                    let events = stored.iter().zip(&yes).filter(|(v, e)| **v == at && **e);
                    left *= 1. - events.count() as f64 / count(&stored, |v| v >= at) as f64;
                    seen.push(at);
                }
            }
            assert!((curve.survival_at(t).unwrap() - left).abs() < 1e-12);
            assert!((risks.overall_survival_at(t).unwrap() - left).abs() < 1e-12);
        }
        if let Some(median) = curve.median_survival {
            assert!(curve.survival_at(median).unwrap() <= 0.5);
        }
    }
}

#[test]
fn a_reported_loss_leaves_the_reported_share_above_it() {
    for Limits { stored, .. } in limits() {
        let n = stored.len() as f64;
        let quantiles = [0.1, 1. / 6., 0.5, 0.75, 0.9];
        for point in weighted_exceedance_curve(&WeightedExceedanceInput {
            losses: &stored,
            weights: None,
            quantiles: &quantiles,
        })
        .unwrap()
        {
            let above = count(&stored, |v| v > point.loss) as f64;
            assert_eq!(point.exceedance_probability, above / n);
        }
        let ones = vec![1.; stored.len()];
        for confidence_level in [0.1, 0.5, 0.75, 0.9] {
            let tail = weighted_cvar(&WeightedCvarInput {
                losses: &stored,
                weights: &ones,
                confidence_level,
            })
            .unwrap();
            let up_to = count(&stored, |v| v <= tail.var);
            let below = count(&stored, |v| v < tail.var);
            assert!(up_to as f64 >= confidence_level * n && confidence_level * n > below as f64);
            if tail.var_upper > tail.var {
                assert_eq!(count(&stored, |v| v < tail.var_upper), up_to);
            }
        }
    }
}

#[test]
fn the_marginal_ratio_parts_those_who_are_funded() {
    for Limits { stored, .. } in limits() {
        let costs = vec![1.; stored.len()];
        for budget in [3., 5., 12., 28.] {
            let input = FractionalUpliftInput {
                uplifts: &stored,
                costs: &costs,
                budget,
            };
            let funded = fractional_uplift_allocation(&input).unwrap();
            for (&ratio, &p) in stored.iter().zip(&funded.probabilities) {
                assert_eq!(ratio > funded.marginal_ratio, p == 1., "{ratio} {p}");
            }
        }
    }
}

#[test]
fn a_mean_threshold_gives_the_reported_quadrants() {
    // The mean of these is stored as the lower one.
    let whole = [2f64.powi(53) - 1., 2f64.powi(53)];
    let ipa = importance_performance(&whole, &whole, &IpaThresholds::default()).unwrap();
    assert_eq!(ipa.importance_threshold, whole[1]);
    assert_eq!(ipa.drivers[0].quadrant, IpaQuadrant::LowPriority);
    for Limits { stored, .. } in limits() {
        // The middle level is the mean of the three on paper.
        let near: Vec<f64> = stored
            .iter()
            .flat_map(|v| [v - 0.01, *v, v + 0.01])
            .collect();
        for scores in [&stored[..], &near[..3], &near[30..33], &near] {
            let ipa = importance_performance(scores, scores, &IpaThresholds::default()).unwrap();
            assert_eq!(ipa.importance_threshold, ipa.performance_threshold);
            for driver in &ipa.drivers {
                let high = driver.importance >= ipa.importance_threshold;
                assert_eq!(
                    high,
                    driver.quadrant == IpaQuadrant::KeepUpGoodWork,
                    "{scores:?}"
                );
            }
        }
    }
}

#[test]
fn every_probability_is_in_the_bin_that_reports_it() {
    for Limits { stored, yes } in limits() {
        for n_bins in [3, 10, 20, 100] {
            let bins = calibration_diagnostics(&stored, &yes, n_bins).unwrap().bins;
            for bin in &bins {
                assert_eq!(
                    count(&stored, |p| bin.lower <= p && p < bin.upper),
                    bin.count
                );
            }
        }
    }
}

#[test]
fn a_contact_pays_by_its_stored_probability() {
    // The threshold is 0.3, and 0.1 + 0.2 is stored as a number above it. That contact alone is worth its cost.
    let near = [0.3, 0.1 + 0.2];
    let curve = targeting_profit_curve(&near, &[false, true], 3., 10.).unwrap();
    let cut = curve.theoretical_cutoff;
    assert_eq!((cut.threshold, cut.contacted), (Some(near[1]), 1));
    assert_eq!((cut.positives, cut.realized_profit), (1, 7.));
}

#[test]
fn numbers_a_step_apart_are_never_one_group() {
    // Three whole numbers that are stored exactly.
    let whole = [WHOLE, WHOLE + 2., WHOLE + 4.];
    let bought = [false, false, true];
    assert_eq!(auroc_and_gini(&whole, &bought).unwrap().auroc, 1.);
    assert_eq!(tree(&whole.map(|v| [v, 0.]), &bought).1, [0., 0., 1.]);
    let rows = whole.map(|t| SurvivalObs::new(t, true));
    assert_eq!(kaplan_meier(&rows, 0.95).unwrap().steps.len(), 3);
    let point = above(&whole, 0.4);
    assert_eq!((point.0, point.1), (whole[1], 1. / 3.));

    // A third number with more decimals changes nothing between the first two.
    for third in [1_700_000_001., 1_700_000_001.000_000_2] {
        let times = [1.7e9, 1.7e9 + 0.001, third];
        let area = auroc_and_gini(&times, &[false, true, true]).unwrap().auroc;
        assert_eq!(area, 1.);
        let rows = times.map(|t| SurvivalObs::new(t, true));
        let first = &kaplan_meier(&rows, 0.95).unwrap().steps[0];
        assert!((first.survival - 2. / 3.).abs() < 1e-15);
    }
}

/// The loss at a quantile, and the share of the losses above it.
fn above(losses: &[f64], quantile: f64) -> (f64, f64) {
    let points = weighted_exceedance_curve(&WeightedExceedanceInput {
        losses,
        weights: None,
        quantiles: &[quantile],
    });
    let points = points.unwrap();
    (points[0].loss, points[0].exceedance_probability)
}

#[test]
fn the_three_tail_functions_agree() {
    let [a, b] = CALCULATED;
    let mut twenty = vec![0.; 18];
    twenty.extend([a, b]);
    for (losses, confidence_level) in [(twenty, 0.95), (vec![0., a, b, b], 0.5)] {
        for turn in 0..losses.len() {
            let mut losses = losses.clone();
            losses.rotate_left(turn);
            let plain = cvar(&CvarInput {
                losses: &losses,
                confidence_level,
            })
            .unwrap();
            let weighted = weighted_cvar(&WeightedCvarInput {
                losses: &losses,
                weights: &vec![1.; losses.len()],
                confidence_level,
            })
            .unwrap();
            // 95 percent of 20 losses and 50 percent of 4 end at a, and b is the next.
            assert_eq!((plain.var, plain.var_upper), (a, b));
            assert_eq!((weighted.var, weighted.var_upper), (a, b));
            assert!((plain.cvar - weighted.cvar).abs() < 1e-15);
            assert!((plain.tail_excess - weighted.tail_excess).abs() < 1e-15);
            assert_eq!(above(&losses, confidence_level).0, a);
        }
    }
}

#[test]
fn a_cent_counts_beside_amounts_that_are_in_both_arms() {
    let roas = |control: &[f64], treated: &[f64]| {
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: control,
            control_spend: &vec![0.; control.len()],
            treatment_outcomes: treated,
            treatment_spend: &vec![1.; treated.len()],
            contribution_margin: None,
        })
        .unwrap()
    };
    let b = CALCULATED[1];
    let small = roas(&[FAR, M[0], b], &[FAR, M[1], b]);
    assert!((small.incremental_outcome - 0.01 / 3.).abs() < 1e-11);
    assert!((small.iroas - 0.01 / 3.).abs() < 1e-11);
    assert!((small.break_even_margin.unwrap() - 300.).abs() < 1e-5);

    let common: Vec<f64> = (0..20_000).map(|i| 500_000.1 + f64::from(i % 41)).collect();
    let arm = |amount: f64| [&common[..], &[amount, b]].concat();
    let large = roas(&arm(M[0]), &arm(M[1])).incremental_outcome;
    assert!((large / (0.01 / 20_002.) - 1.).abs() < 1e-6, "{large}");

    // Two of four. The first is in both choices, and a cent decides about the second.
    let chosen = |uplifts: [f64; 4]| {
        let input = UpliftKnapsackInput {
            uplifts: &uplifts,
            costs: &[1; 4],
            budget: 2,
        };
        budgeted_uplift_knapsack(&input).unwrap().selected_indices
    };
    assert_eq!(chosen([FAR, M[0], M[1], b]), [0, 2]);
    assert_eq!(chosen([FAR, M[1], M[0], b]), [0, 1]);
}

#[test]
fn a_rate_of_zero_is_no_rate() {
    for (flows, period) in [
        (&[-1_000_000.10, 1_000_000.099_999][..], None),
        (&[-FAR, 1.7e12, 0.24], None),
        (&[-FAR, 1.7e12, 0.25], Some(2.)),
        (&[-0.40, 0.10, 0.30], Some(2.)),
    ] {
        for rate in [None, Some(0.)] {
            assert_eq!(payback_period(flows, rate).unwrap(), period, "{flows:?}");
        }
    }
    let plan = CohortPlan {
        acquisition_period: 0,
        initial_customers: 1.,
        cac_per_customer: 2_000_000.199_999,
        revenue_per_active: 1_000_000.099_999,
        variable_cost_rate: 0.,
        retention_cost_per_active: 0.,
        revenue_growth_rate: 0.,
        survival: SurvivalModel::ConstantRetention(1.),
    };
    let short = unit_economics(&plan, 1, 0., 12).unwrap();
    assert!(short.net_ltv < 0.);
    assert_eq!(short.cac_payback_periods_undiscounted, None);
    assert_eq!(short.cac_payback_periods_discounted, None);
}

#[test]
fn times_are_rounded_to_the_unit_they_mean() {
    // A censored time and an event of 1.50 on paper, and one later subject.
    let curve = |[censored, event]: [f64; 2]| {
        let rows = [
            SurvivalObs::new(censored, false),
            SurvivalObs::new(event, true),
            SurvivalObs::new(2., false),
        ];
        kaplan_meier(&rows, 0.95).unwrap().steps[0].survival
    };
    assert_eq!(curve(CALCULATED), 0.5);
    let rounded = CALCULATED.map(|t| (t * 100.).round() / 100.);
    assert!((curve(rounded) - 2. / 3.).abs() < 1e-15);
}

/// Sums that the library makes itself: `f` returns what the reader gets and what the typed numbers give on paper.
fn on_paper<A: Debug, B: Debug>(name: &str, input: &str, f: impl Fn(&mut Draw) -> (A, B)) {
    for i in 0..400_u64 {
        let (got, paper) = f(&mut Draw(0x0a11_5eed_0000_0005 ^ (i << 20)));
        let (got, paper) = (format!("{got:?}"), format!("{paper:?}"));
        let wrong = difference(&paper, &got, 1e-9, 1e-11);
        assert_eq!(wrong, None, "{name}, {input}, case {i}");
    }
}

/// The same question with amounts in cents, which are whole numbers and add up exactly, and in typed units.
/// `f` returns what does not depend on the unit.
fn own<T: Debug>(name: &str, input: &str, f: impl Fn(&mut Draw, &dyn Fn(u32) -> f64) -> T) {
    on_paper(name, input, |g| {
        let cents = f(&mut Draw(g.0), &|n| f64::from(n));
        (f(g, &|n| f64::from(n) / 100.), cents)
    });
}

fn ok<T>(value: T) -> Result<T, marketing::Error> {
    Ok(value)
}

#[test]
#[rustfmt::skip]
fn typed_amounts_add_up() {
    // Two purchases and the refund of both on one day, and a purchase that stands.
    let refunded = |g: &mut Draw, u: &dyn Fn(u32) -> f64| {
        let (a, b, c) = (50 + g.n(9_000), 50 + g.n(9_000), 50 + g.n(9_000));
        [(1, 0, u(c)), (1, 40, u(a)), (1, 40, u(b)), (1, 40, -u(a + b)), (1, 80, u(c)), (1, 85, u(a)), (2, 3, u(b)), (2, 30, u(c))]
            .map(|(who, day, amount)| Transaction::new(who, day, amount))
    };
    for policy in [NegativeAmountPolicy::NetWithinBucket, NegativeAmountPolicy::KeepSigned] {
        let input = format!("a day that adds up to zero, {policy:?}");
        own("clv_prep::prepare_cbs", &input, |g, u| {
            prepare_cbs(&refunded(g, u), &CbsConfig::new(100, TimeUnit::Weeks).unwrap().with_negative_amount_policy(policy))
                .map(|c| c.customers.iter().map(|c| (c.x, c.t_x)).collect::<Vec<_>>())
        });
        own("clv_prep::prepare_cbs_split", &input, |g, u| {
            prepare_cbs_split(&refunded(g, u), &CbsConfig::new(60, TimeUnit::Weeks).unwrap().with_holdout_end(100).with_negative_amount_policy(policy))
                .map(|c| c.customers.iter().map(|c| (c.calibration.x, c.calibration.t_x, c.holdout_transactions)).collect::<Vec<_>>())
        });
        own("clv_prep::assess_cbs_regularity", &input, |g, u| {
            assess_cbs_regularity(&refunded(g, u), &CbsConfig::new(100, TimeUnit::Weeks).unwrap().with_negative_amount_policy(policy))
        });
        own("clv_prep::prepare_bgbb_summaries", &input, |g, u| {
            let config = BgBbConfig::uniform(0, 10, 10).unwrap().with_negative_amount_policy(policy);
            prepare_bgbb_summaries(&refunded(g, u), &config).map(|b| b.customers.iter().map(|c| (c.x, c.t_x, c.n)).collect::<Vec<_>>())
        });
        own("clv_prep::prepare_rfm_inputs", &input, |g, u| {
            prepare_rfm_inputs(&refunded(g, u), &RfmConfig::new(100).with_negative_amount_policy(policy)).map(|r| r.customers.iter().map(|c| (c.recency_days, c.frequency)).collect::<Vec<_>>())
        });
    }
    on_paper("clv_prep::prepare_sbg_cohort", "a last day at the end of a period", |g| {
        // Periods of 7.5, 30.4 or 91.3 days, and a whole number of them.
        let tenths = [75, 304, 913][g.n(3) as usize];
        let periods = 10 * (1 + g.n(6));
        let days = i64::from(tenths * periods / 10);
        let gone = Subscription::new(0, Some(days)).unwrap();
        let stays = Subscription::new(0, None).unwrap();
        let c = prepare_sbg_cohort(&[gone, stays], days, f64::from(tenths) / 10.).map(|c| c.survivors.len());
        (c, ok(periods as usize + 1))
    });

    own("bundling::evaluate_bundling", "bundle price equal to the two values", |g, u| {
        let (a, b) = (50 + g.n(3_000), 50 + g.n(3_000));
        let buyers = [ReservationProfile::additive(u(a), u(b)), ReservationProfile::additive(u(a + 100), u(b))];
        evaluate_bundling(&buyers, UnitCosts::additive(u(10), u(20)), PriceMenu::pure_bundling(u(a + b))).map(|e| (e.choices, e.weight_bundle))
    });
    type Optimize = fn(&[ReservationProfile], UnitCosts) -> Result<BundlingEvaluation, marketing::Error>;
    let optimize: [(&str, Optimize); 2] = [
        ("bundling::optimize_pure_components", optimize_pure_components),
        ("bundling::optimize_pure_bundling", optimize_pure_bundling),
    ];
    let buyers = |g: &mut Draw, u: &dyn Fn(u32) -> f64| -> Vec<ReservationProfile> {
        (0..4).map(|_| ReservationProfile::additive(u(10 * g.n(30)), u(10 * g.n(30)))).collect()
    };
    for (name, optimize) in optimize {
        own(name, "values and costs", |g, u| {
            let one = u(100);
            optimize(&buyers(g, u), UnitCosts::additive(u(10 * g.n(9)), u(10 * g.n(9)))).map(|e| (e.choices, e.profit / one, e.consumer_surplus / one, [e.menu.p1, e.menu.p2, e.menu.p_bundle].map(|p| p.map(|p| p / one))))
        });
    }
    own("bundling::compare_bundling_strategies", "values and costs", |g, u| {
        compare_bundling_strategies(&buyers(g, u), UnitCosts::additive(u(10 * g.n(9)), u(10 * g.n(9)))).map(|c| c.optimal_strategy)
    });

    own("projections::payback_period", "flows that add up to zero at the end", |g, u| {
        let flows: Vec<u32> = (0..5).map(|_| 100 + g.n(5_000)).collect();
        let back: Vec<f64> = [-u(flows.iter().sum())].into_iter().chain(flows.iter().map(|&f| u(f))).collect();
        payback_period(&back, None)
    });
    on_paper("projections::payback_period", "discounted flows that add up to zero at the end", |g| {
        // At 10 percent the flows are worth a and b today.
        let (a, b) = (100 + g.n(900), 100 + g.n(900));
        let units = |n: u32, one: u32| f64::from(n) / f64::from(one);
        let p = payback_period(&[-units(a + b, 100), units(a * 11, 1_000), units(b * 121, 10_000)], Some(0.1));
        (p, ok(Some(2.)))
    });
    let plan = |g: &mut Draw, u: &dyn Fn(u32) -> f64| {
        // A margin of 40 percent, kept at once for periods 0 to 4.
        let revenue = 100 * (1 + g.n(60));
        let service = g.n(20);
        let cac = 5 * (revenue * 2 / 5 - service);
        CohortPlan { acquisition_period: 0, initial_customers: 1., cac_per_customer: u(cac), revenue_per_active: u(revenue), variable_cost_rate: 0.6, retention_cost_per_active: u(service), revenue_growth_rate: 0., survival: SurvivalModel::ConstantRetention(1.) }
    };
    own("projections::unit_economics", "acquisition cost paid back in the last period", |g, u| {
        unit_economics(&plan(g, u), 4, 0., 2).map(|e| (e.cac_payback_periods_undiscounted, e.cac_payback_periods_discounted))
    });
    own("projections::unit_economics", "service cost equal to the margin", |g, u| {
        let margin = plan(g, u);
        let service = 40 * (1 + g.n(60));
        let e = unit_economics(&CohortPlan { cac_per_customer: u(500), revenue_per_active: u(service / 2 * 5), retention_cost_per_active: u(service), ..margin }, 4, 0., 2);
        e.map(|e| (e.cohort_irr, e.cac_payback_periods_undiscounted))
    });

    own("costing::tdabc_pool", "times that add up to the capacity", |g, u| {
        let (a, b, c) = (1 + g.n(900), 1 + g.n(900), 1 + g.n(900));
        let counts = [[f64::from(1 + g.n(9)), 1.], [2., f64::from(1 + g.n(9))]];
        let total = counts.iter().map(|n| c + a * n[0] as u32 + b * n[1] as u32).sum();
        let cases = counts.each_ref().map(|n| TdabcCase { base_time: u(c), driver_counts: n });
        tdabc_pool(&TdabcPoolInput { supplied_cost: 1_000., practical_capacity: u(total), driver_unit_times: &[u(a), u(b)], cases: &cases })
            .map(|p| (p.over_capacity, p.unused_capacity_cost, p.utilization_ratio))
    });

    on_paper("markov::customer_equity", "equity that adds up to zero", |g| {
        // The second cohort loses what the first earns.
        let (n, gain) = (1 + g.n(9), 1 + g.n(900));
        let cohort = |count: u32, cost: u32, value: u32| CohortAcquisition { period: 0, count: f64::from(count), acquisition_cost: f64::from(cost) / 100., value: CohortValue::DirectClv(f64::from(value) / 100.) };
        let cost = 1 + g.n(900);
        let e = customer_equity(&[cohort(n, cost, cost + gain), cohort(1, 5_000 + n * gain, 5_000)], 0., None).map(|e| e.elasticities.acquisition_cost_elasticity);
        (e, ok(None::<f64>))
    });

    on_paper("bass::estimate_trial_potential", "shares that add up to 1", |g| {
        let a = g.n(10_001);
        (estimate_trial_potential(1_000., f64::from(a) / 10_000., f64::from(10_000 - a) / 10_000., 0.8, 0.3).is_ok(), true)
    });

    let channel = |cost: f64, min: f64| ChannelSpec { curve: ResponseCurve::Hill { max: 100., half_saturation: 10., shape: 1.5 }, unit_cost: cost, unit_margin: 1., min_effort: min, max_effort: None };
    on_paper("allocation::optimize_fixed_budget", "budget equal to the least cost", |g| {
        let channels: Vec<[u32; 2]> = (0..3).map(|_| [1 + g.n(500), 1 + g.n(500)]).collect();
        let budget = channels.iter().map(|[c, m]| c * m).sum::<u32>();
        let specs: Vec<ChannelSpec> = channels.iter().map(|&[c, m]| channel(f64::from(c) / 100., f64::from(m) / 100.)).collect();
        (optimize_fixed_budget(&specs, f64::from(budget) / 10_000.).map(|r| r.efforts.len()), ok(3))
    });
}

#[test]
#[rustfmt::skip]
fn typed_costs_and_splits_add_up() {
    let share = |n: u32| f64::from(n) / 100.;

    own("targeting::budgeted_uplift_knapsack", "uplifts that add up to another", |g, u| {
        let (a, b) = (1 + g.n(90), 1 + g.n(90));
        // The third candidate alone brings as much as the first two, for less.
        budgeted_uplift_knapsack(&UpliftKnapsackInput { uplifts: &[u(a), u(b), u(a + b)], costs: &[2, 2, 3], budget: 4 }).map(|k| k.selected_indices)
    });
    own("targeting::fractional_uplift_allocation", "costs that add up to the budget", |g, u| {
        let costs: Vec<u32> = (0..4).map(|_| 1 + g.n(900)).collect();
        let list: Vec<f64> = costs.iter().map(|&c| u(c)).collect();
        fractional_uplift_allocation(&FractionalUpliftInput { uplifts: &[9., 8., 7., 0.01], costs: &list, budget: u(costs[..3].iter().sum()) }).map(|f| f.probabilities)
    });
    on_paper("targeting::fit_classification_tree", "a split that explains what is asked for", |g| {
        // Ten yes and ten no, split into ten and ten with 5 + k and 5 - k yes: the impurity falls by k k / 50.
        let k = 1 + g.n(4);
        let y: Vec<bool> = (0..20).map(|i| if i < 10 { i < 5 + k } else { i < 15 - k }).collect();
        let x: Vec<[f64; 1]> = (0..20).map(|i| [f64::from(i / 10)]).collect();
        let rows: Vec<&[f64]> = x.iter().map(|r| &r[..]).collect();
        let config = CartConfig { criterion: SplitCriterion::Gini, min_samples_leaf: 1, min_samples_split: 2, min_impurity_decrease: share(2 * k * k), ..CartConfig::default() };
        (fit_classification_tree(&rows, &y, &config).map(|t| t.nodes.len()), ok(3))
    });
    on_paper("targeting::fit_classification_tree", "a split that explains nothing", |g| {
        // The same rate on both sides of the only split.
        let (yes, no, times) = (1 + g.n(4) as usize, 1 + g.n(4) as usize, 2 + g.n(3) as usize);
        let block = |n: usize| (0..n * yes).map(|_| true).chain((0..n * no).map(|_| false)).collect::<Vec<_>>();
        let (left, right) = (block(1), block(times));
        let x: Vec<[f64; 1]> = left.iter().map(|_| [1.]).chain(right.iter().map(|_| [2.])).collect();
        let rows: Vec<&[f64]> = x.iter().map(|r| &r[..]).collect();
        let criterion = if g.n(2) == 0 { SplitCriterion::Gini } else { SplitCriterion::Entropy };
        let tree = fit_classification_tree(&rows, &[left, right].concat(), &CartConfig { criterion, min_samples_leaf: 1, min_samples_split: 2, ..CartConfig::default() });
        (tree.map(|t| t.nodes.len()), ok(1))
    });
}

#[test]
#[rustfmt::skip]
fn typed_weights_add_up() {
    let share = |n: u32| f64::from(n) / 100.;
    // Two to nine scenarios weigh 95 percent together, and two weigh the rest.
    let near = |g: &mut Draw, u: &dyn Fn(u32) -> f64| -> (Vec<f64>, Vec<f64>) {
        let mut parts: Vec<u32> = (0..1 + g.n(8)).map(|_| 1 + g.n(11)).collect();
        parts.push(95 - parts.iter().sum::<u32>());
        parts.extend([3, 2]);
        ((1..=parts.len() as u32).map(f64::from).collect(), parts.into_iter().map(u).collect())
    };
    own("risk::weighted_cvar", "weights that add up to the confidence level", |g, u| {
        let (losses, weights) = near(g, u);
        weighted_cvar(&WeightedCvarInput { losses: &losses, weights: &weights, confidence_level: 0.95 }).map(|c| (c.var, c.var_upper, c.cvar))
    });
    own("risk::weighted_exceedance_curve", "weights that add up to the confidence level", |g, u| {
        let (losses, weights) = near(g, u);
        weighted_exceedance_curve(&WeightedExceedanceInput { losses: &losses, weights: Some(&weights), quantiles: &[0.5, 0.95] }).map(|c| c.iter().map(|p| p.loss).collect::<Vec<_>>())
    });
    on_paper("risk::cvar", "a confidence level between two scenarios", |g| {
        let n = 20 * (1 + g.n(9));
        let losses: Vec<f64> = (1..=n).map(f64::from).collect();
        (cvar(&CvarInput { losses: &losses, confidence_level: 0.95 }).map(|c| (c.var, c.var_upper)), ok((f64::from(n / 20 * 19), f64::from(n / 20 * 19 + 1))))
    });

    on_paper("driver::importance_performance", "a score equal to the mean", |g| {
        let m = 200 + g.n(500);
        let mut scores = vec![share(m)];
        for _ in 0..5 {
            let (d, e) = (1 + g.n(90), 1 + g.n(90));
            scores.extend([m - d - e, m + d, m + e].map(share));
        }
        let mut performances = [1.; 16];
        performances[0] = 9.;
        let i = importance_performance(&scores, &performances, &IpaThresholds::means()).map(|i| i.drivers[0].quadrant);
        (i, ok(IpaQuadrant::KeepUpGoodWork))
    });
}

#[test]
#[rustfmt::skip]
fn typed_levels_add_up() {
    let share = |n: u32| f64::from(n) / 100.;

    own("clv_prep::CbsSummary::to_gamma_gamma_histories", "later purchases that add up to zero, kept", |g, u| {
        let (a, b, c) = (50 + g.n(9_000), 50 + g.n(9_000), 50 + g.n(9_000));
        let bought = [(0, u(c)), (20, u(a)), (30, u(b)), (40, -u(a + b))].map(|(day, amount)| Transaction::new(1, day, amount));
        prepare_cbs(&bought, &CbsConfig::new(100, TimeUnit::Weeks).unwrap().with_negative_amount_policy(NegativeAmountPolicy::KeepSigned)).map(|c| c.to_gamma_gamma_histories().len())
    });
    own("clv_prep::CbsSplitSummary::to_gamma_gamma_histories", "later purchases that add up to zero, kept", |g, u| {
        let (a, b, c) = (50 + g.n(9_000), 50 + g.n(9_000), 50 + g.n(9_000));
        let bought = [(0, u(c)), (20, u(a)), (30, u(b)), (40, -u(a + b))].map(|(day, amount)| Transaction::new(1, day, amount));
        prepare_cbs_split(&bought, &CbsConfig::new(60, TimeUnit::Weeks).unwrap().with_holdout_end(100).with_negative_amount_policy(NegativeAmountPolicy::KeepSigned)).map(|c| c.to_gamma_gamma_histories().len())
    });
    own("clv_prep::BgBbResult::to_gamma_gamma_histories", "later purchases that add up to zero, kept", |g, u| {
        let (a, b, c) = (50 + g.n(9_000), 50 + g.n(9_000), 50 + g.n(9_000));
        let bought = [(0, u(c)), (20, u(a)), (30, u(b)), (40, -u(a + b))].map(|(day, amount)| Transaction::new(1, day, amount));
        prepare_bgbb_summaries(&bought, &BgBbConfig::uniform(0, 10, 10).unwrap().with_negative_amount_policy(NegativeAmountPolicy::KeepSigned)).map(|c| c.to_gamma_gamma_histories().len())
    });

    on_paper("clv_extended::clv_elasticities", "a customer who is worth the acquisition cost", |g| {
        // Three payments of m, 0.5 m and 0.25 m.
        let m = 4 * (1 + g.n(900));
        let spec = |unit: f64| GrowingMarginSpec { initial_margin: f64::from(m) / unit, retention: 0.5, growth_rate: 0., discount_rate: 0., retention_cost: 0., acquisition_cost: f64::from(m / 4 * 7) / unit, timing: Paid::BeginningOfPeriod, horizon: Some(3) };
        (clv_elasticities(&spec(100.)).is_err(), clv_elasticities(&spec(1.)).is_err())
    });
    on_paper("markov::customer_equity_markov", "a value equal to the acquisition cost", |g| {
        let r = 1 + g.n(900);
        let stay = TransitionMatrix::from_rows(&[[1., 0.], [0., 1.]]).unwrap();
        let cohort = CohortAcquisition { period: 0, count: 3., acquisition_cost: share(3 * r), value: CohortValue::State(0) };
        let e = customer_equity_markov(&stay, &[share(r), 1.], 0., Some(3), Timing::BeginningOfPeriod, &[cohort]);
        (e.map(|e| e.elasticities.acquisition_cost_elasticity), ok(None::<f64>))
    });
    let next = |g: &mut Draw| {
        // The step takes the whole level away, or fills it up to 1.
        let (gamma, target) = (1 + g.n(99), 1 + g.n(50));
        (f64::from(gamma) / 100., f64::from(target) / 100., f64::from(gamma * (100 - target)) / 10_000.)
    };
    on_paper("conformal::aci_step", "a level that falls to zero", |g| {
        let (gamma, target, level) = next(g);
        (aci_step(&AciStepInput { alpha_t: level, target_alpha: target, gamma, missed: true }).map(|s| s.next_regime), ok(AciRegime::CoverAll))
    });
    on_paper("conformal::aci_trajectory", "a level that falls to zero", |g| {
        let (gamma, target, level) = next(g);
        (aci_trajectory(&AciTrajectoryInput { initial_alpha: level, target_alpha: target, gamma, missed_history: &[true, false] }).map(|s| s.cover_all_steps), ok(1))
    });
    on_paper("conformal::cqr_interval", "a correction that closes the interval", |g| {
        // Every outcome lies in the middle of its interval, of the same width as the prediction.
        let (half, y, p) = (1 + g.n(300), 400 + g.n(900), 400 + g.n(900));
        let at = |v: u32| vec![share(v); 19];
        let c = cqr_interval(&CqrInput { cal_lower: &at(y - half), cal_upper: &at(y + half), cal_y: &at(y), pred_lower: share(p - half), pred_upper: share(p + half), alpha: 0.1 });
        (c.map(|c| c.lower <= c.upper), ok(true))
    });

    on_paper("attribution::position_based", "end weights that add up to 1", |g| {
        let first = g.n(10_001);
        let journey = Journey::new(vec![0, 1, 2], true, 1.);
        (position_based(&[journey], 3, f64::from(first) / 10_000., f64::from(10_000 - first) / 10_000.).map(|a| a.channel_credits[1]), ok(0.))
    });

    on_paper("tracking::randomized_response_prevalence", "a yes rate that is the forced rate", |g| {
        let forced = 1 + g.n(60);
        let design = RandomizedResponseDesign::Forced { p_forced_yes: f64::from(forced) / 100., p_forced_no: 0.3 };
        let r = randomized_response_prevalence(&RandomizedResponseInput { yes_count: forced as usize * 7, total_count: 700, design, confidence_level: 0.95 });
        (r.map(|r| (r.prevalence_unconstrained, r.in_bounds)), ok((0., true)))
    });
    own("stockout::stockout_diversion", "sales that add up to the visits", |g, u| {
        let (a, b) = (1 + g.n(900), 1 + g.n(900));
        (stockout_diversion(&StockoutDiversionInput { full_focal_sales: u(a), full_substitute_sales: u(b), full_visits: u(a + b), outage_substitute_sales: u(b), outage_visits: u(a + b) })).map(|_| true)
    });
}
