// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

use marketing::{bundling::*, customer_equity::*, pareto_nbd, targeting::targeting_profit_curve};

fn one_period() -> CustomerEquitySpec {
    let curve = CeilingCurve::with_floor(0.03, 0.05, 0.08).unwrap();
    CustomerEquitySpec {
        acquisition: curve,
        retention: curve,
        initial_margin: 0.,
        recurring_margin: 625.,
        discount_rate: 0.,
        horizon: Horizon::Finite(1),
        retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
    }
}

#[test]
fn retention_at_unit_slope_is_feasible() {
    let s = one_period();
    let opt = optimal_retention_spend(
        &s.retention,
        s.recurring_margin,
        s.discount_rate,
        s.horizon,
        s.retention_cost_timing,
    )
    .unwrap();
    assert!((0.0..1e-13).contains(&opt.spend));
    assert!(opt.average_retention_cost.unwrap() >= 0.);
    assert_eq!(opt.at_zero_boundary, opt.spend == 0.);
}

#[test]
fn slack_budget_has_no_negative_outlay() {
    let result = optimize_constrained_budget(&one_period(), 1., 1., 100.).unwrap();
    assert!(result.retention_spend_per_customer >= 0.);
    assert!(result.total_retention_spend >= 0.);
    assert!((0.0..=100.0).contains(&result.unused_budget));
}

#[test]
fn equal_incremental_revenue_and_cost_keep_first_cutoff() {
    let curve = targeting_profit_curve(
        &[0.9, 0.8, 0.8, 0.7, 0.7],
        &[true, true, false, true, false],
        0.1,
        0.2,
    )
    .unwrap();
    assert_eq!(curve.empirical_optimal.contacted, 1);
    assert_eq!(curve.points.len(), 3);
    assert!(
        curve
            .points
            .iter()
            .all(|point| point.realized_profit == 0.1)
    );
}

#[test]
fn negative_net_rounded_to_negative_zero_is_a_loss() {
    let t = f64::from_bits(1);
    let curve = targeting_profit_curve(&[0.25], &[false], t, 3. * t).unwrap();
    assert_eq!(curve.theoretical_cutoff.contacted, 0);
}

#[test]
fn equal_histories_pool_in_weight_order() {
    use pareto_nbd::History;
    let mut rows = [0.1, 0.2, 0.3]
        .map(|w| History::new(1, 2., 10.).with_weight(w))
        .to_vec();
    rows.extend([
        History::new(0, 0., 10.),
        History::new(3, 7., 10.),
        History::new(6, 9., 10.),
        History::new(1, 1., 10.),
    ]);
    let a = pareto_nbd::fit(&rows).unwrap();
    rows[..3].reverse();
    let b = pareto_nbd::fit(&rows).unwrap();
    assert_eq!(a.limit_model(), b.limit_model());
    assert_eq!(a.parameters(), b.parameters());
    assert_eq!(a.log_likelihood(), b.log_likelihood());
    assert_eq!(a.search_log_likelihood(), b.search_log_likelihood());
}

#[test]
fn signed_zero_duplicate_at_profile_limit() {
    let mut p: Vec<_> = (1..=200)
        .map(|i| ReservationProfile::additive(0., f64::from(i)))
        .collect();
    p.push(ReservationProfile::additive(-0., 2.));
    let best = optimize_mixed_bundling(&p, UnitCosts::additive(0., 0.)).unwrap();
    assert_eq!(best.profit, 10100.);
}

#[test]
fn strategy_compares_profit_difference_to_threshold() {
    let cmp = compare_bundling_strategies(
        &[ReservationProfile::with_bundle_value(
            1.,
            0.,
            1.00000000001,
            1.,
        )],
        UnitCosts::with_bundle_cost(0., 2., 0.),
    )
    .unwrap();
    assert!(
        cmp.pure_bundling.profit - cmp.pure_components.profit > 1e-11 * cmp.pure_bundling.profit
    );
    assert_eq!(cmp.optimal_strategy, BundlingStrategy::PureBundling);
}

#[test]
fn infinite_retention_bracket_stays_nonnegative() {
    let c = CeilingCurve::new(0.2, 0.05).unwrap();
    let result = optimal_retention_spend(
        &c,
        100.,
        0.,
        Horizon::Infinite,
        RetentionCostTiming::IncurredBeforeRenewal,
    )
    .unwrap();
    assert!(result.spend >= 0.);
    assert_eq!(result.at_zero_boundary, result.spend == 0.);
}

#[test]
fn acquisition_boundary_tracks_rounded_spend() {
    let c = CeilingCurve::new(1., 1.01e308).unwrap();
    let result = optimal_acquisition_spend(&c, 9.900990099009904e-309).unwrap();
    assert_eq!(result.spend, 0.);
    assert!(result.at_zero_boundary);
}

#[test]
fn total_likelihood_orders_weights_like_the_fit() {
    use pareto_nbd::{History, Parameters, total_log_likelihood};
    let p = Parameters {
        r: 1.,
        alpha: 2.,
        s: 1.,
        beta: 3.,
    };
    let h = History::new(1, 2., 10.);
    let mut rows = vec![h.with_weight(2_f64.powi(-54)); 8];
    rows.push(h);
    let total = total_log_likelihood(p, &rows).unwrap();
    rows.reverse();
    assert_eq!(total, total_log_likelihood(p, &rows).unwrap());
}

#[test]
fn a_fully_refunded_day_is_a_cancellation_not_a_purchase() {
    use marketing::clv_prep::{
        CbsConfig, NegativeAmountPolicy, TimeUnit, Transaction, prepare_cbs,
    };
    let cfg = CbsConfig::new(30, TimeUnit::Days)
        .unwrap()
        .with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket);
    // In binary64, 0.1 + 0.2 - 0.3 is a tiny positive number and 0.3 - 0.1 - 0.2 a tiny
    // negative one. Both days are full refunds.
    for day7 in [[0.1, 0.2, -0.3], [-0.3, 0.2, 0.1], [0.3, -0.1, -0.2]] {
        let mut txns = vec![Transaction::new(1, 0, 50.0)];
        txns.extend(day7.iter().map(|&a| Transaction::new(1, 7, a)));
        let out = prepare_cbs(&txns, &cfg).unwrap();
        assert_eq!(out.customers[0].x, 0, "{day7:?}");
        assert_eq!(out.customers[0].monetary_mean, None, "{day7:?}");
        assert_eq!(out.cancelled_buckets_excluded, 1, "{day7:?}");
    }
    // A refund that leaves one cent is still a purchase.
    let txns = [
        Transaction::new(1, 0, 50.0),
        Transaction::new(1, 7, 0.1),
        Transaction::new(1, 7, 0.2),
        Transaction::new(1, 7, -0.29),
    ];
    let out = prepare_cbs(&txns, &cfg).unwrap();
    assert_eq!(out.customers[0].x, 1);
    assert!((out.customers[0].monetary_mean.unwrap() - 0.01).abs() < 1e-15);
    assert_eq!(out.cancelled_buckets_excluded, 0);
}

#[test]
fn a_fully_refunded_opportunity_is_a_cancellation_not_a_purchase() {
    use marketing::clv_prep::{
        BgBbConfig, NegativeAmountPolicy, Transaction, prepare_bgbb_summaries,
    };
    let mut cfg = BgBbConfig::from_boundaries(vec![0, 10, 20, 30], 0, 2).unwrap();
    cfg.negative_amount_policy = NegativeAmountPolicy::NetWithinBucket;
    let txns = [
        Transaction::new(1, 1, 50.0),
        Transaction::new(1, 12, 0.1),
        Transaction::new(1, 12, 0.2),
        Transaction::new(1, 13, -0.3),
    ];
    let out = prepare_bgbb_summaries(&txns, &cfg).unwrap();
    assert_eq!(out.customers[0].x, 0);
    assert_eq!(out.cancelled_opportunities_excluded, 1);
}

#[test]
fn one_cent_left_after_a_large_refund_is_still_a_purchase() {
    use marketing::clv_prep::{
        CbsConfig, NegativeAmountPolicy, TimeUnit, Transaction, prepare_cbs,
    };
    let cfg = CbsConfig::new(30, TimeUnit::Days)
        .unwrap()
        .with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket);
    // 300 lines of one billion and one refund line for the total less one cent.
    let mut txns = vec![Transaction::new(1, 0, 50.0)];
    txns.extend((0..300).map(|_| Transaction::new(1, 7, 1_000_000_000.0)));
    txns.push(Transaction::new(1, 7, -299_999_999_999.99));
    let out = prepare_cbs(&txns, &cfg).unwrap();
    assert_eq!(out.customers[0].x, 1);
    assert_eq!(out.cancelled_buckets_excluded, 0);
}

#[test]
fn rounded_efficiency_and_subnormal_weights() {
    use marketing::{attribution::shapley_attribution, tracking::kish_summary};
    let game = [0., 0.1, 0.1, 0.1, 0.4, 0.5, 0.6, 1.];
    let allocation = shapley_attribution(&game, 3).unwrap();
    assert!((allocation.iter().sum::<f64>() - 1.).abs() <= f64::EPSILON);

    // Halving rounds the first weight up to the second. The two samples
    // really do have different weight ratios after the change of unit.
    let weights = [f64::from_bits(3), f64::from_bits(4)];
    let original = kish_summary(&weights).unwrap();
    let halved = kish_summary(&weights.map(|x| x * 0.5)).unwrap();
    assert!((original.effective_sample_size - 1.96).abs() < 1e-14);
    assert_eq!(halved.effective_sample_size, 2.);
    assert_eq!(
        kish_summary(&[1., 1e-200]).unwrap().effective_sample_size,
        1.
    );
}

#[test]
fn refusal_and_tie_boundaries() {
    use marketing::{bgbb, bgnbd, funnel, reach, tracking};
    assert!(bgbb::History::new(10, 1, 3).validate().is_err());
    assert!(bgnbd::History::new(0, 10., 10.).validate().is_err());
    assert!(pareto_nbd::History::new(0, 10., 10.).validate().is_err());
    bgnbd::History::new(1, 5., 10.).validate().unwrap();
    let utility = ReferencePriceParams::new(1., 1e-310, 1.).unwrap();
    assert_eq!(utility.loss_aversion_ratio(), None);
    let rows = [ReservationProfile::additive(1., 1.)];
    let costs = UnitCosts::additive(0., 0.);
    let menu = PriceMenu::mixed(0., 0., 3.);
    let choice = evaluate_bundling(&rows, costs, menu).unwrap();
    assert_eq!(choice.menu.p_bundle, Some(3.));
    assert_eq!(choice.choices, [ConsumerChoice::Bundle]);
    assert!(reach::huff_probabilities(&[1., 10.], &[[1., 1.]], f64::MAX, 1.).is_err());

    let s = [
        funnel::SurvivalObs::new(1., true),
        funnel::SurvivalObs::new(2., false),
    ];
    let z = funnel::log_rank_test(&s, &s).unwrap().z_statistic;
    assert_eq!(z.to_bits(), 0);
    assert!(tracking::compare_waves_mean(0., 1., 4., f64::MAX, 1., 4., 0., 0., 0.95).is_err());
}

#[test]
fn exact_feature_tie_uses_first_column_for_both_criteria() {
    use marketing::targeting::{CartConfig, CartNode, SplitCriterion, fit_classification_tree};
    let rows: [&[f64]; 4] = [&[-0., 0.], &[0., -0.], &[1., 1.], &[1., 1.]];
    for criterion in [SplitCriterion::Gini, SplitCriterion::Entropy] {
        let config = CartConfig {
            min_samples_split: 2,
            min_samples_leaf: 1,
            criterion,
            ..Default::default()
        };
        let tree = fit_classification_tree(&rows, &[false, false, true, true], &config).unwrap();
        assert!(matches!(
            tree.nodes[0],
            CartNode::Split {
                feature_index: 0,
                ..
            }
        ));
        assert_eq!(tree.predict_probability(&[0.5, 1.]).unwrap(), 0.);
    }
}
