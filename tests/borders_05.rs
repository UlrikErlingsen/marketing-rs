// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Typed numbers that lie exactly on the border of a rule, and one step to either side of it.
//!
//! Whole-number arithmetic says on which side each case lies.

use marketing::clv::infinite_multiple;
use marketing::clv_extended::{
    GrowingMarginSpec, PeriodSpec, TerminalRule, Timing, clv_elasticities, growing_margin_clv,
    schedule_clv,
};
use marketing::conjoint::source_of_volume;
use marketing::customer_equity::{
    CeilingCurve, Horizon, RetentionCostTiming, future_clv, optimal_retention_spend,
};
use marketing::decision::{DecisionProblem, bayes_update, prior_analysis};
use marketing::driver::johnson_relative_weights_from_correlations;
use marketing::ets;
use marketing::experiment::sample_ratio_mismatch;
use marketing::gamma_gamma;
use marketing::geo_experiment::{SdidContrastInput, sdid_weighted_contrast};
use marketing::markov::{TransitionMatrix, state_distribution};
use marketing::pricing::{BertrandEquilibriumInput, bertrand_linear_equilibrium};
use marketing::projections::irr_in_bracket;
use marketing::reach::{MciPeriod, fit_huff, fit_mci, mci_elasticities};
use marketing::{Error, ErrorKind};

/// A whole number of steps, as somebody types it.
fn typed(steps: i64, per_unit: i64) -> f64 {
    steps as f64 / per_unit as f64
}

/// The same number once more, by way of a difference, which can miss it by a last digit.
fn worked_out(steps: i64, per_unit: i64) -> f64 {
    1.0 - typed(per_unit - steps, per_unit)
}

fn spec(retention: f64, growth_rate: f64, discount_rate: f64) -> GrowingMarginSpec {
    GrowingMarginSpec {
        initial_margin: 100.0,
        retention,
        growth_rate,
        discount_rate,
        retention_cost: 0.0,
        acquisition_cost: 0.0,
        timing: Timing::EndOfPeriod,
        horizon: None,
    }
}

/// The value of one endless sum by each function that works one out, less an acquisition cost of 0.
fn endless(r: f64, g: f64, d: f64) -> [Result<f64, Error>; 3] {
    let spec = spec(r, g, d);
    let period = PeriodSpec {
        margin: 100.0,
        retention: 1.0,
        retention_cost: 0.0,
        discount_rate: 0.0,
    };
    let after = TerminalRule::Perpetuity {
        retention: r,
        margin: 100.0,
        retention_cost: 0.0,
        discount_rate: d,
        growth_rate: g,
    };
    [
        growing_margin_clv(&spec).map(|v| v.net_clv),
        clv_elasticities(&spec).map(|v| v.net_clv),
        // The one period before the endless ones earns 100.
        schedule_clv(&[period], 0.0, Timing::EndOfPeriod, after).map(|v| v.net_clv - 100.0),
    ]
}

/// Retention times growth against one plus the discount rate, in half per cents.
#[test]
fn an_endless_sum_ends_only_below_its_border() {
    const ONE: i64 = 200;
    let mut on_border = 0;
    for r in 1..=ONE {
        for g in 0..=80 {
            for d in 0..=80 {
                // Kept less lost, in steps of 1 / 200^2.
                let left = ONE * (ONE + d) - r * (ONE + g);
                if left.abs() > ONE {
                    continue;
                }
                on_border += usize::from(left == 0);
                let numbers = [typed(r, ONE), typed(g, ONE), typed(d, ONE)];
                let stored = [worked_out(r, ONE), worked_out(g, ONE), worked_out(d, ONE)];
                for (calculated, [r_, g_, d_]) in [(false, numbers), (true, stored)] {
                    for value in endless(r_, g_, d_) {
                        let at = format!("{r_} {g_} {d_}: {value:?}");
                        if left > 0 {
                            let expected = 100.0 * (r * (ONE + g)) as f64 / left as f64;
                            let value = value.expect(&at);
                            assert!((value / expected - 1.0).abs() < 1e-9, "{at}");
                        } else {
                            let kind = value.expect_err(&at).kind();
                            let unknown = calculated && left == 0;
                            assert!(
                                kind == ErrorKind::NotConvergent
                                    || unknown && kind == ErrorKind::InsufficientPrecision,
                                "{at}"
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(on_border > 80, "{on_border}");
}

/// A whole retention of 1 has no last digit, so a small discount rate keeps its answer.
#[test]
fn a_small_discount_rate_with_full_retention_still_answers() {
    for d in [1e-3, 1e-5, 2f64.powi(-23), 1e-6, 2f64.powi(-40)] {
        for value in endless(1.0, 0.0, d) {
            let value = value.unwrap();
            assert!((value * d / 100.0 - 1.0).abs() < 1e-9, "{d}: {value}");
        }
    }
}

/// Without growth the border is reached at a negative discount rate.
#[test]
fn a_retention_of_one_plus_the_rate_has_no_infinite_multiple() {
    // On the border, how many are refused as `NotConvergent` and how many as `InsufficientPrecision`: the second
    // where rounding one plus the rate hides that nothing is left.
    for (one, expected) in [(100, [83, 16]), (1000, [828, 171])] {
        let mut kinds = [0, 0];
        for r in 1..one {
            for step in [-1, 0, 1] {
                let left = step;
                let (retention, rate) = (typed(r, one), typed(r + step - one, one));
                if rate <= -1.0 {
                    continue;
                }
                let multiple = infinite_multiple(retention, rate);
                let equity = |retention: f64, rate: f64| {
                    let curve = CeilingCurve::new(retention, 0.1).unwrap();
                    let timing = RetentionCostTiming::IncurredBeforeRenewal;
                    optimal_retention_spend(&curve, 50.0, rate, Horizon::Infinite, timing)
                };
                let spend = equity(retention, rate);
                if left > 0 {
                    let value = multiple.unwrap();
                    assert!((value / r as f64 - 1.0).abs() < 1e-9, "{retention} {rate}");
                    assert!(spend.is_ok(), "{retention} {rate}: {spend:?}");
                } else {
                    let kind = multiple.unwrap_err().kind();
                    let hidden = left == 0 && kind == ErrorKind::InsufficientPrecision;
                    assert!(
                        hidden || kind == ErrorKind::NotConvergent,
                        "{retention} {rate}"
                    );
                    if left == 0 {
                        kinds[usize::from(hidden)] += 1;
                    }
                    let kind = spend.unwrap_err().kind();
                    assert_eq!(kind, ErrorKind::NotConvergent, "{retention} {rate}");
                }
                if left == 0 {
                    let spend = equity(worked_out(r, one), rate);
                    let kind = spend.unwrap_err().kind();
                    assert_eq!(kind, ErrorKind::NotConvergent, "{retention} {rate}");
                }
            }
        }
        assert_eq!(kinds, expected, "in steps of 1 / {one}");
    }
}

/// The floor of a curve is its retention without any spend, and the ceiling the one that a very large spend reaches.
#[test]
fn a_spend_that_keeps_one_plus_the_rate_has_no_endless_value() {
    let timing = RetentionCostTiming::IncurredOnRetained;
    let value = |curve: &CeilingCurve, rate: f64, spend: f64| {
        future_clv(curve, 5000.0, rate, Horizon::Infinite, timing, spend)
    };
    for one in [100, 1000] {
        for r in 1..one - 1 {
            for left in [-1, 0, 1] {
                let rate = typed(r + left - one, one);
                if rate <= -1.0 {
                    continue;
                }
                for kept in [typed(r, one), worked_out(r, one)] {
                    let from_floor = CeilingCurve::with_floor(kept, 1.0, 0.1).unwrap();
                    let to_ceiling =
                        CeilingCurve::with_floor(typed(r, 2 * one), kept, 0.1).unwrap();
                    for (curve, spend) in [(from_floor, 0.0), (to_ceiling, 1000.0)] {
                        let answer = value(&curve, rate, spend);
                        if left > 0 {
                            let expected = (5000.0 - spend) * r as f64;
                            let answer = answer.unwrap();
                            assert!((answer / expected - 1.0).abs() < 1e-9, "{curve:?} {rate}");
                        } else {
                            let at = format!("{curve:?} {rate}: {answer:?}");
                            let kind = answer.expect_err(&at).kind();
                            assert_eq!(kind, ErrorKind::NotConvergent, "{at}");
                        }
                    }
                }
            }
        }
    }
}

/// `count` shares in whole steps that add up to `total`, none of them zero.
fn split(total: i64, count: i64, seed: i64) -> Vec<i64> {
    let weights: Vec<i64> = (0..count)
        .map(|i| 1 + (seed * (i + 3) * 7919) % 97)
        .collect();
    let all: i64 = weights.iter().sum();
    let mut parts: Vec<i64> = weights.iter().map(|w| total * w / all).collect();
    parts[0] += total - parts.iter().sum::<i64>();
    parts
}

/// Whether a function takes these shares. Another refusal than that of the sum is a mistake of the test.
type Takes = fn(&[f64]) -> bool;

fn sum_refused<T: std::fmt::Debug>(answer: Result<T, Error>, message: &str) -> bool {
    match answer {
        Ok(_) => false,
        Err(e) => {
            assert!(e.to_string().contains(message), "{e}");
            true
        }
    }
}

/// Instruments or distances that differ between places and brands.
fn varied(i: usize, j: usize) -> f64 {
    1.0 + ((i * 7 + j * 5 + i * j * 3) % 11) as f64
}

const WITHIN_A_MILLIONTH: [(&str, Takes); 4] = [
    ("sample_ratio_mismatch", |s| {
        !sum_refused(sample_ratio_mismatch(&vec![50; s.len()], s), "sum to 1")
    }),
    ("mci_elasticities", |s| {
        !sum_refused(mci_elasticities(&[0.5], s), "sum to 1")
    }),
    ("fit_huff", |s| {
        let n = s.len();
        let sizes: Vec<f64> = (0..n).map(|j| 1.0 + j as f64).collect();
        let distances: Vec<Vec<f64>> = (0..4)
            .map(|i| (0..n).map(|j| varied(i, j)).collect())
            .collect();
        !sum_refused(fit_huff(&sizes, &distances, &[s; 4]), "sum to 1")
    }),
    ("fit_mci", |s| {
        let period = |i: usize| MciPeriod {
            shares: s.to_vec(),
            instruments: (0..s.len()).map(|j| vec![varied(i, j)]).collect(),
        };
        let periods: Vec<MciPeriod> = (0..4).map(period).collect();
        !sum_refused(fit_mci(&periods), "sum to 1")
    }),
];

const WITHIN_A_BILLIONTH: [(&str, Takes); 7] = [
    ("prior_analysis", |s| {
        let payoffs = vec![vec![1.0; s.len()]];
        let priors = s.to_vec();
        !sum_refused(
            prior_analysis(&DecisionProblem { priors, payoffs }),
            "prior probabilities",
        )
    }),
    ("bayes_update", |s| {
        !sum_refused(bayes_update(&[1.0], &[s.to_vec()]), "sum to 1")
    }),
    ("TransitionMatrix", |s| {
        !sum_refused(TransitionMatrix::from_rows(&vec![s; s.len()]), "sum to 1")
    }),
    ("state_distribution", |s| {
        let n = s.len();
        let stay: Vec<f64> = (0..n * n)
            .map(|i| f64::from(u8::from(i % (n + 1) == 0)))
            .collect();
        let stay = TransitionMatrix::from_flat(n, stay).unwrap();
        !sum_refused(state_distribution(s, &stay, 1), "sum to 1")
    }),
    ("unit weights", |s| {
        let rows: Vec<Vec<f64>> = (0..s.len())
            .map(|i| (0..3).map(|j| varied(i, j)).collect())
            .collect();
        let rows: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        let input = SdidContrastInput {
            control_outcomes: &rows,
            treated_outcomes: &[&[3.0, 2.0, 9.0]],
            pre_periods: 2,
            unit_weights: s,
            time_weights: &[0.5, 0.5],
        };
        !sum_refused(sdid_weighted_contrast(&input), "sum to 1")
    }),
    ("time weights", |s| {
        let row: Vec<f64> = (0..=s.len()).map(|j| varied(1, j)).collect();
        let input = SdidContrastInput {
            control_outcomes: &[&row],
            treated_outcomes: &[&row],
            pre_periods: s.len(),
            unit_weights: &[1.0],
            time_weights: s,
        };
        !sum_refused(sdid_weighted_contrast(&input), "sum to 1")
    }),
    ("source_of_volume", |s| {
        let before = &s[1..];
        !sum_refused(source_of_volume(before, s), "sum above 1")
            && !sum_refused(source_of_volume(s, &[s, &[0.0]].concat()), "sum above 1")
    }),
];

/// Shares may miss 1 by the tolerance itself, and by no step more, in any order and also when one of them was worked
/// out.
#[test]
fn shares_may_miss_one_by_the_tolerance_itself() {
    for (one, functions) in [
        (1_000_000, &WITHIN_A_MILLIONTH[..]),
        (1_000_000_000, &WITHIN_A_BILLIONTH[..]),
    ] {
        for count in 2..=12 {
            for seed in 1..=6 {
                for miss in [-2, -1, 0, 1, 2] {
                    let parts = split(one + miss, count, seed);
                    let mut shares: Vec<f64> = parts.iter().map(|&p| typed(p, one)).collect();
                    let mut orders = vec![shares.clone()];
                    orders.push(shares.iter().rev().copied().collect());
                    shares.rotate_left(1);
                    orders.push(shares.clone());
                    shares[0] = worked_out(parts[1], one);
                    orders.push(shares);
                    for shares in orders {
                        for &(name, takes) in functions {
                            // More than 1 is what two whole markets cannot sell.
                            let free_below = name == "source_of_volume" && miss < 0;
                            assert_eq!(
                                takes(&shares),
                                miss.abs() <= 1 || free_below,
                                "{name}: 1 {miss:+} steps, {shares:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Equal shares of three, nine or eleven, typed with the digits of the tolerance.
#[test]
fn typed_thirds_add_up_to_one() {
    for (one, functions) in [
        (1_000_000, &WITHIN_A_MILLIONTH[..]),
        (1_000_000_000, &WITHIN_A_BILLIONTH[..]),
    ] {
        for count in [3, 9] {
            let shares = vec![typed(one / count, one); count as usize];
            for (name, takes) in functions {
                assert!(takes(&shares), "{name} {shares:?}");
            }
        }
    }
}

/// A single number against 1, and two numbers against each other.
#[test]
fn matrix_entries_may_miss_by_the_tolerance_itself() {
    const ONE: i64 = 1_000_000_000;
    for miss in [-2, -1, 0, 1, 2] {
        let near_one = typed(ONE + miss, ONE);
        let right = miss.abs() <= 1;
        let weights = |r_xx: [[f64; 2]; 2]| {
            johnson_relative_weights_from_correlations(&r_xx, &[0.3, 0.2]).is_ok()
        };
        assert_eq!(weights([[near_one, 0.4], [0.4, 1.0]]), right, "{miss}");
        for steps in (1..90).map(|s| s * ONE / 100) {
            let (a, b) = (typed(steps, ONE), typed(steps + miss, ONE));
            assert_eq!(weights([[1.0, a], [b, 1.0]]), right, "{a} {b}");
        }
        if miss <= 0 {
            let leave = typed(-miss, ONE);
            let rows = [[near_one, 0.0], [leave, 1.0 - leave]];
            let matrix = TransitionMatrix::from_rows(&rows);
            assert_eq!(matrix.is_ok(), right, "{miss}");
            if let Ok(matrix) = matrix {
                assert!(matrix.absorbing_states().contains(&0), "{miss}");
            }
        }
    }
    const FINE: i64 = 1_000_000_000_000;
    for miss in [-2, -1, 0, 1, 2] {
        for steps in (1..90).map(|s| s * FINE / 100) {
            let ownership = [1.0, typed(steps, FINE), typed(steps + miss, FINE), 1.0];
            let prices = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
                intercepts: &[20.0, 20.0],
                slopes: &[-2.0, 1.0, 1.0, -2.0],
                marginal_costs: &[4.0, 4.0],
                ownership: &ownership,
            });
            assert_eq!(prices.is_ok(), miss.abs() <= 1, "{ownership:?}");
        }
    }
}

/// A seasonal coefficient reaches from 0 to 1 less the level coefficient, both ends included.
#[test]
fn the_smoothing_coefficients_may_add_up_to_one() {
    let model = ets::Model {
        trend: ets::Trend::None,
        seasonal_period: Some(4),
    };
    let valid = |alpha: f64, gamma: f64| {
        let parameters = ets::Parameters {
            alpha,
            beta: None,
            gamma: Some(gamma),
            phi: None,
        };
        parameters.validate(model).is_ok()
    };
    for one in [100, 1000] {
        for alpha in 0..=one {
            let rest = one - alpha;
            let a = typed(alpha, one);
            assert!(valid(a, typed(rest, one)), "{a}");
            assert!(valid(a, 1.0 - a), "{a}");
            assert!(!valid(a, typed(rest + 1, one)), "{a}");
            assert_eq!(valid(a, typed(rest - 1, one)), rest > 0, "{a}");
        }
    }
}

/// Flows with one change of sign and a root of exactly `rate` hundredths: a loan that pays its interest every year, and
/// a loan with a first payment of any size and the rest a year later.
fn loans(rate: i64) -> Vec<Vec<f64>> {
    let kept = 100 + rate;
    let mut flows = Vec::new();
    for loan in [100, 200, 500, 1000, 100_000] {
        for years in 2..8 {
            let mut loan_and_interest = vec![typed(loan * rate, 100); years + 1];
            loan_and_interest[0] = -loan as f64;
            loan_and_interest[years] = typed(loan * kept, 100);
            flows.push(loan_and_interest);
        }
        for payment in [1, 7, 50, 90, 330] {
            let rest = (loan * kept - 100 * payment) * kept;
            if rest > 0 {
                flows.push(vec![-loan as f64, payment as f64, typed(rest, 10_000)]);
            }
        }
    }
    flows
}

/// The end is the answer from a rate of -95% to one of 300%.
#[test]
fn a_root_at_an_end_of_the_bracket_is_found() {
    let (mut cases, mut missed) = (0, Vec::new());
    for rate in (-95..=300).filter(|&rate| rate != 0) {
        let root = typed(rate, 100);
        for flows in loans(rate) {
            for root in [root, 1.0 + root - 1.0] {
                for (lo, hi) in [(root, root + 0.3), (root - 0.005, root)] {
                    cases += 1;
                    match irr_in_bracket(&flows, lo, hi) {
                        Ok(answer) => {
                            assert!((answer - root).abs() < 1e-12, "{flows:?} {lo} {hi}");
                        }
                        Err(e) => missed.push((e.kind(), flows.clone(), lo, hi)),
                    }
                }
            }
            // One step beside the root there is none in the bracket.
            let step = 0.0001;
            for (lo, hi) in [(root + step, root + 0.3), (root - 0.005, root - step)] {
                let kind = irr_in_bracket(&flows, lo, hi).unwrap_err().kind();
                assert_eq!(kind, ErrorKind::NotIdentified, "{flows:?} {lo} {hi}");
            }
        }
    }
    assert!(
        missed.is_empty(),
        "{} of {cases}: {:?}",
        missed.len(),
        &missed[..missed.len().min(5)]
    );
    assert!(cases > 80_000, "{cases}");
}

/// The mean of a customer's next purchases exists only when `p x + q` is above 1.
#[test]
fn a_typed_shape_of_one_has_no_mean() {
    let mut on_border = 0;
    for one in [100, 1000] {
        for p in 1..one {
            for x in 1..=9 {
                for step in [-1, 0, 1] {
                    let q = one - p * x + step;
                    if q <= 0 || q == one {
                        continue;
                    }
                    let parameters = gamma_gamma::Parameters {
                        p: typed(p, one),
                        q: typed(q, one),
                        v: 10.0,
                    };
                    let mean = gamma_gamma::conditional_mean(parameters, x as u32, 20.0);
                    if step > 0 {
                        let expected = (p * (10 + x * 20)) as f64;
                        let mean = mean.unwrap();
                        assert!((mean / expected - 1.0).abs() < 1e-9, "{parameters:?} {x}");
                    } else {
                        let kind = mean.unwrap_err().kind();
                        assert_eq!(kind, ErrorKind::NotConvergent, "{parameters:?} {x}");
                    }
                    on_border += usize::from(step == 0);
                }
            }
        }
    }
    assert!(on_border > 2000, "{on_border}");
    // Numbers that were worked out are decided as they are stored. This is the example of the documentation.
    let worked_out = gamma_gamma::Parameters {
        p: 0.003123562196147872,
        q: 0.00046009723268098263,
        v: 68.21390834569158,
    };
    let mean = gamma_gamma::conditional_mean(worked_out, 320, 384.2772843898582).unwrap();
    assert!(
        (mean / 6.415_686_604_821_598e18 - 1.0).abs() < 1e-12,
        "{mean}"
    );
}
