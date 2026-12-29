// SPDX-License-Identifier: MIT OR Apache-2.0
//! A number that the library worked out keeps its rounding when another part of the library decides from it.
//! The expected answers come from whole cents.

use marketing::discrete_choice::*;
use marketing::forecast_accuracy::*;
use marketing::markov::*;
use marketing::pricing::*;
use marketing::projections::*;

/// Collects the cases that went wrong, so that a failure tells how many did.
#[derive(Default)]
struct Cases {
    run: usize,
    wrong: Vec<String>,
}

impl Cases {
    fn check(&mut self, is_right: bool, case: impl Fn() -> String) {
        self.run += 1;
        if !is_right {
            self.wrong.push(case());
        }
    }

    fn finish(self, least: usize) {
        assert!(self.run >= least, "only {} cases", self.run);
        let (wrong, run) = (self.wrong.len(), self.run);
        assert!(
            wrong == 0,
            "{wrong} of {run} are wrong, first {}",
            self.wrong[0]
        );
    }
}

fn cents(n: i64) -> f64 {
    n as f64 / 100.
}

/// A customer who stays with this chance in percent, and never comes back.
fn stays(percent: i64) -> TransitionMatrix {
    TransitionMatrix::from_rows(&[[cents(percent), cents(100 - percent)], [0., 1.]]).unwrap()
}

fn one_customer(cost: i64, value: CohortValue) -> [CohortAcquisition; 1] {
    [CohortAcquisition {
        period: 0,
        count: 1.,
        acquisition_cost: cents(cost),
        value,
    }]
}

/// Asks at a cost that equals the value and a cent on both sides. `equity` gets the cost.
fn break_even(
    cases: &mut Cases,
    value: i64,
    has_retention: bool,
    equity: impl Fn(i64) -> CustomerEquity,
) {
    for off in [-1, 0, 1].into_iter().filter(|off| value + off >= 0) {
        let found = equity(value + off);
        let e = &found.elasticities;
        let all = [
            e.clv_elasticity,
            e.acquisition_cost_elasticity,
            e.future_acquisition_elasticity,
            e.retention_elasticity,
        ];
        let expected = [true, true, true, has_retention].map(|has| has && off != 0);
        let is_worked_out = (found.total_equity + cents(off)).abs() < 1e-9;
        cases.check(
            all.map(|e| e.is_some()) == expected && is_worked_out,
            || format!("{value} cents and {off}: {found:?}"),
        );
    }
}

#[test]
fn an_equity_of_zero_has_no_elasticities_for_a_mix_of_states() {
    let mut cases = Cases::default();
    for i in 1..100 {
        for reward in 1..=100 {
            break_even(&mut cases, i * reward, false, |cost| {
                let mix = CohortValue::StateDistribution(vec![cents(i), cents(100 - i)]);
                customer_equity(&one_customer(cost, mix), 0., Some(&[reward as f64, 0.])).unwrap()
            });
        }
    }
    cases.finish(29_700);
}

#[test]
fn an_equity_of_zero_has_no_elasticities_for_a_chain() {
    let mut cases = Cases::default();
    let mut ask = |i: i64, reward: i64, value: i64, horizon, rate: i64| {
        let chain = stays(i);
        break_even(&mut cases, value, true, |cost| {
            let cohorts = one_customer(cost, CohortValue::State(0));
            let timing = Timing::BeginningOfPeriod;
            let rewards = [reward as f64, 0.];
            customer_equity_markov(&chain, &rewards, cents(rate), horizon, timing, &cohorts)
                .unwrap()
        });
    };
    for i in 1..100 {
        for reward in 1..=100 {
            ask(i, reward, reward * (100 + i), Some(2), 0);
        }
        for reward in 1..=200 {
            // Values in hundredths of a cent and finer, where only whole cents are asked.
            let three = reward * (10_000 + 100 * i + i * i);
            if three % 100 == 0 {
                ask(i, reward, three / 100, Some(3), 0);
            }
            let four = reward * (1_000_000 + 10_000 * i + 100 * i * i + i * i * i);
            if four % 10_000 == 0 {
                ask(i, reward, four / 10_000, Some(4), 0);
            }
            for rate in [5, 10] {
                let forever = 100 * reward * (100 + rate);
                if forever % (100 + rate - i) == 0 {
                    ask(i, reward, forever / (100 + rate - i), None, rate);
                }
            }
        }
    }
    cases.finish(60_000);
}

#[test]
fn a_value_of_zero_from_costs_in_the_rewards_has_no_elasticities() {
    // A first period earns what the service of those who stay costs in the second.
    let mut cases = Cases::default();
    for i in 1..100 {
        let rows = [[0., cents(i), cents(100 - i)], [0., 0., 1.], [0., 0., 1.]];
        let chain = TransitionMatrix::from_rows(&rows).unwrap();
        for service in 1..=60 {
            for off in [-1, 0, 1] {
                let rewards = [cents(i * service + off), -(service as f64), 0.];
                let cohorts = one_customer(0, CohortValue::State(0));
                let timing = Timing::BeginningOfPeriod;
                let e = customer_equity_markov(&chain, &rewards, 0., Some(2), timing, &cohorts)
                    .unwrap()
                    .elasticities;
                let found = [e.clv_elasticity, e.retention_elasticity].map(|e| e.is_some());
                cases.check(found == [off != 0; 2], || {
                    format!("{i} percent, {service}, {off}: {e:?}")
                });
            }
        }
    }
    cases.finish(17_820);
}

fn plan(cac: i64, revenue: f64, survival: SurvivalModel) -> CohortPlan {
    CohortPlan {
        acquisition_period: 0,
        initial_customers: 1.,
        cac_per_customer: cents(cac),
        revenue_per_active: revenue,
        variable_cost_rate: 0.,
        retention_cost_per_active: 0.,
        revenue_growth_rate: 0.,
        survival,
    }
}

/// Asks at an acquisition cost that the last period pays back in full, and a cent on both sides.
fn paid_back(
    cases: &mut Cases,
    cac: i64,
    horizon: usize,
    rate: f64,
    plan: impl Fn(i64) -> CohortPlan,
) {
    for off in [-1, 0, 1] {
        let plan = plan(cac + off);
        let found = unit_economics(&plan, horizon, rate, 12).unwrap();
        let discounted = found.cac_payback_periods_discounted;
        let mut all = vec![discounted];
        if rate == 0. {
            all.push(found.cac_payback_periods_undiscounted);
        }
        let last = horizon as f64;
        let is_right = all.iter().all(|&at| match off {
            -1 => at.is_some_and(|at| at < last),
            0 => at.is_some_and(|at| (at - last).abs() < 1e-9),
            _ => at.is_none(),
        });
        let is_worked_out = (found.net_ltv + cents(off)).abs() < 1e-9 * cents(cac).max(1.);
        cases.check(is_right && is_worked_out, || {
            format!("{off} cents, {plan:?}: {found:?}")
        });
    }
}

#[test]
fn a_cost_that_every_period_pays_a_part_of_is_paid_back() {
    let mut cases = Cases::default();
    for revenue in [10, 50, 100, 500] {
        for variable in 1..100 {
            for net in [1, 5, 10, 33, 100, 250, 1_000, 2_000, 5_000] {
                let service = revenue * (100 - variable) - net;
                if service < 0 {
                    continue;
                }
                for horizon in [1, 2, 5, 11] {
                    let cac = net * (horizon as i64 + 1);
                    paid_back(&mut cases, cac, horizon, 0., |cac| CohortPlan {
                        variable_cost_rate: cents(variable),
                        retention_cost_per_active: cents(service),
                        ..plan(cac, revenue as f64, SurvivalModel::ConstantRetention(1.))
                    });
                }
            }
        }
    }
    cases.finish(30_000);
}

#[test]
fn a_cost_that_those_who_stay_pay_is_paid_back() {
    let mut cases = Cases::default();
    for revenue in 1..=100 {
        for i in 1..100 {
            let model = || SurvivalModel::ConstantRetention(cents(i));
            paid_back(&mut cases, revenue * (100 + i), 1, 0., |cac| {
                plan(cac, revenue as f64, model())
            });
            let curve = || SurvivalModel::ExplicitCurve(vec![1., cents(i)]);
            paid_back(&mut cases, revenue * (100 + i), 1, 0., |cac| {
                plan(cac, revenue as f64, curve())
            });
        }
        // Of new customers a half, a third and a quarter stay.
        let mixed = || SurvivalModel::ShiftedBetaGeometric {
            alpha: 1.,
            beta: 1.,
        };
        paid_back(&mut cases, 25 * revenue, 3, 0., |cac| {
            plan(cac, cents(12 * revenue), mixed())
        });
        // Growth of 10 percent, and a rate of 10 percent.
        let all = || SurvivalModel::ConstantRetention(1.);
        paid_back(&mut cases, 210 * revenue, 1, 0., |cac| CohortPlan {
            revenue_growth_rate: 0.1,
            ..plan(cac, revenue as f64, all())
        });
        paid_back(&mut cases, 21 * revenue, 1, 0.1, |cac| {
            plan(cac, cents(11 * revenue), all())
        });
    }
    cases.finish(60_300);
}

#[test]
fn a_cent_short_is_not_paid_back_for_large_amounts() {
    let mut cases = Cases::default();
    for i in 1..100 {
        // A million, 100 million and 10 billion in cents.
        for revenue in [1_000_000, 100_000_000, 10_000_000_000_i64] {
            paid_back(&mut cases, revenue * 12, 11, 0., |cac| {
                plan(cac, cents(revenue), SurvivalModel::ConstantRetention(1.))
            });
            let model = || SurvivalModel::ConstantRetention(cents(i));
            paid_back(&mut cases, revenue / 100 * (100 + i), 1, 0., |cac| {
                plan(cac, cents(revenue), model())
            });
        }
    }
    cases.finish(1_782);
}

/// The share of origins that the model wins, for one origin with a forecast of each.
fn won(actual: f64, model: f64, naive: f64) -> f64 {
    rolling_seasonal_naive_comparison(&RollingComparisonInput {
        series: &[naive + 1., naive + 3., naive, actual],
        model_forecasts: &[model],
        initial_window: 3,
        horizon: 1,
        seasonal_period: 1,
    })
    .unwrap()
    .percent_better
}

#[test]
fn the_smaller_forecast_error_wins() {
    let mut cases = Cases::default();
    let mut ask = |actual: f64, model: f64, naive: f64, expected: f64| {
        let found = won(actual, model, naive);
        cases.check(found == expected, || {
            format!("{actual} {model} {naive}: {found} is not {expected}")
        });
    };
    // Every step above 1 is nearer to the actual, also where the errors round to one number.
    for i in 2..12 {
        let actual = 2_f64.powi(i);
        for steps in 1..=16 {
            let nearer = 1. + f64::from(steps) * 2_f64.powi(-52);
            ask(actual, nearer, 1., 100.);
            ask(actual, 1., nearer, 0.);
            ask(actual, nearer, nearer, 0.);
        }
    }
    ask(0.1 + 0.2, 0.1 + 0.2, 0.3, 100.);
    ask(0.1 + 0.2, 0.3, 0.1 + 0.2, 0.);
    // Typed decimals: a tie on paper, and a cent nearer and further.
    for actual in 101..400_i64 {
        for off in 1..=20 {
            let actual = 7 * actual;
            for (model, naive) in [(-off, off), (off, -off), (off, off)] {
                ask(
                    cents(actual),
                    cents(actual + model),
                    cents(actual + naive),
                    0.,
                );
            }
            ask(
                cents(actual),
                cents(actual + off),
                cents(actual - off - 1),
                100.,
            );
            ask(
                cents(actual),
                cents(actual - off - 1),
                cents(actual + off),
                0.,
            );
        }
    }
    ask(0.3, 0.2, 0.4, 0.);
    cases.finish(30_000);
}

/// Three prices at equal steps, from 1.00 to 6.90 and in steps of 0.05 to 1.00, in cents.
fn ladders() -> impl Iterator<Item = [i64; 3]> {
    (100..700)
        .step_by(10)
        .flat_map(|p| [5, 10, 20, 25, 50, 100].map(|step| [p, p + step, p + 2 * step]))
}

#[test]
fn a_demand_line_without_a_slope_has_no_best_price() {
    let mut cases = Cases::default();
    for prices in ladders() {
        for (outer, middle) in [
            (12, 15),
            (40, 44),
            (7, 9),
            (103, 110),
            (5_023_417, 5_023_419),
        ] {
            for unit in [1., 10., 100.] {
                // The slope comes from the outer two quantities alone.
                let best = |last: i64| {
                    let quantities = [outer, middle, last].map(|q| q as f64 / unit);
                    let fit = linear_demand_fit(&prices.map(cents), &quantities).unwrap();
                    (
                        fit,
                        [
                            fit.revenue_maximizing_price(),
                            fit.profit_maximizing_price(1.),
                        ],
                    )
                };
                let (fit, none) = best(outer);
                cases.check(
                    fit.slope == 0. && none.iter().all(|price| price.is_err()),
                    || format!("{prices:?} {outer} {middle} {unit}: {fit:?} {none:?}"),
                );
                let (fit, some) = best(outer - 1);
                let slope = -100. / ((prices[2] - prices[0]) as f64 * unit);
                cases.check(
                    (fit.slope / slope - 1.).abs() < 1e-6 && some.iter().all(|price| price.is_ok()),
                    || format!("{prices:?} {outer} {middle} {unit}, falling: {fit:?} {some:?}"),
                );
            }
        }
    }
    cases.finish(10_000);
}

#[test]
fn a_demand_line_has_no_elasticity_where_demand_ends() {
    let mut cases = Cases::default();
    for prices in ladders() {
        for (x, off) in [(12, 1), (40, 3), (7, 2), (103, 11)] {
            for unit in [1., 10.] {
                // The line falls by `x` a step to zero one step after the last price.
                let quantities = [3 * x + off, 2 * x - 2 * off, x + off].map(|q| q as f64 / unit);
                let fit = linear_demand_fit(&prices.map(cents), &quantities).unwrap();
                let end = 2 * prices[2] - prices[1];
                let at = |price: i64| fit.point_elasticity(cents(price));
                // The elasticity a cent before is the price in cents, with the sign turned.
                let before = at(end - 1);
                cases.check(
                    at(end).is_err()
                        && matches!(before, Ok(e) if (e / (1 - end) as f64 - 1.).abs() < 1e-9),
                    || format!("{prices:?} {x} {unit}: {:?} {before:?}", at(end)),
                );
            }
        }
    }
    cases.finish(2_500);
}

/// A cost at the price in cents where demand ends leaves no profit. A cent less leaves a price halfway to the end.
fn ends_at(cases: &mut Cases, end: i64, prices: &[f64], quantities: &[f64]) {
    let fit = linear_demand_fit(prices, quantities).unwrap();
    let at = |cost: i64| fit.profit_maximizing_price(cents(cost));
    let (none, some) = (at(end), at(end - 1));
    let halfway = (2 * end - 1) as f64 / 200.;
    cases.check(
        none.is_err() && matches!(some, Ok(price) if (price - halfway).abs() < 1e-9 * halfway),
        || format!("{prices:?} {quantities:?} at {end}: {none:?} {some:?}"),
    );
}

#[test]
fn a_cost_at_the_price_where_demand_ends_has_no_best_price() {
    let mut cases = Cases::default();
    let (prices, quantities) = ([3.34, 3.52, 3.7], [2.94, 2.52, 2.1]);
    ends_at(&mut cases, 460, &prices, &quantities);
    let (prices, quantities) = ([4.33, 4.52, 4.71, 4.9], [27.8, 15.7, 21.6, 15.5]);
    ends_at(&mut cases, 585, &prices, &quantities);
    for first in (101..700).step_by(23) {
        for step in [5, 18, 19, 25, 60] {
            let prices = [0, 1, 2, 3].map(|i| cents(first + i * step));
            for steps in 4..8 {
                for fall in [7, 31, 42, 122] {
                    // Demand falls evenly to zero. The scatter around the line has no level and no slope.
                    for scatter in [[0; 4], [1, -1, -1, 1], [1, -3, 3, -1], [-2, 6, -6, 2]] {
                        let sold = [0, 1, 2, 3].map(|i| fall * (steps - i) + scatter[i as usize]);
                        for unit in [1., 10., 100.] {
                            let quantities = sold.map(|q| q as f64 / unit);
                            ends_at(&mut cases, first + steps * step, &prices, &quantities);
                        }
                    }
                }
            }
        }
    }
    cases.finish(25_000);
}

#[test]
fn a_fitted_elasticity_of_minus_one_has_no_best_price() {
    let mut cases = Cases::default();
    let mut ask = |prices: [i64; 3], quantities: [i64; 3]| {
        let best = |quantities: [i64; 3]| {
            let fit =
                constant_elasticity_fit(&prices.map(cents), &quantities.map(|q| q as f64)).unwrap();
            (fit.elasticity, fit.optimal_price(2.))
        };
        let (at, [first, middle, last]) = (best(quantities), quantities);
        // One unit less at the highest price makes demand elastic.
        let beyond = best([first, middle, last - 1]);
        cases.check(at.1.is_err() && beyond.1.is_ok(), || {
            format!("{prices:?} {quantities:?}: {at:?} {beyond:?}")
        });
    };
    // Revenue is the same at every price.
    let prices: Vec<i64> = (100..2_000).filter(|p| 720_000 % p == 0).collect();
    for (i, &low) in prices.iter().enumerate() {
        for (j, &middle) in prices.iter().enumerate().skip(i + 1) {
            for &high in &prices[j + 1..] {
                let list = [low, middle, high];
                ask(list, list.map(|p| 720_000 / p));
            }
        }
    }
    // Revenue is the same at the lowest and the highest of three prices that double.
    for price in 100..200 {
        for (sold, middle) in [(5, 6), (5, 12), (15, 40), (35, 70), (55, 100)] {
            ask([price, 2 * price, 4 * price], [4 * sold, middle, sold]);
        }
    }
    cases.finish(1_500);
}

#[test]
fn quotes_won_at_the_mean_price_have_no_best_bid() {
    let mut cases = Cases::default();
    for middle in (120..400).step_by(5) {
        for (near, far) in [(5, 20), (10, 35), (15, 70), (45, 100)] {
            let best = |won: [bool; 6]| {
                let prices = [-far, -near, 0, 0, near, far].map(|off| cents(middle + off));
                let fit = fit_bid_response(&BidResponseFitInput {
                    prices: &prices,
                    covariates: &[],
                    won: &won,
                })
                .unwrap();
                let deal = BidDeal {
                    unit_cost: 0.5,
                    quantity: 1.,
                    covariates: &[],
                };
                (fit.price_slope, fit.optimal_bid(&deal))
            };
            // The quotes won lie evenly around the middle.
            for won in [
                [true, false, false, true, false, true],
                [false, true, true, false, true, false],
                [true, false, true, true, false, true],
                [false, true, false, false, true, false],
            ] {
                let found = best(won);
                cases.check(found.1.is_err(), || {
                    format!("{middle} {near} {far} {won:?}: {found:?}")
                });
            }
            let found = best([true, true, false, false, true, false]);
            cases.check(found.1.is_ok(), || {
                format!("{middle} {near} {far}, cheap quotes won: {found:?}")
            });
        }
    }
    cases.finish(1_000);
}

#[test]
fn a_price_that_does_not_move_choices_has_no_willingness_to_pay() {
    let mut cases = Cases::default();
    for low in (100..400).step_by(15) {
        for high in (410..700).step_by(35) {
            for (first, second) in [(27, 12), (20, 22), (11, 8), (5, 10), (400, 900)] {
                // Both products are shown at both prices.
                let willing = |swapped: [i64; 2]| {
                    let task = |prices: [i64; 2], chosen: [i64; 2]| ChoiceTask {
                        alternatives: vec![
                            ChoiceAlternative {
                                features: vec![0., cents(prices[0])],
                                chosen_count: chosen[0] as f64,
                            },
                            ChoiceAlternative {
                                features: vec![1., cents(prices[1])],
                                chosen_count: chosen[1] as f64,
                            },
                        ],
                    };
                    let tasks = [
                        task([low, high], [first, second]),
                        task([high, low], swapped),
                    ];
                    let fit = fit_conditional_logit(&tasks).unwrap();
                    let wtp = fit.marginal_wtp(WtpIndices {
                        feature_index: 0,
                        price_index: 1,
                    });
                    (fit.coefficients, wtp)
                };
                let same = willing([first, second]);
                // One more buyer of the second product where it is cheap.
                let more = willing([first, second + 1]);
                cases.check(same.1.is_err() && more.1.is_ok(), || {
                    format!("{low} {high} {first} {second}: {same:?} {more:?}")
                });
            }
        }
    }
    cases.finish(900);
}
