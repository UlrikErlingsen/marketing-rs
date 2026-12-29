// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! A buyer compares sums and differences of a few typed amounts. The choice is the one that whole cents give, in
//! every unit. The key here decides in whole numbers.

use marketing::bundling::{
    ConsumerChoice, PriceMenu, ReservationProfile, UnitCosts, evaluate_bundling,
    optimize_pure_components,
};

struct Random(u64);
impl Random {
    fn below(&mut self, n: u64) -> i64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n) as i64
    }
}

/// Values, prices and costs of one buyer and one menu in whole steps.
#[derive(Debug, Clone, Copy)]
struct Case {
    values: [i64; 2],
    bundle_value: Option<i64>,
    prices: [Option<i64>; 3],
    costs: [i64; 2],
    bundle_cost: Option<i64>,
}

/// The highest surplus of at least zero, then the highest profit, then both goods, good 1, good 2, nothing.
fn by_hand(c: Case) -> (ConsumerChoice, i64) {
    let both = c.bundle_value.unwrap_or(c.values[0] + c.values[1]);
    let separate = c.costs[0] + c.costs[1];
    let [p1, p2, pb] = c.prices;
    let offers = [
        p1.map(|p| (c.values[0], p, c.costs[0], ConsumerChoice::Good1)),
        p2.map(|p| (c.values[1], p, c.costs[1], ConsumerChoice::Good2)),
        p1.zip(p2)
            .map(|(a, b)| (both, a + b, separate, ConsumerChoice::Bundle)),
        pb.map(|p| {
            (
                both,
                p,
                c.bundle_cost.unwrap_or(separate),
                ConsumerChoice::Bundle,
            )
        }),
    ];
    let mut best = (0, 0, 0, ConsumerChoice::None);
    for (value, price, cost, choice) in offers.into_iter().flatten() {
        let rank = match choice {
            ConsumerChoice::Bundle => 3,
            ConsumerChoice::Good1 => 2,
            _ => 1,
        };
        let offer = (value - price, price - cost, rank, choice);
        if offer.0 >= 0 && (offer.0, offer.1, offer.2) > (best.0, best.1, best.2) {
            best = offer;
        }
    }
    (best.3, best.1)
}

/// The choice and the profit of the library, with every amount divided by `per_unit`.
fn by_library(c: Case, per_unit: f64) -> (ConsumerChoice, f64, f64) {
    let unit = |steps: i64| steps as f64 / per_unit;
    let r = evaluate_bundling(
        &[ReservationProfile {
            v1: unit(c.values[0]),
            v2: unit(c.values[1]),
            bundle_value: c.bundle_value.map(unit),
            weight: 1.0,
        }],
        UnitCosts {
            c1: unit(c.costs[0]),
            c2: unit(c.costs[1]),
            bundle_cost: c.bundle_cost.map(unit),
        },
        PriceMenu {
            p1: c.prices[0].map(unit),
            p2: c.prices[1].map(unit),
            p_bundle: c.prices[2].map(unit),
        },
    )
    .unwrap();
    (
        r.choices[0],
        r.profit * per_unit,
        r.consumer_surplus * per_unit,
    )
}

#[test]
fn a_choice_is_the_same_in_cents_and_in_dollars() {
    // Small ranges tie often. The larger ones add a large equal amount to every value and price.
    for (range, base) in [
        (4, 0),
        (12, 0),
        (60, 0),
        (12, 995),
        (30, 19_990),
        (12, 1_234_560),
    ] {
        let mut random = Random(7 + range + base as u64);
        for _ in 0..4_000 {
            let mut amount = |parts: i64| parts * base + random.below(range);
            let (values, prices) = ([amount(1), amount(1)], [amount(1), amount(1), amount(2)]);
            let (bundle_value, costs) = (amount(2), [amount(0), amount(0)]);
            let bundle_cost = amount(0) + amount(0);
            let mut given = |x: i64| (random.below(4) > 0).then_some(x);
            let case = Case {
                values,
                bundle_value: given(bundle_value),
                prices: prices.map(&mut given),
                costs,
                bundle_cost: given(bundle_cost),
            };
            let (choice, profit) = by_hand(case);
            for per_unit in [1.0, 10.0, 100.0, 1_000.0] {
                let found = by_library(case, per_unit);
                assert_eq!(found.0, choice, "{per_unit} {case:?}");
                assert!(
                    (found.1 - profit as f64).abs() < 1e-6,
                    "{per_unit} {case:?}"
                );
                assert!(found.2 >= 0.0);
            }
        }
    }
}

#[test]
fn an_offer_that_nobody_can_pay_changes_no_choice() {
    // The price of a good that is out of reach has more digits than the others.
    for far in [1.0e17, 100.0 / 3.0] {
        let menu = |p_bundle| PriceMenu {
            p1: Some(0.10),
            p2: Some(0.20),
            p_bundle,
        };
        let buyers = [ReservationProfile::with_bundle_value(
            0.05, 0.05, 0.30, 100.0,
        )];
        let costs = UnitCosts::additive(0.0, 0.0);
        for p_bundle in [None, Some(far)] {
            let r = evaluate_bundling(&buyers, costs, menu(p_bundle)).unwrap();
            assert_eq!(r.choices, [ConsumerChoice::Bundle]);
            assert!((r.profit - 30.0).abs() < 1e-12);
            assert_eq!(r.consumer_surplus, 0.0);
        }
    }
}

#[test]
fn calculated_amounts_are_compared_as_they_are_stored() {
    let third = 1.0 / 3.0;
    let buy = |price: f64| {
        let buyer = [ReservationProfile::with_bundle_value(0.0, 0.0, third, 1.0)];
        let menu = PriceMenu::pure_bundling(price);
        evaluate_bundling(&buyer, UnitCosts::additive(0.0, 0.0), menu)
            .unwrap()
            .choices[0]
    };
    assert_eq!(buy(third), ConsumerChoice::Bundle);
    assert_eq!(buy(third.next_up()), ConsumerChoice::None);
}

/// The search and the evaluation use the same choice, so a price in dollars is as good as in cents.
#[test]
fn separate_prices_earn_the_same_in_cents_and_in_dollars() {
    let mut random = Random(11);
    for _ in 0..300 {
        let buyers: Vec<[i64; 4]> = (0..4)
            .map(|_| {
                let [a, b] = [random.below(12), random.below(12)];
                [
                    a,
                    b,
                    (a + b + random.below(7) - 3).max(0),
                    1 + random.below(3),
                ]
            })
            .collect();
        let costs = [random.below(3), random.below(3)];
        let earned = |per_unit: f64| {
            let unit = |steps: i64| steps as f64 / per_unit;
            let buyers: Vec<_> = (buyers.iter())
                .map(|&[a, b, both, weight]| {
                    ReservationProfile::with_bundle_value(
                        unit(a),
                        unit(b),
                        unit(both),
                        weight as f64,
                    )
                })
                .collect();
            let costs = UnitCosts::additive(unit(costs[0]), unit(costs[1]));
            optimize_pure_components(&buyers, costs).unwrap().profit * per_unit
        };
        let cents = earned(1.0);
        for per_unit in [10.0, 100.0] {
            assert!(
                (earned(per_unit) - cents).abs() < 1e-6,
                "{per_unit} {buyers:?} {costs:?}"
            );
        }
    }
}
