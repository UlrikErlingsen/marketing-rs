// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use marketing::bundling::{
    PriceMenu, ReservationProfile as Buyer, UnitCosts as Costs, evaluate_bundling,
};

#[test]
fn adding_a_good_worth_its_cost_changes_nothing() {
    for (v, c, p, other, net) in [
        (0.1, 0., 0.05, 1., 0.1),
        (4.95, 1.49, 2.75, 1.99, 3.46),
        (0.3, 0.2, 0.25, 0., 0.1),
    ] {
        for (a, b, x, y, p1, p2) in [
            (v, other, c, other, Some(p), None),
            (other, v, other, c, None, Some(p)),
        ] {
            let menu = PriceMenu {
                p1,
                p2,
                p_bundle: None,
            };
            let r =
                evaluate_bundling(&[Buyer::additive(a, b)], Costs::additive(x, y), menu).unwrap();
            assert_eq!(r.deadweight_loss, 0.);
            assert_eq!(r.first_best_welfare, net);
            assert_eq!(r.total_welfare, net);
        }
    }
}

#[test]
fn a_different_value_and_cost_can_give_the_same_welfare() {
    let buyer = Buyer::with_bundle_value(0.3, 0.1, 0.6, 1.);
    let costs = Costs::with_bundle_cost(0.2, 0.5, 0.5);
    for menu in [
        PriceMenu::pure_bundling(0.55),
        PriceMenu::pure_components(0.25, 1.),
    ] {
        let r = evaluate_bundling(&[buyer], costs, menu).unwrap();
        assert_eq!(r.deadweight_loss, 0.);
        assert_eq!(r.total_welfare, 0.1);
        assert_eq!(r.first_best_welfare, 0.1);
    }
}

#[test]
fn keep_the_stored_difference_even_when_the_totals_round_alike() {
    // When this value came from a calculation the extra step is real.
    // The added value and cost disagree by one step of the stored value.
    let third = 1. / 3_f64;
    let costs = Costs::additive(0., third);
    let menu = PriceMenu {
        p1: Some(1.),
        p2: None,
        p_bundle: None,
    };
    for v in [third, third.next_up()] {
        let r = evaluate_bundling(&[Buyer::additive(200., v)], costs, menu).unwrap();
        assert_eq!(r.first_best_welfare, 200.);
        assert_eq!(r.total_welfare, 200.);
        assert_eq!(r.deadweight_loss, v - third);
    }
}
