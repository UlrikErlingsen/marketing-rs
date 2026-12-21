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

//! Golden tests and structural invariants for `marketing::bundling`.
//!
//! All markets are synthetic. On 30 small markets with integer values, the mixed-bundling optimum
//! must match within 1e-11 the best profit found by an exhaustive search over integer prices with
//! `evaluate_bundling`, so the search shares the crate's evaluation of a menu. The accounting
//! identities are checked within 1e-11. The keys of the exact-rational generator in
//! `tools/reference/bundling` are read by `tests/late_04_independent_keys.rs`.

use marketing::ErrorKind;
use marketing::bundling::{
    BundlingStrategy, ConsumerChoice, PriceMenu, ReferencePriceParams, ReservationProfile,
    UnitCosts, bundle_perceived_savings, compare_bundling_strategies, evaluate_bundling,
    optimize_mixed_bundling, optimize_pure_bundling, optimize_pure_components,
    reference_price_utility,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.17e}, expected={expected:.17e}, diff={diff:.3e}"
    );
}

#[test]
fn golden_negatively_correlated_valuations_mixed_strictly_dominates() {
    // Classic 3-segment synthetic market with negatively correlated valuations and positive costs:
    // Segment A: (10, 1) -> values Good 2 below c2 = 2!
    // Segment B: (6, 6)  -> balanced buyer (bundle value 12)
    // Segment C: (1, 10) -> values Good 1 below c1 = 2!
    let profiles = [
        ReservationProfile::additive(10.0, 1.0),
        ReservationProfile::additive(6.0, 6.0),
        ReservationProfile::additive(1.0, 10.0),
    ];
    let costs = UnitCosts::additive(2.0, 2.0);
    let cmp = compare_bundling_strategies(&profiles, costs).unwrap();

    // Pure components: p1 = 10 (only A buys, profit 8) or p1 = 6 (A & B buy, profit 2*4 = 8);
    // symmetrically for Good 2 -> total pure-components profit = 16.
    assert_close(cmp.pure_components.profit, 16.0, 1e-12, "pc profit");

    // Pure bundling: bundle values are 11, 12, 11 with c_B = 4.
    // p_B = 11 -> all 3 buy -> profit = 3 * (11 - 4) = 21 (vs p_B = 12 -> 1 * 8 = 8).
    assert_close(cmp.pure_bundling.profit, 21.0, 1e-12, "pb profit");
    assert_eq!(cmp.pure_bundling.menu.p_bundle, Some(11.0));
    // Under pure bundling at p_B = 11, A and C both buy a good they value at 1 < cost 2!
    assert_close(
        cmp.pure_bundling.inefficient_inclusion_weight,
        2.0,
        1e-12,
        "pb inclusion inefficiency",
    );

    // Mixed bundling: p1 = 10, p2 = 10, p_B = 12 -> A buys Good 1 (+8), C buys Good 2 (+8),
    // B buys Bundle (+8) -> total profit = 24, ZERO deadweight loss, ZERO inclusion inefficiency!
    assert_close(cmp.mixed_bundling.profit, 24.0, 1e-12, "mixed profit");
    assert_eq!(cmp.optimal_strategy, BundlingStrategy::MixedBundling);
    assert_close(cmp.mixed_over_components_gain, 8.0, 1e-12, "gain over pc");
    assert_close(cmp.mixed_over_pure_bundle_gain, 3.0, 1e-12, "gain over pb");
    assert_close(cmp.mixed_bundling.deadweight_loss, 0.0, 1e-12, "mixed dwl");
    assert_close(
        cmp.mixed_bundling.inefficient_inclusion_weight,
        0.0,
        1e-12,
        "mixed inclusion inefficiency",
    );
    assert_eq!(
        cmp.mixed_bundling.choices,
        vec![
            ConsumerChoice::Good1,
            ConsumerChoice::Bundle,
            ConsumerChoice::Good2
        ]
    );
}

#[test]
fn golden_zero_cost_pure_bundling_extracts_full_surplus() {
    // Symmetric negatively correlated market with zero marginal cost:
    // (10, 2) and (2, 10), c1 = c2 = 0.
    // Pure components: p1 = 10 -> 10, p2 = 10 -> 10 => profit = 20, first-best = 24, DWL = 4.
    // Pure bundling: p_B = 12 -> both buy => profit = 24, CS = 0, DWL = 0!
    let profiles = [
        ReservationProfile::additive(10.0, 2.0),
        ReservationProfile::additive(2.0, 10.0),
    ];
    let costs = UnitCosts::additive(0.0, 0.0);
    let cmp = compare_bundling_strategies(&profiles, costs).unwrap();

    assert_close(cmp.pure_components.profit, 20.0, 1e-12, "pc profit");
    assert_close(cmp.pure_components.deadweight_loss, 4.0, 1e-12, "pc dwl");
    assert_close(cmp.pure_bundling.profit, 24.0, 1e-12, "pb profit");
    assert_close(cmp.pure_bundling.consumer_surplus, 0.0, 1e-12, "pb cs");
    assert_close(cmp.pure_bundling.deadweight_loss, 0.0, 1e-12, "pb dwl");
    assert_close(cmp.mixed_bundling.profit, 24.0, 1e-12, "mixed profit");
    assert_eq!(cmp.optimal_strategy, BundlingStrategy::PureBundling);
}

#[test]
fn golden_positively_correlated_valuations_pure_components_optimal() {
    // Perfectly positively correlated valuations with equal cost structure:
    // (12, 12) and (4, 4), c1 = 1, c2 = 1.
    // First-best = (11 + 11) + (3 + 3) = 28.
    // Pure components: p1 = 12 -> 11, p2 = 12 -> 11 => profit = 22.
    // Pure bundling: p_B = 24 -> 22 (vs p_B = 8 -> 2 * 6 = 12).
    // Mixed bundling cannot beat 22; tie prefers simpler PureComponents.
    let profiles = [
        ReservationProfile::additive(12.0, 12.0),
        ReservationProfile::additive(4.0, 4.0),
    ];
    let costs = UnitCosts::additive(1.0, 1.0);
    let cmp = compare_bundling_strategies(&profiles, costs).unwrap();

    assert_close(cmp.pure_components.profit, 22.0, 1e-12, "pc profit");
    assert_close(cmp.pure_bundling.profit, 22.0, 1e-12, "pb profit");
    assert_close(cmp.mixed_bundling.profit, 22.0, 1e-12, "mixed profit");
    assert_eq!(cmp.optimal_strategy, BundlingStrategy::PureComponents);
    assert_close(
        cmp.pure_components.excluded_positive_surplus_weight,
        1.0,
        1e-12,
        "excluded positive surplus",
    );
}

#[test]
fn dual_route_brute_force_verification_across_weighted_and_non_additive_markets() {
    // Deterministic LCG generating 30 diverse synthetic markets (integer valuations, non-additive
    // bundle synergy/substitutability, custom bundle costs, unequal weights) checked against an
    // exhaustive search over integer prices with `evaluate_bundling`.
    let mut seed: u64 = 0x5EED_B0AD_CAFE_1234;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    for trial in 0..30 {
        let n = 5;
        let mut profiles = Vec::with_capacity(n);
        for _ in 0..n {
            let v1 = ((next_u64() >> 33) % 10 + 1) as f64;
            let v2 = ((next_u64() >> 33) % 10 + 1) as f64;
            let syn = (((next_u64() >> 33) % 5) as i64 - 2) as f64;
            let vb = (v1 + v2 + syn).max(0.0);
            let w = ((next_u64() >> 33) % 4 + 1) as f64;
            if trial % 2 == 0 {
                profiles.push(ReservationProfile::weighted(v1, v2, w));
            } else {
                profiles.push(ReservationProfile::with_bundle_value(v1, v2, vb, w));
            }
        }
        let c1 = ((next_u64() >> 33) % 4) as f64;
        let c2 = ((next_u64() >> 33) % 4) as f64;
        let costs = if trial % 3 == 0 {
            UnitCosts::with_bundle_cost(c1, c2, (c1 + c2 - 1.0).max(0.0))
        } else {
            UnitCosts::additive(c1, c2)
        };

        let cmp = compare_bundling_strategies(&profiles, costs).unwrap();
        // Domination invariant, within 1e-11:
        assert!(cmp.mixed_bundling.profit + 1e-11 >= cmp.pure_components.profit);
        assert!(cmp.mixed_bundling.profit + 1e-11 >= cmp.pure_bundling.profit);
        // Welfare accounting identity:
        for ev in [
            &cmp.pure_components,
            &cmp.pure_bundling,
            &cmp.mixed_bundling,
        ] {
            assert_close(ev.revenue - ev.total_cost, ev.profit, 1e-11, "rev - cost");
            assert_close(
                ev.profit + ev.consumer_surplus,
                ev.total_welfare,
                1e-11,
                "total welfare",
            );
            assert!(ev.deadweight_loss >= 0.0);
            assert_close(
                ev.total_welfare + ev.deadweight_loss,
                ev.first_best_welfare,
                1e-11,
                "first-best identity",
            );
        }

        // Exhaustive search over the integer prices p1, p2 in {None, 0..=11}, pB in {None, 0..=23}.
        let mut bf_best = 0.0_f64;
        let p1_grid: Vec<Option<f64>> = std::iter::once(None)
            .chain((0..=11).map(|x| Some(x as f64)))
            .collect();
        let p2_grid: Vec<Option<f64>> = std::iter::once(None)
            .chain((0..=11).map(|x| Some(x as f64)))
            .collect();
        let pb_grid: Vec<Option<f64>> = std::iter::once(None)
            .chain((0..=23).map(|x| Some(x as f64)))
            .collect();
        for &p1 in &p1_grid {
            for &p2 in &p2_grid {
                for &p_bundle in &pb_grid {
                    let ev = evaluate_bundling(&profiles, costs, PriceMenu { p1, p2, p_bundle })
                        .unwrap();
                    if ev.profit > bf_best {
                        bf_best = ev.profit;
                    }
                }
            }
        }
        assert_close(
            cmp.mixed_bundling.profit,
            bf_best,
            1e-11,
            &format!("trial {trial} exact == brute-force"),
        );
    }
}

#[test]
fn aggregation_of_duplicate_profiles_is_exact_and_invariant() {
    let split = [
        ReservationProfile::weighted(10.0, 2.0, 3.0),
        ReservationProfile::weighted(10.0, 2.0, 2.0),
        ReservationProfile::weighted(6.0, 6.0, 4.0),
        ReservationProfile::weighted(2.0, 10.0, 5.0),
    ];
    let merged = [
        ReservationProfile::weighted(10.0, 2.0, 5.0),
        ReservationProfile::weighted(6.0, 6.0, 4.0),
        ReservationProfile::weighted(2.0, 10.0, 5.0),
    ];
    let costs = UnitCosts::additive(1.5, 1.5);
    let r1 = optimize_mixed_bundling(&split, costs).unwrap();
    let r2 = optimize_mixed_bundling(&merged, costs).unwrap();
    assert_close(r1.profit, r2.profit, 1e-12, "aggregated profit");
    assert_close(
        r1.consumer_surplus,
        r2.consumer_surplus,
        1e-12,
        "aggregated cs",
    );
    assert_eq!(r1.choices.len(), 4);
    assert_eq!(r2.choices.len(), 3);
}

#[test]
fn golden_thaler_tversky_kahneman_and_yadav_monroe_reference_pricing() {
    // Asymmetric loss aversion: acquisition_weight = 1.0, gain_weight = 0.4, loss_weight = 1.0 (lambda = 2.5).
    let params = ReferencePriceParams::new(1.0, 0.4, 1.0).unwrap();
    assert_close(params.loss_aversion_ratio().unwrap(), 2.5, 1e-15, "lambda");

    // Gain case: v = 60, offer = 40, reference = 50 -> acq = 20, gap = +10, trans = +4, total = 24.
    let g = reference_price_utility(60.0, 40.0, 50.0, params).unwrap();
    assert!(g.is_gain);
    assert_close(g.acquisition_utility, 20.0, 1e-15, "gain acq");
    assert_close(g.reference_gap, 10.0, 1e-15, "gain gap");
    assert_close(g.transaction_utility, 4.0, 1e-15, "gain trans");
    assert_close(g.total_utility, 24.0, 1e-15, "gain total");

    // Loss case: v = 60, offer = 60, reference = 50 -> acq = 0, gap = -10, trans = -10, total = -10.
    let l = reference_price_utility(60.0, 60.0, 50.0, params).unwrap();
    assert!(!l.is_gain);
    assert_close(l.acquisition_utility, 0.0, 1e-15, "loss acq");
    assert_close(l.reference_gap, -10.0, 1e-15, "loss gap");
    assert_close(l.transaction_utility, -10.0, 1e-15, "loss trans");
    assert_close(l.total_utility, -10.0, 1e-15, "loss total");

    // Bundle savings decomposition, this crate's formula:
    // Item 1: ref 60, standalone 50 (+10 gain)
    // Item 2: ref 40, standalone 45 (-5 loss)
    // Bundle price: 80 -> additional bundle savings = (50 + 45) - 80 = +15.
    // Total nominal savings = (60 + 40) - 80 = 20 = (10 - 5) + 15.
    // Individual transaction utility = 0.4 * 10 + 1.0 * (-5) = 4 - 5 = -1.0!
    // Bundle transaction utility = 0.4 * 15 = +6.0.
    // Acquisition utility (bundle_v = 95) = 95 - 80 = 15.0.
    // Total perceived value = 1.0 * 15.0 + (-1.0) + 6.0 = 20.0.
    let bd = bundle_perceived_savings(95.0, &[60.0, 40.0], &[50.0, 45.0], 80.0, params).unwrap();
    assert_close(bd.component_reference_sum, 100.0, 1e-15, "ref_sum");
    assert_close(bd.component_price_sum, 95.0, 1e-15, "price_sum");
    assert_close(bd.individual_item_savings, 5.0, 1e-15, "indiv_savings");
    assert_close(bd.additional_bundle_savings, 15.0, 1e-15, "bundle_savings");
    assert_close(bd.total_savings, 20.0, 1e-15, "total_savings");
    assert_close(bd.acquisition_utility, 15.0, 1e-15, "acq_u");
    assert_close(bd.individual_transaction_utility, -1.0, 1e-15, "indiv_tu");
    assert_close(bd.bundle_transaction_utility, 6.0, 1e-15, "bundle_tu");
    assert_close(bd.total_perceived_value, 20.0, 1e-15, "total_pv");
}

#[test]
fn reference_pricing_and_bundling_refusals() {
    let params = ReferencePriceParams::new(1.0, 0.5, 1.0).unwrap();
    assert_eq!(
        ReferencePriceParams::new(-0.1, 0.5, 1.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        reference_price_utility(-1.0, 10.0, 10.0, params)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bundle_perceived_savings(50.0, &[], &[], 30.0, params)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bundle_perceived_savings(50.0, &[20.0, 30.0], &[20.0], 30.0, params)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimize_pure_bundling(
            &[ReservationProfile::weighted(10.0, 10.0, 0.0)],
            UnitCosts::additive(1.0, 1.0)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimize_pure_components(
            &[ReservationProfile::additive(10.0, 10.0)],
            UnitCosts::additive(-1.0, 1.0)
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Finite welfare terms whose difference (first_best_welfare - total_welfare) overflows must refuse.
    let overflow_profiles = [ReservationProfile::additive(1.0e300, 1.7e308)];
    let overflow_costs = UnitCosts::additive(1.7e308, 0.0);
    let overflow_menu = PriceMenu {
        p1: Some(0.0),
        p2: None,
        p_bundle: None,
    };
    assert_eq!(
        evaluate_bundling(&overflow_profiles, overflow_costs, overflow_menu)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );
}

#[test]
fn regression_compare_strategies_overflow_and_complements() {
    // compare_bundling_strategies propagates OutOfRange when optimal profit overflows.
    let overflow_cmp = compare_bundling_strategies(
        &[ReservationProfile::weighted(1.0e300, 1.7e308, 2.0)],
        UnitCosts::additive(0.0, 0.0),
    )
    .unwrap_err();
    assert_eq!(overflow_cmp.kind(), ErrorKind::OutOfRange);

    // Under pure components, a buyer may buy both goods at p1 + p2.
    let ev_both = evaluate_bundling(
        &[ReservationProfile::additive(10.0, 10.0)],
        UnitCosts::additive(0.0, 0.0),
        PriceMenu::pure_components(5.0, 5.0),
    )
    .unwrap();
    assert_close(ev_both.profit, 10.0, 1e-12, "pc_both_goods");

    let ev_mkt = evaluate_bundling(
        &[
            ReservationProfile::additive(10.0, 1.0),
            ReservationProfile::additive(6.0, 6.0),
            ReservationProfile::additive(1.0, 10.0),
        ],
        UnitCosts::additive(2.0, 2.0),
        PriceMenu::pure_components(6.0, 6.0),
    )
    .unwrap();
    assert_close(ev_mkt.profit, 16.0, 1e-12, "pc_market_example");

    // Mixed bundling never claims unachievable gain above pure components.
    let tie_mkt = [
        ReservationProfile::additive(4.0, 0.0),
        ReservationProfile::additive(0.0, 4.0),
        ReservationProfile::additive(6.0, 6.0),
    ];
    let mb = optimize_mixed_bundling(&tie_mkt, UnitCosts::additive(0.0, 0.0)).unwrap();
    if let (Some(a), Some(b), Some(pb)) = (mb.menu.p1, mb.menu.p2, mb.menu.p_bundle) {
        assert!(pb <= a + b);
    }
    assert_close(mb.profit, 16.0, 1e-12, "mb_achievable_profit");
    let cmp_tie = compare_bundling_strategies(&tie_mkt, UnitCosts::additive(0.0, 0.0)).unwrap();
    assert_eq!(cmp_tie.optimal_strategy, BundlingStrategy::PureComponents);
    assert_close(
        cmp_tie.mixed_over_components_gain,
        0.0,
        1e-12,
        "mb_zero_gain",
    );

    // Non-additive complements exact pure-components optima and comparison gain.
    let pc_comp = optimize_pure_components(
        &[ReservationProfile::with_bundle_value(6.0, 1.0, 9.0, 3.0)],
        UnitCosts::additive(3.0, 1.0),
    )
    .unwrap();
    assert_close(pc_comp.profit, 15.0, 1e-12, "pc_complements");

    let pc_pure_comp = optimize_pure_components(
        &[ReservationProfile::with_bundle_value(0.0, 0.0, 10.0, 1.0)],
        UnitCosts::additive(0.0, 0.0),
    )
    .unwrap();
    assert_close(pc_pure_comp.profit, 10.0, 1e-12, "pc_pure_complements");

    let non_add_mkt = [
        ReservationProfile::with_bundle_value(2.0, 3.0, 7.0, 2.0),
        ReservationProfile::with_bundle_value(4.0, 10.0, 15.0, 3.0),
        ReservationProfile::with_bundle_value(6.0, 2.0, 7.0, 2.0),
        ReservationProfile::with_bundle_value(9.0, 1.0, 7.0, 3.0),
    ];
    let cmp_na = compare_bundling_strategies(&non_add_mkt, UnitCosts::additive(0.0, 1.0)).unwrap();
    assert_close(cmp_na.pure_components.profit, 67.0, 1e-12, "na_pc_profit");
    assert_close(
        cmp_na.mixed_over_components_gain,
        5.0,
        1e-12,
        "na_mixed_gain",
    );
}

mod numerical_boundaries {
    use marketing::bundling::{
        BundlingStrategy, PriceMenu, ReservationProfile, UnitCosts, compare_bundling_strategies,
        evaluate_bundling, optimize_mixed_bundling, optimize_pure_bundling,
        optimize_pure_components,
    };

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * (1.0 + b.abs())
    }

    #[test]

    fn k04_mixed_bundling_answers_a_200_respondent_survey() {
        let profiles: Vec<ReservationProfile> = (0..200)
            .map(|i| {
                let i = i as f64;
                ReservationProfile::additive(5.0 + (i * 7.0) % 53.0, 3.0 + (i * 11.0) % 37.0)
            })
            .collect();
        let r = optimize_mixed_bundling(&profiles, UnitCosts::additive(2.5, 1.25));
        assert!(r.is_ok(), "refused: {:?}", r.err().map(|e| e.kind()));
    }

    fn example_market() -> [ReservationProfile; 3] {
        [
            ReservationProfile::additive(10.0, 1.0),
            ReservationProfile::additive(6.0, 6.0),
            ReservationProfile::additive(1.0, 10.0),
        ]
    }

    #[test]

    fn h01_prohibitive_component_price_does_not_create_buyers() {
        let ev = evaluate_bundling(
            &example_market(),
            UnitCosts::additive(2.0, 2.0),
            PriceMenu::mixed(1e12, 1e12, 12.0),
        )
        .unwrap();
        assert!(
            close(ev.profit, 8.0) && ev.consumer_surplus >= 0.0,
            "profit {:.16e} (expected 8), consumer surplus {:.16e} (expected 0)",
            ev.profit,
            ev.consumer_surplus
        );
    }

    #[test]

    fn h01_buyer_never_pays_more_than_the_bundle_is_worth() {
        let ev = evaluate_bundling(
            &[ReservationProfile::additive(10.0, 1.0)],
            UnitCosts::additive(0.0, 0.0),
            PriceMenu::mixed(1e13, 1e13, 20.0),
        )
        .unwrap();
        assert!(
            close(ev.profit, 0.0) && ev.consumer_surplus >= 0.0,
            "profit {:.16e} (expected 0), consumer surplus {:.16e}",
            ev.profit,
            ev.consumer_surplus
        );
    }

    fn scaled_market(k: f64) -> Vec<ReservationProfile> {
        [
            (7.0, 10.0, 3.0),
            (8.0, 12.0, 1.0),
            (6.0, 10.0, 2.0),
            (1.0, 18.0, 1.0),
            (5.0, 9.0, 4.0),
            (2.0, 2.0, 1.0),
        ]
        .iter()
        .map(|&(a, b, w)| ReservationProfile::weighted(a, b, w * k))
        .collect()
    }

    #[test]

    fn h02_optimisers_do_not_depend_on_the_unit_of_the_weights() {
        let k = 2f64.powi(-47);
        let ps = scaled_market(k);
        let costs = UnitCosts::additive(4.0, 2.0);
        let pc = optimize_pure_components(&ps, costs).unwrap().profit;
        let pb = optimize_pure_bundling(&ps, costs).unwrap().profit;
        let mb = optimize_mixed_bundling(&ps, costs).unwrap().profit;
        assert!(
            close(pc / k, 89.0) && close(pb / k, 88.0) && close(mb / k, 91.0),
            "profits / k: pure components {:.16e} (89), pure bundling {:.16e} (88), mixed {:.16e} (91)",
            pc / k,
            pb / k,
            mb / k
        );
    }

    #[test]

    fn h02_comparison_does_not_depend_on_the_unit_of_the_weights() {
        let k = 2f64.powi(-40);
        let cmp =
            compare_bundling_strategies(&scaled_market(k), UnitCosts::additive(4.0, 2.0)).unwrap();
        assert_eq!(cmp.optimal_strategy, BundlingStrategy::MixedBundling);
    }

    #[test]

    fn h05_last_bit_duplicates_are_aggregated() {
        let ps: Vec<ReservationProfile> = (0..200u64)
            .map(|i| ReservationProfile::additive(f64::from_bits(10.0f64.to_bits() + i), 5.0))
            .collect();
        let r = optimize_mixed_bundling(&ps, UnitCosts::additive(1.0, 1.0));
        match r {
            Ok(ev) => assert!(
                (ev.profit - 2600.0).abs() <= 1e-9,
                "profit {:.16e}",
                ev.profit
            ),
            Err(e) => panic!("refused: {:?}", e.kind()),
        }
    }

    #[test]
    fn participation_and_profit_are_independent_of_unused_prices_and_weight_units() {
        for price in [12.0_f64.next_down(), 12.0, 12.0_f64.next_up()] {
            let ev = evaluate_bundling(
                &example_market(),
                UnitCosts::additive(2.0, 2.0),
                PriceMenu::mixed(1e100, 1e100, price),
            )
            .unwrap();
            assert_eq!(ev.profit, if price > 12.0 { 0.0 } else { price - 4.0 });
            assert!(ev.consumer_surplus >= 0.0);
        }
        for k in [1e-100, 1.0, 1e100] {
            let cmp = compare_bundling_strategies(&scaled_market(k), UnitCosts::additive(4.0, 2.0))
                .unwrap();
            assert_eq!(cmp.optimal_strategy, BundlingStrategy::MixedBundling);
            assert!(close(cmp.mixed_bundling.profit / k, 91.0));
        }
    }
}

#[test]
fn a_zero_surplus_sale_is_eligible_but_a_loss_for_the_buyer_is_not() {
    let profiles = [ReservationProfile::additive(5., 0.)];
    let costs = UnitCosts::additive(1., 0.);
    for (price, choice) in [
        (5., ConsumerChoice::Bundle),
        (5_f64.next_up(), ConsumerChoice::None),
    ] {
        let result = evaluate_bundling(&profiles, costs, PriceMenu::pure_bundling(price)).unwrap();
        assert_eq!(result.choices, [choice]);
    }
}

#[test]
fn equal_surplus_compares_profits_in_profit_units() {
    // The two goods each leave 1 of surplus. Buying both costs more
    // than the explicit bundle value. A profit tie favors good 1.
    for (gap, winner) in [(0.5, ConsumerChoice::Good1), (2., ConsumerChoice::Good2)] {
        let price = 1e12;
        let profiles = [ReservationProfile::with_bundle_value(
            price + 1.,
            price + gap + 1.,
            0.,
            1.,
        )];
        let result = evaluate_bundling(
            &profiles,
            UnitCosts::additive(0., 0.),
            PriceMenu::pure_components(price, price + gap),
        )
        .unwrap();
        assert_eq!(result.choices, [winner]);
    }
}

/// Small deterministic markets in whole currency units for the unit and rounding tests below:
/// two to six buyers, values `0..=6`, some with their own bundle value, some with a bundle cost.
struct WholeUnitMarkets(u64);

type RawProfile = (f64, f64, Option<f64>, f64);
type RawCosts = (f64, f64, Option<f64>);

impl WholeUnitMarkets {
    fn below(&mut self, bound: u64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % bound) as f64
    }

    fn market(&mut self, trial: usize) -> (Vec<RawProfile>, RawCosts) {
        let buyers = 2 + self.below(5) as usize;
        let mut profiles = Vec::with_capacity(buyers);
        for _ in 0..buyers {
            let v1 = self.below(7);
            let v2 = self.below(7);
            let synergy = self.below(5) - 2.0;
            let weight = self.below(4) + 1.0;
            let bundle = (trial % 2 == 1).then(|| (v1 + v2 + synergy).max(0.0));
            profiles.push((v1, v2, bundle, weight));
        }
        let c1 = self.below(3);
        let c2 = self.below(3);
        let bundle_cost = trial
            .is_multiple_of(3)
            .then(|| (c1 + c2 - self.below(2)).max(0.0));
        (profiles, (c1, c2, bundle_cost))
    }
}

/// The market with every amount multiplied by `unit` and every weight by `weight_unit`.
fn in_units(
    profiles: &[RawProfile],
    costs: RawCosts,
    unit: f64,
    weight_unit: f64,
) -> (Vec<ReservationProfile>, UnitCosts) {
    let profiles = profiles
        .iter()
        .map(|&(v1, v2, bundle, weight)| ReservationProfile {
            v1: v1 * unit,
            v2: v2 * unit,
            bundle_value: bundle.map(|b| b * unit),
            weight: weight * weight_unit,
        })
        .collect();
    let costs = UnitCosts {
        c1: costs.0 * unit,
        c2: costs.1 * unit,
        bundle_cost: costs.2.map(|c| c * unit),
    };
    (profiles, costs)
}

#[test]
fn small_amounts_keep_their_own_candidate_prices() {
    // Amounts of `2^-44` with weights of `2^44`. The reservation prices differ by less than
    // `1e-12`, and each must stay a candidate price of its own for the best menu to be found.
    let s = 2f64.powi(-44);
    let w = 2f64.powi(44);
    let profiles = [
        ReservationProfile::weighted(2.0 * s, 3.0 * s, w),
        ReservationProfile::weighted(3.0 * s, s, w),
        ReservationProfile::weighted(s, s, w),
    ];
    let cmp = compare_bundling_strategies(&profiles, UnitCosts::additive(s, s)).unwrap();
    assert_eq!(cmp.pure_components.profit, 4.0);
    assert_eq!(cmp.pure_bundling.profit, 4.0);
    assert_eq!(cmp.mixed_bundling.profit, 5.0);
    assert_eq!(cmp.optimal_strategy, BundlingStrategy::MixedBundling);

    // One buyer who values either good, or both together, at `s`: selling one good at `s` earns 1.
    let one = [ReservationProfile::with_bundle_value(s, s, s, w)];
    let pc = optimize_pure_components(&one, UnitCosts::additive(0.0, 0.0)).unwrap();
    assert_eq!(pc.profit, 1.0);
}

#[test]
fn optimisers_match_exhaustive_search_and_scale_in_five_power_of_two_units() {
    // Whole-unit markets have every vertex menu on the half-unit grid (pure components) or the
    // whole-unit grid (with a bundle price), so an exhaustive search over those grids with
    // `evaluate_bundling`, in the base unit, checks the optimisers. The same market in five
    // chosen pairs of power-of-two money and weight units must then scale exactly.
    let half_grid: Vec<Option<f64>> = std::iter::once(None)
        .chain((0..=28).map(|x| Some(f64::from(x) * 0.5)))
        .collect();
    let whole_grid: Vec<Option<f64>> = std::iter::once(None)
        .chain((0..=14).map(|x| Some(f64::from(x))))
        .collect();
    let mut markets = WholeUnitMarkets(0x1234_5678_9ABC_DEF0);
    for trial in 0..150 {
        let (raw, raw_costs) = markets.market(trial);
        let (profiles, costs) = in_units(&raw, raw_costs, 1.0, 1.0);
        let base = compare_bundling_strategies(&profiles, costs).unwrap();

        let profit = |p1, p2, p_bundle| {
            evaluate_bundling(&profiles, costs, PriceMenu { p1, p2, p_bundle })
                .unwrap()
                .profit
        };
        let mut best_components = 0.0_f64;
        for &p1 in &half_grid {
            for &p2 in &half_grid {
                best_components = best_components.max(profit(p1, p2, None));
            }
        }
        let mut best_bundle = 0.0_f64;
        let mut best_mixed = best_components;
        for &p_bundle in &whole_grid {
            best_bundle = best_bundle.max(profit(None, None, p_bundle));
            for &p1 in &whole_grid {
                for &p2 in &whole_grid {
                    best_mixed = best_mixed.max(profit(p1, p2, p_bundle));
                }
            }
        }
        assert_eq!(
            base.pure_components.profit, best_components,
            "trial {trial}"
        );
        assert_eq!(base.pure_bundling.profit, best_bundle, "trial {trial}");
        assert_eq!(base.mixed_bundling.profit, best_mixed, "trial {trial}");

        for (unit, weight_unit) in [
            (2f64.powi(-44), 2f64.powi(44)),
            (2f64.powi(40), 2f64.powi(-40)),
            (2f64.powi(-44), 1.0),
            (1.0, 2f64.powi(-47)),
            (2f64.powi(-300), 2f64.powi(200)),
        ] {
            let (profiles, costs) = in_units(&raw, raw_costs, unit, weight_unit);
            let scaled = compare_bundling_strategies(&profiles, costs).unwrap();
            assert_eq!(scaled.optimal_strategy, base.optimal_strategy);
            let money = unit * weight_unit;
            for (a, b) in [
                (&base.pure_components, &scaled.pure_components),
                (&base.pure_bundling, &scaled.pure_bundling),
                (&base.mixed_bundling, &scaled.mixed_bundling),
            ] {
                let label = format!("trial {trial}, unit {unit:e}, weight unit {weight_unit:e}");
                assert_eq!(a.profit * money, b.profit, "{label}");
                assert_eq!(a.consumer_surplus * money, b.consumer_surplus, "{label}");
                assert_eq!(a.deadweight_loss * money, b.deadweight_loss, "{label}");
                assert_eq!(a.menu.p1.map(|p| p * unit), b.menu.p1, "{label}");
                assert_eq!(a.menu.p2.map(|p| p * unit), b.menu.p2, "{label}");
                assert_eq!(
                    a.menu.p_bundle.map(|p| p * unit),
                    b.menu.p_bundle,
                    "{label}"
                );
                assert_eq!(
                    a.excluded_positive_surplus_weight * weight_unit,
                    b.excluded_positive_surplus_weight,
                    "{label}"
                );
                assert_eq!(
                    a.inefficient_inclusion_weight * weight_unit,
                    b.inefficient_inclusion_weight,
                    "{label}"
                );
                assert_eq!(a.choices, b.choices, "{label}");
            }
        }
    }
}

#[test]
fn decimal_amounts_give_the_profit_of_the_same_market_in_whole_units() {
    // Tenths, hundredths, thirds and sevenths are rounded on input, and so are the candidate
    // prices formed from them. The profit must still be that of the whole-unit market, to the
    // rounding of the amounts: no buyer who sits exactly on a limit may be lost.
    let mut markets = WholeUnitMarkets(0xFEED_F00D_0BAD_CAFE);
    for trial in 0..4000 {
        let (raw, raw_costs) = markets.market(trial);
        let (profiles, costs) = in_units(&raw, raw_costs, 1.0, 1.0);
        let whole = compare_bundling_strategies(&profiles, costs).unwrap();
        let size: f64 = raw
            .iter()
            .map(|&(v1, v2, bundle, weight)| weight * (1.0 + v1 + v2 + bundle.unwrap_or(0.0)))
            .sum();
        for divisor in [10.0, 100.0, 3.0, 7.0, 1e5, 1e-3, 0.7] {
            let scale = |x: f64| x / divisor;
            let profiles: Vec<ReservationProfile> = raw
                .iter()
                .map(|&(v1, v2, bundle, weight)| ReservationProfile {
                    v1: scale(v1),
                    v2: scale(v2),
                    bundle_value: bundle.map(scale),
                    weight,
                })
                .collect();
            let costs = UnitCosts {
                c1: scale(raw_costs.0),
                c2: scale(raw_costs.1),
                bundle_cost: raw_costs.2.map(scale),
            };
            let decimal = compare_bundling_strategies(&profiles, costs).unwrap();
            for (a, b, name) in [
                (
                    &whole.pure_components,
                    &decimal.pure_components,
                    "components",
                ),
                (&whole.pure_bundling, &decimal.pure_bundling, "bundle"),
                (&whole.mixed_bundling, &decimal.mixed_bundling, "mixed"),
            ] {
                let diff = (b.profit * divisor - a.profit).abs();
                assert!(
                    diff <= 1e-12 * size,
                    "trial {trial}, divisor {divisor}, {name}: whole units {}, decimal {}",
                    a.profit,
                    b.profit * divisor
                );
            }
        }
    }
}

#[test]
fn decimal_amounts_keep_the_buyers_on_a_limit() {
    // Three cases where rounding of decimal amounts puts a buyer on a limit.
    // 1. `1.8 - 0.6` rounds up, and `0.6 + 1.2000000000000002` lands above the bundle value `1.8`.
    let profiles = [
        ReservationProfile::with_bundle_value(0.6, 0.0, 0.8, 3.0),
        ReservationProfile::with_bundle_value(0.6, 1.0, 1.8, 3.0),
        ReservationProfile::with_bundle_value(0.6, 0.5, 1.1, 2.0),
    ];
    let pc = optimize_pure_components(&profiles, UnitCosts::additive(0.0, 0.2)).unwrap();
    assert_close(pc.profit, 7.8, 1e-14, "pure components in tenths");

    // 2. `6e-5 + 8e-5` is above `14e-5`. One price steps down a unit in the last place; the buyer
    //    must then still take both goods and not one good for a surplus of `1e-20`.
    let profiles = [
        ReservationProfile::with_bundle_value(6e-5, 8e-5, 14e-5, 4.0),
        ReservationProfile::with_bundle_value(6e-5, 7e-5, 14e-5, 1.0),
    ];
    let costs = UnitCosts::with_bundle_cost(1e-5, 0.0, 0.0);
    let pc = optimize_pure_components(&profiles, costs).unwrap();
    assert_close(
        pc.profit,
        65e-5,
        1e-18,
        "pure components in hundred-thousandths",
    );
    let ev = evaluate_bundling(
        &profiles[..1],
        costs,
        PriceMenu::pure_components(6e-5, 8e-5_f64.next_down()),
    )
    .unwrap();
    assert_eq!(ev.choices, [ConsumerChoice::Bundle]);

    // 3. Three buyers switch at the same mixed-bundling vertex `(12, 10, 20) / 7`, each through a
    //    differently rounded difference.
    let sevenths = |x: f64| x / 7.0;
    let profiles: Vec<ReservationProfile> = [
        (14.0, 16.0, 29.0, 2.0),
        (13.0, 11.0, 19.0, 1.0),
        (14.0, 9.0, 23.0, 1.0),
        (1.0, 10.0, 14.0, 2.0),
        (2.0, 0.0, 5.0, 4.0),
        (9.0, 16.0, 26.0, 2.0),
        (18.0, 8.0, 26.0, 3.0),
    ]
    .iter()
    .map(|&(v1, v2, bundle, weight)| {
        ReservationProfile::with_bundle_value(sevenths(v1), sevenths(v2), sevenths(bundle), weight)
    })
    .collect();
    let mixed =
        optimize_mixed_bundling(&profiles, UnitCosts::additive(sevenths(1.0), 0.0)).unwrap();
    assert_close(
        mixed.profit,
        183.0 / 7.0,
        1e-13,
        "mixed bundling in sevenths",
    );
}

/// The best profit over every menu that a spanning set of tight constraints fixes, scored by
/// `evaluate_bundling`. A constraint puts one price at a buyer's reservation value (`p1 = v1`,
/// `p2 = v2`, `p_bundle = vb`) or two prices on a buyer's indifference line (`p1 - p2 = v1 - v2`,
/// `p_bundle - p1 = vb - v1`, `p_bundle - p2 = vb - v2`). Every choice of up to three constraint
/// kinds and of one buyer for each is tried; a good that no constraint reaches is not offered.
fn best_constraint_vertex(profiles: &[ReservationProfile], costs: UnitCosts) -> f64 {
    let values: Vec<(f64, f64, f64)> = profiles
        .iter()
        .map(|p| (p.v1, p.v2, p.effective_bundle_value()))
        .collect();
    let mut best = 0.0_f64;
    for kinds in 1_u32..64 {
        let kinds: Vec<u32> = (0..6).filter(|kind| kinds & (1 << kind) != 0).collect();
        if kinds.len() > 3 {
            continue;
        }
        let mut buyers = vec![0_usize; kinds.len()];
        loop {
            // Prices of Good 1, Good 2 and the bundle. Three passes settle any chain.
            let mut price: [Option<f64>; 3] = [None; 3];
            for _ in 0..3 {
                for (&kind, &buyer) in kinds.iter().zip(&buyers) {
                    let (v1, v2, vb) = values[buyer];
                    let (from, to, gap) = match kind {
                        0 => {
                            price[0] = price[0].or(Some(v1));
                            continue;
                        }
                        1 => {
                            price[1] = price[1].or(Some(v2));
                            continue;
                        }
                        2 => {
                            price[2] = price[2].or(Some(vb));
                            continue;
                        }
                        3 => (1, 0, v1 - v2),
                        4 => (0, 2, vb - v1),
                        _ => (1, 2, vb - v2),
                    };
                    // The line is `price[to] - price[from] = gap`.
                    match (price[from], price[to]) {
                        (Some(low), None) => price[to] = Some(low + gap),
                        (None, Some(high)) => price[from] = Some(high - gap),
                        _ => {}
                    }
                }
            }
            let fixed = price.iter().filter(|p| p.is_some()).count();
            if fixed == kinds.len() && price.iter().all(|p| p.is_none_or(|p| p >= 0.0)) {
                let menu = PriceMenu {
                    p1: price[0],
                    p2: price[1],
                    p_bundle: price[2],
                };
                best = best.max(evaluate_bundling(profiles, costs, menu).unwrap().profit);
            }
            let mut slot = 0;
            while slot < buyers.len() {
                buyers[slot] += 1;
                if buyers[slot] < profiles.len() {
                    break;
                }
                buyers[slot] = 0;
                slot += 1;
            }
            if slot == buyers.len() {
                break;
            }
        }
    }
    best
}

#[test]
fn mixed_bundling_is_at_least_as_good_as_every_constraint_vertex() {
    // The best mixed menu of this market lies on the chain "Good 2 at a reservation price, Good 1
    // on an indifference line through it, the bundle on a line through Good 1". It earns 630 and
    // beats pure components.
    let profiles = [
        ReservationProfile::weighted(112.0, 7.0, 2.0),
        ReservationProfile::weighted(11.0, 10.0, 4.0),
        ReservationProfile::with_bundle_value(103.0, 12.0, 103.0, 4.0),
    ];
    let costs = UnitCosts::additive(3.0, 2.0);
    let cmp = compare_bundling_strategies(&profiles, costs).unwrap();
    assert_eq!(cmp.mixed_bundling.profit, 630.0);
    assert_eq!(cmp.optimal_strategy, BundlingStrategy::MixedBundling);
    assert_eq!(best_constraint_vertex(&profiles, costs), 630.0);

    // Whole-unit markets of two to four buyers whose amounts have two sizes (`0..=12` and
    // `100..=112`): on each, the mixed search must reach at least the best constraint vertex.
    let mut state: u64 = 0x0DDB_A115_EED0;
    let mut below = |bound: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) % bound) as f64
    };
    for trial in 0..400 {
        let buyers = 2 + below(3) as usize;
        let mut profiles = Vec::with_capacity(buyers);
        for _ in 0..buyers {
            let v1 = below(13) + if below(2) == 0.0 { 0.0 } else { 100.0 };
            let v2 = below(13) + if below(4) == 0.0 { 100.0 } else { 0.0 };
            let weight = below(4) + 1.0;
            let bundle_value = if trial % 2 == 0 {
                None
            } else {
                let synergy = below(9) - 4.0;
                let substitute = if below(3) == 0.0 { v2 } else { 0.0 };
                Some((v1 + v2 + synergy - substitute).max(0.0))
            };
            profiles.push(ReservationProfile {
                v1,
                v2,
                bundle_value,
                weight,
            });
        }
        let c1 = below(4);
        let c2 = below(4);
        let bundle_cost = if trial % 3 == 0 {
            Some((c1 + c2 + below(3) - 1.0).max(0.0))
        } else {
            None
        };
        let costs = UnitCosts {
            c1,
            c2,
            bundle_cost,
        };
        let mixed = optimize_mixed_bundling(&profiles, costs).unwrap().profit;
        let vertex = best_constraint_vertex(&profiles, costs);
        assert!(
            mixed >= vertex,
            "trial {trial}: mixed bundling {mixed}, best constraint vertex {vertex}"
        );
    }
}

#[test]
fn a_menu_just_off_a_vertex_does_not_beat_the_search() {
    // The surplus tie is `64 * f64::EPSILON` times the value. A bundle price raised by
    // `3e-11` above the vertex price 30 is far outside it: the second buyer then prefers Good 1.
    let profiles = [
        ReservationProfile::weighted(10.0, 0.0, 1.0),
        ReservationProfile::weighted(20.0, 20.0, 1.0),
    ];
    let costs = UnitCosts::additive(0.0, 0.0);
    let best = optimize_mixed_bundling(&profiles, costs).unwrap().profit;
    assert_eq!(best, 40.0);
    let raised = PriceMenu {
        p1: Some(10.0),
        p2: None,
        p_bundle: Some(30.0 + 3e-11),
    };
    assert_eq!(
        evaluate_bundling(&profiles, costs, raised).unwrap().profit,
        20.0
    );

    // Large amounts with small margins: values near `2^40`, margins of 10 and 20.
    let v = 2f64.powi(40);
    let profiles = [
        ReservationProfile::weighted(v + 10.0, 0.0, 1.0),
        ReservationProfile::weighted(v + 20.0, v + 20.0, 1.0),
    ];
    let costs = UnitCosts::additive(v, v);
    let best = optimize_mixed_bundling(&profiles, costs).unwrap().profit;
    assert_eq!(best, 40.0);
    let raised = PriceMenu {
        p1: Some(v + 10.0),
        p2: None,
        p_bundle: Some(2.0 * v + 32.0),
    };
    assert_eq!(
        evaluate_bundling(&profiles, costs, raised).unwrap().profit,
        20.0
    );
}

#[test]
fn mixed_preserves_distinct_affordability_limits_inside_a_tie() {
    let h = 2f64.powi(46);
    let hi = h + 1.;
    let v = ReservationProfile::with_bundle_value;
    let ps = [v(hi, h, h, 100.), v(h, hi, h, 100.), v(h, h, hi, 100.)];
    let c = UnitCosts::with_bundle_cost(h, h, h);
    let cmp = compare_bundling_strategies(&ps, c).unwrap();
    let better = evaluate_bundling(&ps, c, PriceMenu::mixed(hi, hi, hi)).unwrap();
    assert_eq!(cmp.mixed_bundling.profit, better.profit);
    assert_eq!(better.profit, 300.);
    assert_eq!(
        better.choices,
        [
            ConsumerChoice::Good1,
            ConsumerChoice::Good2,
            ConsumerChoice::Bundle
        ]
    );
}

#[test]
fn pure_sweeps_keep_small_weights_in_either_order() {
    let mut ps = vec![ReservationProfile::weighted(1., 0., 2f64.powi(-53)); 1 << 19];
    ps.push(ReservationProfile::weighted(2., 0., 1.));
    ps.push(ReservationProfile::weighted(1., 0., 1. - 2f64.powi(-35)));
    let c = UnitCosts::additive(0., 0.);
    // At price 1 the small buyers together contribute 2^-34. Price 2 earns exactly 2.
    let expected = 2. + 2f64.powi(-35);
    for _ in 0..2 {
        let pb = optimize_pure_bundling(&ps, c).unwrap();
        let pc = optimize_pure_components(&ps, c).unwrap();
        assert_eq!((pb.menu.p_bundle, pc.menu.p1), (Some(1.), Some(1.)));
        assert_eq!((pb.profit, pc.profit), (expected, expected));
        ps.reverse();
    }
}

#[test]
fn surplus_difference_just_above_the_tolerance_decides_choice() {
    let v = 1.006;
    let p1 = v - 0.5;
    let p2 = p1 - 129. * f64::EPSILON / 2.;
    let s1 = v - p1;
    let s2 = v - p2;
    let tol = 64. * f64::EPSILON * v;
    assert!(s2 - s1 > tol);
    assert_eq!(s2, s1 + tol);
    let ps = [ReservationProfile::with_bundle_value(v, v, 0., 1.)];
    let e = evaluate_bundling(
        &ps,
        UnitCosts::additive(0., 0.),
        PriceMenu::pure_components(p1, p2),
    )
    .unwrap();
    assert_eq!(e.choices, [ConsumerChoice::Good2]);
}

#[test]
fn first_best_includes_both_goods_bought_separately() {
    let ps = [ReservationProfile::with_bundle_value(0., 0., 10., 1.)];
    let e = evaluate_bundling(
        &ps,
        UnitCosts::with_bundle_cost(1., 1., 10.),
        PriceMenu::pure_components(5., 5.),
    )
    .unwrap();
    assert_eq!(
        (e.total_welfare, e.first_best_welfare, e.deadweight_loss),
        (8., 8., 0.)
    );
}

#[test]
fn inclusion_uses_effective_additive_values_and_costs() {
    for c in [
        UnitCosts::additive(1., 0.),
        UnitCosts::with_bundle_cost(1., 0., 1.),
    ] {
        for v in [0., 1. - 5e-13] {
            for p in [
                ReservationProfile::additive(v, 2.),
                ReservationProfile::with_bundle_value(v, 2., v + 2., 1.),
            ] {
                let e = evaluate_bundling(&[p], c, PriceMenu::pure_bundling(2.)).unwrap();
                assert_eq!(e.inefficient_inclusion_weight, 1.);
            }
        }
    }
}

#[test]
fn exclusion_counts_any_positive_first_best() {
    let p = ReservationProfile::additive(1. + 5e-13, 0.);
    let e = evaluate_bundling(
        &[p],
        UnitCosts::additive(1., 0.),
        PriceMenu::pure_components(2., 1.),
    )
    .unwrap();
    assert!(e.first_best_welfare > 0.);
    assert_eq!(e.excluded_positive_surplus_weight, 1.);
}

#[test]
fn individual_savings_keep_small_item_gaps() {
    let params = ReferencePriceParams::new(0., 1., 1.).unwrap();
    let result = bundle_perceived_savings(1e16, &[1e16, 1.], &[1e16, 0.], 1e16, params).unwrap();
    assert_eq!(result.individual_item_savings, 1.);
    assert_eq!(result.total_savings, 1.);
    assert_eq!(result.individual_transaction_utility, 1.);
}

#[test]
fn additional_savings_keep_a_small_gap_to_the_bundle_price() {
    let params = ReferencePriceParams::new(0., 1., 1.).unwrap();
    let result = bundle_perceived_savings(1e16, &[1e16, 1.], &[1e16, 1.], 1e16, params).unwrap();
    assert_eq!(result.individual_item_savings, 0.);
    assert_eq!(result.additional_bundle_savings, 1.);
    assert_eq!(result.total_savings, 1.);
}

#[test]
fn diagnostics_compare_decimal_amounts_as_binary64() {
    // 0.1 + 0.2 is one unit in the last place above 0.3, so the buyer's first-best surplus is
    // positive in binary64 although it is zero in decimal arithmetic.
    let e = evaluate_bundling(
        &[ReservationProfile::additive(0.1, 0.2)],
        UnitCosts::with_bundle_cost(0.5, 0.5, 0.3),
        PriceMenu::pure_bundling(1.0),
    )
    .unwrap();
    assert_eq!(e.choices, [ConsumerChoice::None]);
    assert_eq!(e.excluded_positive_surplus_weight, 1.);
    assert!(e.first_best_welfare > 0. && e.first_best_welfare < 1e-16);

    // An explicit bundle value of 0.3 is not the rounded sum 0.1 + 0.2, so this buyer of the
    // bundle is not counted, while the same buyer with the default bundle value is.
    let costs = UnitCosts::additive(0.15, 0.1);
    let menu = PriceMenu::pure_bundling(0.3);
    let explicit = [ReservationProfile::with_bundle_value(0.1, 0.2, 0.3, 1.)];
    let e = evaluate_bundling(&explicit, costs, menu).unwrap();
    assert_eq!(e.choices, [ConsumerChoice::Bundle]);
    assert_eq!(e.inefficient_inclusion_weight, 0.);
    let e = evaluate_bundling(&[ReservationProfile::additive(0.1, 0.2)], costs, menu).unwrap();
    assert_eq!(e.choices, [ConsumerChoice::Bundle]);
    assert_eq!(e.inefficient_inclusion_weight, 1.);
}

#[test]
fn both_goods_bought_separately_count_as_a_bundle_purchase() {
    let e = evaluate_bundling(
        &[ReservationProfile::weighted(6., 7., 2.)],
        UnitCosts::additive(1., 1.),
        PriceMenu::pure_components(5., 5.),
    )
    .unwrap();
    assert_eq!(e.choices, [ConsumerChoice::Bundle]);
    assert_eq!((e.weight_bundle, e.revenue, e.total_cost), (2., 20., 4.));
}
