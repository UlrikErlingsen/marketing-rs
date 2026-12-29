// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Generated-input property tests. The numbers 01 to 18 only order the methods.
//!
//! Depending on the method, the tests check:
//! - The same answer, within a stated tolerance, for reordered rows, reversed time or swapped arms.
//! - The expected change of the answer under a new unit or a shift of the origin.
//! - Finite main results, without a panic, when extreme values are drawn. That sweep covers
//!   methods 3 to 18 except 11, 14 and 17.

use marketing::changepoint::{PeltCost, PeltInput, pelt_segment};
use marketing::conformal::{
    AciRegime, AciStepInput, AciTrajectoryInput, CqrInput, SplitConformalInput, aci_step,
    aci_trajectory, cqr_interval, split_conformal_interval,
};
use marketing::costing::{TdabcCase, TdabcPoolInput, tdabc_pool};
use marketing::experiment::{
    IncrementalRoasInput, LeeBoundsInput, OutcomeMargin, StaggeredControlGroup,
    StaggeredObservation, SwitchbackArm, SwitchbackInput, callaway_santanna_att, incremental_roas,
    lee_bounds, sun_abraham_event_study, switchback_zero_carryover,
};
use marketing::funnel::{CompetingRiskObs, CompetingRisksInput, competing_risks_cif};
use marketing::geo_experiment::{TimeBasedRegressionInput, time_based_regression};
use marketing::price_index::{MatchedProduct, PeriodObservation, bilateral_indexes};
use marketing::recommend::{
    AprioriConfig, DEFAULT_MAX_FREQUENT_ITEMSETS, IpsRankingInput, LoggedRankingObservation,
    ips_ranking_evaluation, mine_itemset_rules,
};
use marketing::reconciliation::{ReconciliationInput, ReconciliationMethod, reconcile_forecasts};
use marketing::risk::{CvarInput, WeightedCvarInput, cvar, weighted_cvar};
use marketing::sensitivity::{
    EValueCiInput, confounding_bias_factor, e_value_contour, e_value_risk_ratio,
    e_value_risk_ratio_ci,
};
use marketing::tracking::{PpiMeanInput, ppi_mean};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

#[path = "support/property_config.rs"]
mod property_config;
use property_config::{CASES, config};

fn close(actual: f64, expected: f64, rel: f64, abs: f64) -> Result<(), TestCaseError> {
    prop_assert!(
        actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= abs + rel * expected.abs(),
        "expected {expected:e}, got {actual:e} (diff {:e}, rel {rel:e}, abs {abs:e})",
        (actual - expected).abs()
    );
    Ok(())
}

/// Deterministic Fisher-Yates shuffle driven by a generated 64-bit seed.
fn shuffle_with_seed<T>(slice: &mut [T], mut seed: u64) {
    let n = slice.len();
    for i in (1..n).rev() {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = ((seed >> 33) as usize) % (i + 1);
        slice.swap(i, j);
    }
}

fn adversarial_f64() -> impl Strategy<Value = f64> {
    prop_oneof![
        -1e6f64..1e6f64,
        Just(0.0),
        Just(-0.0),
        Just(1e-12),
        Just(-1e-12),
        Just(1e12),
        Just(f64::NAN),
        Just(f64::INFINITY),
        Just(f64::NEG_INFINITY),
    ]
}

proptest! {
    #![proptest_config(config(CASES / 16))]

    // 01: experiment::incremental_roas
    #[test]
    fn prop_01_iroas_invariants(
        ctrl_s in prop::collection::vec(10.0f64..200.0, 2..16),
        ctrl_o in prop::collection::vec(-500.0f64..500.0, 2..16),
        trt_s_raw in prop::collection::vec(10.0f64..200.0, 2..16),
        trt_o in prop::collection::vec(-500.0f64..500.0, 2..16),
        margin in 0.05f64..0.95,
        ky in 0.01f64..100.0,
        kx in 0.01f64..100.0,
        cy in -1000.0f64..1000.0,
        cx in 0.0f64..1000.0,
        seed in any::<u64>(),
    ) {
        let nc = ctrl_s.len().min(ctrl_o.len());
        let nt = trt_s_raw.len().min(trt_o.len());
        let cs = &ctrl_s[..nc];
        let co = &ctrl_o[..nc];
        // Guarantee non-zero spend difference so the call succeeds.
        let ts: Vec<f64> = trt_s_raw[..nt].iter().map(|&v| v + 250.0).collect();
        let to = &trt_o[..nt];

        let base = incremental_roas(&IncrementalRoasInput {
            control_outcomes: co,
            control_spend: cs,
            treatment_outcomes: to,
            treatment_spend: &ts,
            contribution_margin: Some(OutcomeMargin::GrossMarginFraction(margin)),
        })?;
        prop_assert!(base.iroas.is_finite());
        prop_assert!(base.incremental_outcome.is_finite());
        prop_assert!(base.incremental_spend.is_finite());
        prop_assert!(base.contribution_iroas.unwrap().is_finite());

        // Permutation invariance across both arms independently.
        let mut c_pairs: Vec<(f64, f64)> = co.iter().copied().zip(cs.iter().copied()).collect();
        let mut t_pairs: Vec<(f64, f64)> = to.iter().copied().zip(ts.iter().copied()).collect();
        shuffle_with_seed(&mut c_pairs, seed);
        shuffle_with_seed(&mut t_pairs, seed.rotate_left(17));
        let (co_p, cs_p): (Vec<_>, Vec<_>) = c_pairs.into_iter().unzip();
        let (to_p, ts_p): (Vec<_>, Vec<_>) = t_pairs.into_iter().unzip();
        let perm = incremental_roas(&IncrementalRoasInput {
            control_outcomes: &co_p,
            control_spend: &cs_p,
            treatment_outcomes: &to_p,
            treatment_spend: &ts_p,
            contribution_margin: Some(OutcomeMargin::GrossMarginFraction(margin)),
        })?;
        close(perm.iroas, base.iroas, 1e-12, 1e-12)?;
        close(perm.incremental_outcome, base.incremental_outcome, 1e-12, 1e-12)?;
        close(perm.incremental_spend, base.incremental_spend, 1e-12, 1e-12)?;

        // Unit scaling: outcomes * ky, spend * kx => iROAS * (ky / kx).
        let co_s: Vec<f64> = co.iter().map(|&v| v * ky).collect();
        let to_s: Vec<f64> = to.iter().map(|&v| v * ky).collect();
        let cs_s: Vec<f64> = cs.iter().map(|&v| v * kx).collect();
        let ts_s: Vec<f64> = ts.iter().map(|&v| v * kx).collect();
        let scaled = incremental_roas(&IncrementalRoasInput {
            control_outcomes: &co_s,
            control_spend: &cs_s,
            treatment_outcomes: &to_s,
            treatment_spend: &ts_s,
            contribution_margin: Some(OutcomeMargin::GrossMarginFraction(margin)),
        })?;
        close(scaled.iroas, base.iroas * (ky / kx), 1e-11, 1e-11)?;
        close(scaled.incremental_outcome, base.incremental_outcome * ky, 1e-11, 1e-11)?;
        close(scaled.incremental_spend, base.incremental_spend * kx, 1e-11, 1e-11)?;

        // Additive shift invariance on outcomes and spend.
        let co_sh: Vec<f64> = co.iter().map(|&v| v + cy).collect();
        let to_sh: Vec<f64> = to.iter().map(|&v| v + cy).collect();
        let cs_sh: Vec<f64> = cs.iter().map(|&v| v + cx).collect();
        let ts_sh: Vec<f64> = ts.iter().map(|&v| v + cx).collect();
        let shifted = incremental_roas(&IncrementalRoasInput {
            control_outcomes: &co_sh,
            control_spend: &cs_sh,
            treatment_outcomes: &to_sh,
            treatment_spend: &ts_sh,
            contribution_margin: Some(OutcomeMargin::GrossMarginFraction(margin)),
        })?;
        close(shifted.iroas, base.iroas, 1e-10, 1e-10)?;
    }

    #[test]
    fn prop_01_iroas_adversarial_no_panic_no_nan(
        co in prop::collection::vec(adversarial_f64(), 0..6),
        cs in prop::collection::vec(adversarial_f64(), 0..6),
        to in prop::collection::vec(adversarial_f64(), 0..6),
        ts in prop::collection::vec(adversarial_f64(), 0..6),
        margin in prop::option::of(adversarial_f64()),
    ) {
        for contribution_margin in [
            margin.map(OutcomeMargin::GrossMarginFraction),
            margin.map(OutcomeMargin::UnitContribution),
        ] {
            if let Ok(r) = incremental_roas(&IncrementalRoasInput {
                control_outcomes: &co,
                control_spend: &cs,
                treatment_outcomes: &to,
                treatment_spend: &ts,
                contribution_margin,
            }) {
                prop_assert!(r.iroas.is_finite());
                prop_assert!(r.incremental_outcome.is_finite());
                prop_assert!(r.incremental_spend.is_finite());
            }
        }
    }

    // 02: sensitivity::{e_value_risk_ratio, e_value_risk_ratio_ci, confounding_bias_factor, e_value_contour}
    #[test]
    fn prop_02_e_value_invariants(
        rr in 0.05f64..25.0,
        lo_mult in 0.2f64..0.95,
        hi_mult in 1.05f64..5.0,
        offsets in prop::collection::vec(0.1f64..15.0, 2..12),
        seed in any::<u64>(),
    ) {
        let pt = e_value_risk_ratio(rr)?;
        let pt_inv = e_value_risk_ratio(1.0 / rr)?;
        prop_assert!(pt.e_value >= 1.0 && pt.e_value.is_finite());
        close(pt.e_value, pt_inv.e_value, 1e-12, 1e-12)?;

        let lo = rr * lo_mult;
        let hi = rr * hi_mult;
        let ci = e_value_risk_ratio_ci(&EValueCiInput {
            risk_ratio: rr,
            ci_lower: lo,
            ci_upper: hi,
        })?;
        let ci_inv = e_value_risk_ratio_ci(&EValueCiInput {
            risk_ratio: 1.0 / rr,
            ci_lower: 1.0 / hi,
            ci_upper: 1.0 / lo,
        })?;
        close(ci.point_e_value, ci_inv.point_e_value, 1e-12, 1e-12)?;
        close(ci.ci_e_value, ci_inv.ci_e_value, 1e-12, 1e-12)?;
        prop_assert!(ci.ci_e_value >= 1.0 && ci.ci_e_value <= ci.point_e_value + 1e-12);

        // Contour permutation invariance and the bias-factor identity.
        let rr_eff = if rr < 1.0 { 1.0 / rr } else { rr };
        if rr_eff > 1.0 + 1e-6 {
            let grid: Vec<f64> = offsets.iter().map(|&o| rr_eff + o).collect();
            let c1 = e_value_contour(rr, &grid)?;
            let mut idx: Vec<usize> = (0..grid.len()).collect();
            shuffle_with_seed(&mut idx, seed);
            let grid_p: Vec<f64> = idx.iter().map(|&i| grid[i]).collect();
            let c2 = e_value_contour(rr, &grid_p)?;
            close(c1.e_value, c2.e_value, 1e-12, 1e-12)?;
            for (pos, &orig_i) in idx.iter().enumerate() {
                close(c2.points[pos].rr_eu, c1.points[orig_i].rr_eu, 1e-12, 1e-12)?;
                let bf = confounding_bias_factor(c1.points[orig_i].rr_eu, c1.points[orig_i].rr_ud)?;
                close(bf, rr_eff, 1e-11, 1e-11)?;
            }
        }
    }

    #[test]
    fn prop_02_e_value_adversarial_no_panic_no_nan(
        rr in adversarial_f64(),
        lo in adversarial_f64(),
        hi in adversarial_f64(),
    ) {
        if let Ok(p) = e_value_risk_ratio(rr) {
            prop_assert!(p.e_value.is_finite() && p.e_value >= 1.0);
        }
        if let Ok(r) = e_value_risk_ratio_ci(&EValueCiInput {
            risk_ratio: rr,
            ci_lower: lo,
            ci_upper: hi,
        }) {
            prop_assert!(r.point_e_value.is_finite() && r.ci_e_value.is_finite());
        }
    }

    // 03: costing::tdabc_pool
    #[test]
    fn prop_03_tdabc_invariants(
        supplied_cost in 100.0f64..1e6,
        practical_cap in 100.0f64..1e6,
        unit_times in prop::collection::vec(0.1f64..50.0, 1..6),
        base_times in prop::collection::vec(0.0f64..30.0, 2..10),
        counts_flat in prop::collection::vec(0.0f64..100.0, 60),
        kc in 0.01f64..100.0,
        kt in 0.01f64..100.0,
        seed in any::<u64>(),
    ) {
        let d = unit_times.len();
        let n = base_times.len();
        let driver_rows: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..d).map(|j| counts_flat[(i * d + j) % counts_flat.len()]).collect())
            .collect();
        let cases: Vec<TdabcCase<'_>> = (0..n)
            .map(|i| TdabcCase { base_time: base_times[i], driver_counts: &driver_rows[i] })
            .collect();
        let base = tdabc_pool(&TdabcPoolInput {
            supplied_cost,
            practical_capacity: practical_cap,
            driver_unit_times: &unit_times,
            cases: &cases,
        })?;
        prop_assert!(base.capacity_cost_rate.is_finite());
        prop_assert!(base.assigned_cost_total.is_finite());
        prop_assert!(base.utilization_ratio.is_finite());

        // Permuting cases keeps totals and utilization and permutes the results per case.
        let mut order: Vec<usize> = (0..n).collect();
        shuffle_with_seed(&mut order, seed);
        let perm_cases: Vec<TdabcCase<'_>> = order.iter().map(|&i| cases[i]).collect();
        let perm = tdabc_pool(&TdabcPoolInput {
            supplied_cost,
            practical_capacity: practical_cap,
            driver_unit_times: &unit_times,
            cases: &perm_cases,
        })?;
        close(perm.used_capacity, base.used_capacity, 1e-12, 1e-12)?;
        close(perm.assigned_cost_total, base.assigned_cost_total, 1e-12, 1e-12)?;
        close(perm.utilization_ratio, base.utilization_ratio, 1e-12, 1e-12)?;
        for (pos, &orig_i) in order.iter().enumerate() {
            close(perm.cases[pos].assigned_cost, base.cases[orig_i].assigned_cost, 1e-12, 1e-12)?;
        }

        // Currency scaling (* kc) and time-unit scaling (* kt).
        let ut_s: Vec<f64> = unit_times.iter().map(|&u| u * kt).collect();
        let cases_s: Vec<TdabcCase<'_>> = (0..n)
            .map(|i| TdabcCase { base_time: base_times[i] * kt, driver_counts: &driver_rows[i] })
            .collect();
        let scaled = tdabc_pool(&TdabcPoolInput {
            supplied_cost: supplied_cost * kc,
            practical_capacity: practical_cap * kt,
            driver_unit_times: &ut_s,
            cases: &cases_s,
        })?;
        close(scaled.capacity_cost_rate, base.capacity_cost_rate * (kc / kt), 1e-11, 1e-11)?;
        close(scaled.used_capacity, base.used_capacity * kt, 1e-11, 1e-11)?;
        close(scaled.assigned_cost_total, base.assigned_cost_total * kc, 1e-11, 1e-11)?;
        close(scaled.utilization_ratio, base.utilization_ratio, 1e-11, 1e-11)?;
    }

    // 04: experiment::switchback_zero_carryover
    #[test]
    fn prop_04_switchback_invariants(
        half_n in 2usize..20,
        raw_y in prop::collection::vec(-500.0f64..500.0, 40),
        k in 0.01f64..100.0,
        c in -1000.0f64..1000.0,
        seed in any::<u64>(),
    ) {
        let n = 2 * half_n;
        let mut arms: Vec<SwitchbackArm> = (0..n)
            .map(|i| if i < half_n { SwitchbackArm::Treatment } else { SwitchbackArm::Control })
            .collect();
        shuffle_with_seed(&mut arms, seed);
        let y = &raw_y[..n];

        let base = switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: y,
            carryover_order: 0,
            assignment_probability: 0.5,
        })?;
        prop_assert!(base.effect.is_finite());

        // Joint permutation of (arm, outcome) leaves balanced zero-carryover estimate invariant.
        let mut pairs: Vec<(SwitchbackArm, f64)> = arms.iter().copied().zip(y.iter().copied()).collect();
        shuffle_with_seed(&mut pairs, seed.rotate_left(13));
        let (arms_p, y_p): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        let perm = switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms_p,
            outcomes: &y_p,
            carryover_order: 0,
            assignment_probability: 0.5,
        })?;
        close(perm.effect, base.effect, 1e-12, 1e-12)?;

        // Arm swap negates effect.
        let swapped: Vec<SwitchbackArm> = arms
            .iter()
            .map(|&a| match a {
                SwitchbackArm::Treatment => SwitchbackArm::Control,
                SwitchbackArm::Control => SwitchbackArm::Treatment,
            })
            .collect();
        let sw = switchback_zero_carryover(&SwitchbackInput {
            assignments: &swapped,
            outcomes: y,
            carryover_order: 0,
            assignment_probability: 0.5,
        })?;
        close(sw.effect, -base.effect, 1e-12, 1e-12)?;

        // Affine change of units: y -> k*y + c scales effect by k.
        let y_aff: Vec<f64> = y.iter().map(|&v| k * v + c).collect();
        let aff = switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &y_aff,
            carryover_order: 0,
            assignment_probability: 0.5,
        })?;
        close(aff.effect, base.effect * k, 1e-10, 1e-10)?;
        close(aff.treatment_mean, base.treatment_mean * k + c, 1e-10, 1e-10)?;
    }

    // 05: tracking::ppi_mean
    #[test]
    fn prop_05_ppi_mean_invariants(
        f_lab in prop::collection::vec(-200.0f64..200.0, 5..30),
        err_lab in prop::collection::vec(-30.0f64..30.0, 5..30),
        f_unlab in prop::collection::vec(-200.0f64..200.0, 10..60),
        conf in 0.5f64..0.99,
        k in 0.01f64..100.0,
        c in -1000.0f64..1000.0,
        seed in any::<u64>(),
    ) {
        let n = f_lab.len().min(err_lab.len());
        let fl = &f_lab[..n];
        let yl: Vec<f64> = fl.iter().zip(&err_lab[..n]).map(|(&f, &e)| f + e).collect();
        let base = ppi_mean(&PpiMeanInput {
            labeled_predictions: fl,
            labeled_outcomes: &yl,
            unlabeled_predictions: &f_unlab,
            confidence_level: conf,
        })?;
        prop_assert!(base.estimate.is_finite() && base.ci_lower.unwrap() <= base.ci_upper.unwrap());

        // Permutation invariance on labeled pairs and unlabeled predictions independently.
        let mut lab_pairs: Vec<(f64, f64)> = fl.iter().copied().zip(yl.iter().copied()).collect();
        let mut fu_p = f_unlab.clone();
        shuffle_with_seed(&mut lab_pairs, seed);
        shuffle_with_seed(&mut fu_p, seed.rotate_left(23));
        let (fl_p, yl_p): (Vec<_>, Vec<_>) = lab_pairs.into_iter().unzip();
        let perm = ppi_mean(&PpiMeanInput {
            labeled_predictions: &fl_p,
            labeled_outcomes: &yl_p,
            unlabeled_predictions: &fu_p,
            confidence_level: conf,
        })?;
        close(perm.estimate, base.estimate, 1e-12, 1e-12)?;
        close(perm.standard_error.unwrap(), base.standard_error.unwrap(), 1e-12, 1e-12)?;
        close(perm.ci_lower.unwrap(), base.ci_lower.unwrap(), 1e-12, 1e-12)?;
        close(perm.ci_upper.unwrap(), base.ci_upper.unwrap(), 1e-12, 1e-12)?;

        // Affine change of units: x -> k*x + c.
        let fl_s: Vec<f64> = fl.iter().map(|&v| k * v + c).collect();
        let yl_s: Vec<f64> = yl.iter().map(|&v| k * v + c).collect();
        let fu_s: Vec<f64> = f_unlab.iter().map(|&v| k * v + c).collect();
        let aff = ppi_mean(&PpiMeanInput {
            labeled_predictions: &fl_s,
            labeled_outcomes: &yl_s,
            unlabeled_predictions: &fu_s,
            confidence_level: conf,
        })?;
        close(aff.estimate, base.estimate * k + c, 1e-10, 1e-10)?;
        close(aff.standard_error.unwrap(), base.standard_error.unwrap() * k, 1e-10, 1e-10)?;
        close(aff.ci_lower.unwrap(), base.ci_lower.unwrap() * k + c, 1e-10, 1e-10)?;
        close(aff.ci_upper.unwrap(), base.ci_upper.unwrap() * k + c, 1e-10, 1e-10)?;
    }

    // 06: price_index::bilateral_indexes
    #[test]
    fn prop_06_price_index_invariants(
        raw in prop::collection::vec((0.5f64..200.0, 0.5f64..200.0, 0.5f64..200.0, 0.5f64..200.0), 2..15),
        kp in 0.01f64..100.0,
        unit_scales in prop::collection::vec(0.1f64..10.0, 15),
        seed in any::<u64>(),
    ) {
        let mut prods: Vec<MatchedProduct> = raw
            .iter()
            .map(|&(p0, q0, p1, q1)| MatchedProduct {
                base: Some(PeriodObservation { price: p0, quantity: q0 }),
                current: Some(PeriodObservation { price: p1, quantity: q1 }),
            })
            .collect();
        let base = bilateral_indexes(&prods)?;
        // Fisher factor reversal: P_F * Q_F == V_1 / V_0.
        close(base.fisher_price * base.fisher_volume, base.matched_value_ratio, 1e-12, 1e-12)?;

        // Product permutation invariance.
        let mut perm_prods = prods.clone();
        shuffle_with_seed(&mut perm_prods, seed);
        let perm = bilateral_indexes(&perm_prods)?;
        close(perm.laspeyres_price, base.laspeyres_price, 1e-12, 1e-12)?;
        close(perm.paasche_price, base.paasche_price, 1e-12, 1e-12)?;
        close(perm.fisher_price, base.fisher_price, 1e-12, 1e-12)?;
        close(perm.fisher_volume, base.fisher_volume, 1e-12, 1e-12)?;

        // Currency scaling (all prices * kp) + per-product unit commensurability (q * a_i, p / a_i).
        for (i, prod) in prods.iter_mut().enumerate() {
            let a = unit_scales[i % unit_scales.len()];
            if let Some(b) = prod.base.as_mut() {
                b.price = b.price * kp / a;
                b.quantity *= a;
            }
            if let Some(c) = prod.current.as_mut() {
                c.price = c.price * kp / a;
                c.quantity *= a;
            }
        }
        let comm = bilateral_indexes(&prods)?;
        close(comm.laspeyres_price, base.laspeyres_price, 1e-11, 1e-11)?;
        close(comm.paasche_price, base.paasche_price, 1e-11, 1e-11)?;
        close(comm.fisher_price, base.fisher_price, 1e-11, 1e-11)?;
        close(comm.laspeyres_volume, base.laspeyres_volume, 1e-11, 1e-11)?;
        close(comm.paasche_volume, base.paasche_volume, 1e-11, 1e-11)?;
        close(comm.fisher_volume, base.fisher_volume, 1e-11, 1e-11)?;
    }

    // 07: conformal::{aci_step, aci_trajectory}
    #[test]
    fn prop_07_aci_invariants(
        alpha0 in 0.01f64..0.99,
        target in 0.01f64..0.99,
        gamma in 0.001f64..0.5,
        missed in prop::collection::vec(any::<bool>(), 1..60),
    ) {
        let tr = aci_trajectory(&AciTrajectoryInput {
            initial_alpha: alpha0,
            target_alpha: target,
            gamma,
            missed_history: &missed,
        })?;
        prop_assert_eq!(tr.levels.len(), missed.len() + 1);
        for &lv in &tr.levels {
            prop_assert!(lv.is_finite());
        }
        // Telescoping conservation: final_alpha == alpha0 + gamma * (T * target - missed_count).
        let expected_final =
            alpha0 + gamma * ((missed.len() as f64) * target - (tr.missed_count as f64));
        close(tr.final_alpha, expected_final, 1e-11, 1e-11)?;
        prop_assert_eq!(
            tr.interior_steps + tr.cover_all_steps + tr.empty_set_steps,
            missed.len()
        );
        // Single-step consistency with trajectory.
        let step1 = aci_step(&AciStepInput {
            alpha_t: alpha0,
            target_alpha: target,
            gamma,
            missed: missed[0],
        })?;
        close(step1.next_alpha, tr.levels[1], 1e-13, 1e-13)?;
        prop_assert_eq!(step1.next_regime, AciRegime::from_alpha(step1.next_alpha)?);
    }

    // 08a & 08b: conformal::{split_conformal_interval, cqr_interval}
    #[test]
    fn prop_08_conformal_invariants(
        residuals in prop::collection::vec(0.0f64..50.0, 20..80),
        pred in -500.0f64..500.0,
        alpha in 0.05f64..0.5,
        k in 0.01f64..100.0,
        c in -1000.0f64..1000.0,
        seed in any::<u64>(),
    ) {
        let base = split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &residuals,
            prediction: pred,
            alpha,
        })?;
        prop_assert!(base.lower <= base.upper && base.radius >= 0.0);

        // Permutation invariance.
        let mut perm_res = residuals.clone();
        shuffle_with_seed(&mut perm_res, seed);
        let perm = split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &perm_res,
            prediction: pred,
            alpha,
        })?;
        close(perm.lower, base.lower, 1e-13, 1e-13)?;
        close(perm.upper, base.upper, 1e-13, 1e-13)?;
        close(perm.radius, base.radius, 1e-13, 1e-13)?;

        // Affine equivariance: residuals * k, pred -> k*pred + c.
        let res_s: Vec<f64> = residuals.iter().map(|&r| r * k).collect();
        let scaled = split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &res_s,
            prediction: k * pred + c,
            alpha,
        })?;
        close(scaled.radius, base.radius * k, 1e-11, 1e-11)?;
        close(scaled.lower, base.lower * k + c, 1e-10, 1e-10)?;
        close(scaled.upper, base.upper * k + c, 1e-10, 1e-10)?;

        // CQR permutation and affine equivariance (Romano et al. 2019 eq. 9:
        // lower = pred_lower - Q, upper = pred_upper + Q; Q can be negative when calibration intervals over-cover).
        let cal_lo: Vec<f64> = residuals.iter().enumerate().map(|(i, &r)| (i as f64) - r).collect();
        let cal_hi: Vec<f64> = residuals.iter().enumerate().map(|(i, &r)| (i as f64) + 1.0 + 0.5 * r).collect();
        let cal_y: Vec<f64> = residuals.iter().enumerate().map(|(i, &r)| (i as f64) + 0.25 * r - 0.5).collect();
        let cqr_base = cqr_interval(&CqrInput {
            cal_lower: &cal_lo,
            cal_upper: &cal_hi,
            cal_y: &cal_y,
            pred_lower: pred - 2.0,
            pred_upper: pred + 2.0,
            alpha,
        })?;
        prop_assert!(cqr_base.lower.is_finite() && cqr_base.upper.is_finite() && cqr_base.adjustment.is_finite());
        close(cqr_base.lower, (pred - 2.0) - cqr_base.adjustment, 1e-12, 1e-12)?;
        close(cqr_base.upper, (pred + 2.0) + cqr_base.adjustment, 1e-12, 1e-12)?;

        let mut idx: Vec<usize> = (0..residuals.len()).collect();
        shuffle_with_seed(&mut idx, seed.rotate_left(11));
        let lo_p: Vec<f64> = idx.iter().map(|&i| cal_lo[i]).collect();
        let hi_p: Vec<f64> = idx.iter().map(|&i| cal_hi[i]).collect();
        let y_p: Vec<f64> = idx.iter().map(|&i| cal_y[i]).collect();
        let cqr_perm = cqr_interval(&CqrInput {
            cal_lower: &lo_p,
            cal_upper: &hi_p,
            cal_y: &y_p,
            pred_lower: pred - 2.0,
            pred_upper: pred + 2.0,
            alpha,
        })?;
        close(cqr_perm.lower, cqr_base.lower, 1e-13, 1e-13)?;
        close(cqr_perm.upper, cqr_base.upper, 1e-13, 1e-13)?;

        let lo_a: Vec<f64> = cal_lo.iter().map(|&v| k * v + c).collect();
        let hi_a: Vec<f64> = cal_hi.iter().map(|&v| k * v + c).collect();
        let y_a: Vec<f64> = cal_y.iter().map(|&v| k * v + c).collect();
        let cqr_aff = cqr_interval(&CqrInput {
            cal_lower: &lo_a,
            cal_upper: &hi_a,
            cal_y: &y_a,
            pred_lower: k * (pred - 2.0) + c,
            pred_upper: k * (pred + 2.0) + c,
            alpha,
        })?;
        close(cqr_aff.adjustment, cqr_base.adjustment * k, 1e-10, 1e-10)?;
        close(cqr_aff.lower, cqr_base.lower * k + c, 1e-10, 1e-10)?;
        close(cqr_aff.upper, cqr_base.upper * k + c, 1e-10, 1e-10)?;
    }

    // 09: experiment::lee_bounds
    #[test]
    fn prop_09_lee_bounds_invariants(
        co in prop::collection::vec(-200.0f64..200.0, 3..30),
        to in prop::collection::vec(-200.0f64..200.0, 3..30),
        c_extra in 0usize..20,
        t_extra in 0usize..20,
        k in 0.01f64..100.0,
        c in -1000.0f64..1000.0,
        seed in any::<u64>(),
    ) {
        let nc_inv = co.len() + c_extra;
        let nt_inv = to.len() + t_extra;
        let base = lee_bounds(&LeeBoundsInput {
            control_invited: nc_inv,
            control_outcomes: &co,
            treatment_invited: nt_inv,
            treatment_outcomes: &to,
        })?;
        prop_assert!(base.lower_bound <= base.upper_bound + 1e-12);
        prop_assert!(base.trimmed_share >= 0.0 && base.trimmed_share < 1.0);

        let mut co_p = co.clone();
        let mut to_p = to.clone();
        shuffle_with_seed(&mut co_p, seed);
        shuffle_with_seed(&mut to_p, seed.rotate_left(19));
        let perm = lee_bounds(&LeeBoundsInput {
            control_invited: nc_inv,
            control_outcomes: &co_p,
            treatment_invited: nt_inv,
            treatment_outcomes: &to_p,
        })?;
        close(perm.lower_bound, base.lower_bound, 1e-12, 1e-12)?;
        close(perm.upper_bound, base.upper_bound, 1e-12, 1e-12)?;
        close(perm.trimmed_share, base.trimmed_share, 1e-12, 1e-12)?;

        // Affine change of units: y -> k*y + c scales bounds by k (shift cancels).
        let co_a: Vec<f64> = co.iter().map(|&v| k * v + c).collect();
        let to_a: Vec<f64> = to.iter().map(|&v| k * v + c).collect();
        let aff = lee_bounds(&LeeBoundsInput {
            control_invited: nc_inv,
            control_outcomes: &co_a,
            treatment_invited: nt_inv,
            treatment_outcomes: &to_a,
        })?;
        close(aff.lower_bound, base.lower_bound * k, 1e-10, 1e-10)?;
        close(aff.upper_bound, base.upper_bound * k, 1e-10, 1e-10)?;
        close(aff.trimmed_share, base.trimmed_share, 1e-12, 1e-12)?;
    }

    // 10: recommend::ips_ranking_evaluation
    #[test]
    fn prop_10_ips_ranking_invariants(
        rows in prop::collection::vec((1u64..8, any::<bool>(), 0.0f64..100.0, 0.05f64..1.0), 3..40),
        clip in prop::option::of(0.1f64..0.8),
        k in 0.01f64..100.0,
        seed in any::<u64>(),
    ) {
        let obs: Vec<LoggedRankingObservation> = rows
            .iter()
            .map(|&(query_id, clicked, loss, propensity)| LoggedRankingObservation {
                query_id,
                clicked,
                loss,
                propensity,
            })
            .collect();
        let base = ips_ranking_evaluation(&IpsRankingInput {
            observations: &obs,
            propensity_clip_floor: clip,
        })?;
        prop_assert!(base.ips_loss.is_finite() && base.ips_loss >= 0.0);

        let mut perm_obs = obs.clone();
        shuffle_with_seed(&mut perm_obs, seed);
        let perm = ips_ranking_evaluation(&IpsRankingInput {
            observations: &perm_obs,
            propensity_clip_floor: clip,
        })?;
        close(perm.ips_loss, base.ips_loss, 1e-12, 1e-12)?;
        close(perm.total_weighted_loss, base.total_weighted_loss, 1e-12, 1e-12)?;
        close(perm.naive_loss, base.naive_loss, 1e-12, 1e-12)?;

        // Scaling loss units by k > 0 scales the weighted losses and the query SE by k.
        let scaled_obs: Vec<LoggedRankingObservation> = obs
            .iter()
            .map(|o| LoggedRankingObservation { loss: o.loss * k, ..*o })
            .collect();
        let scaled = ips_ranking_evaluation(&IpsRankingInput {
            observations: &scaled_obs,
            propensity_clip_floor: clip,
        })?;
        close(scaled.ips_loss, base.ips_loss * k, 1e-11, 1e-11)?;
        close(scaled.total_weighted_loss, base.total_weighted_loss * k, 1e-11, 1e-11)?;
        if let (Some(se_b), Some(se_s)) = (base.query_standard_error, scaled.query_standard_error) {
            close(se_s, se_b * k, 1e-11, 1e-11)?;
        }
    }

    // 11a & 11b: experiment::{callaway_santanna_att, sun_abraham_event_study}
    #[test]
    fn prop_11_staggered_did_invariants(
        noise in prop::collection::vec(-10.0f64..10.0, 54),
        k in 0.05f64..50.0,
        c in -500.0f64..500.0,
        t_shift in -100i64..100,
        seed in any::<u64>(),
    ) {
        // Balanced panel: 9 units (3 never-treated, 3 cohort=3, 3 cohort=5), 6 periods 1..=6.
        let mut obs = Vec::with_capacity(54);
        let mut idx = 0;
        for u in 1u64..=9 {
            let coh = if u <= 3 { None } else if u <= 6 { Some(3i64) } else { Some(5i64) };
            for t in 1i64..=6 {
                obs.push(StaggeredObservation {
                    unit_id: u,
                    period: t,
                    outcome: 20.0 + (u as f64) * 1.5 + (t as f64) * 0.8 + noise[idx],
                    cohort: coh,
                });
                idx += 1;
            }
        }
        let cs_base = callaway_santanna_att(&obs, StaggeredControlGroup::NeverTreated)?;
        let cs_ny_base = callaway_santanna_att(&obs, StaggeredControlGroup::NotYetTreated)?;
        let sa_base = sun_abraham_event_study(&obs)?;

        // Row permutation invariance.
        let mut perm_obs = obs.clone();
        shuffle_with_seed(&mut perm_obs, seed);
        let cs_perm = callaway_santanna_att(&perm_obs, StaggeredControlGroup::NeverTreated)?;
        let cs_ny_perm = callaway_santanna_att(&perm_obs, StaggeredControlGroup::NotYetTreated)?;
        let sa_perm = sun_abraham_event_study(&perm_obs)?;
        close(cs_perm.simple_overall_att, cs_base.simple_overall_att, 1e-12, 1e-12)?;
        close(cs_ny_perm.simple_overall_att, cs_ny_base.simple_overall_att, 1e-12, 1e-12)?;
        for (a, b) in sa_perm.event_study.iter().zip(&sa_base.event_study) {
            prop_assert_eq!(a.event_time, b.event_time);
            close(a.estimate, b.estimate, 1e-11, 1e-11)?;
        }

        // Affine outcome units (y -> k*y + c) + calendar period shift (+ t_shift).
        let aff_obs: Vec<StaggeredObservation> = obs
            .iter()
            .map(|o| StaggeredObservation {
                unit_id: o.unit_id,
                period: o.period + t_shift,
                outcome: k * o.outcome + c,
                cohort: o.cohort.map(|g| g + t_shift),
            })
            .collect();
        let cs_aff = callaway_santanna_att(&aff_obs, StaggeredControlGroup::NeverTreated)?;
        let sa_aff = sun_abraham_event_study(&aff_obs)?;
        close(cs_aff.simple_overall_att, cs_base.simple_overall_att * k, 1e-10, 1e-10)?;
        for (a, b) in sa_aff.event_study.iter().zip(&sa_base.event_study) {
            prop_assert_eq!(a.event_time, b.event_time);
            close(a.estimate, b.estimate * k, 1e-9, 1e-9)?;
        }
    }

    // 12: funnel::competing_risks_cif
    #[test]
    fn prop_12_competing_risks_invariants(
        rows in prop::collection::vec((0.1f64..50.0, 0usize..3), 3..40),
        kt in 0.01f64..100.0,
        seed in any::<u64>(),
    ) {
        let obs: Vec<CompetingRiskObs> = rows
            .iter()
            .map(|&(t, code)| CompetingRiskObs {
                time: (t * 2.0).round() / 2.0, // induces realistic ties
                cause: if code == 0 { None } else { Some(code - 1) },
            })
            .collect();
        let base = competing_risks_cif(&CompetingRisksInput {
            observations: &obs,
            n_causes: 2,
        })?;
        let mut prev_cif = [0.0f64; 2];
        for step in &base.steps {
            prop_assert!(step.overall_survival >= -1e-15 && step.overall_survival <= 1.0 + 1e-15);
            let sum_cif: f64 = step.cumulative_incidence.iter().sum();
            close(step.overall_survival + sum_cif, 1.0, 1e-12, 1e-12)?;
            for (k_idx, &v) in step.cumulative_incidence.iter().enumerate() {
                prop_assert!(v >= prev_cif[k_idx] - 1e-15);
                prev_cif[k_idx] = v;
            }
        }

        // Permutation invariance.
        let mut perm_obs = obs.clone();
        shuffle_with_seed(&mut perm_obs, seed);
        let perm = competing_risks_cif(&CompetingRisksInput {
            observations: &perm_obs,
            n_causes: 2,
        })?;
        prop_assert_eq!(perm.steps.len(), base.steps.len());
        for (a, b) in perm.steps.iter().zip(&base.steps) {
            close(a.time, b.time, 1e-13, 1e-13)?;
            close(a.overall_survival, b.overall_survival, 1e-13, 1e-13)?;
            for (c1, c2) in a.cumulative_incidence.iter().zip(&b.cumulative_incidence) {
                close(*c1, *c2, 1e-13, 1e-13)?;
            }
        }

        // Time-unit scaling: time * kt scales step times by kt and keeps the survival curve.
        let scaled_obs: Vec<CompetingRiskObs> = obs
            .iter()
            .map(|o| CompetingRiskObs { time: o.time * kt, cause: o.cause })
            .collect();
        let scaled = competing_risks_cif(&CompetingRisksInput {
            observations: &scaled_obs,
            n_causes: 2,
        })?;
        prop_assert_eq!(scaled.steps.len(), base.steps.len());
        for (a, b) in scaled.steps.iter().zip(&base.steps) {
            close(a.time, b.time * kt, 1e-11, 1e-11)?;
            close(a.overall_survival, b.overall_survival, 1e-12, 1e-12)?;
        }
    }

    // 13: risk::{cvar, weighted_cvar}
    #[test]
    fn prop_13_cvar_invariants(
        losses in prop::collection::vec(-500.0f64..500.0, 2..40),
        weights in prop::collection::vec(0.1f64..10.0, 40),
        conf in 0.05f64..0.98,
        k in 0.01f64..100.0,
        kw in 0.01f64..100.0,
        c in -1000.0f64..1000.0,
        seed in any::<u64>(),
    ) {
        let n = losses.len();
        let w = &weights[..n];
        let min_l = losses.iter().copied().fold(f64::INFINITY, f64::min);
        let max_l = losses.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let u_base = cvar(&CvarInput {
            losses: &losses,
            confidence_level: conf,
        })?;
        let w_base = weighted_cvar(&WeightedCvarInput {
            losses: &losses,
            weights: w,
            confidence_level: conf,
        })?;
        prop_assert!(u_base.var >= min_l - 1e-12 && u_base.var <= u_base.cvar + 1e-12 && u_base.cvar <= max_l + 1e-12);
        prop_assert!(w_base.var >= min_l - 1e-12 && w_base.var <= w_base.cvar + 1e-12 && w_base.cvar <= max_l + 1e-12);

        // Permutation invariance.
        let mut pairs: Vec<(f64, f64)> = losses.iter().copied().zip(w.iter().copied()).collect();
        shuffle_with_seed(&mut pairs, seed);
        let (l_p, w_p): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        let u_perm = cvar(&CvarInput {
            losses: &l_p,
            confidence_level: conf,
        })?;
        let w_perm = weighted_cvar(&WeightedCvarInput {
            losses: &l_p,
            weights: &w_p,
            confidence_level: conf,
        })?;
        close(u_perm.cvar, u_base.cvar, 1e-12, 1e-12)?;
        close(w_perm.cvar, w_base.cvar, 1e-12, 1e-12)?;

        // Positive homogeneity, translation equivariance and weight scaling.
        let l_aff: Vec<f64> = losses.iter().map(|&v| k * v + c).collect();
        let w_sc: Vec<f64> = w.iter().map(|&v| v * kw).collect();
        let u_aff = cvar(&CvarInput {
            losses: &l_aff,
            confidence_level: conf,
        })?;
        let w_aff = weighted_cvar(&WeightedCvarInput {
            losses: &l_aff,
            weights: &w_sc,
            confidence_level: conf,
        })?;
        close(u_aff.var, u_base.var * k + c, 1e-10, 1e-10)?;
        close(u_aff.cvar, u_base.cvar * k + c, 1e-10, 1e-10)?;
        close(w_aff.var, w_base.var * k + c, 1e-10, 1e-10)?;
        close(w_aff.cvar, w_base.cvar * k + c, 1e-10, 1e-10)?;
    }

    // 14: recommend::mine_itemset_rules
    #[test]
    fn prop_14_apriori_invariants(
        baskets_raw in prop::collection::vec(prop::collection::vec(1usize..7, 1..5), 10..35),
        rep in 2usize..5,
        seed in any::<u64>(),
    ) {
        let cfg = AprioriConfig {
            min_support: 0.20,
            min_confidence: 0.50,
            min_count: 2,
            max_itemset_len: 3,
            max_consequent_len: 2,
            max_frequent_itemsets: DEFAULT_MAX_FREQUENT_ITEMSETS,
        };
        let base = mine_itemset_rules(&baskets_raw, &cfg)?;

        // Permute basket order AND item order within each basket.
        let mut perm_baskets = baskets_raw.clone();
        for (i, b) in perm_baskets.iter_mut().enumerate() {
            shuffle_with_seed(b, seed.wrapping_add(i as u64));
        }
        shuffle_with_seed(&mut perm_baskets, seed.rotate_left(7));
        let perm = mine_itemset_rules(&perm_baskets, &cfg)?;
        prop_assert_eq!(perm.frequent_itemsets.len(), base.frequent_itemsets.len());
        prop_assert_eq!(perm.rules.len(), base.rules.len());
        for (a, b) in perm.frequent_itemsets.iter().zip(&base.frequent_itemsets) {
            prop_assert_eq!(&a.items, &b.items);
            close(a.support, b.support, 1e-13, 1e-13)?;
        }

        // Count-unit replication: repeating each basket `rep` times and scaling `min_count` by `rep`
        // keeps the number of itemsets and the rules with their support, confidence and lift.
        let mut rep_baskets = Vec::with_capacity(baskets_raw.len() * rep);
        for _ in 0..rep {
            rep_baskets.extend(baskets_raw.iter().cloned());
        }
        let cfg_rep = AprioriConfig { min_count: cfg.min_count * rep, ..cfg };
        let replicated = mine_itemset_rules(&rep_baskets, &cfg_rep)?;
        prop_assert_eq!(replicated.frequent_itemsets.len(), base.frequent_itemsets.len());
        prop_assert_eq!(replicated.rules.len(), base.rules.len());
        for (a, b) in replicated.rules.iter().zip(&base.rules) {
            prop_assert_eq!(&a.antecedent, &b.antecedent);
            prop_assert_eq!(&a.consequent, &b.consequent);
            close(a.support, b.support, 1e-12, 1e-12)?;
            close(a.confidence, b.confidence, 1e-12, 1e-12)?;
            close(a.lift, b.lift, 1e-12, 1e-12)?;
        }
    }

    // 16: geo_experiment::time_based_regression
    #[test]
    fn prop_16_tbr_invariants(
        pre_x in prop::collection::vec(50.0f64..500.0, 8..25),
        pre_e in prop::collection::vec(-5.0f64..5.0, 25),
        post_x in prop::collection::vec(50.0f64..500.0, 3..12),
        post_e in prop::collection::vec(-5.0f64..5.0, 12),
        alpha in -50.0f64..50.0,
        beta in 0.2f64..3.0,
        lift in -20.0f64..40.0,
        ky in 0.05f64..50.0,
        kx in 0.05f64..50.0,
        cy in -200.0f64..200.0,
        seed in any::<u64>(),
    ) {
        // Ensure non-constant pre_x by adding small deterministic ramp.
        let px: Vec<f64> = pre_x.iter().enumerate().map(|(i, &v)| v + 2.0 * (i as f64)).collect();
        let py: Vec<f64> = px.iter().enumerate().map(|(i, &x)| alpha + beta * x + pre_e[i]).collect();
        let qx = post_x;
        let qy: Vec<f64> = qx.iter().enumerate().map(|(i, &x)| alpha + beta * x + lift + post_e[i]).collect();

        let base = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &px,
            pre_treated: &py,
            post_control: &qx,
            post_treated: &qy,
            confidence_level: 0.95,
            incremental_cost: Some(100.0),
        })?;
        prop_assert!(base.ci_lower.unwrap() <= base.cumulative_effect + 1e-10 && base.cumulative_effect <= base.ci_upper.unwrap() + 1e-10);
        prop_assert!(base.prob_positive.unwrap() >= 0.0 && base.prob_positive.unwrap() <= 1.0);

        // Permuting pre pairs and post pairs independently preserves regression & cumulative totals.
        let mut pre_pairs: Vec<(f64, f64)> = px.iter().copied().zip(py.iter().copied()).collect();
        let mut post_pairs: Vec<(f64, f64)> = qx.iter().copied().zip(qy.iter().copied()).collect();
        shuffle_with_seed(&mut pre_pairs, seed);
        shuffle_with_seed(&mut post_pairs, seed.rotate_left(15));
        let (px_p, py_p): (Vec<_>, Vec<_>) = pre_pairs.into_iter().unzip();
        let (qx_p, qy_p): (Vec<_>, Vec<_>) = post_pairs.into_iter().unzip();
        let perm = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &px_p,
            pre_treated: &py_p,
            post_control: &qx_p,
            post_treated: &qy_p,
            confidence_level: 0.95,
            incremental_cost: Some(100.0),
        })?;
        close(perm.slope, base.slope, 1e-11, 1e-11)?;
        close(perm.cumulative_effect, base.cumulative_effect, 1e-10, 1e-10)?;
        close(perm.cumulative_scale.unwrap(), base.cumulative_scale.unwrap(), 1e-10, 1e-10)?;
        close(perm.prob_positive.unwrap(), base.prob_positive.unwrap(), 1e-11, 1e-11)?;

        // Unit change: control * kx, treated -> ky*y + cy, cost * ky.
        let px_s: Vec<f64> = px.iter().map(|&v| v * kx).collect();
        let qx_s: Vec<f64> = qx.iter().map(|&v| v * kx).collect();
        let py_s: Vec<f64> = py.iter().map(|&v| v * ky + cy).collect();
        let qy_s: Vec<f64> = qy.iter().map(|&v| v * ky + cy).collect();
        let scaled = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &px_s,
            pre_treated: &py_s,
            post_control: &qx_s,
            post_treated: &qy_s,
            confidence_level: 0.95,
            incremental_cost: Some(100.0 * ky),
        })?;
        close(scaled.slope, base.slope * (ky / kx), 1e-10, 1e-10)?;
        close(scaled.cumulative_effect, base.cumulative_effect * ky, 1e-9, 1e-9)?;
        close(scaled.cumulative_scale.unwrap(), base.cumulative_scale.unwrap() * ky, 1e-9, 1e-9)?;
        close(scaled.prob_positive.unwrap(), base.prob_positive.unwrap(), 1e-10, 1e-10)?;
        close(scaled.iroas.unwrap(), base.iroas.unwrap(), 1e-9, 1e-9)?;
    }

    // 17: reconciliation::reconcile_forecasts
    #[test]
    fn prop_17_reconciliation_invariants(
        base_fc in prop::collection::vec(-200.0f64..200.0, 3),
        res_rows in prop::collection::vec((-5.0f64..5.0, -5.0f64..5.0, -5.0f64..5.0), 12..30),
        kf in 0.05f64..50.0,
        kr in 0.05f64..50.0,
        seed in any::<u64>(),
    ) {
        // Minimal 2-level hierarchy: Total = A + B (m=3, nb=2).
        let s = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let n_obs = res_rows.len();
        // Add full-rank jitter to prevent singular sample covariance on generated rows.
        let rows: Vec<[f64; 3]> = res_rows
            .iter()
            .enumerate()
            .map(|(i, &(r0, r1, r2))| {
                let d0 = r0 + if i % 3 == 0 { 0.5 } else { -0.25 };
                let d1 = r1 + if i % 3 == 1 { 0.5 } else { -0.25 };
                let d2 = r2 + if i % 3 == 2 { 0.5 } else { -0.25 };
                [d0, d1, d2]
            })
            .collect();
        let flat: Vec<f64> = rows.iter().flat_map(|r| r.iter().copied()).collect();

        let ols = reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &base_fc,
            method: ReconciliationMethod::Ols,
        })?;
        let wls_s = reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &base_fc,
            method: ReconciliationMethod::WlsStructural,
        })?;
        let shr = reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &base_fc,
            method: ReconciliationMethod::MinTShrink { residuals: &flat, n_obs },
        })?;
        // Coherence: reconciled_all[0] == reconciled_bottom[0] + reconciled_bottom[1] within rounding.
        for r in [&ols, &wls_s, &shr] {
            close(
                r.reconciled_all[0],
                r.reconciled_bottom[0] + r.reconciled_bottom[1],
                1e-12,
                1e-12,
            )?;
        }

        // Residual row permutation invariance for MinTShrink.
        let mut perm_rows = rows.clone();
        shuffle_with_seed(&mut perm_rows, seed);
        let perm_flat: Vec<f64> = perm_rows.iter().flat_map(|r| r.iter().copied()).collect();
        let shr_p = reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &base_fc,
            method: ReconciliationMethod::MinTShrink { residuals: &perm_flat, n_obs },
        })?;
        for (a, b) in shr_p.reconciled_all.iter().zip(&shr.reconciled_all) {
            close(*a, *b, 1e-11, 1e-11)?;
        }
        close(shr_p.shrinkage_intensity.unwrap(), shr.shrinkage_intensity.unwrap(), 1e-11, 1e-11)?;

        // Linear homogeneity in base_forecasts (* kf) and scale invariance in residuals (* kr).
        let fc_s: Vec<f64> = base_fc.iter().map(|&v| v * kf).collect();
        let flat_s: Vec<f64> = flat.iter().map(|&v| v * kr).collect();
        let shr_s = reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &fc_s,
            method: ReconciliationMethod::MinTShrink { residuals: &flat_s, n_obs },
        })?;
        for (a, b) in shr_s.reconciled_all.iter().zip(&shr.reconciled_all) {
            close(*a, *b * kf, 1e-10, 1e-10)?;
        }
        close(shr_s.shrinkage_intensity.unwrap(), shr.shrinkage_intensity.unwrap(), 1e-10, 1e-10)?;
    }

    // 18: changepoint::pelt_segment
    #[test]
    fn prop_18_pelt_invariants(
        n1 in 6usize..16,
        n2 in 6usize..16,
        noise in prop::collection::vec(-0.3f64..0.3, 32),
        jump in 3.0f64..8.0,
        k in 0.1f64..20.0,
        c in -200.0f64..200.0,
    ) {
        // Two well-separated regimes so the optimum segmentation is unique (no exact-tie ambiguity).
        let n = n1 + n2;
        let mut series = Vec::with_capacity(n);
        for (i, &e) in noise.iter().take(n).enumerate() {
            let mu = if i < n1 { 0.0 } else { jump };
            let sd = if i < n1 { 1.0 } else { 2.5 };
            series.push(mu + sd * e + 0.01 * ((i % 5) as f64));
        }

        // QuadraticMean: shift-invariant, scales penalty by k^2, mirror-symmetric under reversal.
        let pen_m = 4.0;
        let qm = pelt_segment(&PeltInput {
            series: &series,
            cost: PeltCost::QuadraticMean,
            penalty: pen_m,
            min_segment_len: 4,
        })?;
        let rev: Vec<f64> = series.iter().copied().rev().collect();
        let qm_rev = pelt_segment(&PeltInput {
            series: &rev,
            cost: PeltCost::QuadraticMean,
            penalty: pen_m,
            min_segment_len: 4,
        })?;
        let expected_rev: Vec<usize> = qm.changepoints.iter().rev().map(|&cp| n - cp).collect();
        prop_assert_eq!(qm_rev.changepoints, expected_rev);

        let aff: Vec<f64> = series.iter().map(|&v| k * v + c).collect();
        let qm_aff = pelt_segment(&PeltInput {
            series: &aff,
            cost: PeltCost::QuadraticMean,
            penalty: pen_m * k * k,
            min_segment_len: 4,
        })?;
        prop_assert_eq!(qm_aff.changepoints, qm.changepoints);

        // GaussianMeanVar: the same segments under a shift (+c) and a scale (*k) at the same penalty.
        let pen_mv = 12.0;
        let mv = pelt_segment(&PeltInput {
            series: &series,
            cost: PeltCost::GaussianMeanVar,
            penalty: pen_mv,
            min_segment_len: 4,
        })?;
        let mv_aff = pelt_segment(&PeltInput {
            series: &aff,
            cost: PeltCost::GaussianMeanVar,
            penalty: pen_mv,
            min_segment_len: 4,
        })?;
        prop_assert_eq!(&mv_aff.changepoints, &mv.changepoints);
        let mv_rev = pelt_segment(&PeltInput {
            series: &rev,
            cost: PeltCost::GaussianMeanVar,
            penalty: pen_mv,
            min_segment_len: 4,
        })?;
        let expected_mv_rev: Vec<usize> = mv.changepoints.iter().rev().map(|&cp| n - cp).collect();
        prop_assert_eq!(mv_rev.changepoints, expected_mv_rev);
    }

    // Extreme values: no panic and finite main results, for methods 3 to 18 except 11, 14 and 17
    #[test]
    fn prop_03_18_adversarial_no_panic_no_nan(
        xs in prop::collection::vec(adversarial_f64(), 0..8),
        ys in prop::collection::vec(adversarial_f64(), 0..8),
        scalar in adversarial_f64(),
    ) {
        let case_row = [TdabcCase { base_time: scalar, driver_counts: &xs }];
        if let Ok(r) = tdabc_pool(&TdabcPoolInput {
            supplied_cost: scalar,
            practical_capacity: ys.first().copied().unwrap_or(0.0),
            driver_unit_times: &xs,
            cases: &case_row,
        }) {
            prop_assert!(r.capacity_cost_rate.is_finite() && r.assigned_cost_total.is_finite());
        }
        let arms: Vec<SwitchbackArm> = (0..xs.len())
            .map(|i| if i % 2 == 0 { SwitchbackArm::Treatment } else { SwitchbackArm::Control })
            .collect();
        if let Ok(r) = switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &xs,
            carryover_order: 0,
            assignment_probability: scalar,
        }) {
            prop_assert!(r.effect.is_finite());
        }
        if let Ok(r) = ppi_mean(&PpiMeanInput {
            labeled_predictions: &xs,
            labeled_outcomes: &ys,
            unlabeled_predictions: &xs,
            confidence_level: scalar,
        }) {
            prop_assert!(r.estimate.is_finite() && r.standard_error.is_none_or(f64::is_finite));
        }
        let prods: Vec<MatchedProduct> = xs
            .iter()
            .zip(&ys)
            .map(|(&p, &q)| MatchedProduct {
                base: Some(PeriodObservation { price: p, quantity: q }),
                current: Some(PeriodObservation { price: q, quantity: p }),
            })
            .collect();
        if let Ok(r) = bilateral_indexes(&prods) {
            prop_assert!(r.fisher_price.is_finite() && r.fisher_volume.is_finite());
        }
        if let Ok(r) = aci_step(&AciStepInput {
            alpha_t: scalar,
            target_alpha: 0.1,
            gamma: 0.05,
            missed: true,
        }) {
            prop_assert!(r.next_alpha.is_finite());
        }
        if let Ok(r) = split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &xs,
            prediction: scalar,
            alpha: 0.1,
        }) {
            prop_assert!(r.lower.is_finite() && r.upper.is_finite());
        }
        if let Ok(r) = cqr_interval(&CqrInput {
            cal_lower: &xs,
            cal_upper: &ys,
            cal_y: &xs,
            pred_lower: scalar,
            pred_upper: scalar,
            alpha: 0.1,
        }) {
            prop_assert!(r.lower.is_finite() && r.upper.is_finite());
        }
        if let Ok(r) = lee_bounds(&LeeBoundsInput {
            control_invited: xs.len() + 1,
            control_outcomes: &xs,
            treatment_invited: ys.len() + 1,
            treatment_outcomes: &ys,
        }) {
            prop_assert!(r.lower_bound.is_finite() && r.upper_bound.is_finite());
        }
        let rank_obs: Vec<LoggedRankingObservation> = xs
            .iter()
            .zip(&ys)
            .enumerate()
            .map(|(i, (&loss, &prop))| LoggedRankingObservation {
                query_id: (i % 3) as u64,
                clicked: i % 2 == 0,
                loss,
                propensity: prop,
            })
            .collect();
        if let Ok(r) = ips_ranking_evaluation(&IpsRankingInput {
            observations: &rank_obs,
            propensity_clip_floor: Some(scalar),
        }) {
            prop_assert!(r.ips_loss.is_finite() && r.total_weighted_loss.is_finite());
        }
        let cr_obs: Vec<CompetingRiskObs> = xs
            .iter()
            .enumerate()
            .map(|(i, &t)| CompetingRiskObs {
                time: t,
                cause: if i % 3 == 0 { None } else { Some(i % 2) },
            })
            .collect();
        if let Ok(r) = competing_risks_cif(&CompetingRisksInput {
            observations: &cr_obs,
            n_causes: 2,
        }) {
            for s in &r.steps {
                prop_assert!(s.overall_survival.is_finite() && s.total_cif.is_finite());
            }
        }
        if let Ok(r) = cvar(&CvarInput {
            losses: &xs,
            confidence_level: scalar,
        }) {
            prop_assert!(r.var.is_finite() && r.cvar.is_finite());
        }
        if let Ok(r) = weighted_cvar(&WeightedCvarInput {
            losses: &xs,
            weights: &ys,
            confidence_level: scalar,
        }) {
            prop_assert!(r.var.is_finite() && r.cvar.is_finite());
        }
        if let Ok(r) = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &xs,
            pre_treated: &ys,
            post_control: &xs,
            post_treated: &ys,
            confidence_level: scalar,
            incremental_cost: Some(scalar),
        }) {
            prop_assert!(r.cumulative_effect.is_finite() && r.prob_positive.is_none_or(f64::is_finite));
        }
        if let Ok(r) = pelt_segment(&PeltInput {
            series: &xs,
            cost: PeltCost::QuadraticMean,
            penalty: scalar,
            min_segment_len: 2,
        }) {
            prop_assert!(r.total_cost.is_finite() && r.penalized_cost.is_finite());
        }
        if let Ok(r) = pelt_segment(&PeltInput {
            series: &xs,
            cost: PeltCost::GaussianMeanVar,
            penalty: scalar,
            min_segment_len: 2,
        }) {
            prop_assert!(r.total_cost.is_finite() && r.penalized_cost.is_finite());
        }
    }
}
