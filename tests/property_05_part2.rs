// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Generated-input property tests. The numbers 19 to 31 only order the methods.
//!
//! Depending on the method, the tests check:
//! - The same answer, within a stated tolerance, for reordered rows, reversed time or swapped arms.
//! - The expected change of the answer under a new unit or a shift of the origin.
//! - Finite main results, without a panic, when extreme values are drawn. That sweep calls at
//!   least one function of each method.

use marketing::assortment::{
    AssortmentOptimizeInput, AssortmentProfitInput, mnl_assortment_profit, optimize_mnl_assortment,
};
use marketing::discrete_choice::{
    ChoiceAlternative, ChoiceTask, PriceTiersInput, TierSpec, WtpIndices, evaluate_price_tiers,
    fit_conditional_logit,
};
use marketing::experiment::{
    BoundedCsInput, MsprtNormalStepInput, MsprtNormalTrajectoryInput, MsprtTwoSampleInput,
    NormalMixtureCsInput, OptimalRhoInput, bounded_confidence_sequence, msprt_normal_step,
    msprt_normal_trajectory, msprt_two_sample_trajectory, normal_mixture_confidence_sequence,
    optimal_normal_mixture_rho,
};
use marketing::forecast_accuracy::{
    ForecastAccuracyInput, RollingComparisonInput, forecast_accuracy,
    rolling_seasonal_naive_comparison,
};
use marketing::geo_experiment::{
    AugmentedScmInput, SdidContrastInput, SdidInput, SyntheticControlInput,
    augmented_synthetic_control, sdid_weighted_contrast, synthetic_control, synthetic_did,
};
use marketing::pricing::{
    BertrandEquilibriumInput, BertrandImpliedCostsInput, BidDeal, BidResponseFitInput,
    CrossDemandInput, bertrand_implied_marginal_costs, bertrand_linear_equilibrium,
    fit_bid_response, linear_cross_demand_fit,
};
use marketing::stockout::{
    AvailabilityRegime, LatentStockoutPeriod, StockoutDiversionInput, fit_availability_mnl,
    fit_latent_stockout, stockout_diversion,
};
use marketing::targeting::{
    FractionalUpliftInput, OpeObservation, PolicyOpeInput, UpliftKnapsackInput,
    budgeted_uplift_knapsack, evaluate_policy_ope, fractional_uplift_allocation,
};
use marketing::tracking::{
    RandomizedResponseDesign, RandomizedResponseInput, RandomizedResponsePowerInput,
    randomized_response_power, randomized_response_prevalence,
};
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
        -1e5f64..1e5f64,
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

    // 19: pricing::{linear_cross_demand_fit, bertrand_linear_equilibrium, bertrand_implied_marginal_costs}
    #[test]
    fn prop_19_portfolio_pricing_invariants(
        p1_raw in prop::collection::vec(-2.0f64..2.0, 20),
        p2_raw in prop::collection::vec(-2.0f64..2.0, 20),
        e1 in prop::collection::vec(-0.5f64..0.5, 20),
        e2 in prop::collection::vec(-0.5f64..0.5, 20),
        a1 in 60.0f64..120.0,
        a2 in 60.0f64..120.0,
        b_own1 in 2.5f64..5.0,
        b_own2 in 2.5f64..5.0,
        b_cross in 0.1f64..0.8,
        mc1 in 2.0f64..8.0,
        mc2 in 2.0f64..8.0,
        kp in 0.1f64..50.0,
        kq in 0.1f64..50.0,
        seed in any::<u64>(),
    ) {
        let n = 20usize;
        let p1: Vec<f64> = (0..n).map(|i| 10.0 + p1_raw[i] + 0.15 * (i as f64)).collect();
        let p2: Vec<f64> = (0..n)
            .map(|i| 12.0 + p2_raw[i] + 0.25 * (((i * 7) % n) as f64))
            .collect();
        let q1: Vec<f64> = (0..n).map(|i| a1 - b_own1 * p1[i] + b_cross * p2[i] + e1[i]).collect();
        let q2: Vec<f64> = (0..n).map(|i| a2 + b_cross * p1[i] - b_own2 * p2[i] + e2[i]).collect();

        let fit = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&p1, &p2],
            quantities: &[&q1, &q2],
        })?;

        // Observation permutation invariance.
        let mut idx: Vec<usize> = (0..n).collect();
        shuffle_with_seed(&mut idx, seed);
        let p1_p: Vec<f64> = idx.iter().map(|&i| p1[i]).collect();
        let p2_p: Vec<f64> = idx.iter().map(|&i| p2[i]).collect();
        let q1_p: Vec<f64> = idx.iter().map(|&i| q1[i]).collect();
        let q2_p: Vec<f64> = idx.iter().map(|&i| q2[i]).collect();
        let fit_p = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&p1_p, &p2_p],
            quantities: &[&q1_p, &q2_p],
        })?;
        for (x, y) in fit_p.intercepts.iter().zip(&fit.intercepts) {
            close(*x, *y, 1e-11, 1e-11)?;
        }
        for (x, y) in fit_p.slopes.iter().zip(&fit.slopes) {
            close(*x, *y, 1e-11, 1e-11)?;
        }

        // Price (* kp) and quantity (* kq) unit scaling for OLS and Bertrand equilibrium.
        let p1_s: Vec<f64> = p1.iter().map(|&v| v * kp).collect();
        let p2_s: Vec<f64> = p2.iter().map(|&v| v * kp).collect();
        let q1_s: Vec<f64> = q1.iter().map(|&v| v * kq).collect();
        let q2_s: Vec<f64> = q2.iter().map(|&v| v * kq).collect();
        let fit_s = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&p1_s, &p2_s],
            quantities: &[&q1_s, &q2_s],
        })?;
        for (x, y) in fit_s.intercepts.iter().zip(&fit.intercepts) {
            close(*x, *y * kq, 1e-10, 1e-10)?;
        }
        for (x, y) in fit_s.slopes.iter().zip(&fit.slopes) {
            close(*x, *y * (kq / kp), 1e-10, 1e-10)?;
        }

        let intercepts = [a1, a2];
        let slopes = [-b_own1, b_cross, b_cross, -b_own2];
        let mc = [mc1, mc2];
        let own = [1.0, 0.0, 0.0, 1.0];
        let eq = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &intercepts,
            slopes: &slopes,
            marginal_costs: &mc,
            ownership: &own,
        })?;
        let imp = bertrand_implied_marginal_costs(&BertrandImpliedCostsInput {
            prices: &eq.prices,
            quantities: &eq.quantities,
            slopes: &slopes,
            ownership: &own,
        })?;
        for (c_hat, &c_true) in imp.marginal_costs.iter().zip(&mc) {
            close(*c_hat, c_true, 1e-11, 1e-11)?;
        }
        let slopes_s: Vec<f64> = slopes.iter().map(|&v| v * (kq / kp)).collect();
        let eq_s = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &[a1 * kq, a2 * kq],
            slopes: &slopes_s,
            marginal_costs: &[mc1 * kp, mc2 * kp],
            ownership: &own,
        })?;
        for (ps, pb) in eq_s.prices.iter().zip(&eq.prices) {
            close(*ps, *pb * kp, 1e-10, 1e-10)?;
        }
        for (qs, qb) in eq_s.quantities.iter().zip(&eq.quantities) {
            close(*qs, *qb * kq, 1e-10, 1e-10)?;
        }
    }

    // 20: pricing::{fit_bid_response, optimal_bid_price}
    #[test]
    fn prop_20_bid_response_invariants(
        price_jit in prop::collection::vec(-3.0f64..3.0, 24),
        cov_jit in prop::collection::vec(-0.3f64..0.3, 24),
        unit_cost in 25.0f64..45.0,
        qty in 1.0f64..200.0,
        kp in 0.05f64..50.0,
        seed in any::<u64>(),
    ) {
        // Overlapping price ranges across wins/losses so MLE is guaranteed non-separated.
        let n = 24usize;
        let prices: Vec<f64> = (0..n).map(|i| 40.0 + 3.0 * (i as f64) + price_jit[i]).collect();
        let cov: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 } + cov_jit[i]).collect();
        let won: Vec<bool> = (0..n)
            .map(|i| if i < 10 { i != 8 } else if i < 14 { i % 2 == 0 } else { i == 16 })
            .collect();

        let base = fit_bid_response(&BidResponseFitInput {
            prices: &prices,
            covariates: &[&cov],
            won: &won,
        })?;
        let opt_base = base.optimal_bid(&BidDeal {
            unit_cost,
            quantity: qty,
            covariates: &[0.25],
        })?;
        prop_assert!(opt_base.price > unit_cost && opt_base.expected_contribution > 0.0);

        // Permutation invariance.
        let mut idx: Vec<usize> = (0..n).collect();
        shuffle_with_seed(&mut idx, seed);
        let p_p: Vec<f64> = idx.iter().map(|&i| prices[i]).collect();
        let c_p: Vec<f64> = idx.iter().map(|&i| cov[i]).collect();
        let w_p: Vec<bool> = idx.iter().map(|&i| won[i]).collect();
        let perm = fit_bid_response(&BidResponseFitInput {
            prices: &p_p,
            covariates: &[&c_p],
            won: &w_p,
        })?;
        close(perm.intercept, base.intercept, 1e-10, 1e-10)?;
        close(perm.price_slope, base.price_slope, 1e-10, 1e-10)?;
        close(perm.log_likelihood, base.log_likelihood, 1e-10, 1e-10)?;

        // Currency scaling: price & unit_cost * kp => price_slope / kp, opt.price * kp, contrib * kp.
        let p_s: Vec<f64> = prices.iter().map(|&v| v * kp).collect();
        let scaled = fit_bid_response(&BidResponseFitInput {
            prices: &p_s,
            covariates: &[&cov],
            won: &won,
        })?;
        close(scaled.intercept, base.intercept, 1e-9, 1e-9)?;
        close(scaled.price_slope, base.price_slope / kp, 1e-9, 1e-9)?;
        close(scaled.log_likelihood, base.log_likelihood, 1e-9, 1e-9)?;
        let opt_s = scaled.optimal_bid(&BidDeal {
            unit_cost: unit_cost * kp,
            quantity: qty,
            covariates: &[0.25],
        })?;
        close(opt_s.price, opt_base.price * kp, 1e-9, 1e-9)?;
        close(opt_s.expected_contribution, opt_base.expected_contribution * kp, 1e-9, 1e-9)?;
    }

    // 21-22: discrete_choice::{fit_conditional_logit, marginal_wtp, evaluate_price_tiers}
    #[test]
    fn prop_21_22_discrete_choice_invariants(
        price_jit in prop::collection::vec(-0.2f64..0.2, 18),
        kp in 0.1f64..50.0,
        rep in 2.0f64..10.0,
        u_shift in -50.0f64..50.0,
        seed in any::<u64>(),
    ) {
        // 6 balanced aggregate choice tasks with strictly positive counts where higher price
        // lowers choice count independently of feature0 so MLE is interior with beta_price < 0.
        let mut tasks = Vec::with_capacity(6);
        for t in 0..6usize {
            let p0 = 2.0 + 0.4 * ((t % 3) as f64) + price_jit[3 * t];
            let p1 = 5.0 + 0.3 * (((t + 1) % 3) as f64) + price_jit[3 * t + 1];
            let p2 = 3.2 + 0.2 * (((t + 2) % 3) as f64) + price_jit[3 * t + 2];
            tasks.push(ChoiceTask {
                alternatives: vec![
                    ChoiceAlternative { features: vec![0.0, p0], chosen_count: 14.0 },
                    ChoiceAlternative { features: vec![1.0, p1], chosen_count: 4.0 },
                    ChoiceAlternative { features: vec![1.0, p2], chosen_count: 11.0 },
                ],
            });
        }
        let base = fit_conditional_logit(&tasks)?;
        let wtp_base = base.marginal_wtp(WtpIndices {
            feature_index: 0,
            price_index: 1,
        })?;

        // Permute tasks AND alternatives within each task.
        let mut perm_tasks = tasks.clone();
        for (i, task) in perm_tasks.iter_mut().enumerate() {
            shuffle_with_seed(&mut task.alternatives, seed.wrapping_add(i as u64));
        }
        shuffle_with_seed(&mut perm_tasks, seed.rotate_left(9));
        let perm = fit_conditional_logit(&perm_tasks)?;
        for (a, b) in perm.coefficients.iter().zip(&base.coefficients) {
            close(*a, *b, 1e-10, 1e-10)?;
        }
        close(perm.log_likelihood, base.log_likelihood, 1e-10, 1e-10)?;

        // Price-unit scaling (* kp) + aggregate count scaling (* rep).
        let scaled_tasks: Vec<ChoiceTask> = tasks
            .iter()
            .map(|task| ChoiceTask {
                alternatives: task
                    .alternatives
                    .iter()
                    .map(|alt| ChoiceAlternative {
                        features: vec![alt.features[0], alt.features[1] * kp],
                        chosen_count: alt.chosen_count * rep,
                    })
                    .collect(),
            })
            .collect();
        let scaled = fit_conditional_logit(&scaled_tasks)?;
        close(scaled.coefficients[0], base.coefficients[0], 1e-9, 1e-9)?;
        close(scaled.coefficients[1], base.coefficients[1] / kp, 1e-9, 1e-9)?;
        close(scaled.log_likelihood, base.log_likelihood * rep, 1e-9, 1e-9)?;
        close(scaled.standard_errors[0], base.standard_errors[0] / rep.sqrt(), 1e-9, 1e-9)?;
        let wtp_s = scaled.marginal_wtp(WtpIndices {
            feature_index: 0,
            price_index: 1,
        })?;
        close(wtp_s.wtp, wtp_base.wtp * kp, 1e-9, 1e-9)?;

        // Price tiers: utility-shift invariance, tier-permutation invariance, and currency scaling.
        let tiers = vec![
            TierSpec { utility: 0.4, price: 20.0, unit_cost: 7.0 },
            TierSpec { utility: 1.1, price: 40.0, unit_cost: 12.0 },
            TierSpec { utility: 0.6, price: 70.0, unit_cost: 22.0 },
        ];
        let pt_base = evaluate_price_tiers(&PriceTiersInput {
            tiers: &tiers,
            outside_utility: Some(0.0),
        })?;
        let mut tiers_perm = tiers.clone();
        shuffle_with_seed(&mut tiers_perm, seed.rotate_left(21));
        let pt_perm = evaluate_price_tiers(&PriceTiersInput {
            tiers: &tiers_perm,
            outside_utility: Some(0.0),
        })?;
        close(pt_perm.expected_revenue, pt_base.expected_revenue, 1e-12, 1e-12)?;
        close(pt_perm.expected_contribution, pt_base.expected_contribution, 1e-12, 1e-12)?;
        close(pt_perm.outside_share, pt_base.outside_share, 1e-12, 1e-12)?;

        let tiers_aff: Vec<TierSpec> = tiers
            .iter()
            .map(|t| TierSpec {
                utility: t.utility + u_shift,
                price: t.price * kp,
                unit_cost: t.unit_cost * kp,
            })
            .collect();
        let pt_aff = evaluate_price_tiers(&PriceTiersInput {
            tiers: &tiers_aff,
            outside_utility: Some(u_shift),
        })?;
        close(pt_aff.outside_share, pt_base.outside_share, 1e-12, 1e-12)?;
        close(pt_aff.expected_revenue, pt_base.expected_revenue * kp, 1e-11, 1e-11)?;
        close(pt_aff.expected_contribution, pt_base.expected_contribution * kp, 1e-11, 1e-11)?;
    }

    // 23: assortment::{optimize_mnl_assortment, mnl_assortment_profit}
    #[test]
    fn prop_23_assortment_invariants(
        v in prop::collection::vec(0.1f64..5.0, 4..14),
        m in prop::collection::vec(1.0f64..50.0, 14),
        v0 in 0.2f64..5.0,
        cap_raw in 1usize..6,
        km in 0.05f64..50.0,
        kv in 0.05f64..50.0,
        seed in any::<u64>(),
    ) {
        let n = v.len();
        let margins = &m[..n];
        let cap = cap_raw.min(n);
        let base = optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &v,
            unit_margins: margins,
            outside_weight: v0,
            capacity: cap,
        })?;
        let check_p = mnl_assortment_profit(&AssortmentProfitInput {
            preference_weights: &v,
            unit_margins: margins,
            outside_weight: v0,
            selected_indices: &base.selected_indices,
        })?;
        close(check_p, base.expected_profit, 1e-12, 1e-12)?;

        // Monotonicity in capacity.
        if cap < n {
            let bigger = optimize_mnl_assortment(&AssortmentOptimizeInput {
                preference_weights: &v,
                unit_margins: margins,
                outside_weight: v0,
                capacity: cap + 1,
            })?;
            prop_assert!(bigger.expected_profit + 1e-11 >= base.expected_profit);
        }

        // Permutation invariance.
        let mut pairs: Vec<(f64, f64)> = v.iter().copied().zip(margins.iter().copied()).collect();
        shuffle_with_seed(&mut pairs, seed);
        let (v_p, m_p): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        let perm = optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &v_p,
            unit_margins: &m_p,
            outside_weight: v0,
            capacity: cap,
        })?;
        close(perm.expected_profit, base.expected_profit, 1e-11, 1e-11)?;

        // Unit scaling: margins * km => expected_profit * km; weights * kv & v0 * kv => invariant.
        let v_s: Vec<f64> = v.iter().map(|&x| x * kv).collect();
        let m_s: Vec<f64> = margins.iter().map(|&x| x * km).collect();
        let scaled = optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &v_s,
            unit_margins: &m_s,
            outside_weight: v0 * kv,
            capacity: cap,
        })?;
        close(scaled.expected_profit, base.expected_profit * km, 1e-10, 1e-10)?;
    }

    // 24a, 24b, 24c: targeting::{budgeted_uplift_knapsack, fractional_uplift_allocation, evaluate_policy_ope}
    #[test]
    fn prop_24_targeting_invariants(
        uplifts in prop::collection::vec(-5.0f64..30.0, 4..18),
        costs_u64 in prop::collection::vec(1u64..15, 18),
        budget in 5u64..60,
        ku in 0.05f64..50.0,
        kc_int in 2u64..6,
        kc_flt in 0.05f64..50.0,
        c_ope in -200.0f64..200.0,
        seed in any::<u64>(),
    ) {
        let n = uplifts.len();
        let costs = &costs_u64[..n];
        let costs_f: Vec<f64> = costs.iter().map(|&c| c as f64).collect();

        let ks = budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &uplifts,
            costs,
            budget,
        })?;
        let fr = fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &uplifts,
            costs: &costs_f,
            budget: budget as f64,
        })?;
        prop_assert!(ks.total_cost <= budget);
        prop_assert!(fr.expected_uplift + 1e-11 >= ks.total_uplift);

        // Permutation invariance for both knapsack and fractional LP.
        let mut pairs: Vec<(f64, u64)> = uplifts.iter().copied().zip(costs.iter().copied()).collect();
        shuffle_with_seed(&mut pairs, seed);
        let (u_p, c_p): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        let cf_p: Vec<f64> = c_p.iter().map(|&c| c as f64).collect();
        let ks_p = budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &u_p,
            costs: &c_p,
            budget,
        })?;
        let fr_p = fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &u_p,
            costs: &cf_p,
            budget: budget as f64,
        })?;
        close(ks_p.total_uplift, ks.total_uplift, 1e-11, 1e-11)?;
        close(fr_p.expected_uplift, fr.expected_uplift, 1e-11, 1e-11)?;

        // Unit scaling for uplifts (* ku) and costs/budget (* kc).
        let u_s: Vec<f64> = uplifts.iter().map(|&u| u * ku).collect();
        let c_si: Vec<u64> = costs.iter().map(|&c| c * kc_int).collect();
        let cf_s: Vec<f64> = costs_f.iter().map(|&c| c * kc_flt).collect();
        let ks_s = budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &u_s,
            costs: &c_si,
            budget: budget * kc_int,
        })?;
        let fr_s = fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &u_s,
            costs: &cf_s,
            budget: (budget as f64) * kc_flt,
        })?;
        close(ks_s.total_uplift, ks.total_uplift * ku, 1e-10, 1e-10)?;
        close(fr_s.expected_uplift, fr.expected_uplift * ku, 1e-10, 1e-10)?;

        // 24c Policy OPE: permutation invariance, scaling, and DR/DM shift equivariance.
        let obs: Vec<OpeObservation> = (0..n)
            .map(|i| {
                let a_log = i % 2;
                let a_pol = (i + 1) % 3 % 2;
                let y_log = 10.0 + uplifts[i];
                let y_pol = if a_pol == a_log { y_log } else { 12.0 + 0.5 * uplifts[i] };
                OpeObservation {
                    logged_action: a_log,
                    policy_action: a_pol,
                    propensity: if a_log == 0 { 0.4 } else { 0.6 },
                    outcome: y_log + 0.3 * (i as f64),
                    predicted_logged_outcome: Some(y_log),
                    predicted_policy_outcome: Some(y_pol),
                }
            })
            .collect();
        let ope_base = evaluate_policy_ope(&PolicyOpeInput {
            observations: &obs,
            confidence_level: Some(0.95),
        })?;
        let mut obs_p = obs.clone();
        shuffle_with_seed(&mut obs_p, seed.rotate_left(7));
        let ope_p = evaluate_policy_ope(&PolicyOpeInput {
            observations: &obs_p,
            confidence_level: Some(0.95),
        })?;
        close(ope_p.ips_value.unwrap(), ope_base.ips_value.unwrap(), 1e-12, 1e-12)?;
        close(ope_p.dm_value.unwrap(), ope_base.dm_value.unwrap(), 1e-12, 1e-12)?;
        close(ope_p.dr_value.unwrap(), ope_base.dr_value.unwrap(), 1e-12, 1e-12)?;

        let obs_aff: Vec<OpeObservation> = obs
            .iter()
            .map(|o| OpeObservation {
                outcome: o.outcome * ku + c_ope,
                predicted_logged_outcome: o.predicted_logged_outcome.map(|v| v * ku + c_ope),
                predicted_policy_outcome: o.predicted_policy_outcome.map(|v| v * ku + c_ope),
                ..*o
            })
            .collect();
        let ope_aff = evaluate_policy_ope(&PolicyOpeInput {
            observations: &obs_aff,
            confidence_level: Some(0.95),
        })?;
        close(ope_aff.dm_value.unwrap(), ope_base.dm_value.unwrap() * ku + c_ope, 1e-10, 1e-10)?;
        close(ope_aff.dr_value.unwrap(), ope_base.dr_value.unwrap() * ku + c_ope, 1e-10, 1e-10)?;
    }

    // 26a & 26b: geo_experiment::{synthetic_control, augmented_synthetic_control}
    #[test]
    fn prop_26_scm_ascm_invariants(
        noise in prop::collection::vec(-0.5f64..0.5, 48),
        ridge_lam in 0.5f64..25.0,
        k in 0.05f64..50.0,
        c in -200.0f64..200.0,
        seed in any::<u64>(),
    ) {
        // 4 distinct donors, 8 pre periods, 4 post periods (unique interior/face optimum).
        let t_pre = 8usize;
        let t_post = 4usize;
        let t_tot = t_pre + t_post;
        let donors: Vec<Vec<f64>> = (0..4usize)
            .map(|j| {
                (0..t_tot)
                    .map(|t| {
                        let base = 10.0 + (j as f64) * 3.0 + (t as f64) * (0.5 + 0.4 * (j as f64));
                        let wave = ((t + j) as f64).sin() * (1.5 + 0.5 * (j as f64));
                        base + wave + noise[j * t_tot + t]
                    })
                    .collect()
            })
            .collect();
        let true_w = [0.2, 0.5, 0.3, 0.0];
        let y1: Vec<f64> = (0..t_tot)
            .map(|t| {
                let cf: f64 = (0..4).map(|j| true_w[j] * donors[j][t]).sum();
                cf + 0.6 + if t >= t_pre { 3.0 } else { 0.0 }
            })
            .collect();
        let x0_pre: Vec<&[f64]> = donors.iter().map(|d| &d[..t_pre]).collect();
        let y0_post: Vec<&[f64]> = donors.iter().map(|d| &d[t_pre..]).collect();

        let scm = synthetic_control(&SyntheticControlInput {
            treated_pre: &y1[..t_pre],
            donors_pre: &x0_pre,
            predictor_weights: None,
            treated_post: &y1[t_pre..],
            donors_post: &y0_post,
        })?;
        let ascm = augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &y1[..t_pre],
            donors_pre: &x0_pre,
            treated_post: &y1[t_pre..],
            donors_post: &y0_post,
            ridge_lambda: ridge_lam,
        })?;
        close(scm.weights.iter().sum(), 1.0, 1e-12, 1e-12)?;
        close(ascm.augmented_weights.iter().sum(), 1.0, 1e-11, 1e-11)?;
        prop_assert!(ascm.pre_l2_augmented <= ascm.pre_l2_scm + 1e-11);

        // Donor permutation invariance.
        let mut order: Vec<usize> = (0..4).collect();
        shuffle_with_seed(&mut order, seed);
        let x0_p: Vec<&[f64]> = order.iter().map(|&j| &donors[j][..t_pre]).collect();
        let y0_p: Vec<&[f64]> = order.iter().map(|&j| &donors[j][t_pre..]).collect();
        let scm_p = synthetic_control(&SyntheticControlInput {
            treated_pre: &y1[..t_pre],
            donors_pre: &x0_p,
            predictor_weights: None,
            treated_post: &y1[t_pre..],
            donors_post: &y0_p,
        })?;
        let ascm_p = augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &y1[..t_pre],
            donors_pre: &x0_p,
            treated_post: &y1[t_pre..],
            donors_post: &y0_p,
            ridge_lambda: ridge_lam,
        })?;
        close(scm_p.average_effect, scm.average_effect, 1e-9, 1e-9)?;
        close(ascm_p.average_effect, ascm.average_effect, 1e-9, 1e-9)?;

        // Affine outcome units (y -> k*y + c, ridge_lambda * k^2): weights invariant, effects scale by k.
        let y1_a: Vec<f64> = y1.iter().map(|&v| k * v + c).collect();
        let donors_a: Vec<Vec<f64>> = donors
            .iter()
            .map(|d| d.iter().map(|&v| k * v + c).collect())
            .collect();
        let x0_a: Vec<&[f64]> = donors_a.iter().map(|d| &d[..t_pre]).collect();
        let y0_a: Vec<&[f64]> = donors_a.iter().map(|d| &d[t_pre..]).collect();
        let scm_a = synthetic_control(&SyntheticControlInput {
            treated_pre: &y1_a[..t_pre],
            donors_pre: &x0_a,
            predictor_weights: None,
            treated_post: &y1_a[t_pre..],
            donors_post: &y0_a,
        })?;
        let ascm_a = augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &y1_a[..t_pre],
            donors_pre: &x0_a,
            treated_post: &y1_a[t_pre..],
            donors_post: &y0_a,
            ridge_lambda: ridge_lam * k * k,
        })?;
        close(scm_a.average_effect, scm.average_effect * k, 1e-8, 1e-8)?;
        close(ascm_a.average_effect, ascm.average_effect * k, 1e-8, 1e-8)?;
    }

    // 28a & 28b: stockout::{stockout_diversion, fit_availability_mnl}
    #[test]
    fn prop_28ab_stockout_invariants(
        n_full in 100.0f64..500.0,
        n_out in 100.0f64..500.0,
        k1 in 0.1f64..50.0,
        k2 in 0.1f64..50.0,
        rep in 2.0f64..8.0,
        seed in any::<u64>(),
    ) {
        let f_a = 0.25 * n_full;
        let f_b = 0.20 * n_full;
        let o_b = 0.30 * n_out;
        let d_base = stockout_diversion(&StockoutDiversionInput {
            full_focal_sales: f_a,
            full_substitute_sales: f_b,
            full_visits: n_full,
            outage_substitute_sales: o_b,
            outage_visits: n_out,
        })?;
        let d_sc = stockout_diversion(&StockoutDiversionInput {
            full_focal_sales: f_a * k1,
            full_substitute_sales: f_b * k1,
            full_visits: n_full * k1,
            outage_substitute_sales: o_b * k2,
            outage_visits: n_out * k2,
        })?;
        close(d_sc.diversion_ratio, d_base.diversion_ratio, 1e-12, 1e-12)?;
        close(d_sc.full_focal_share, d_base.full_focal_share, 1e-12, 1e-12)?;

        let regimes = vec![
            AvailabilityRegime { available: vec![true, true], sales: vec![f_a, f_b], outside_sales: n_full - f_a - f_b },
            AvailabilityRegime { available: vec![false, true], sales: vec![0.0, o_b], outside_sales: n_out - o_b },
            AvailabilityRegime { available: vec![true, false], sales: vec![0.32 * n_out, 0.0], outside_sales: 0.68 * n_out },
        ];
        let fit = fit_availability_mnl(&regimes)?;
        let mut perm_reg = regimes.clone();
        shuffle_with_seed(&mut perm_reg, seed);
        let fit_p = fit_availability_mnl(&perm_reg)?;
        for (a, b) in fit_p.utilities.iter().zip(&fit.utilities) {
            close(*a, *b, 1e-11, 1e-11)?;
        }
        let scaled_reg: Vec<AvailabilityRegime> = regimes
            .iter()
            .map(|r| AvailabilityRegime {
                available: r.available.clone(),
                sales: r.sales.iter().map(|&s| s * rep).collect(),
                outside_sales: r.outside_sales * rep,
            })
            .collect();
        let fit_s = fit_availability_mnl(&scaled_reg)?;
        for (a, b) in fit_s.utilities.iter().zip(&fit.utilities) {
            close(*a, *b, 1e-10, 1e-10)?;
        }
        close(fit_s.log_likelihood, fit.log_likelihood * rep, 1e-10, 1e-10)?;
        for (a, b) in fit_s.standard_errors.iter().zip(&fit.standard_errors) {
            close(*a, *b / rep.sqrt(), 1e-10, 1e-10)?;
        }
    }

    // 29: experiment::{optimal_normal_mixture_rho, msprt_*, normal_mixture_cs, bounded_cs}
    #[test]
    fn prop_29_sequential_ab_invariants(
        ctrl in prop::collection::vec(-20.0f64..20.0, 8..30),
        diff in prop::collection::vec(-5.0f64..6.0, 30),
        var in 0.5f64..10.0,
        mix_var in 0.2f64..5.0,
        alpha in 0.01f64..0.2,
        k in 0.05f64..50.0,
        c in -200.0f64..200.0,
    ) {
        let n = ctrl.len();
        let trt: Vec<f64> = ctrl.iter().zip(&diff[..n]).map(|(&x, &d)| x + d).collect();
        let obs = &diff[..n];

        let m1 = msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: obs,
            null_mean: 0.0,
            variance: var,
            mixing_variance: mix_var,
            alpha,
        })?;
        let m2 = msprt_two_sample_trajectory(&MsprtTwoSampleInput {
            control: &ctrl,
            treatment: &trt,
            null_diff: 0.0,
            variance: var,
            mixing_variance: mix_var,
            alpha,
        })?;
        // Monotonicity of always-valid running p-values and intersected confidence bounds.
        for w in m1.steps.windows(2) {
            prop_assert!(w[1].running_p_value <= w[0].running_p_value + 1e-15);
            prop_assert!(w[1].running_ci_lower >= w[0].running_ci_lower - 1e-12);
            prop_assert!(w[1].running_ci_upper <= w[0].running_ci_upper + 1e-12);
        }
        // Single-step consistency with trajectory final step.
        let step_n = msprt_normal_step(&MsprtNormalStepInput {
            sample_mean: m1.steps[n - 1].sample_mean,
            sample_size: n,
            null_mean: 0.0,
            variance: var,
            mixing_variance: mix_var,
            alpha,
        })?;
        close(step_n.log_likelihood_ratio, m1.steps[n - 1].log_likelihood_ratio, 1e-12, 1e-12)?;

        // Affine unit transformation: x -> k*x + c, null -> k*0 + c, var * k^2, mix_var * k^2.
        let obs_aff: Vec<f64> = obs.iter().map(|&x| k * x + c).collect();
        let m1_aff = msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: &obs_aff,
            null_mean: c,
            variance: var * k * k,
            mixing_variance: mix_var * k * k,
            alpha,
        })?;
        close(m1_aff.final_p_value, m1.final_p_value, 1e-11, 1e-11)?;
        close(m1_aff.final_ci_lower, m1.final_ci_lower * k + c, 1e-10, 1e-10)?;
        close(m1_aff.final_ci_upper, m1.final_ci_upper * k + c, 1e-10, 1e-10)?;

        let ctrl_aff: Vec<f64> = ctrl.iter().map(|&x| k * x + c).collect();
        let trt_aff: Vec<f64> = trt.iter().map(|&x| k * x + c).collect();
        let m2_aff = msprt_two_sample_trajectory(&MsprtTwoSampleInput {
            control: &ctrl_aff,
            treatment: &trt_aff,
            null_diff: 0.0,
            variance: var * k * k,
            mixing_variance: mix_var * k * k,
            alpha,
        })?;
        close(m2_aff.final_p_value, m2.final_p_value, 1e-11, 1e-11)?;

        // Howard normal-mixture & bounded confidence sequences: rho scales by k^2, half-width scales by k.
        let v_opt = (n as f64) * var;
        let rho = optimal_normal_mixture_rho(&OptimalRhoInput {
            target_variance_time: v_opt,
            alpha,
        })?;
        let rho_s = optimal_normal_mixture_rho(&OptimalRhoInput {
            target_variance_time: v_opt * k * k,
            alpha,
        })?;
        close(rho_s, rho * k * k, 1e-11, 1e-11)?;

        let cs = normal_mixture_confidence_sequence(&NormalMixtureCsInput {
            observations: obs,
            sub_gaussian_scale: var.sqrt(),
            rho,
            alpha,
        })?;
        let cs_aff = normal_mixture_confidence_sequence(&NormalMixtureCsInput {
            observations: &obs_aff,
            sub_gaussian_scale: var.sqrt() * k,
            rho: rho_s,
            alpha,
        })?;
        close(cs_aff.final_ci_lower, cs.final_ci_lower * k + c, 1e-10, 1e-10)?;
        close(cs_aff.final_ci_upper, cs.final_ci_upper * k + c, 1e-10, 1e-10)?;

        let b_obs: Vec<f64> = obs.iter().map(|&x| (x + 10.0).clamp(0.0, 20.0)).collect();
        let b_aff: Vec<f64> = b_obs.iter().map(|&x| k * x + c).collect();
        let bcs = bounded_confidence_sequence(&BoundedCsInput {
            observations: &b_obs,
            lower_bound: 0.0,
            upper_bound: 20.0,
            rho,
            alpha,
        })?;
        let bcs_aff = bounded_confidence_sequence(&BoundedCsInput {
            observations: &b_aff,
            lower_bound: c,
            upper_bound: 20.0 * k + c,
            rho: rho_s,
            alpha,
        })?;
        close(bcs_aff.final_ci_lower, bcs.final_ci_lower * k + c, 1e-10, 1e-10)?;
        close(bcs_aff.final_ci_upper, bcs.final_ci_upper * k + c, 1e-10, 1e-10)?;
    }

    // 30: forecast_accuracy::{forecast_accuracy, rolling_seasonal_naive_comparison}
    #[test]
    fn prop_30_forecast_accuracy_invariants(
        actual in prop::collection::vec(10.0f64..200.0, 6..20),
        err in prop::collection::vec(-15.0f64..15.0, 20),
        in_sample in prop::collection::vec(10.0f64..200.0, 12),
        k in 0.05f64..50.0,
        seed in any::<u64>(),
    ) {
        let n = actual.len();
        let forecast: Vec<f64> = actual.iter().zip(&err[..n]).map(|(&a, &e)| a + e).collect();
        // Ensure non-zero seasonal difference in in_sample so MASE/RMSSE/MdASE are defined.
        let ins: Vec<f64> = in_sample.iter().enumerate().map(|(i, &v)| v + 3.0 * (i as f64)).collect();

        let base = forecast_accuracy(&ForecastAccuracyInput {
            actual: &actual,
            forecast: &forecast,
            in_sample: Some(&ins),
            seasonal_period: 4,
        })?;
        prop_assert!(base.rmse + 1e-12 >= base.mae && base.mae >= 0.0);

        // Aligned pair permutation invariance.
        let mut pairs: Vec<(f64, f64)> = actual.iter().copied().zip(forecast.iter().copied()).collect();
        shuffle_with_seed(&mut pairs, seed);
        let (a_p, f_p): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        let perm = forecast_accuracy(&ForecastAccuracyInput {
            actual: &a_p,
            forecast: &f_p,
            in_sample: Some(&ins),
            seasonal_period: 4,
        })?;
        close(perm.mae, base.mae, 1e-12, 1e-12)?;
        close(perm.rmse, base.rmse, 1e-12, 1e-12)?;
        close(perm.mdae, base.mdae, 1e-12, 1e-12)?;
        close(perm.mape.unwrap(), base.mape.unwrap(), 1e-12, 1e-12)?;
        close(perm.mase.unwrap(), base.mase.unwrap(), 1e-12, 1e-12)?;

        // Unit scaling (* k): MAE/RMSE scale by k, MSE by k^2, MAPE/MASE/RMSSE invariant.
        let a_s: Vec<f64> = actual.iter().map(|&v| v * k).collect();
        let f_s: Vec<f64> = forecast.iter().map(|&v| v * k).collect();
        let ins_s: Vec<f64> = ins.iter().map(|&v| v * k).collect();
        let scaled = forecast_accuracy(&ForecastAccuracyInput {
            actual: &a_s,
            forecast: &f_s,
            in_sample: Some(&ins_s),
            seasonal_period: 4,
        })?;
        close(scaled.mae, base.mae * k, 1e-11, 1e-11)?;
        close(scaled.rmse, base.rmse * k, 1e-11, 1e-11)?;
        close(scaled.mse, base.mse * k * k, 1e-11, 1e-11)?;
        close(scaled.mape.unwrap(), base.mape.unwrap(), 1e-11, 1e-11)?;
        close(scaled.mase.unwrap(), base.mase.unwrap(), 1e-11, 1e-11)?;
        close(scaled.rmsse.unwrap(), base.rmsse.unwrap(), 1e-11, 1e-11)?;

        // Rolling seasonal-naive comparison: dimensionless relative metrics invariant under scaling * k.
        let mut full_series = ins.clone();
        full_series.extend_from_slice(&actual);
        let full_s: Vec<f64> = full_series.iter().map(|&v| v * k).collect();
        let roll = rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &full_series,
            model_forecasts: &forecast,
            initial_window: ins.len(),
            horizon: 1,
            seasonal_period: 4,
        })?;
        let roll_s = rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &full_s,
            model_forecasts: &f_s,
            initial_window: ins.len(),
            horizon: 1,
            seasonal_period: 4,
        })?;
        close(roll_s.percent_better, roll.percent_better, 1e-12, 1e-12)?;
        if let (Some(r1), Some(r2)) = (roll.rel_mae, roll_s.rel_mae) {
            close(r2, r1, 1e-11, 1e-11)?;
        }
    }

    // 31: tracking::{randomized_response_prevalence, randomized_response_power}
    #[test]
    fn prop_31_randomized_response_invariants(
        total in 20usize..500,
        yes_frac in 0.05f64..0.95,
        rep in 2usize..6,
        design_idx in 0usize..4,
        conf in 0.8f64..0.99,
    ) {
        let yes = ((total as f64) * yes_frac).round().clamp(0.0, total as f64) as usize;
        let design = match design_idx {
            0 => RandomizedResponseDesign::Mirrored { p: 0.75 },
            1 => RandomizedResponseDesign::Forced { p_forced_yes: 0.15, p_forced_no: 0.15 },
            2 => RandomizedResponseDesign::Disguised { p: 0.70 },
            _ => RandomizedResponseDesign::UnrelatedQuestion { p_sensitive: 0.75, p_unrelated_yes: 0.50 },
        };
        let base = randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: yes,
            total_count: total,
            design,
            confidence_level: conf,
        })?;
        prop_assert!(base.prevalence_mle >= 0.0 && base.prevalence_mle <= 1.0);
        prop_assert!(base.unconstrained_ci_lower < base.unconstrained_ci_upper);
        match (base.ci_lower, base.ci_upper) {
            (Some(lo), Some(hi)) => prop_assert!(lo >= 0.0 && lo < hi && hi <= 1.0),
            (None, None) => prop_assert!(
                base.unconstrained_ci_upper <= 0.0 || base.unconstrained_ci_lower >= 1.0
            ),
            other => prop_assert!(false, "asymmetric CI: {other:?}"),
        }

        // Count-unit replication (* rep): point estimates invariant, SE scales by 1 / sqrt(rep).
        let rep_res = randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: yes * rep,
            total_count: total * rep,
            design,
            confidence_level: conf,
        })?;
        close(rep_res.prevalence_unconstrained, base.prevalence_unconstrained, 1e-12, 1e-12)?;
        close(rep_res.prevalence_mle, base.prevalence_mle, 1e-12, 1e-12)?;
        close(rep_res.standard_error, base.standard_error / (rep as f64).sqrt(), 1e-12, 1e-12)?;

        // Power monotonicity in sample size n.
        let p_small = randomized_response_power(&RandomizedResponsePowerInput {
            design,
            sample_size: total,
            null_prevalence: 0.20,
            alt_prevalence: 0.35,
            alpha: 0.05,
        })?;
        let p_large = randomized_response_power(&RandomizedResponsePowerInput {
            design,
            sample_size: total * rep,
            null_prevalence: 0.20,
            alt_prevalence: 0.35,
            alpha: 0.05,
        })?;
        prop_assert!((0.0..=1.0).contains(&p_small) && (0.0..=1.0).contains(&p_large));
        prop_assert!(p_large + 1e-12 >= p_small);
    }

    // Extreme values: no panic and finite main results, for at least one function of each method
    #[test]
    fn prop_19_31_adversarial_no_panic_no_nan(
        xs in prop::collection::vec(adversarial_f64(), 0..6),
        ys in prop::collection::vec(adversarial_f64(), 0..6),
        scalar in adversarial_f64(),
    ) {
        if let Ok(r) = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&xs],
            quantities: &[&ys],
        }) {
            prop_assert!(r.intercepts.iter().all(|v| v.is_finite()));
        }
        if let Ok(r) = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &xs,
            slopes: &ys,
            marginal_costs: &xs,
            ownership: &ys,
        }) {
            prop_assert!(r.prices.iter().all(|v| v.is_finite()));
        }
        let won: Vec<bool> = (0..xs.len()).map(|i| i % 2 == 0).collect();
        if let Ok(r) = fit_bid_response(&BidResponseFitInput {
            prices: &xs,
            covariates: &[&ys],
            won: &won,
        }) {
            prop_assert!(r.intercept.is_finite() && r.price_slope.is_finite());
        }
        let tasks = vec![ChoiceTask {
            alternatives: xs
                .iter()
                .zip(&ys)
                .map(|(&f, &c)| ChoiceAlternative { features: vec![f], chosen_count: c })
                .collect(),
        }];
        if let Ok(r) = fit_conditional_logit(&tasks) {
            prop_assert!(r.log_likelihood.is_finite());
        }
        let tiers: Vec<TierSpec> = xs
            .iter()
            .zip(&ys)
            .map(|(&u, &p)| TierSpec { utility: u, price: p, unit_cost: scalar })
            .collect();
        if let Ok(r) = evaluate_price_tiers(&PriceTiersInput {
            tiers: &tiers,
            outside_utility: Some(scalar),
        }) {
            prop_assert!(r.expected_revenue.is_finite() && r.expected_contribution.is_finite());
        }
        if let Ok(r) = optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &xs,
            unit_margins: &ys,
            outside_weight: scalar,
            capacity: 2,
        }) {
            prop_assert!(r.expected_profit.is_finite() && r.outside_share.is_finite());
        }
        let int_costs: Vec<u64> = (0..xs.len()).map(|i| (i as u64) + 1).collect();
        if let Ok(r) = budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &xs,
            costs: &int_costs,
            budget: 5,
        }) {
            prop_assert!(r.total_uplift.is_finite());
        }
        if let Ok(r) = fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &xs,
            costs: &ys,
            budget: scalar,
        }) {
            prop_assert!(r.expected_uplift.is_finite() && r.expected_cost.is_finite());
        }
        let ope_obs: Vec<OpeObservation> = xs
            .iter()
            .zip(&ys)
            .enumerate()
            .map(|(i, (&y, &p))| OpeObservation {
                logged_action: i % 2,
                policy_action: (i + 1) % 2,
                propensity: p,
                outcome: y,
                predicted_logged_outcome: Some(scalar),
                predicted_policy_outcome: Some(scalar),
            })
            .collect();
        if let Ok(r) = evaluate_policy_ope(&PolicyOpeInput {
            observations: &ope_obs,
            confidence_level: Some(scalar),
        }) {
            prop_assert!(r.ips_value.is_none_or(f64::is_finite));
        }
        if let Ok(r) = synthetic_control(&SyntheticControlInput {
            treated_pre: &xs,
            donors_pre: &[&ys],
            predictor_weights: None,
            treated_post: &xs,
            donors_post: &[&ys],
        }) {
            prop_assert!(r.average_effect.is_finite());
        }
        if let Ok(r) = augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &xs,
            donors_pre: &[&ys],
            treated_post: &xs,
            donors_post: &[&ys],
            ridge_lambda: scalar,
        }) {
            prop_assert!(r.average_effect.is_finite());
        }
        if let Ok(r) = synthetic_did(&SdidInput {
            control_outcomes: &[&xs],
            treated_outcomes: &[&ys],
            pre_periods: 2,
        }) {
            prop_assert!(r.estimate.is_finite());
        }
        if let Ok(r) = stockout_diversion(&StockoutDiversionInput {
            full_focal_sales: scalar,
            full_substitute_sales: xs.first().copied().unwrap_or(0.0),
            full_visits: ys.first().copied().unwrap_or(0.0),
            outage_substitute_sales: 1.0,
            outage_visits: 2.0,
        }) {
            prop_assert!(r.diversion_ratio.is_finite());
        }
        let regs = vec![AvailabilityRegime {
            available: vec![true; xs.len()],
            sales: xs.clone(),
            outside_sales: scalar,
        }];
        if let Ok(r) = fit_availability_mnl(&regs) {
            prop_assert!(r.log_likelihood.is_finite());
        }
        if let Ok(r) = forecast_accuracy(&ForecastAccuracyInput {
            actual: &xs,
            forecast: &ys,
            in_sample: None,
            seasonal_period: 1,
        }) {
            prop_assert!(r.mae.is_finite() && r.rmse.is_finite());
        }
        if let Ok(r) = rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &xs,
            model_forecasts: &ys,
            initial_window: 2,
            horizon: 1,
            seasonal_period: 1,
        }) {
            prop_assert!(r.percent_better.is_finite());
        }
        if let Ok(r) = msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: &xs,
            null_mean: scalar,
            variance: 1.0,
            mixing_variance: 0.5,
            alpha: 0.05,
        }) {
            prop_assert!(r.final_p_value.is_finite() && r.final_ci_lower.is_finite());
        }
        if let Ok(r) = normal_mixture_confidence_sequence(&NormalMixtureCsInput {
            observations: &xs,
            sub_gaussian_scale: 1.0,
            rho: scalar,
            alpha: 0.05,
        }) {
            prop_assert!(r.final_mean.is_finite() && r.final_ci_lower.is_finite());
        }
        if let Ok(r) = bounded_confidence_sequence(&BoundedCsInput {
            observations: &xs,
            lower_bound: scalar,
            upper_bound: scalar + 1.0,
            rho: 1.0,
            alpha: 0.05,
        }) {
            prop_assert!(r.final_mean.is_finite() && r.final_ci_lower.is_finite());
        }
        if let Ok(r) = randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: xs.len(),
            total_count: xs.len() + ys.len(),
            design: RandomizedResponseDesign::Mirrored { p: scalar },
            confidence_level: 0.95,
        }) {
            prop_assert!(r.prevalence_mle.is_finite() && r.standard_error.is_finite());
        }
    }
}

// Fewer cases (32) for the iterative fits 27 and 28c, to keep the run short.
proptest! {
    #![proptest_config(config(CASES / 32))]

    // 27: geo_experiment::{synthetic_did, sdid_weighted_contrast}
    #[test]
    fn prop_27_sdid_invariants(
        noise in prop::collection::vec(-1.5f64..1.5, 56),
        unit_shifts in prop::collection::vec(-50.0f64..50.0, 7),
        k in 0.05f64..50.0,
        seed in any::<u64>(),
    ) {
        // 5 control units + 2 treated units, 5 pre periods + 3 post periods = 8 periods.
        let t_pre = 5usize;
        let t_tot = 8usize;
        let co: Vec<Vec<f64>> = (0..5usize)
            .map(|i| {
                (0..t_tot)
                    .map(|t| 15.0 + (i as f64) * 2.0 + (t as f64) * 0.7 + noise[i * t_tot + t])
                    .collect()
            })
            .collect();
        let tr: Vec<Vec<f64>> = (0..2usize)
            .map(|i| {
                (0..t_tot)
                    .map(|t| {
                        18.0 + (t as f64) * 0.7
                            + if t >= t_pre { 2.5 } else { 0.0 }
                            + noise[(5 + i) * t_tot + t]
                    })
                    .collect()
            })
            .collect();
        let co_refs: Vec<&[f64]> = co.iter().map(Vec::as_slice).collect();
        let tr_refs: Vec<&[f64]> = tr.iter().map(Vec::as_slice).collect();

        let base = synthetic_did(&SdidInput {
            control_outcomes: &co_refs,
            treated_outcomes: &tr_refs,
            pre_periods: t_pre,
        })?;
        close(base.unit_weights.iter().sum(), 1.0, 1e-12, 1e-12)?;
        close(base.time_weights.iter().sum(), 1.0, 1e-12, 1e-12)?;
        let contrast = sdid_weighted_contrast(&SdidContrastInput {
            control_outcomes: &co_refs,
            treated_outcomes: &tr_refs,
            pre_periods: t_pre,
            unit_weights: &base.unit_weights,
            time_weights: &base.time_weights,
        })?;
        close(contrast, base.estimate, 1e-12, 1e-12)?;

        // Control and treated unit permutation invariance.
        let mut co_ord: Vec<usize> = (0..5).collect();
        let mut tr_ord: Vec<usize> = (0..2).collect();
        shuffle_with_seed(&mut co_ord, seed);
        shuffle_with_seed(&mut tr_ord, seed.rotate_left(13));
        let co_p: Vec<&[f64]> = co_ord.iter().map(|&i| co[i].as_slice()).collect();
        let tr_p: Vec<&[f64]> = tr_ord.iter().map(|&i| tr[i].as_slice()).collect();
        let perm = synthetic_did(&SdidInput {
            control_outcomes: &co_p,
            treated_outcomes: &tr_p,
            pre_periods: t_pre,
        })?;
        close(perm.estimate, base.estimate, 1e-10, 1e-10)?;
        close(perm.sigma_hat, base.sigma_hat, 1e-11, 1e-11)?;

        // Scale (* k) + arbitrary per-unit fixed-effect shifts (+ unit_shifts[i]):
        // weights & time_weights invariant, estimate & sigma_hat scale by k.
        let co_a: Vec<Vec<f64>> = co
            .iter()
            .enumerate()
            .map(|(i, row)| row.iter().map(|&v| k * v + unit_shifts[i]).collect())
            .collect();
        let tr_a: Vec<Vec<f64>> = tr
            .iter()
            .enumerate()
            .map(|(i, row)| row.iter().map(|&v| k * v + unit_shifts[5 + i]).collect())
            .collect();
        let co_ar: Vec<&[f64]> = co_a.iter().map(Vec::as_slice).collect();
        let tr_ar: Vec<&[f64]> = tr_a.iter().map(Vec::as_slice).collect();
        let aff = synthetic_did(&SdidInput {
            control_outcomes: &co_ar,
            treated_outcomes: &tr_ar,
            pre_periods: t_pre,
        })?;
        close(aff.estimate, base.estimate * k, 1e-9, 1e-9)?;
        close(aff.sigma_hat, base.sigma_hat * k, 1e-10, 1e-10)?;
        for (a, b) in aff.unit_weights.iter().zip(&base.unit_weights) {
            close(*a, *b, 1e-8, 1e-8)?;
        }
        for (a, b) in aff.time_weights.iter().zip(&base.time_weights) {
            close(*a, *b, 1e-8, 1e-8)?;
        }
    }

    // 28c: stockout::fit_latent_stockout
    #[test]
    fn prop_28c_stockout_latent_invariants(
        y_a_full in 4usize..9,
        y_b_full in 4usize..8,
        y_b_out in 6usize..11,
        seed in any::<u64>(),
    ) {
        let periods = vec![
            LatentStockoutPeriod { arrivals: 25, focal_stock: 25, focal_sales: y_a_full, substitute_sales: y_b_full },
            LatentStockoutPeriod { arrivals: 25, focal_stock: 25, focal_sales: y_a_full + 1, substitute_sales: y_b_full },
            LatentStockoutPeriod { arrivals: 25, focal_stock: 4, focal_sales: 4, substitute_sales: y_b_full + 2 },
            LatentStockoutPeriod { arrivals: 20, focal_stock: 0, focal_sales: 0, substitute_sales: y_b_out },
        ];
        let base = fit_latent_stockout(&periods)?;
        close(
            base.focal_full_share + base.substitute_full_share + base.outside_full_share,
            1.0,
            1e-12,
            1e-12,
        )?;
        close(base.substitute_outage_share + base.outside_outage_share, 1.0, 1e-12, 1e-12)?;

        // Period permutation invariance.
        let mut perm_p = periods.clone();
        shuffle_with_seed(&mut perm_p, seed);
        let perm = fit_latent_stockout(&perm_p)?;
        close(perm.focal_full_share, base.focal_full_share, 1e-8, 1e-8)?;
        close(perm.substitute_full_share, base.substitute_full_share, 1e-8, 1e-8)?;
        close(perm.substitute_outage_share, base.substitute_outage_share, 1e-8, 1e-8)?;
        close(perm.log_likelihood, base.log_likelihood, 1e-10, 1e-10)?;
    }
}
