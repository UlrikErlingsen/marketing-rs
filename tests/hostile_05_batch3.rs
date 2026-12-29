// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Tests with extreme and invalid inputs, reordered rows, changed units and work limits.
//! The numbers 19 to 28 only order the methods:
//! - 19 multi-product linear cross-demand & Bertrand pricing
//! - 20 B2B logistic bid-response & optimal pricing
//! - 21-22 conditional logit, marginal WTP, Good/Better/Best price tiers
//! - 23 capacity-constrained MNL assortment optimization
//! - 24 budgeted uplift targeting (knapsack, fractional) & off-policy evaluation
//! - 26 synthetic control & ridge-augmented synthetic control
//! - 27 synthetic difference-in-differences
//! - 28 stockout diversion, availability MNL, and latent stockout EM

use std::time::Instant;

use marketing::ErrorKind;
use marketing::assortment::{
    AssortmentOptimizeInput, AssortmentProfitInput, mnl_assortment_profit, optimize_mnl_assortment,
};
use marketing::discrete_choice::{
    ChoiceAlternative, ChoiceTask, MarginalWtpInput, PriceTiersInput, TierSpec, WtpIndices,
    evaluate_price_tiers, fit_conditional_logit, marginal_wtp,
};
use marketing::geo_experiment::{
    AugmentedScmInput, SdidContrastInput, SdidInput, SyntheticControlInput,
    augmented_synthetic_control, sdid_weighted_contrast, synthetic_control, synthetic_did,
};
use marketing::pricing::{
    BertrandEquilibriumInput, BertrandImpliedCostsInput, BidGridInput, BidResponseFitInput,
    CrossDemandInput, OptimalBidInput, bertrand_implied_marginal_costs,
    bertrand_linear_equilibrium, evaluate_bid_grid, fit_bid_response, linear_cross_demand_fit,
    optimal_bid_price,
};
use marketing::stockout::{
    AvailabilityRegime, LatentStockoutPeriod, StockoutDiversionInput, fit_availability_mnl,
    fit_latent_stockout, stockout_diversion,
};
use marketing::targeting::{
    FractionalUpliftInput, OpeObservation, PolicyOpeInput, UpliftKnapsackInput,
    budgeted_uplift_knapsack, evaluate_policy_ope, fractional_uplift_allocation,
};

fn assert_clean_f64(v: f64, label: &str) {
    assert!(v.is_finite(), "{label} must be finite, got {v:?}");
    if v == 0.0 {
        assert!(
            v.is_sign_positive(),
            "{label} must not leak -0.0, got {v:?}"
        );
    }
}

#[test]
fn hostile_19_bertrand_portfolio() {
    // 1. Empty / too few / NaN / Inf / -0.0
    assert_eq!(
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &[],
            quantities: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&[1.0, 2.0]],
            quantities: &[&[5.0, 4.0]],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&[1.0, f64::NAN, 3.0]],
            quantities: &[&[5.0, 4.0, 3.0]],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &[],
            slopes: &[],
            marginal_costs: &[],
            ownership: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bertrand_implied_marginal_costs(&BertrandImpliedCostsInput {
            prices: &[],
            quantities: &[],
            slopes: &[],
            ownership: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // 2. Large offsets and cancelling giants in prices and quantities. First a base fit.
    let p_base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let q_base = [10.0, 8.2, 5.9, 4.1, 1.8, 0.0];
    let fit_base = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&p_base],
        quantities: &[&q_base],
    })
    .unwrap();

    // Large constant offset on prices and quantities -> slope and SE invariant. At 1e10 the range is below a billionth,
    // which is no spread, so there is no SE.
    for (offset, known) in [(1e9, true), (1e10, false)] {
        let shift = |v: &[f64]| -> Vec<f64> { v.iter().map(|&v| v + offset).collect() };
        let fit_shift = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&shift(&p_base)],
            quantities: &[&shift(&q_base)],
        })
        .unwrap();
        assert!(
            (fit_shift.slopes[0] - fit_base.slopes[0]).abs() < 1e-6,
            "offset slope mismatch: {} vs {}",
            fit_shift.slopes[0],
            fit_base.slopes[0]
        );
        assert_eq!(fit_shift.slope_standard_errors[0].is_some(), known);
        if let Some(se) = fit_shift.slope_standard_errors[0] {
            let base = fit_base.slope_standard_errors[0].unwrap();
            assert!((se - base).abs() < 1e-6, "offset SE: {se} vs {base}");
        }
    }

    // Cancelling giants in quantities: p = [0, 0, 1, 1, 2, 2] and
    // q = [1e40, -1e40, 1e20, -1e20, 3, 3]. p has mean 1 and centered values
    // [-1, -1, 0, 0, 1, 1]. q has mean 1, so the slope is 6 / 4 = 1.5 and the intercept -0.5.
    let p_cg = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let q_cg = [1e40, 1e20, 6.0, -1e40, -1e20, 0.0];
    let p_g = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0];
    let q_g = [1e40, -1e40, 1e20, -1e20, 3.0, 3.0];
    let fit_g = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&p_g],
        quantities: &[&q_g],
    })
    .unwrap();
    assert!(
        (fit_g.slopes[0] - 1.5).abs() < 1e-12,
        "cancelling giants slope expected 1.5, got {}",
        fit_g.slopes[0]
    );
    assert!(
        (fit_g.intercepts[0] - (-0.5)).abs() < 1e-12,
        "cancelling giants intercept expected -0.5, got {}",
        fit_g.intercepts[0]
    );

    // 3. Extreme scales (1e-200 and 1e200) in linear_cross_demand_fit & bertrand_*
    for &s in &[1e-200_f64, 1e200_f64] {
        let ps: Vec<f64> = p_base.iter().map(|&v| v * s).collect();
        let qs: Vec<f64> = q_base.iter().map(|&v| v * s).collect();
        let fit_s = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&ps],
            quantities: &[&qs],
        })
        .unwrap_or_else(|e| panic!("scale {s:e} fit failed: {e}"));
        assert!(
            (fit_s.slopes[0] - fit_base.slopes[0]).abs() < 1e-10,
            "scale {s:e} slope mismatch: {} vs {}",
            fit_s.slopes[0],
            fit_base.slopes[0]
        );
        assert!(
            ((fit_s.intercepts[0] / s) - fit_base.intercepts[0]).abs() < 1e-10,
            "scale {s:e} intercept mismatch"
        );
        assert!(
            (fit_s.r_squared[0] - fit_base.r_squared[0]).abs() < 1e-10,
            "scale {s:e} R^2 mismatch"
        );
    }

    // Extreme scale in Bertrand equilibrium (slopes scaled by 1e-200 and 1e200):
    // q_1 = 20*s - 2*s*p_1 + s*p_2, q_2 = 20*s + s*p_1 - 2*s*p_2, c = [4, 4] -> p* = [12, 12], q* = [8*s, 8*s]
    for &s in &[1e-200_f64, 1e200_f64] {
        let eq = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &[20.0 * s, 20.0 * s],
            slopes: &[-2.0 * s, s, s, -2.0 * s],
            marginal_costs: &[4.0, 4.0],
            ownership: &[1.0, 1.0, 1.0, 1.0],
        })
        .unwrap_or_else(|e| panic!("bertrand scale {s:e} failed: {e}"));
        assert!((eq.prices[0] - 12.0).abs() < 1e-10);
        assert!(((eq.quantities[0] / s) - 8.0).abs() < 1e-10);

        let imp = bertrand_implied_marginal_costs(&BertrandImpliedCostsInput {
            prices: &eq.prices,
            quantities: &eq.quantities,
            slopes: &[-2.0 * s, s, s, -2.0 * s],
            ownership: &[1.0, 1.0, 1.0, 1.0],
        })
        .unwrap_or_else(|e| panic!("implied costs scale {s:e} failed: {e}"));
        assert!((imp.marginal_costs[0] - 4.0).abs() < 1e-10);
    }

    // 4. A tiny negative equilibrium quantity is refused with NotIdentified, not set to 0.0.
    // q(p) = 1e-12 - 2e-12 * p, c = 10.0 -> p* = 5.25, q* = -9.5e-12.
    let neg_tiny = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
        intercepts: &[1e-12],
        slopes: &[-2e-12],
        marginal_costs: &[10.0],
        ownership: &[1.0],
    });
    assert_eq!(
        neg_tiny.unwrap_err().kind(),
        ErrorKind::NotIdentified,
        "tiny-scale negative equilibrium quantity must be refused with NotIdentified"
    );

    // 5. Shuffled row order invariance
    let perm = [4, 1, 5, 0, 3, 2];
    let p_shuf: Vec<f64> = perm.iter().map(|&i| p_base[i]).collect();
    let q_shuf: Vec<f64> = perm.iter().map(|&i| q_base[i]).collect();
    let fit_shuf = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&p_shuf],
        quantities: &[&q_shuf],
    })
    .unwrap();
    assert!((fit_shuf.slopes[0] - fit_base.slopes[0]).abs() < 1e-12);
    assert!((fit_shuf.intercepts[0] - fit_base.intercepts[0]).abs() < 1e-12);

    // 6. Work limit: m = 32, n = 25_000 -> n * m * m = 25_600_000 > MAX_PORTFOLIO_GRAM_OPS
    let col = vec![1.0_f64; 25_000];
    let p_big: Vec<&[f64]> = vec![&col[..]; 32];
    let q_big: Vec<&[f64]> = vec![&col[..]; 32];
    let t0 = Instant::now();
    let err = linear_cross_demand_fit(&CrossDemandInput {
        prices: &p_big,
        quantities: &q_big,
    })
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::WorkLimit);
    assert!(
        t0.elapsed().as_secs_f64() < 1.0,
        "portfolio work limit must fail promptly"
    );

    // p_cg and q_cg take no part in a check.
    let _ = (p_cg, q_cg);
}

#[test]
fn hostile_20_bid_response() {
    // 1. Empty / single-row / NaN / Inf / -0.0 / non-positive quantity / non-negative slope
    assert_eq!(
        fit_bid_response(&BidResponseFitInput {
            prices: &[],
            covariates: &[],
            won: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_bid_response(&BidResponseFitInput {
            prices: &[1.0],
            covariates: &[],
            won: &[true],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimal_bid_price(&OptimalBidInput {
            base_logit: f64::NAN,
            price_slope: -1.0,
            unit_cost: 0.0,
            quantity: 1.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert!(
        optimal_bid_price(&OptimalBidInput {
            base_logit: 0.0,
            price_slope: -1.0,
            unit_cost: -0.0,
            quantity: 1.0,
        })
        .unwrap()
        .price
            > 0.0
    );

    // 2. Huge base_logit in optimal_bid_price, where 1 - prob is far below one:
    // z = 1e20 - 1.0 => u = W_0(e^z) ≈ 1e20 - 46.0517, eta* = ln(u) ≈ 46.0517.
    // Exact prob = u / (1 + u) ≈ 1.0 - 1e-20, exact price_elasticity = 1.0 (for c = 0).
    let opt_huge = optimal_bid_price(&OptimalBidInput {
        base_logit: 1e20,
        price_slope: -1.0,
        unit_cost: 0.0,
        quantity: 1.0,
    })
    .unwrap();
    assert_clean_f64(opt_huge.price, "opt_huge.price");
    assert_clean_f64(opt_huge.win_probability, "opt_huge.win_probability");
    assert_clean_f64(opt_huge.price_elasticity, "opt_huge.price_elasticity");
    assert_clean_f64(
        opt_huge.expected_contribution,
        "opt_huge.expected_contribution",
    );
    assert!(
        (opt_huge.win_probability - 1.0).abs() < 1e-12,
        "huge base_logit win_probability should be ~1.0, got {}",
        opt_huge.win_probability
    );
    assert!(
        (opt_huge.price_elasticity - 1.0).abs() < 1e-10,
        "huge base_logit price_elasticity at c=0 should be 1.0, got {}",
        opt_huge.price_elasticity
    );

    // 3. Large cost offset and its effect on expected_contribution:
    // unit_cost = 1e15, k = 1.0, base_logit = 1e15 + 1.0 => z = 0.0 => u = W_0(1) = Omega ≈ 0.5671432904097838.
    // Optimal markup = (1 + u) / k, expected_contribution = u / k = 0.5671432904097838.
    let omega = 0.567_143_290_409_783_8_f64;
    let opt_cost = optimal_bid_price(&OptimalBidInput {
        base_logit: 1e15 + 1.0,
        price_slope: -1.0,
        unit_cost: 1e15,
        quantity: 1.0,
    })
    .unwrap();
    assert!(
        (opt_cost.expected_contribution - omega).abs() < 1e-12,
        "large cost expected_contribution should be {omega}, got {}",
        opt_cost.expected_contribution
    );
    assert!(
        (opt_cost.win_probability - omega / (1.0 + omega)).abs() < 1e-12,
        "large cost win_probability mismatch: {}",
        opt_cost.win_probability
    );

    // 4. evaluate_bid_grid cancellation of (1 - prob) at eta = 50.0:
    // base_logit = 51.0, k = 1.0, p = 1.0 => eta = 50.0 => 1 - rho = exp(-50) / (1 + exp(-50)) ≈ 1.928749847963918e-22.
    let grid = evaluate_bid_grid(&BidGridInput {
        base_logit: 51.0,
        price_slope: -1.0,
        unit_cost: 0.0,
        quantity: 1.0,
        candidate_prices: &[1.0],
    })
    .unwrap();
    let expected_elast = (-50.0_f64).exp() / (1.0 + (-50.0_f64).exp());
    assert!(
        grid[0].price_elasticity > 0.0
            && (grid[0].price_elasticity - expected_elast).abs() / expected_elast < 1e-12,
        "grid elasticity at eta=50 cancelled to {}, expected {expected_elast:e}",
        grid[0].price_elasticity
    );

    // 5. Extreme scale equivariance in optimal_bid_price (s = 1e-100, 1e100)
    let opt_ref = optimal_bid_price(&OptimalBidInput {
        base_logit: 3.0,
        price_slope: -0.5,
        unit_cost: 2.0,
        quantity: 10.0,
    })
    .unwrap();
    for &s in &[1e-100_f64, 1e100_f64] {
        let opt_s = optimal_bid_price(&OptimalBidInput {
            base_logit: 3.0,
            price_slope: -0.5 / s,
            unit_cost: 2.0 * s,
            quantity: 10.0,
        })
        .unwrap();
        assert!((opt_s.price / s - opt_ref.price).abs() / opt_ref.price < 1e-12);
        assert!((opt_s.win_probability - opt_ref.win_probability).abs() < 1e-12);
        assert!((opt_s.price_elasticity - opt_ref.price_elasticity).abs() < 1e-12);
        assert!(
            (opt_s.expected_contribution / s - opt_ref.expected_contribution).abs()
                / opt_ref.expected_contribution
                < 1e-12
        );
    }

    // 6. Shuffled quote order invariance
    let prices = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0];
    let won = [true, true, false, true, false, false, false, true];
    let fit1 = fit_bid_response(&BidResponseFitInput {
        prices: &prices,
        covariates: &[],
        won: &won,
    })
    .unwrap();
    let perm = [7, 2, 5, 0, 6, 3, 1, 4];
    let prices_s: Vec<f64> = perm.iter().map(|&i| prices[i]).collect();
    let won_s: Vec<bool> = perm.iter().map(|&i| won[i]).collect();
    let fit2 = fit_bid_response(&BidResponseFitInput {
        prices: &prices_s,
        covariates: &[],
        won: &won_s,
    })
    .unwrap();
    assert!((fit1.intercept - fit2.intercept).abs() < 1e-11);
    assert!((fit1.price_slope - fit2.price_slope).abs() < 1e-11);

    // 7. Work limits: too many quotes / too many grid points
    let big_p = vec![1.0_f64; 500_001];
    let big_w = vec![true; 500_001];
    let t0 = Instant::now();
    assert_eq!(
        fit_bid_response(&BidResponseFitInput {
            prices: &big_p,
            covariates: &[],
            won: &big_w,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert!(t0.elapsed().as_secs_f64() < 1.0);

    let big_grid = vec![1.0_f64; 1_000_001];
    let t1 = Instant::now();
    assert_eq!(
        evaluate_bid_grid(&BidGridInput {
            base_logit: 2.0,
            price_slope: -1.0,
            unit_cost: 0.5,
            quantity: 1.0,
            candidate_prices: &big_grid,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert!(t1.elapsed().as_secs_f64() < 1.0);
}

#[test]
fn hostile_21_22_discrete_choice_wtp_tiers() {
    // 1. Empty / invalid / NaN / -0.0
    assert_eq!(
        fit_conditional_logit(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_price_tiers(&PriceTiersInput {
            tiers: &[],
            outside_utility: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        marginal_wtp(&MarginalWtpInput {
            feature_coef: f64::NAN,
            price_coef: -1.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_clean_f64(
        marginal_wtp(&MarginalWtpInput {
            feature_coef: -0.0,
            price_coef: -1.0,
        })
        .unwrap(),
        "marginal_wtp(-0.0)",
    );

    let base_tasks = vec![
        ChoiceTask {
            alternatives: vec![
                ChoiceAlternative {
                    features: vec![0.0, 0.0],
                    chosen_count: 10.0,
                },
                ChoiceAlternative {
                    features: vec![1.0, 2.0],
                    chosen_count: 20.0,
                },
                ChoiceAlternative {
                    features: vec![2.0, 5.0],
                    chosen_count: 10.0,
                },
            ],
        },
        ChoiceTask {
            alternatives: vec![
                ChoiceAlternative {
                    features: vec![0.0, 0.0],
                    chosen_count: 15.0,
                },
                ChoiceAlternative {
                    features: vec![1.0, 3.0],
                    chosen_count: 10.0,
                },
                ChoiceAlternative {
                    features: vec![2.0, 2.5],
                    chosen_count: 25.0,
                },
            ],
        },
    ];
    let fit_base = fit_conditional_logit(&base_tasks).unwrap();

    // 2. A large constant feature offset within a task (+1e12) does not change the choice model
    let offset_tasks: Vec<ChoiceTask> = base_tasks
        .iter()
        .enumerate()
        .map(|(t_idx, task)| {
            let off0 = 1e12 + (t_idx as f64) * 5e11;
            let off1 = -2e12 + (t_idx as f64) * 3e11;
            ChoiceTask {
                alternatives: task
                    .alternatives
                    .iter()
                    .map(|a| ChoiceAlternative {
                        features: vec![a.features[0] + off0, a.features[1] + off1],
                        chosen_count: a.chosen_count,
                    })
                    .collect(),
            }
        })
        .collect();
    let fit_off = fit_conditional_logit(&offset_tasks)
        .unwrap_or_else(|e| panic!("within-task +1e12 offset failed: {e}"));
    for a in 0..2 {
        assert!(
            (fit_off.coefficients[a] - fit_base.coefficients[a]).abs() < 1e-8,
            "offset coef[{a}] mismatch: {} vs {}",
            fit_off.coefficients[a],
            fit_base.coefficients[a]
        );
        assert!(
            (fit_off.standard_errors[a] - fit_base.standard_errors[a]).abs() < 1e-8,
            "offset se[{a}] mismatch"
        );
    }

    // predict_shares also stays the same under the feature offset (+1e12)
    let sh_base = fit_base
        .predict_shares(&[&[0.0, 0.0], &[1.0, 2.0], &[2.0, 5.0]])
        .unwrap();
    let sh_off = fit_base
        .predict_shares(&[
            &[1e12, -2e12],
            &[1e12 + 1.0, -2e12 + 2.0],
            &[1e12 + 2.0, -2e12 + 5.0],
        ])
        .unwrap();
    for j in 0..3 {
        assert!(
            (sh_off[j] - sh_base[j]).abs() < 1e-10,
            "predict_shares offset mismatch[{j}]: {} vs {}",
            sh_off[j],
            sh_base[j]
        );
    }

    // 3. Extreme feature scales (1e-100 and 1e100) -> coefs scale by 1/s, covariance ~ s^-2 finite;
    // at 1e-200 the variance (~1e400) exceeds f64::MAX, so the fit is refused with OutOfRange.
    for &s in &[1e-100_f64, 1e100_f64] {
        let scaled_tasks: Vec<ChoiceTask> = base_tasks
            .iter()
            .map(|task| ChoiceTask {
                alternatives: task
                    .alternatives
                    .iter()
                    .map(|a| ChoiceAlternative {
                        features: vec![a.features[0] * s, a.features[1] * s],
                        chosen_count: a.chosen_count,
                    })
                    .collect(),
            })
            .collect();
        let fit_s = fit_conditional_logit(&scaled_tasks)
            .unwrap_or_else(|e| panic!("feature scale {s:e} failed: {e}"));
        for a in 0..2 {
            assert!(
                (fit_s.coefficients[a] * s - fit_base.coefficients[a]).abs() < 1e-9,
                "feature scale {s:e} coef[{a}] mismatch"
            );
        }
        let wtp_base = fit_base
            .marginal_wtp(WtpIndices {
                feature_index: 0,
                price_index: 1,
            })
            .unwrap();
        let wtp_s = fit_s
            .marginal_wtp(WtpIndices {
                feature_index: 0,
                price_index: 1,
            })
            .unwrap_or_else(|e| panic!("marginal_wtp at feature scale {s:e} failed: {e}"));
        assert!((wtp_s.wtp - wtp_base.wtp).abs() < 1e-9);
        assert!((wtp_s.standard_error - wtp_base.standard_error).abs() < 1e-9);
    }
    let ovf_tasks: Vec<ChoiceTask> = base_tasks
        .iter()
        .map(|task| ChoiceTask {
            alternatives: task
                .alternatives
                .iter()
                .map(|a| ChoiceAlternative {
                    features: vec![a.features[0] * 1e-200, a.features[1] * 1e-200],
                    chosen_count: a.chosen_count,
                })
                .collect(),
        })
        .collect();
    assert_eq!(
        fit_conditional_logit(&ovf_tasks).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // 4. Extreme count scales (1e-200 and 1e150) -> the same coefficients
    for &cs in &[1e-200_f64, 1e150_f64] {
        let count_tasks: Vec<ChoiceTask> = base_tasks
            .iter()
            .map(|task| ChoiceTask {
                alternatives: task
                    .alternatives
                    .iter()
                    .map(|a| ChoiceAlternative {
                        features: a.features.clone(),
                        chosen_count: a.chosen_count * cs,
                    })
                    .collect(),
            })
            .collect();
        let fit_c = fit_conditional_logit(&count_tasks)
            .unwrap_or_else(|e| panic!("count scale {cs:e} failed: {e}"));
        for a in 0..2 {
            assert!(
                (fit_c.coefficients[a] - fit_base.coefficients[a]).abs() < 1e-9,
                "count scale {cs:e} coef[{a}] mismatch: {} vs {}",
                fit_c.coefficients[a],
                fit_base.coefficients[a]
            );
        }
    }

    // 5. evaluate_price_tiers cancelling giants and huge utility offset
    let tiers_cg = [
        TierSpec {
            utility: 1e150,
            price: 1e16,
            unit_cost: 0.0,
        },
        TierSpec {
            utility: 1e150,
            price: 3.0,
            unit_cost: 0.0,
        },
        TierSpec {
            utility: 1e150,
            price: -1e16,
            unit_cost: 0.0,
        },
    ];
    let eval_cg = evaluate_price_tiers(&PriceTiersInput {
        tiers: &tiers_cg,
        outside_utility: None,
    })
    .unwrap();
    assert!(
        (eval_cg.expected_contribution - 1.0).abs() < 1e-12,
        "tiers cancelling giants expected 1.0, got {}",
        eval_cg.expected_contribution
    );

    // 6. Shuffled task & alternative order invariance
    let shuf_tasks = vec![
        ChoiceTask {
            alternatives: vec![
                base_tasks[1].alternatives[2].clone(),
                base_tasks[1].alternatives[0].clone(),
                base_tasks[1].alternatives[1].clone(),
            ],
        },
        ChoiceTask {
            alternatives: vec![
                base_tasks[0].alternatives[1].clone(),
                base_tasks[0].alternatives[2].clone(),
                base_tasks[0].alternatives[0].clone(),
            ],
        },
    ];
    let fit_shuf = fit_conditional_logit(&shuf_tasks).unwrap();
    for a in 0..2 {
        assert!((fit_shuf.coefficients[a] - fit_base.coefficients[a]).abs() < 1e-11);
    }

    // 7. Work limits
    let many_tasks: Vec<ChoiceTask> = (0..250_001)
        .map(|_| ChoiceTask {
            alternatives: vec![
                ChoiceAlternative {
                    features: vec![0.0],
                    chosen_count: 1.0,
                },
                ChoiceAlternative {
                    features: vec![1.0],
                    chosen_count: 1.0,
                },
            ],
        })
        .collect();
    let t0 = Instant::now();
    assert_eq!(
        fit_conditional_logit(&many_tasks).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );
    assert!(t0.elapsed().as_secs_f64() < 1.0);

    let many_tiers = vec![
        TierSpec {
            utility: 0.0,
            price: 10.0,
            unit_cost: 5.0,
        };
        100_001
    ];
    let t1 = Instant::now();
    assert_eq!(
        evaluate_price_tiers(&PriceTiersInput {
            tiers: &many_tiers,
            outside_utility: Some(0.0),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert!(t1.elapsed().as_secs_f64() < 1.0);
}

#[test]
fn hostile_23_assortment() {
    // 1. Empty / capacity 0 / all negative / NaN / -0.0
    assert_eq!(
        optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &[],
            unit_margins: &[],
            outside_weight: 1.0,
            capacity: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    let neg_only = optimize_mnl_assortment(&AssortmentOptimizeInput {
        preference_weights: &[1.0, 2.0],
        unit_margins: &[-5.0, -0.0],
        outside_weight: 1.0,
        capacity: 2,
    })
    .unwrap();
    assert!(neg_only.selected_indices.is_empty());
    assert_clean_f64(neg_only.expected_profit, "neg_only.expected_profit");

    // 2. Tiny margins (1e-15): product [1] with profit 3.75e-15 is selected, not the empty set
    let tiny = optimize_mnl_assortment(&AssortmentOptimizeInput {
        preference_weights: &[1.0, 3.0],
        unit_margins: &[6e-15, 5e-15],
        outside_weight: 1.0,
        capacity: 1,
    })
    .unwrap();
    assert_eq!(
        tiny.selected_indices,
        vec![1],
        "tiny margin assortment wrongly collapsed to {:?}",
        tiny.selected_indices
    );
    assert!(
        (tiny.expected_profit - 3.75e-15).abs() < 1e-26,
        "tiny margin profit expected 3.75e-15, got {:e}",
        tiny.expected_profit
    );
    assert!(!tiny.has_tie_within_tolerance);

    // Tiny-scale exact tie: {0} (4e-15*1/2 = 2e-15) vs {1} (3e-15*2/3 = 2e-15)
    let tiny_tie = optimize_mnl_assortment(&AssortmentOptimizeInput {
        preference_weights: &[1.0, 2.0],
        unit_margins: &[4e-15, 3e-15],
        outside_weight: 1.0,
        capacity: 1,
    })
    .unwrap();
    assert_eq!(tiny_tie.selected_indices, vec![0]);
    assert!(tiny_tie.has_tie_within_tolerance);

    // Every single product earns exactly 1, so the lowest index must win.
    let four_way = optimize_mnl_assortment(&AssortmentOptimizeInput {
        preference_weights: &[2.0, 3.0, 1.0, 1.0],
        unit_margins: &[4.0, 3.0, 7.0, 7.0],
        outside_weight: 6.0,
        capacity: 1,
    })
    .unwrap();
    assert_eq!(four_way.selected_indices, vec![0]);
    assert!(four_way.has_tie_within_tolerance);

    // 3. Extreme preference-weight scales (1e-200 and 1e200) AND extreme margin scales (1e-200, 1e200)
    for &vs in &[1e-200_f64, 1e200_f64] {
        for &ws in &[1e-200_f64, 1e200_f64] {
            let res = optimize_mnl_assortment(&AssortmentOptimizeInput {
                preference_weights: &[1.0 * vs, 3.0 * vs, 2.0 * vs],
                unit_margins: &[6.0 * ws, 5.0 * ws, 4.0 * ws],
                outside_weight: 1.0 * vs,
                capacity: 1,
            })
            .unwrap_or_else(|e| panic!("scale vs={vs:e} ws={ws:e} failed: {e}"));
            assert_eq!(res.selected_indices, vec![1]);
            assert!((res.expected_profit / ws - 3.75).abs() < 1e-12);
            assert!((res.purchase_shares[0] - 0.75).abs() < 1e-12);
            assert!((res.outside_share - 0.25).abs() < 1e-12);

            let p_eval = mnl_assortment_profit(&AssortmentProfitInput {
                preference_weights: &[1.0 * vs, 3.0 * vs, 2.0 * vs],
                unit_margins: &[6.0 * ws, 5.0 * ws, 4.0 * ws],
                outside_weight: 1.0 * vs,
                selected_indices: &[1],
            })
            .unwrap_or_else(|e| panic!("mnl_assortment_profit scale failed: {e}"));
            assert!((p_eval / ws - 3.75).abs() < 1e-12);
        }
    }

    // 4. Shuffled product order invariance
    let v = [1.0, 3.0, 0.5, 4.0, 2.0];
    let w = [10.0, 6.0, 15.0, 4.0, 8.0];
    let r1 = optimize_mnl_assortment(&AssortmentOptimizeInput {
        preference_weights: &v,
        unit_margins: &w,
        outside_weight: 1.5,
        capacity: 2,
    })
    .unwrap();
    let perm = [3, 0, 4, 2, 1];
    let v_s: Vec<f64> = perm.iter().map(|&i| v[i]).collect();
    let w_s: Vec<f64> = perm.iter().map(|&i| w[i]).collect();
    let r2 = optimize_mnl_assortment(&AssortmentOptimizeInput {
        preference_weights: &v_s,
        unit_margins: &w_s,
        outside_weight: 1.5,
        capacity: 2,
    })
    .unwrap();
    assert!((r1.expected_profit - r2.expected_profit).abs() < 1e-12);

    // 5. N = 500, the largest size (MAX_ASSORTMENT_PRODUCTS), must finish within one second
    let n = 500_usize;
    let v_big: Vec<f64> = (1..=n).map(|i| 0.1 + (i as f64) * 0.013).collect();
    let w_big: Vec<f64> = (1..=n)
        .map(|i| 20.0 - (i as f64) * 0.03 + ((i * 7) % 11) as f64 * 0.1)
        .collect();
    let t0 = Instant::now();
    let res_big = optimize_mnl_assortment(&AssortmentOptimizeInput {
        preference_weights: &v_big,
        unit_margins: &w_big,
        outside_weight: 5.0,
        capacity: 20,
    })
    .unwrap();
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(elapsed < 1.0, "assortment N=500 took {elapsed:.2}s");
    assert!(res_big.expected_profit > 0.0 && res_big.selected_indices.len() <= 20);
    // The reported profit matches direct evaluation of the selection
    let direct = mnl_assortment_profit(&AssortmentProfitInput {
        preference_weights: &v_big,
        unit_margins: &w_big,
        outside_weight: 5.0,
        selected_indices: &res_big.selected_indices,
    })
    .unwrap();
    assert!((direct - res_big.expected_profit).abs() < 1e-11);
}

#[test]
fn hostile_24_targeting_policy_ope() {
    // 1. Empty / invalid / -0.0
    assert_eq!(
        budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &[],
            costs: &[],
            budget: 10,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &[],
            costs: &[],
            budget: 10.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        evaluate_policy_ope(&PolicyOpeInput {
            observations: &[],
            confidence_level: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // 2. fractional_uplift_allocation tells the ratios 1e-14 and 1e-15 apart
    let frac = fractional_uplift_allocation(&FractionalUpliftInput {
        uplifts: &[1e-14, 1e-15],
        costs: &[1.0, 1.0],
        budget: 1.0,
    })
    .unwrap();
    assert!(
        (frac.probabilities[0] - 1.0).abs() < 1e-12 && frac.probabilities[1].abs() < 1e-12,
        "tiny ratio fractional allocation wrongly tied: {:?}",
        frac.probabilities
    );
    assert!((frac.expected_uplift - 1e-14).abs() < 1e-26);

    // 3. Cancelling giants in evaluate_policy_ope (IPS and DM)
    let cg_vals = [1e40, 1e20, 5.0, -1e40, -1e20];
    let cg_obs: Vec<OpeObservation> = cg_vals
        .iter()
        .map(|&y| OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1.0,
            outcome: y,
            predicted_logged_outcome: Some(0.0),
            predicted_policy_outcome: Some(y),
        })
        .collect();
    let res_cg = evaluate_policy_ope(&PolicyOpeInput {
        observations: &cg_obs,
        confidence_level: None,
    })
    .unwrap();
    assert!(
        (res_cg.ips_value.unwrap() - 1.0).abs() < 1e-12,
        "OPE cancelling giants ips_value expected 1.0, got {:?}",
        res_cg.ips_value
    );
    assert!(
        (res_cg.dm_value.unwrap() - 1.0).abs() < 1e-12,
        "OPE cancelling giants dm_value expected 1.0, got {:?}",
        res_cg.dm_value
    );

    // Huge cancelling giants near f64::MAX
    let huge_obs = [
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1.0,
            outcome: 1e308,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1.0,
            outcome: 1e308,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1.0,
            outcome: -1e308,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
    ];
    let res_huge = evaluate_policy_ope(&PolicyOpeInput {
        observations: &huge_obs,
        confidence_level: None,
    })
    .unwrap();
    assert!((res_huge.ips_value.unwrap() / 1e308 - 1.0 / 3.0).abs() < 1e-12);

    // 4. Extreme scale in evaluate_policy_ope: outcome = 1e-200 / 1e200 SE + tiny propensity ESS
    let tiny_y_obs = [
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1.0,
            outcome: 0.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1.0,
            outcome: 2e-200,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
    ];
    let res_tiny_y = evaluate_policy_ope(&PolicyOpeInput {
        observations: &tiny_y_obs,
        confidence_level: Some(0.95),
    })
    .unwrap();
    assert!(
        (res_tiny_y.ips_standard_error.unwrap() / 1e-200 - 1.0).abs() < 1e-12,
        "OPE tiny-scale SE underflowed: {:?}",
        res_tiny_y.ips_standard_error
    );

    let big_y_obs = [
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1.0,
            outcome: 0.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1.0,
            outcome: 2e200,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
    ];
    let res_big_y = evaluate_policy_ope(&PolicyOpeInput {
        observations: &big_y_obs,
        confidence_level: Some(0.95),
    })
    .unwrap();
    assert!(
        (res_big_y.ips_standard_error.unwrap() / 1e200 - 1.0).abs() < 1e-12,
        "OPE huge-scale SE overflowed: {:?}",
        res_big_y.ips_standard_error
    );

    // Propensity 1e-200 with outcomes 1e-200 and 3e-200: the weighted outcomes are 1 and 3, ESS = 2
    let tiny_p_obs = [
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1e-200,
            outcome: 1e-200,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1e-200,
            outcome: 3e-200,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
    ];
    let res_tiny_p = evaluate_policy_ope(&PolicyOpeInput {
        observations: &tiny_p_obs,
        confidence_level: None,
    })
    .unwrap_or_else(|e| panic!("tiny propensity ESS failed: {e}"));
    assert!(
        (res_tiny_p.effective_sample_size - 2.0).abs() < 1e-12,
        "Kish ESS expected 2.0, got {}",
        res_tiny_p.effective_sample_size
    );
    assert!((res_tiny_p.ips_value.unwrap() - 2.0).abs() < 1e-12);

    // 5. Tiny confidence (1e-20): the interval keeps a width above zero
    let sym_obs = [
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1.0,
            outcome: -1.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 1.0,
            outcome: 1.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
    ];
    let res_tconf = evaluate_policy_ope(&PolicyOpeInput {
        observations: &sym_obs,
        confidence_level: Some(1e-20),
    })
    .unwrap();
    let lo = res_tconf.ips_ci_lower.unwrap();
    let hi = res_tconf.ips_ci_upper.unwrap();
    assert!(
        hi > lo,
        "OPE tiny confidence 1e-20 collapsed CI to [{lo:e}, {hi:e}]"
    );

    // 6. Work limit on huge candidate slices
    let big_u = vec![1.0_f64; 1_000_001];
    let big_c = vec![1.0_f64; 1_000_001];
    let t0 = Instant::now();
    assert_eq!(
        fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &big_u,
            costs: &big_c,
            budget: 100.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert!(t0.elapsed().as_secs_f64() < 1.0);

    let big_obs = vec![sym_obs[0]; 1_000_001];
    let t1 = Instant::now();
    assert_eq!(
        evaluate_policy_ope(&PolicyOpeInput {
            observations: &big_obs,
            confidence_level: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert!(t1.elapsed().as_secs_f64() < 1.0);
}

#[test]
fn hostile_26_synthetic_control() {
    // 1. Empty / invalid / NaN / -0.0
    assert_eq!(
        synthetic_control(&SyntheticControlInput {
            treated_pre: &[],
            donors_pre: &[&[1.0]],
            predictor_weights: None,
            treated_post: &[2.0],
            donors_post: &[&[2.0]],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        synthetic_control(&SyntheticControlInput {
            treated_pre: &[f64::NAN],
            donors_pre: &[&[1.0]],
            predictor_weights: None,
            treated_post: &[2.0],
            donors_post: &[&[2.0]],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Base problem with unique interior optimum w* = [0.25, 0.75]:
    // x1 = 0.25*[0, 4] + 0.75*[4, 0] = [3.0, 1.0], y1 = [10.0], y0 = [[2.0], [6.0]] => cf = 5.0, eff = 5.0.
    let x1 = [3.0, 1.0];
    let d0 = [0.0, 4.0];
    let d1 = [4.0, 0.0];
    let y1 = [10.0];
    let yd0 = [2.0];
    let yd1 = [6.0];
    let base = synthetic_control(&SyntheticControlInput {
        treated_pre: &x1,
        donors_pre: &[&d0, &d1],
        predictor_weights: None,
        treated_post: &y1,
        donors_post: &[&yd0, &yd1],
    })
    .unwrap();
    assert!((base.weights[0] - 0.25).abs() < 1e-10);
    assert!((base.weights[1] - 0.75).abs() < 1e-10);
    assert!((base.average_effect - 5.0).abs() < 1e-10);

    // 2. Large constant offset (+1e10): weights and treatment effect stay the same within 1e-6
    let off = 1e10_f64;
    let x1_o = [x1[0] + off, x1[1] + off];
    let d0_o = [d0[0] + off, d0[1] + off];
    let d1_o = [d1[0] + off, d1[1] + off];
    let y1_o = [y1[0] + off];
    let yd0_o = [yd0[0] + off];
    let yd1_o = [yd1[0] + off];
    let res_o = synthetic_control(&SyntheticControlInput {
        treated_pre: &x1_o,
        donors_pre: &[&d0_o, &d1_o],
        predictor_weights: None,
        treated_post: &y1_o,
        donors_post: &[&yd0_o, &yd1_o],
    })
    .unwrap_or_else(|e| panic!("SCM +1e10 offset failed: {e}"));
    assert!(
        (res_o.weights[0] - 0.25).abs() < 1e-6 && (res_o.weights[1] - 0.75).abs() < 1e-6,
        "SCM +1e10 offset weights wrong: {:?}",
        res_o.weights
    );
    assert!(
        (res_o.average_effect - 5.0).abs() < 1e-4,
        "SCM +1e10 offset effect wrong: {}",
        res_o.average_effect
    );

    // 3. Extreme scales (1e-15, 1e-150, 1e150) in the synthetic control:
    for &s in &[1e-15_f64, 1e-150_f64, 1e150_f64] {
        let x1_s = [x1[0] * s, x1[1] * s];
        let d0_s = [d0[0] * s, d0[1] * s];
        let d1_s = [d1[0] * s, d1[1] * s];
        let y1_s = [y1[0] * s];
        let yd0_s = [yd0[0] * s];
        let yd1_s = [yd1[0] * s];
        let res_s = synthetic_control(&SyntheticControlInput {
            treated_pre: &x1_s,
            donors_pre: &[&d0_s, &d1_s],
            predictor_weights: None,
            treated_post: &y1_s,
            donors_post: &[&yd0_s, &yd1_s],
        })
        .unwrap_or_else(|e| panic!("SCM scale {s:e} failed: {e}"));
        assert!(
            (res_s.weights[0] - 0.25).abs() < 1e-9 && (res_s.weights[1] - 0.75).abs() < 1e-9,
            "SCM scale {s:e} weights wrong: {:?}",
            res_s.weights
        );
        assert!(
            (res_s.average_effect / s - 5.0).abs() < 1e-9,
            "SCM scale {s:e} effect wrong: {:e}",
            res_s.average_effect
        );
    }

    // Augmented synthetic control outside the convex hull at extreme scales (ridge_lambda as s^2)
    let ax1 = [35.0, 38.0, 42.0, 45.0];
    let ad0 = [10.0, 11.0, 13.0, 14.0];
    let ad1 = [20.0, 22.0, 25.0, 28.0];
    let ad2 = [25.0, 27.0, 29.0, 30.0];
    let ay1 = [55.0, 60.0];
    let ayd0 = [15.0, 16.0];
    let ayd1 = [30.0, 33.0];
    let ayd2 = [31.0, 32.0];
    let ascm_base = augmented_synthetic_control(&AugmentedScmInput {
        treated_pre: &ax1,
        donors_pre: &[&ad0, &ad1, &ad2],
        treated_post: &ay1,
        donors_post: &[&ayd0, &ayd1, &ayd2],
        ridge_lambda: 2.0,
    })
    .unwrap();
    for &s in &[1e-100_f64, 1e100_f64] {
        let sx1: Vec<f64> = ax1.iter().map(|&v| v * s).collect();
        let sd0: Vec<f64> = ad0.iter().map(|&v| v * s).collect();
        let sd1: Vec<f64> = ad1.iter().map(|&v| v * s).collect();
        let sd2: Vec<f64> = ad2.iter().map(|&v| v * s).collect();
        let sy1: Vec<f64> = ay1.iter().map(|&v| v * s).collect();
        let syd0: Vec<f64> = ayd0.iter().map(|&v| v * s).collect();
        let syd1: Vec<f64> = ayd1.iter().map(|&v| v * s).collect();
        let syd2: Vec<f64> = ayd2.iter().map(|&v| v * s).collect();
        let ascm_s = augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &sx1,
            donors_pre: &[&sd0, &sd1, &sd2],
            treated_post: &sy1,
            donors_post: &[&syd0, &syd1, &syd2],
            ridge_lambda: 2.0 * s * s,
        })
        .unwrap_or_else(|e| panic!("ASCM scale {s:e} failed: {e}"));
        for j in 0..3 {
            assert!(
                (ascm_s.augmented_weights[j] - ascm_base.augmented_weights[j]).abs() < 1e-8,
                "ASCM scale {s:e} weight[{j}] mismatch"
            );
        }
        assert!(
            (ascm_s.average_effect / s - ascm_base.average_effect).abs() < 1e-8,
            "ASCM scale {s:e} effect mismatch"
        );
    }

    // 4. Several solutions at a tiny scale are still refused with NotIdentified
    let err_tie_tiny = synthetic_control(&SyntheticControlInput {
        treated_pre: &[1e-15, 2e-15],
        donors_pre: &[&[1e-15, 2e-15], &[1e-15, 2e-15]],
        predictor_weights: None,
        treated_post: &[4e-15],
        donors_post: &[&[3e-15], &[5e-15]],
    })
    .unwrap_err();
    assert_eq!(
        err_tie_tiny.kind(),
        ErrorKind::NotIdentified,
        "tiny-scale conflicting tied donors must refuse NotIdentified"
    );

    // 5. Shuffled donor order invariance
    let shuf = synthetic_control(&SyntheticControlInput {
        treated_pre: &x1,
        donors_pre: &[&d1, &d0],
        predictor_weights: None,
        treated_post: &y1,
        donors_post: &[&yd1, &yd0],
    })
    .unwrap();
    assert!((shuf.weights[0] - base.weights[1]).abs() < 1e-10);
    assert!((shuf.weights[1] - base.weights[0]).abs() < 1e-10);
    assert!((shuf.average_effect - base.average_effect).abs() < 1e-10);

    // 6. Work limit: > MAX_SYNTHETIC_PERIODS (50_000)
    let long_pre = vec![1.0_f64; 50_001];
    let t0 = Instant::now();
    assert_eq!(
        synthetic_control(&SyntheticControlInput {
            treated_pre: &long_pre,
            donors_pre: &[&long_pre],
            predictor_weights: None,
            treated_post: &[2.0],
            donors_post: &[&[2.0]],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert!(t0.elapsed().as_secs_f64() < 1.0);
}

#[test]
fn hostile_27_sdid() {
    // 1. Empty / invalid / NaN
    assert_eq!(
        synthetic_did(&SdidInput {
            control_outcomes: &[],
            treated_outcomes: &[&[1.0, 2.0, 3.0]],
            pre_periods: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sdid_weighted_contrast(&SdidContrastInput {
            control_outcomes: &[],
            treated_outcomes: &[&[1.0, 2.0]],
            pre_periods: 1,
            unit_weights: &[],
            time_weights: &[1.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    let c0 = [10.0, 12.0, 13.5, 16.0, 17.5, 19.5, 21.0];
    let c1 = [20.0, 21.0, 23.0, 24.5, 27.0, 28.0, 30.0];
    let c2 = [15.0, 18.0, 19.0, 22.0, 24.0, 26.5, 29.0];
    let tr = [14.0, 16.5, 18.0, 21.0, 23.0, 29.5, 33.0];
    let base = synthetic_did(&SdidInput {
        control_outcomes: &[&c0, &c1, &c2],
        treated_outcomes: &[&tr],
        pre_periods: 5,
    })
    .unwrap();

    // 2a. Large unit fixed effects (+1e9) and linear time trend (+1e9 * t):
    // eq. (2.2) first-difference variance sigma_hat, weights, and estimate are all mathematically
    // invariant to arbitrary unit fixed effects plus any global linear time trend.
    let u_off = [1e9, -2e9, 3e9, 5e9];
    let t_lin = [0.0, 1e9, 2e9, 3e9, 4e9, 5e9, 6e9];
    let shift_lin = |row: &[f64], u: f64| -> Vec<f64> {
        row.iter().zip(&t_lin).map(|(&v, &t)| v + u + t).collect()
    };
    let c0_lin = shift_lin(&c0, u_off[0]);
    let c1_lin = shift_lin(&c1, u_off[1]);
    let c2_lin = shift_lin(&c2, u_off[2]);
    let tr_lin = shift_lin(&tr, u_off[3]);
    let res_off = synthetic_did(&SdidInput {
        control_outcomes: &[&c0_lin, &c1_lin, &c2_lin],
        treated_outcomes: &[&tr_lin],
        pre_periods: 5,
    })
    .unwrap_or_else(|e| panic!("SDID unit FE + linear trend offset failed: {e}"));
    assert!(
        (res_off.estimate - base.estimate).abs() < 1e-4,
        "SDID unit FE + linear trend estimate mismatch: {} vs {}",
        res_off.estimate,
        base.estimate
    );
    assert!(
        (res_off.sigma_hat - base.sigma_hat).abs() < 1e-4,
        "SDID unit FE + linear trend sigma_hat mismatch: {} vs {}",
        res_off.sigma_hat,
        base.sigma_hat
    );

    // 2b. Arbitrary nonlinear time fixed effects (+1e10) plus unit fixed effects (+1e10):
    // fixed-weight sdid_weighted_contrast is mathematically invariant to arbitrary two-way FE.
    let u_big = [1e10, -2e10, 3e10, 5e10];
    let t_off = [0.0, 1e10, -1e10, 2e10, -2e10, 4e10, -3e10];
    let shift_nl = |row: &[f64], u: f64| -> Vec<f64> {
        row.iter().zip(&t_off).map(|(&v, &t)| v + u + t).collect()
    };
    let c0_s = shift_nl(&c0, u_big[0]);
    let c1_s = shift_nl(&c1, u_big[1]);
    let c2_s = shift_nl(&c2, u_big[2]);
    let tr_s = shift_nl(&tr, u_big[3]);
    let contrast_off = sdid_weighted_contrast(&SdidContrastInput {
        control_outcomes: &[&c0_s, &c1_s, &c2_s],
        treated_outcomes: &[&tr_s],
        pre_periods: 5,
        unit_weights: &base.unit_weights,
        time_weights: &base.time_weights,
    })
    .unwrap();
    assert!(
        (contrast_off - base.estimate).abs() < 1e-4,
        "sdid_weighted_contrast two-way FE offset mismatch: {contrast_off} vs {}",
        base.estimate
    );

    // 3. Extreme scales (1e-150 and 1e150): weights invariant, estimate & sigma_hat scale by s.
    for &s in &[1e-150_f64, 1e150_f64] {
        let sc = |row: &[f64]| -> Vec<f64> { row.iter().map(|&v| v * s).collect() };
        let c0_k = sc(&c0);
        let c1_k = sc(&c1);
        let c2_k = sc(&c2);
        let tr_k = sc(&tr);
        let res_s = synthetic_did(&SdidInput {
            control_outcomes: &[&c0_k, &c1_k, &c2_k],
            treated_outcomes: &[&tr_k],
            pre_periods: 5,
        })
        .unwrap_or_else(|e| panic!("SDID scale {s:e} failed: {e}"));
        assert!(
            (res_s.estimate / s - base.estimate).abs() < 1e-8,
            "SDID scale {s:e} estimate mismatch"
        );
        assert!(
            (res_s.sigma_hat / s - base.sigma_hat).abs() < 1e-8,
            "SDID scale {s:e} sigma_hat mismatch"
        );
        for i in 0..3 {
            assert!(
                (res_s.unit_weights[i] - base.unit_weights[i]).abs() < 1e-8,
                "SDID scale {s:e} unit_weights[{i}] mismatch"
            );
        }
        for t in 0..5 {
            assert!(
                (res_s.time_weights[t] - base.time_weights[t]).abs() < 1e-8,
                "SDID scale {s:e} time_weights[{t}] mismatch"
            );
        }
    }

    // 4. Shuffled control-unit order invariance
    let res_shuf = synthetic_did(&SdidInput {
        control_outcomes: &[&c2, &c0, &c1],
        treated_outcomes: &[&tr],
        pre_periods: 5,
    })
    .unwrap();
    assert!((res_shuf.estimate - base.estimate).abs() < 1e-10);
    assert!((res_shuf.unit_weights[0] - base.unit_weights[2]).abs() < 1e-10);

    // 5. Work limit on huge (n_co + n_tr) * t_tot panel (> MAX_SDID_CELLS = 5_000_000)
    let big_row = vec![1.0_f64; 12_000];
    let big_tr: Vec<&[f64]> = vec![&big_row[..]; 500];
    let t0 = Instant::now();
    assert_eq!(
        synthetic_did(&SdidInput {
            control_outcomes: &[&big_row[..], &big_row[..]],
            treated_outcomes: &big_tr,
            pre_periods: 5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert!(t0.elapsed().as_secs_f64() < 1.0);
}

#[test]
fn hostile_28_stockout() {
    // 1. Empty / invalid / NaN / -0.0
    assert_eq!(
        fit_availability_mnl(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_latent_stockout(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        stockout_diversion(&StockoutDiversionInput {
            full_focal_sales: f64::NAN,
            full_substitute_sales: 1.0,
            full_visits: 10.0,
            outage_substitute_sales: 2.0,
            outage_visits: 10.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // 2. stockout_diversion near f64::MAX does not overflow in full_visits * (1 + 1e-12)
    let max_v = f64::MAX;
    let div_max = stockout_diversion(&StockoutDiversionInput {
        full_focal_sales: 0.4 * max_v,
        full_substitute_sales: 0.3 * max_v,
        full_visits: max_v,
        outage_substitute_sales: 0.5 * max_v,
        outage_visits: max_v,
    })
    .unwrap_or_else(|e| panic!("stockout_diversion at f64::MAX failed: {e}"));
    assert!(
        (div_max.diversion_ratio - 0.5).abs() < 1e-12,
        "f64::MAX diversion expected 0.5, got {}",
        div_max.diversion_ratio
    );
    // 0.6*MAX + 0.6*MAX overflows to +Inf and must still be refused as InvalidInput (sales > visits)
    assert_eq!(
        stockout_diversion(&StockoutDiversionInput {
            full_focal_sales: 0.6 * max_v,
            full_substitute_sales: 0.6 * max_v,
            full_visits: max_v,
            outage_substitute_sales: 0.5 * max_v,
            outage_visits: max_v,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // 3. fit_availability_mnl extreme count scales (1e-200 and 1e200) -> utilities invariant.
    let base_regimes = [
        AvailabilityRegime {
            available: vec![true, true],
            sales: vec![40.0, 20.0],
            outside_sales: 40.0,
        },
        AvailabilityRegime {
            available: vec![false, true],
            sales: vec![0.0, 35.0],
            outside_sales: 65.0,
        },
    ];
    let fit_base = fit_availability_mnl(&base_regimes).unwrap();
    for &cs in &[1e-200_f64, 1e200_f64] {
        let scaled: Vec<AvailabilityRegime> = base_regimes
            .iter()
            .map(|r| AvailabilityRegime {
                available: r.available.clone(),
                sales: r.sales.iter().map(|&s| s * cs).collect(),
                outside_sales: r.outside_sales * cs,
            })
            .collect();
        let fit_s = fit_availability_mnl(&scaled)
            .unwrap_or_else(|e| panic!("availability MNL scale {cs:e} failed: {e}"));
        for j in 0..2 {
            assert!(
                (fit_s.utilities[j] - fit_base.utilities[j]).abs() < 1e-9,
                "availability MNL scale {cs:e} utility[{j}] mismatch: {} vs {}",
                fit_s.utilities[j],
                fit_base.utilities[j]
            );
        }
    }

    // A total of visits above f64::MAX is refused with OutOfRange
    let ovf_regimes = [
        AvailabilityRegime {
            available: vec![true, true],
            sales: vec![0.4 * f64::MAX, 0.2 * f64::MAX],
            outside_sales: 0.2 * f64::MAX,
        },
        AvailabilityRegime {
            available: vec![true, true],
            sales: vec![0.4 * f64::MAX, 0.2 * f64::MAX],
            outside_sales: 0.2 * f64::MAX,
        },
    ];
    assert_eq!(
        fit_availability_mnl(&ovf_regimes).unwrap_err().kind(),
        ErrorKind::OutOfRange,
        "overflowing total_visits must return OutOfRange"
    );

    // 4. fit_availability_mnl extreme utility dominance (theta_0 ≈ 39.1 -> 1 - p_0 == 0.0 in float):
    // diversion_matrix[0, 1] must be finite and about 0.5
    let dom_regimes = [AvailabilityRegime {
        available: vec![true, true],
        sales: vec![1e17, 1.0],
        outside_sales: 1.0,
    }];
    let fit_dom = fit_availability_mnl(&dom_regimes).unwrap();
    let d01 = fit_dom.diversion_matrix[1];
    assert_clean_f64(d01, "diversion_matrix[0, 1]");
    assert!(
        (d01 - 0.5).abs() < 1e-10,
        "dominant product diversion[0,1] expected 0.5, got {d01}"
    );

    // 5. Shuffled regime / period order invariance
    let shuf_reg = [base_regimes[1].clone(), base_regimes[0].clone()];
    let fit_shuf = fit_availability_mnl(&shuf_reg).unwrap();
    for j in 0..2 {
        assert!((fit_shuf.utilities[j] - fit_base.utilities[j]).abs() < 1e-12);
    }

    let lat_periods = [
        LatentStockoutPeriod {
            arrivals: 10,
            focal_stock: 10,
            focal_sales: 4,
            substitute_sales: 3,
        },
        LatentStockoutPeriod {
            arrivals: 10,
            focal_stock: 0,
            focal_sales: 0,
            substitute_sales: 5,
        },
        LatentStockoutPeriod {
            arrivals: 10,
            focal_stock: 3,
            focal_sales: 3,
            substitute_sales: 4,
        },
    ];
    let lat1 = fit_latent_stockout(&lat_periods).unwrap();
    let lat2 = fit_latent_stockout(&[lat_periods[2], lat_periods[0], lat_periods[1]]).unwrap();
    assert!((lat1.focal_full_share - lat2.focal_full_share).abs() < 1e-12);
    assert!((lat1.diversion_ratio - lat2.diversion_ratio).abs() < 1e-12);

    // 6. Work limits on fit_availability_mnl and fit_latent_stockout
    let many_reg = vec![base_regimes[0].clone(); 50_001];
    let t0 = Instant::now();
    assert_eq!(
        fit_availability_mnl(&many_reg).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );
    assert!(t0.elapsed().as_secs_f64() < 1.0);

    // 500 different periods with arrivals=500, omega=1 and y_a=1 have 20,958,500 pairs, above a
    // twentieth of MAX_LATENT_EM_WORK (400,000,000).
    let period = |substitute_sales| LatentStockoutPeriod {
        arrivals: 500,
        focal_stock: 1,
        focal_sales: 1,
        substitute_sales,
    };
    let heavy_lat: Vec<_> = (0..500).map(period).collect();
    let t1 = Instant::now();
    assert_eq!(
        fit_latent_stockout(&heavy_lat).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );
    assert!(
        t1.elapsed().as_secs_f64() < 2.0,
        "fit_latent_stockout work limit took too long"
    );
    // Equal periods are worked out once. These do not determine the shares.
    assert_eq!(
        fit_latent_stockout(&[period(250); 50]).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
}
