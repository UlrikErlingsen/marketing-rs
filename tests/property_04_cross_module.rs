// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Cross-module mathematical invariants and adversarial fuzz/property tests across the 0.4.0
//! modules: CLV pipeline (`clv_prep` -> lifetime & spending models -> `clv_extended` ->
//! `projections`), `markov`, `pricing`, `attribution`, `experiment`, `targeting`, `funnel`,
//! `reach`, `recommend`, `driver`, `measure`, `allocation`, `bass`, `clustering`, `conjoint`,
//! `panel`, and `positioning`.

use marketing::{
    allocation, attribution, bass, bgbb, bgcnbdk, bgnbd, clustering, clv, clv_extended, clv_prep,
    conjoint, driver, experiment, funnel, gamma_gamma, markov, measure, panel, pareto_nbd,
    positioning, pricing, projections, reach, recommend, rfm, sbg, targeting,
};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

#[path = "support/property_config.rs"]
mod property_config;
use property_config::{CASES, config};

fn close(actual: f64, expected: f64, relative: f64, absolute: f64) -> Result<(), TestCaseError> {
    prop_assert!(
        actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= absolute + relative * expected.abs(),
        "expected {expected:e}, got {actual:e} (rel {relative:e}, abs {absolute:e})"
    );
    Ok(())
}

proptest! {
    #![proptest_config(config(CASES / 4))]

    #[test]
    fn property_clv_prep_to_clv_extended_cross_model_consistency(
        r in 0.3f64..4.0,
        alpha in 1.0f64..20.0,
        a in 0.2f64..3.0,
        b in 0.5f64..6.0,
        s_pareto in 0.4f64..4.0,
        beta_pareto in 1.0f64..20.0,
        p_gg in 1.0f64..6.0,
        q_gg in 2.0f64..8.0,
        v_gg in 10.0f64..120.0,
        margin in 0.05f64..0.85,
        annual_rate in 0.02f64..0.35,
        repeat_gaps in prop::collection::vec(7i64..45, 1..6),
        amounts in prop::collection::vec(15.0f64..250.0, 2..7),
    ) {
        // Build raw transactions from civil dates, permute order, and verify clv_prep invariance.
        let start = clv_prep::CivilDate::new(2025, 1, 1)?;
        let start_day = start.to_days_since_epoch();
        let mut day = start_day;
        let mut txns = vec![clv_prep::Transaction::new(1, day, amounts[0])];
        for (idx, &gap) in repeat_gaps.iter().enumerate() {
            day += gap;
            let amt = amounts[(idx + 1) % amounts.len()];
            txns.push(clv_prep::Transaction::new(1, day, amt));
        }
        let cal_end = day + 28;
        let cfg = clv_prep::CbsConfig::new(cal_end, clv_prep::TimeUnit::Weeks)?;
        let prep = clv_prep::prepare_cbs(&txns, &cfg)?;
        let mut reversed = txns.clone();
        reversed.reverse();
        let prep_rev = clv_prep::prepare_cbs(&reversed, &cfg)?;

        prop_assert_eq!(prep.customers.len(), 1);
        prop_assert_eq!(prep_rev.customers.len(), 1);
        let c1 = &prep.customers[0];
        let c2 = &prep_rev.customers[0];
        prop_assert_eq!(c1.x, c2.x);
        close(c1.t_x, c2.t_x, 1e-12, 1e-12)?;
        close(c1.t_cal, c2.t_cal, 1e-12, 1e-12)?;
        close(
            c1.monetary_mean.unwrap(),
            c2.monetary_mean.unwrap(),
            1e-12,
            1e-12,
        )?;

        // Cross-check clv_extended against base models and clv::discounted_transactions_value.
        let gg = gamma_gamma::Parameters { p: p_gg, q: q_gg, v: v_gg };
        let spend_spec = clv_extended::SpendMarginSpec {
            gamma_gamma: gg,
            observed_mean_spend: c1.monetary_mean,
            profit_margin: margin,
            zero_repeat_fallback: clv_extended::ZeroRepeatFallback::PriorMean,
        };
        let weekly_eff = clv_extended::effective_period_discount_rate(annual_rate, 52)?;
        let weekly_cont = clv_extended::continuous_discount_rate(annual_rate, 52)?;
        let higher_cont = clv_extended::continuous_discount_rate(annual_rate * 2.0, 52)?;

        let bg_p = bgnbd::Parameters { r, alpha, a, b };
        let bg_h = c1.to_bgnbd_history()?;
        let res_finite = clv_extended::bgnbd_clv(
            bg_p,
            bg_h,
            clv_extended::DiscountedHorizon::DiscreteFinite {
                rate_per_period: weekly_eff,
                periods: 52,
            },
            &spend_spec,
        )?;
        let res_inf = clv_extended::bgnbd_clv(
            bg_p,
            bg_h,
            clv_extended::DiscountedHorizon::ContinuousInfinite {
                continuous_rate: weekly_cont,
            },
            &spend_spec,
        )?;
        let res_inf_hi = clv_extended::bgnbd_clv(
            bg_p,
            bg_h,
            clv_extended::DiscountedHorizon::ContinuousInfinite {
                continuous_rate: higher_cont,
            },
            &spend_spec,
        )?;
        prop_assert!(res_finite.clv >= 0.0);
        prop_assert!(res_inf.clv >= res_inf_hi.clv);
        let expected_clv = clv::discounted_transactions_value(
            margin,
            res_inf.expected_spend,
            res_inf.discounted_transactions,
        )?;
        close(res_inf.clv, expected_clv, 1e-12, 1e-12)?;

        // BG/CNBD-k at k = 1 must match BG/NBD discounted CLV on the exact same finite horizon.
        let cnbd_p = bgcnbdk::BgCnbdKParams::new(1, r, alpha, a, b)?;
        let cnbd_h = c1.to_bgcnbdk_history()?;
        let res_cnbd = clv_extended::bgcnbdk_clv(&cnbd_p, &cnbd_h, weekly_eff, 52, &spend_spec)?;
        close(res_cnbd.clv, res_finite.clv, 1e-8, 1e-9)?;

        // Pareto/NBD clv_extended must match base pareto_nbd::discounted_expected_purchases * spend * margin.
        let pnbd_p = pareto_nbd::Parameters {
            r,
            alpha,
            s: s_pareto,
            beta: beta_pareto,
        };
        let pnbd_h = c1.to_pareto_nbd_history()?;
        let pnbd_res = clv_extended::pareto_nbd_clv(
            pnbd_p,
            pnbd_h,
            clv_extended::DiscountedHorizon::ContinuousInfinite {
                continuous_rate: weekly_cont,
            },
            &spend_spec,
        )?;
        let pnbd_det = pareto_nbd::discounted_expected_purchases(pnbd_p, pnbd_h, weekly_cont)?;
        close(pnbd_res.discounted_transactions, pnbd_det, 1e-12, 1e-12)?;
    }

    #[test]
    fn property_bgbb_clv_matches_base_discounted_expected_purchases(
        alpha in 0.5f64..5.0,
        beta in 0.5f64..5.0,
        gamma in 0.5f64..5.0,
        delta in 0.5f64..8.0,
        x in 1u32..6,
        gap in 0u32..4,
        tail in 1u32..6,
        rate in 0.01f64..0.25,
        margin in 0.1f64..0.9,
        mean_spend in 10.0f64..200.0,
    ) {
        let tx = x + gap;
        let h = bgbb::History::new(tx + tail, tx, x);
        let p = bgbb::Parameters { alpha, beta, gamma, delta };
        let gg = gamma_gamma::Parameters { p: 2.0, q: 4.0, v: 50.0 };
        let spec = clv_extended::SpendMarginSpec {
            gamma_gamma: gg,
            observed_mean_spend: Some(mean_spend),
            profit_margin: margin,
            zero_repeat_fallback: clv_extended::ZeroRepeatFallback::PriorMean,
        };
        let inf = clv_extended::bgbb_clv(p, h, rate, None, &spec)?;
        let fin = clv_extended::bgbb_clv(p, h, rate, Some(12), &spec)?;
        let base_dert = bgbb::discounted_expected_purchases(p, h, rate)?.value;
        close(inf.discounted_transactions, base_dert, 1e-12, 1e-12)?;
        prop_assert!(fin.clv <= inf.clv + 1e-10);
        prop_assert!(fin.clv >= 0.0);
    }

    #[test]
    fn property_sbg_clv_extended_matches_projections_and_clv_and_markov(
        alpha in 0.5f64..5.0,
        beta in 1.0f64..12.0,
        cohort_size in 10.0f64..2_000.0,
        revenue in 20.0f64..200.0,
        var_rate in 0.1f64..0.5,
        ret_cost in 0.0f64..10.0,
        cac in 10.0f64..150.0,
        discount in 0.01f64..0.20,
        horizon in 3usize..18,
    ) {
        let margin = revenue * (1.0 - var_rate);
        let sbg_p = sbg::Parameters { alpha, beta };
        let specs = vec![
            clv_extended::SbgPeriodSpec {
                margin,
                retention_cost: ret_cost,
            };
            horizon + 1
        ];
        let cf = clv_extended::sbg_cohort_cashflows(sbg_p, discount, cohort_size, &specs, cac)?;

        let plan = projections::CohortPlan {
            acquisition_period: 0,
            initial_customers: cohort_size,
            cac_per_customer: cac,
            revenue_per_active: revenue,
            variable_cost_rate: var_rate,
            retention_cost_per_active: ret_cost,
            revenue_growth_rate: 0.0,
            survival: projections::SurvivalModel::ShiftedBetaGeometric { alpha, beta },
        };
        let cfg = projections::ProjectionConfig::new(horizon, discount);
        let proj = projections::project_cohorts(std::slice::from_ref(&plan), &cfg)?;

        // Period-by-period cash flow conservation and NPV agreement between clv_extended and projections.
        prop_assert_eq!(cf.periods.len(), proj.periods.len());
        let stream: Vec<f64> = proj.periods.iter().map(|p| p.free_cash_flow).collect();
        let npv_val = projections::npv(&stream, discount)?;
        close(npv_val, proj.operating_npv, 1e-10, 1e-8)?;
        close(cf.finite_net_value, proj.customer_equity_npv, 1e-10, 1e-8)?;

        let ue = projections::unit_economics(&plan, horizon, discount, 12)?;
        close(ue.net_ltv * cohort_size, proj.customer_equity_npv, 1e-10, 1e-8)?;

        // Constant-retention cross-check: clv::constant_margin_value == clv_extended::growing_margin_clv == markov::clv_infinite.
        let r_const = beta / (alpha + beta);
        let base_clv = clv::constant_margin_value(margin, r_const, discount)?;
        let gm = clv_extended::growing_margin_clv(&clv_extended::GrowingMarginSpec {
            initial_margin: margin,
            retention: r_const,
            growth_rate: 0.0,
            discount_rate: discount,
            retention_cost: 0.0,
            acquisition_cost: 0.0,
            timing: clv_extended::Timing::EndOfPeriod,
            horizon: None,
        })?;
        close(gm.gross_clv, base_clv, 1e-11, 1e-11)?;

        let p_mat = markov::TransitionMatrix::from_rows(&[
            [r_const, 1.0 - r_const],
            [0.0, 1.0],
        ])?;
        let mk_clv = markov::clv_infinite(
            &p_mat,
            &[margin, 0.0],
            discount,
            markov::Timing::EndOfPeriod,
        )?;
        close(mk_clv[0], base_clv, 1e-11, 1e-11)?;
    }

    #[test]
    fn property_clv_elasticities_match_central_finite_differences(
        margin in 20.0f64..150.0,
        retention in 0.4f64..0.90,
        growth in -0.02f64..0.04,
        discount in 0.06f64..0.25,
        ret_cost in 1.0f64..15.0,
        cac in 20.0f64..120.0,
    ) {
        prop_assume!(retention * (1.0 + growth) < 1.0 + discount - 0.02);
        let spec = clv_extended::GrowingMarginSpec {
            initial_margin: margin,
            retention,
            growth_rate: growth,
            discount_rate: discount,
            retention_cost: ret_cost,
            acquisition_cost: cac,
            timing: clv_extended::Timing::EndOfPeriod,
            horizon: None,
        };
        let el = clv_extended::clv_elasticities(&spec)?;
        let h = 1e-6;
        let plus_r = clv_extended::growing_margin_clv(&clv_extended::GrowingMarginSpec {
            retention: retention + h,
            ..spec
        })?.net_clv;
        let minus_r = clv_extended::growing_margin_clv(&clv_extended::GrowingMarginSpec {
            retention: retention - h,
            ..spec
        })?.net_clv;
        let fd_r = (plus_r - minus_r) / (2.0 * h);
        close(el.d_retention, fd_r, 1e-5, 1e-4)?;

        let plus_d = clv_extended::growing_margin_clv(&clv_extended::GrowingMarginSpec {
            discount_rate: discount + h,
            ..spec
        })?.net_clv;
        let minus_d = clv_extended::growing_margin_clv(&clv_extended::GrowingMarginSpec {
            discount_rate: discount - h,
            ..spec
        })?.net_clv;
        let fd_d = (plus_d - minus_d) / (2.0 * h);
        close(el.d_discount, fd_d, 1e-5, 1e-4)?;
    }

    #[test]
    fn property_pricing_invariants(
        unit_cost in 1.0f64..100.0,
        elasticity in -8.0f64..-1.15,
        scale_a in 50.0f64..5000.0,
        p_base in 5.0f64..40.0,
        responses in prop::collection::vec(
            (5.0f64..15.0, 1.0f64..10.0, 1.0f64..10.0, 1.0f64..10.0),
            3..20,
        ),
    ) {
        let p_opt = pricing::lerner_optimal_price(unit_cost, elasticity)?;
        close((p_opt - unit_cost) / p_opt, -1.0 / elasticity, 1e-12, 1e-12)?;

        // Exact constant-elasticity curve recovery and permutation invariance.
        let prices: Vec<f64> = (0..6).map(|i| p_base * (1.0 + 0.15 * i as f64)).collect();
        let quantities: Vec<f64> = prices.iter().map(|&p| scale_a * p.powf(elasticity)).collect();
        let fit = pricing::constant_elasticity_fit(&prices, &quantities)?;
        close(fit.elasticity, elasticity, 1e-10, 1e-10)?;
        close(fit.optimal_price(unit_cost)?, p_opt, 1e-10, 1e-10)?;

        let mut rev_p = prices.clone();
        let mut rev_q = quantities.clone();
        rev_p.reverse();
        rev_q.reverse();
        let fit_rev = pricing::constant_elasticity_fit(&rev_p, &rev_q)?;
        close(fit_rev.elasticity, fit.elasticity, 1e-12, 1e-12)?;

        // Van Westendorp monotonicity: PMC <= OPP <= PME and PMC <= IDP <= PME.
        let vw_rows: Vec<_> = responses
            .into_iter()
            .map(|(tc, d1, d2, d3)| {
                pricing::VanWestendorpResponse::new(tc, tc + d1, tc + d1 + d2, tc + d1 + d2 + d3)
            })
            .collect();
        let vw = pricing::van_westendorp(&vw_rows)?;
        prop_assert!(vw.pmc <= vw.opp + 1e-12 && vw.opp <= vw.pme + 1e-12);
        prop_assert!(vw.pmc <= vw.idp + 1e-12 && vw.idp <= vw.pme + 1e-12);
    }

    #[test]
    fn property_attribution_efficiency_and_permutation_invariance(
        specs in prop::collection::vec(
            (prop::collection::vec(0usize..3, 1..5), any::<bool>(), 10.0f64..300.0),
            4..20,
        ),
    ) {
        let mut journeys: Vec<attribution::Journey> = specs
            .into_iter()
            .map(|(chs, conv, val)| {
                let ts: Vec<f64> = (0..chs.len()).map(|i| i as f64 * 2.0).collect();
                attribution::Journey::with_timestamps(chs, conv, if conv { val } else { 0.0 }, ts)
            })
            .collect();
        // Ensure at least one converting and one non-converting journey across channels.
        journeys.push(attribution::Journey::with_timestamps(
            vec![0, 1, 2],
            true,
            100.0,
            vec![0.0, 1.0, 2.0],
        ));
        journeys.push(attribution::Journey::with_timestamps(
            vec![2, 0],
            false,
            0.0,
            vec![0.0, 1.0],
        ));

        let total: f64 = journeys.iter().filter(|j| j.converted).map(|j| j.value).sum();
        let ft = attribution::first_touch(&journeys, 3)?;
        let lt = attribution::last_touch(&journeys, 3)?;
        let lin = attribution::linear(&journeys, 3)?;
        let pos = attribution::position_based(&journeys, 3, 0.4, 0.4)?;
        let td = attribution::time_decay(&journeys, 3, 2.0)?;
        let sh = attribution::shapley_from_journeys(&journeys, 3)?;
        let mk = attribution::markov_attribution(&journeys, 3, 1)?;

        for res in [&ft, &lt, &lin, &pos, &td, &sh] {
            close(res.channel_shares.iter().sum(), 1.0, 1e-10, 1e-10)?;
            close(res.channel_credits.iter().sum(), total, 1e-10, 1e-8)?;
        }
        close(mk.channel_shares.iter().sum(), 1.0, 1e-10, 1e-10)?;
        close(mk.channel_credits.iter().sum(), total, 1e-10, 1e-8)?;

        // Permutation invariance of Shapley and Markov attribution.
        let mut rev = journeys.clone();
        rev.reverse();
        let sh_rev = attribution::shapley_from_journeys(&rev, 3)?;
        let mk_rev = attribution::markov_attribution(&rev, 3, 1)?;
        for i in 0..3 {
            close(sh_rev.channel_shares[i], sh.channel_shares[i], 1e-10, 1e-10)?;
            close(mk_rev.channel_shares[i], mk.channel_shares[i], 1e-10, 1e-10)?;
        }
    }

    #[test]
    fn property_experiment_statistical_identities_and_sizing_roundtrip(
        c_succ in 5u64..150,
        c_extra in 20u64..300,
        t_succ in 5u64..150,
        t_extra in 20u64..300,
        p_vals in prop::collection::vec(0.0001f64..0.9999, 2..12),
        baseline in 0.05f64..0.5,
        mde in 0.01f64..0.15,
        std_dev in 1.0f64..50.0,
        shift in -500.0f64..500.0,
    ) {
        let c_n = c_succ + c_extra;
        let t_n = t_succ + t_extra;
        let prop_test = experiment::two_proportion_test(c_succ, c_n, t_succ, t_n, 0.95)?;
        close(
            prop_test.z_statistic * prop_test.z_statistic,
            prop_test.chi_square_statistic,
            1e-10,
            1e-10,
        )?;
        prop_assert!(
            prop_test.control_interval.lower <= prop_test.control_rate + 1e-12
                && prop_test.control_rate <= prop_test.control_interval.upper + 1e-12
        );

        // Multiplicity ordering: raw <= BH <= Holm <= Bonferroni in [0, 1].
        let bonf = experiment::bonferroni_adjust(&p_vals)?;
        let holm = experiment::holm_bonferroni_adjust(&p_vals)?;
        let bh = experiment::benjamini_hochberg_adjust(&p_vals)?;
        for i in 0..p_vals.len() {
            prop_assert!(p_vals[i] <= bh[i] + 1e-12);
            prop_assert!(bh[i] <= holm[i] + 1e-12);
            prop_assert!(holm[i] <= bonf[i] + 1e-12);
            prop_assert!((0.0..=1.0).contains(&bonf[i]));
        }

        // Sample size / MDE roundtrip inversion (proportions & means).
        if baseline + mde < 0.95 {
            let ss = experiment::sample_size_proportions(baseline, mde, 0.05, 0.80, 1.0)?;
            let inv_mde = experiment::minimum_detectable_effect_proportions(
                baseline,
                ss.n_control,
                ss.n_treatment,
                0.05,
                0.80,
            )?;
            prop_assert!(inv_mde <= mde + 1e-6);
            prop_assert!(inv_mde >= mde * 0.90);
        }
        let ss_m = experiment::sample_size_means(std_dev, mde * 10.0, 0.05, 0.80, 1.0)?;
        let inv_m = experiment::minimum_detectable_effect_means(
            std_dev,
            ss_m.n_control,
            ss_m.n_treatment,
            0.05,
            0.80,
        )?;
        prop_assert!(inv_m <= mde * 10.0 + 1e-6);

        // Lin (2013) ANCOVA invariance under additive covariate shift.
        let cx = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let cy = [2.2, 4.1, 5.9, 8.3, 9.8, 12.1];
        let tx = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5];
        let ty = [4.0, 6.1, 7.8, 10.2, 11.9, 14.3];
        let cx_s: Vec<f64> = cx.iter().map(|&v| v + shift).collect();
        let tx_s: Vec<f64> = tx.iter().map(|&v| v + shift).collect();
        let lin_a = experiment::lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, experiment::RobustSe::Hc3)?;
        let lin_b = experiment::lin_ancova_test(&cy, &cx_s, &ty, &tx_s, 0.95, experiment::RobustSe::Hc3)?;
        close(lin_a.estimate, lin_b.estimate, 1e-9, 1e-9)?;
        close(lin_a.standard_error, lin_b.standard_error, 1e-9, 1e-9)?;
    }

    #[test]
    fn property_targeting_auroc_murphy_and_cutoff_identities(
        pairs in prop::collection::vec((0.01f64..0.99, any::<bool>()), 12..60),
        contact_cost in 1.0f64..20.0,
        margin_mult in 1.5f64..10.0,
    ) {
        let mut probs: Vec<f64> = pairs.iter().map(|p| p.0).collect();
        let mut outcomes: Vec<bool> = pairs.iter().map(|p| p.1).collect();
        // Guarantee both classes present.
        probs[0] = 0.95;
        outcomes[0] = true;
        probs[1] = 0.05;
        outcomes[1] = false;

        let disc = targeting::auroc_and_gini(&probs, &outcomes)?;
        let neg: Vec<f64> = probs.iter().map(|&s| -s).collect();
        let disc_neg = targeting::auroc_and_gini(&neg, &outcomes)?;
        close(disc.gini, 2.0 * disc.auroc - 1.0, 1e-12, 1e-12)?;
        close(disc.auroc + disc_neg.auroc, 1.0, 1e-12, 1e-12)?;
        prop_assert!((0.0..=1.0).contains(&disc.ks_statistic));

        // Exact Murphy binned Brier decomposition.
        let cal = targeting::calibration_diagnostics(&probs, &outcomes, 5)?;
        close(
            cal.binned_brier_score,
            cal.reliability - cal.resolution + cal.uncertainty,
            1e-11,
            1e-11,
        )?;

        // Break-even cutoff matches minimum_profitable_probability.
        let margin = contact_cost * margin_mult;
        let p_star = targeting::minimum_profitable_probability(contact_cost, margin)?;
        let profit = targeting::targeting_profit_curve(&probs, &outcomes, contact_cost, margin)?;
        close(profit.break_even_probability, p_star, 1e-12, 1e-12)?;
        prop_assert!(profit.empirical_optimal.realized_profit + 1e-9 >= profit.blanket_profit);
        prop_assert!(profit.empirical_optimal.realized_profit + 1e-9 >= profit.target_none_profit);
    }

    #[test]
    fn property_funnel_and_survival_invariants(
        drops in prop::collection::vec(0u64..200, 2..6),
        final_count in 1u64..200,
        obs_a in prop::collection::vec((0.5f64..30.0, any::<bool>()), 6..25),
        obs_b in prop::collection::vec((0.5f64..30.0, any::<bool>()), 6..25),
    ) {
        let mut counts = vec![final_count];
        for &d in &drops {
            counts.push(counts.last().unwrap() + d);
        }
        counts.reverse();
        let f = funnel::conversion_funnel(&counts, 0.95)?;
        let mut prod = 1.0;
        for step in &f.steps {
            let rate = step.step_conversion_rate.unwrap();
            prop_assert!((0.0..=1.0).contains(&rate));
            prod *= rate;
        }
        close(prod, f.overall_conversion_rate, 1e-12, 1e-12)?;

        let mut a: Vec<_> = obs_a.into_iter().map(|(t, e)| funnel::SurvivalObs::new(t, e)).collect();
        let mut b: Vec<_> = obs_b.into_iter().map(|(t, e)| funnel::SurvivalObs::new(t, e)).collect();
        a[0].event = true;
        b[0].event = true;

        let km = funnel::kaplan_meier(&a, 0.95)?;
        let mut prev_s = 1.0;
        for step in &km.steps {
            prop_assert!(step.survival <= prev_s + 1e-12);
            prop_assert!(step.survival >= 0.0);
            prop_assert!(step.std_error >= 0.0);
            prev_s = step.survival;
        }
        let rmst = km.rmst(km.max_time)?;
        prop_assert!(rmst >= 0.0 && rmst <= km.max_time + 1e-9);

        // Log-rank symmetry when swapping groups A and B.
        if let (Ok(lr_ab), Ok(lr_ba)) = (funnel::log_rank_test(&a, &b), funnel::log_rank_test(&b, &a)) {
            close(lr_ab.statistic, lr_ba.statistic, 1e-11, 1e-11)?;
            close(lr_ab.p_value, lr_ba.p_value, 1e-11, 1e-11)?;
            close(lr_ab.z_statistic, -lr_ba.z_statistic, 1e-11, 1e-11)?;
        }
    }

    #[test]
    fn property_reach_recommend_driver_and_measure_invariants(
        attr in prop::collection::vec(100.0f64..5000.0, 2..5),
        alpha in 0.2f64..2.0,
        beta in 0.5f64..3.0,
        n_baskets in 40u64..200,
        c_a in 10u64..35,
        c_b in 10u64..35,
        scale_x in 0.1f64..50.0,
    ) {
        // Huff probability simplex and new-store cannibalization conservation.
        let n_stores = attr.len();
        let dists: Vec<Vec<f64>> = (0..3)
            .map(|o| (0..n_stores).map(|s| 1.0 + ((o + s) as f64) * 1.5).collect())
            .collect();
        let demands = [1000.0, 1500.0, 800.0];
        let trade = reach::huff_trade_area(&attr, &dists, &demands, alpha, beta)?;
        for row in &trade.probabilities {
            close(row.iter().sum(), 1.0, 1e-12, 1e-12)?;
        }
        let impact = reach::huff_new_store_impact(
            &attr,
            &dists,
            &demands,
            1200.0,
            &[2.0, 3.0, 2.5],
            alpha,
            beta,
        )?;
        close(
            impact.cannibalized_demand.iter().sum(),
            impact.new_store_demand,
            1e-10,
            1e-8,
        )?;

        // MCI elasticity sum-to-zero property across brands.
        let shares = [0.45, 0.35, 0.20];
        let elas = reach::mci_elasticities(&[-1.5, 0.4], &shares)?;
        for mat in &elas {
            for col in 0..shares.len() {
                let weighted_sum: f64 = shares
                    .iter()
                    .zip(mat.iter())
                    .map(|(&s, row)| s * row[col])
                    .sum();
                close(weighted_sum, 0.0, 1e-12, 1e-12)?;
            }
        }

        // Recommend rule symmetry: lift(A->B) == lift(B->A), conf * sup(A) == sup(A,B).
        let c_ab = (c_a.min(c_b)) / 2;
        let ab = recommend::evaluate_rule(n_baskets, c_a, c_b, c_ab)?;
        let ba = recommend::evaluate_rule(n_baskets, c_b, c_a, c_ab)?;
        close(ab.lift, ba.lift, 1e-12, 1e-12)?;
        close(ab.confidence * ab.antecedent_support, ab.support, 1e-12, 1e-12)?;

        // Driver exact R^2 decomposition & predictor scale invariance.
        let x_base = [
            [1.0, 2.0, 4.0],
            [2.0, 3.5, 3.0],
            [3.0, 2.5, 5.0],
            [4.0, 5.0, 4.5],
            [5.0, 4.5, 6.0],
            [6.0, 6.5, 5.5],
            [7.0, 6.0, 7.5],
            [8.0, 8.5, 6.5],
        ];
        let y = [3.1, 4.8, 5.9, 7.6, 9.2, 10.9, 12.5, 14.1];
        let x_scaled: Vec<[f64; 3]> = x_base
            .iter()
            .map(|row| [row[0] * scale_x, row[1], row[2]])
            .collect();
        let reg = driver::driver_regression(&x_base, &y)?;
        let reg_s = driver::driver_regression(&x_scaled, &y)?;
        let jrw = driver::johnson_relative_weights(&x_base, &y)?;
        let shp = driver::shapley_r_squared(&x_base, &y)?;
        close(jrw.raw_weights.iter().sum(), reg.r_squared, 1e-10, 1e-10)?;
        close(shp.raw_weights.iter().sum(), reg.r_squared, 1e-10, 1e-10)?;
        close(reg.standardized_betas[0], reg_s.standardized_betas[0], 1e-10, 1e-10)?;

        // Measure: Varimax preserves communalities and cumulative variance explained.
        let m_data: Vec<[f64; 4]> = (0..20)
            .map(|i| {
                let f1 = (i as f64) * 0.3 - 3.0;
                let f2 = ((i * 7 % 11) as f64) * 0.4 - 2.0;
                [
                    f1 * 0.9 + f2 * 0.1 + 0.1 * ((i % 3) as f64),
                    f1 * 0.85 - f2 * 0.05 + 0.1 * (((i + 1) % 3) as f64),
                    f2 * 0.9 + f1 * 0.1 + 0.1 * (((i + 2) % 3) as f64),
                    f2 * 0.85 + f1 * 0.05 - 0.1 * ((i % 2) as f64),
                ]
            })
            .collect();
        let efa_none = measure::exploratory_factor_analysis(
            &m_data,
            &measure::EfaConfig::new(2, measure::ExtractionMethod::PrincipalComponents, measure::Rotation::None),
        )?;
        let efa_rot = measure::exploratory_factor_analysis(
            &m_data,
            &measure::EfaConfig::new(2, measure::ExtractionMethod::PrincipalComponents, measure::Rotation::Varimax),
        )?;
        for j in 0..4 {
            close(efa_none.communalities[j], efa_rot.communalities[j], 1e-9, 1e-9)?;
        }
        close(efa_none.cumulative_variance[1], efa_rot.cumulative_variance[1], 1e-9, 1e-9)?;
    }

    #[test]
    fn property_allocation_bass_clustering_conjoint_panel_positioning_invariants(
        p_bass in 0.005f64..0.08,
        q_bass in 0.1f64..0.7,
        m_bass in 100.0f64..50_000.0,
        budget in 5.0f64..40.0,
        entity_shift in -200.0f64..200.0,
    ) {
        // Bass: sum of discrete incremental adoptions equals cumulative(T).
        let bp = bass::BassParams { p: p_bass, q: q_bass, m: m_bass };
        let inc_sum: f64 = (1..=10).map(|t| bass::incremental(&bp, t).unwrap()).sum();
        let cum_10 = bass::cumulative(&bp, 10.0)?;
        close(inc_sum, cum_10, 1e-11, 1e-9)?;

        // Allocation: fixed-budget optimizer respects budget and channel bounds.
        let ch1 = allocation::ChannelSpec {
            curve: allocation::ResponseCurve::Exponential { min: 0.0, max: 100.0, rate: 0.25 },
            unit_cost: 1.0,
            unit_margin: 3.0,
            min_effort: 0.0,
            max_effort: Some(25.0),
        };
        let ch2 = allocation::ChannelSpec {
            curve: allocation::ResponseCurve::Adbudg {
                min: 0.0,
                max: 120.0,
                shape: 0.8,
                half_saturation: 5.0,
            },
            unit_cost: 1.0,
            unit_margin: 2.5,
            min_effort: 0.0,
            max_effort: Some(25.0),
        };
        let alloc = allocation::optimize_fixed_budget(&[ch1, ch2], budget)?;
        prop_assert!(alloc.total_cost <= budget + 1e-8);
        for &e in &alloc.efforts {
            prop_assert!((0.0..=25.0 + 1e-8).contains(&e));
        }

        // Panel fixed effects: adding an entity-specific constant leaves slope beta unchanged.
        let base_obs = vec![
            panel::PanelObservation { entity_id: 0, y: 2.0, x: vec![1.0] },
            panel::PanelObservation { entity_id: 0, y: 4.5, x: vec![2.0] },
            panel::PanelObservation { entity_id: 0, y: 6.2, x: vec![3.0] },
            panel::PanelObservation { entity_id: 1, y: 5.1, x: vec![1.0] },
            panel::PanelObservation { entity_id: 1, y: 7.4, x: vec![2.0] },
            panel::PanelObservation { entity_id: 1, y: 9.8, x: vec![3.0] },
        ];
        let shifted_obs: Vec<_> = base_obs
            .iter()
            .map(|o| panel::PanelObservation {
                entity_id: o.entity_id,
                y: o.y + if o.entity_id == 0 { entity_shift } else { -entity_shift },
                x: o.x.clone(),
            })
            .collect();
        let fe1 = panel::fixed_effects(&panel::PanelData::new(base_obs)?)?;
        let fe2 = panel::fixed_effects(&panel::PanelData::new(shifted_obs)?)?;
        close(fe1.coefficients[0], fe2.coefficients[0], 1e-10, 1e-10)?;

        // Conjoint share rules all sum to 1.0.
        let levels = [2, 2];
        let profiles = [[0, 0], [0, 1], [1, 0], [1, 1]];
        let ratings = [[2.0, 5.0, 4.0, 8.0], [3.0, 4.5, 6.0, 9.0]];
        let cfit = conjoint::fit_conjoint(&levels, &profiles, &ratings, 0.0)?;
        for rule in [
            conjoint::ShareRule::FirstChoice,
            conjoint::ShareRule::Btl,
            conjoint::ShareRule::Logit { scale: 1.0 },
        ] {
            let sim = conjoint::simulate_shares(&cfit, &[[0, 1], [1, 0]], rule, None, None, None)?;
            close(sim.shares.iter().sum(), 1.0, 1e-12, 1e-12)?;
        }

        // Clustering & positioning basic structural invariants.
        let pts = [[0.0, 0.0], [0.2, 0.1], [5.0, 5.0], [5.2, 4.9], [10.0, 0.0], [9.8, 0.2]];
        let km = clustering::kmeans(&pts, &clustering::KMeansConfig::new(3))?;
        prop_assert!(km.inertia >= 0.0 && km.inertia.is_finite());
        let map = positioning::perceptual_map(
            &[[5.0, 1.0, 3.0], [1.0, 5.0, 2.0], [3.0, 3.0, 5.0], [4.0, 2.0, 4.0]],
            &positioning::PerceptualMapConfig::new(2, true),
        )?;
        prop_assert!(map.explained_variance_ratio[0] >= map.explained_variance_ratio[1] - 1e-12);
        prop_assert!(map.cumulative_variance_ratio[1] <= 1.0 + 1e-12);
    }

    #[test]
    fn property_adversarial_extreme_and_nonfinite_inputs_never_panic(
        bad in prop_oneof![
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
            Just(-0.0),
            Just(f64::MIN_POSITIVE),
            Just(5e-324),
            Just(1e308),
            Just(-1e308),
        ],
    ) {
        // 1. clv_prep
        let _ = clv_prep::unix_seconds_f64_to_epoch_day(bad);
        let _ = clv_prep::TimeUnit::CustomDays(bad).period_days();
        let _ = clv_prep::prepare_cbs(
            &[clv_prep::Transaction::new(1, 0, bad)],
            &clv_prep::CbsConfig::new(10, clv_prep::TimeUnit::Days)?,
        );
        let _ = clv_prep::prepare_rfm_inputs(
            &[clv_prep::Transaction::new(1, 0, bad)],
            &clv_prep::RfmConfig::new(10),
        );

        // 2. clv_extended & projections
        let _ = clv_extended::effective_period_discount_rate(bad, 12);
        let _ = clv_extended::continuous_discount_rate(bad, 12);
        let _ = clv_extended::growing_margin_clv(&clv_extended::GrowingMarginSpec {
            initial_margin: bad,
            retention: 0.8,
            growth_rate: 0.0,
            discount_rate: 0.1,
            retention_cost: 0.0,
            acquisition_cost: 0.0,
            timing: clv_extended::Timing::EndOfPeriod,
            horizon: None,
        });
        let _ = projections::npv(&[-100.0, bad, 50.0], 0.1);
        let _ = projections::irr(&[-100.0, bad, 150.0]);
        let _ = projections::payback_period(&[-100.0, bad, 150.0], Some(0.1));

        // 3. bgcnbdk & markov
        let _ = bgcnbdk::BgCnbdKParams::new(2, bad, 1.0, 1.0, 1.0);
        let _ = bgcnbdk::CustomerHistory::new(1, bad, 10.0);
        let _ = markov::TransitionMatrix::from_rows(&[[bad, 1.0 - bad], [0.0, 1.0]]);

        // 4. pricing, attribution, experiment, targeting, funnel
        let _ = pricing::lerner_optimal_price(bad, -2.0);
        let _ = pricing::constant_elasticity_fit(&[1.0, 2.0, 3.0], &[10.0, bad, 5.0]);
        let _ = pricing::van_westendorp(&[pricing::VanWestendorpResponse::new(bad, 2.0, 3.0, 4.0)]);
        let _ = pricing::gabor_granger(&[1.0, 2.0], &[bad, 0.5], Some(0.5));

        let _ = attribution::time_decay(
            &[attribution::Journey::with_timestamps(vec![0, 1], true, bad, vec![0.0, 1.0])],
            2,
            1.0,
        );
        let _ = attribution::shapley_attribution(&[0.0, bad, 1.0, 2.0], 2);

        let _ = experiment::welch_t_test(&[1.0, bad, 3.0], &[2.0, 3.0, 4.0], 0.95);
        let _ = experiment::cuped_test(&[1.0, 2.0, 3.0], &[bad, 2.0, 3.0], &[2.0, 3.0, 4.0], &[1.0, 2.0, 3.0], 0.95);
        let _ = experiment::bonferroni_adjust(&[0.05, bad]);
        let _ = experiment::sample_size_proportions(bad, 0.05, 0.05, 0.8, 1.0);

        let _ = targeting::auroc_and_gini(&[bad, 0.5, 0.2], &[true, false, true]);
        let _ = targeting::targeting_profit_curve(&[bad, 0.5], &[true, false], 5.0, 20.0);
        let _ = targeting::calibration_diagnostics(&[bad, 0.5], &[true, false], 2);

        let _ = funnel::kaplan_meier(&[funnel::SurvivalObs::new(bad, true)], 0.95);
        let _ = funnel::wilson_interval(5, 10, bad);

        // 5. reach, recommend, driver, measure, allocation, bass, clustering, conjoint, panel, positioning
        let _ = reach::huff_probabilities(&[bad, 10.0], &[[1.0, 2.0]], 1.0, 2.0);
        let _ = recommend::item_similarity_matrix(
            &[&[(0, bad), (1, 2.0)][..]],
            2,
            recommend::SimilarityMetric::Cosine,
            0.0,
        );
        let _ = driver::driver_regression(&[[1.0, bad], [2.0, 3.0], [4.0, 5.0]], &[1.0, 2.0, 3.0]);
        let _ = measure::scale_reliability(&[[1.0, bad], [2.0, 3.0], [4.0, 5.0]]);
        let _ = allocation::calibrate_exponential(bad, 1.0, 5.0, 10.0);
        let _ = bass::cumulative(&bass::BassParams { p: bad, q: 0.3, m: 100.0 }, 5.0);
        let _ = clustering::kmeans(&[[bad, 1.0], [2.0, 3.0]], &clustering::KMeansConfig::new(2));
        let _ = conjoint::fit_conjoint(&[2], &[[0], [1]], &[[bad, 2.0]], 0.0);
        let _ = panel::PanelData::new(vec![panel::PanelObservation {
            entity_id: 0,
            y: bad,
            x: vec![1.0],
        }]);
        let _ = positioning::perceptual_map(
            &[[bad, 1.0], [2.0, 3.0]],
            &positioning::PerceptualMapConfig::new(1, true),
        );

        // 6. customer_equity, bundling, decision, bgnbd_complaints, tracking, Hill, and CART
        let _ = marketing::customer_equity::CeilingCurve::new(bad, 0.05);
        let _ = marketing::bundling::reference_price_utility(
            bad,
            50.0,
            40.0,
            marketing::bundling::ReferencePriceParams::new(1.0, 1.0, 2.25)
                .expect("valid reference-price params"),
        );
        let _ = marketing::decision::DecisionProblem::new(
            vec![bad, 0.5],
            vec![vec![10.0, 0.0], vec![0.0, 0.0]],
        );
        let _ = marketing::bgnbd_complaints::ComplaintParams::new(
            bad, 5.0, 1.0, 2.0, 1.0, 2.0, 1.0, 5.0, 1.0, 2.0,
        );
        let _ = marketing::tracking::kish_summary(&[bad, 1.0, 2.0]);
        let _ = allocation::ResponseCurve::Hill {
            max: bad,
            half_saturation: 10.0,
            shape: 1.5,
        }
        .evaluate(5.0);
        let _ = targeting::fit_classification_tree(
            &[&[bad, 1.0], &[2.0, 3.0]],
            &[false, true],
            &targeting::CartConfig::default(),
        );

        // Explicitly confirm non-finite inputs are refused across representative entry points.
        if !bad.is_finite() {
            prop_assert!(clv_extended::effective_period_discount_rate(bad, 12).is_err());
            prop_assert!(projections::npv(&[-100.0, bad, 50.0], 0.1).is_err());
            prop_assert!(pricing::lerner_optimal_price(bad, -2.0).is_err());
            prop_assert!(experiment::bonferroni_adjust(&[0.05, bad]).is_err());
            prop_assert!(targeting::auroc_and_gini(&[bad, 0.5], &[true, false]).is_err());
            prop_assert!(funnel::kaplan_meier(&[funnel::SurvivalObs::new(bad, true)], 0.95).is_err());
            prop_assert!(driver::driver_regression(&[[1.0, bad], [2.0, 3.0], [4.0, 5.0]], &[1.0, 2.0, 3.0]).is_err());
            prop_assert!(measure::scale_reliability(&[[1.0, bad], [2.0, 3.0], [4.0, 5.0]]).is_err());
            prop_assert!(marketing::customer_equity::CeilingCurve::new(bad, 0.05).is_err());
            prop_assert!(
                marketing::bundling::reference_price_utility(
                    bad,
                    50.0,
                    40.0,
                    marketing::bundling::ReferencePriceParams::new(1.0, 1.0, 2.25)
                .expect("valid reference-price params"),
                )
                .is_err()
            );
            prop_assert!(marketing::tracking::kish_summary(&[bad, 1.0]).is_err());
            prop_assert!(marketing::bgnbd_complaints::MbgNbdParams::new(bad, 5.0, 1.0, 2.0).is_err());
        }

        // Cross-check RFM with clv_prep on valid synthetic data when bad is finite and positive.
        if bad.is_finite() && (1.0..=1e6).contains(&bad) {
            let rfm_in = clv_prep::prepare_rfm_inputs(
                &[
                    clv_prep::Transaction::new(1, 0, bad),
                    clv_prep::Transaction::new(2, 5, bad * 2.0),
                ],
                &clv_prep::RfmConfig::new(10),
            )?;
            let scores = rfm_in.score(2, rfm::Scoring::Independent)?;
            prop_assert_eq!(scores.len(), 2);
        }
    }

    #[test]
    fn property_new_modules_core_mathematical_invariants(
        p0 in 0.1f64..0.9,
        v1 in 10.0f64..80.0,
        v2 in 10.0f64..80.0,
        c1 in 1.0f64..8.0,
        c2 in 1.0f64..8.0,
        w1 in 0.5f64..5.0,
        w2 in 0.5f64..5.0,
        w3 in 0.5f64..5.0,
        scale in 0.25f64..64.0,
        hill_k in 2.0f64..40.0,
        hill_s in 0.4f64..3.5,
    ) {
        // 1. Decision VoI invariant: 0 <= EVSI <= EVPI for any noisy binary signal.
        let problem = marketing::decision::DecisionProblem::new(
            vec![p0, 1.0 - p0],
            vec![vec![100.0, -50.0], vec![0.0, 0.0]],
        )?;
        let evpi_val = marketing::decision::evpi(&problem)?;
        let evsi_res = marketing::decision::evsi(
            &problem,
            &[vec![0.8, 0.2], vec![0.3, 0.7]],
            0.0,
        )?;
        prop_assert!(evpi_val >= -1e-12);
        prop_assert!(evsi_res.evsi >= -1e-12);
        prop_assert!(evsi_res.evsi <= evpi_val + 1e-9);

        // 2. Bundling dominance invariant: Mixed Bundling profit >= max(Pure Components, Pure Bundling).
        let profiles = [
            marketing::bundling::ReservationProfile::additive(v1, v2),
            marketing::bundling::ReservationProfile::additive(v2, v1),
            marketing::bundling::ReservationProfile::additive(0.5 * (v1 + v2), 0.5 * (v1 + v2)),
        ];
        let cmp = marketing::bundling::compare_bundling_strategies(
            &profiles,
            marketing::bundling::UnitCosts::additive(c1, c2),
        )?;
        let best_pure = cmp.pure_components.profit.max(cmp.pure_bundling.profit);
        prop_assert!(cmp.mixed_bundling.profit + 1e-8 >= best_pure);

        // 3. Kish effective sample size scale invariance & deff >= 1.
        let k_base = marketing::tracking::kish_summary(&[w1, w2, w3])?;
        let k_scaled = marketing::tracking::kish_summary(&[w1 * scale, w2 * scale, w3 * scale])?;
        prop_assert!(k_base.design_effect >= 1.0 - 1e-12);
        close(k_base.effective_sample_size, k_scaled.effective_sample_size, 1e-12, 1e-12)?;

        // 4. Hill exact half-saturation and elasticity identities.
        let hill = allocation::ResponseCurve::Hill {
            max: 200.0,
            half_saturation: hill_k,
            shape: hill_s,
        };
        close(hill.evaluate(hill_k)?, 100.0, 1e-12, 1e-12)?;
        close(hill.elasticity(hill_k)?, 0.5 * hill_s, 1e-12, 1e-12)?;

        // 5. Van Oest & Knox complaint monotonicity: a recent complaint strictly reduces P(active at T)
        //    when u_c / (u_c + v_c) > u_p / (u_p + v_p).
        let cp = marketing::bgnbd_complaints::ComplaintParams::new(
            0.9, 8.0, 0.6, 5.0, 0.4, 4.0, 0.4, 15.0, 3.0, 1.5,
        )?;
        let h_clean = marketing::bgnbd_complaints::ComplaintHistory::new(2, 0, 0, false, 15.0, 30.0)?;
        let h_comp = marketing::bgnbd_complaints::ComplaintHistory::new(2, 1, 0, true, 15.0, 30.0)?;
        let p_clean = marketing::bgnbd_complaints::probability_active(&cp, &h_clean, 0.0)?;
        let p_comp = marketing::bgnbd_complaints::probability_active(&cp, &h_comp, 0.0)?;
        prop_assert!(p_comp < p_clean);
    }
}
