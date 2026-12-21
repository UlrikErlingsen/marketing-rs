//! End-to-end customer lifetime value pipeline: raw transaction and subscription preparation
//! (`clv_prep`), lifetime and spending models (`bgnbd`, `pareto_nbd`, `bgcnbdk`, `bgbb`, `sbg`,
//! `gamma_gamma`), unified discounted residual CLV (`clv_extended`), and multi-cohort accounting
//! projections and valuation (`projections`).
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

use marketing::clv_extended::{
    DiscountedHorizon, GrowingMarginSpec, SbgValuationPoint, SpendMarginSpec, Timing,
    ZeroRepeatFallback, bgcnbdk_clv, bgnbd_clv, clv_elasticities, continuous_discount_rate,
    effective_period_discount_rate, growing_margin_clv, pareto_nbd_clv, sbg_clv, sbg_cohort_value,
};
use marketing::clv_prep::{
    BgBbConfig, CbsConfig, CivilDate, NegativeAmountPolicy, RfmConfig, Subscription, TimeUnit,
    Transaction, prepare_bgbb_summaries, prepare_cbs_split, prepare_rfm_inputs, prepare_sbg_cohort,
};
use marketing::projections::{
    CohortPlan, ProjectionConfig, SurvivalModel, irr, npv, payback_period, profitability_index,
    project_cohorts, unit_economics,
};
use marketing::{bgbb, bgcnbdk, bgnbd, clv, gamma_gamma, pareto_nbd, rfm};

/// Simple deterministic PRNG (xorshift64*) for reproducible synthetic data.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1_u64 << 53) as f64)
    }

    fn exp(&mut self, rate: f64) -> f64 {
        -self.uniform().ln() / rate
    }
}

fn synthetic_transactions(start_day: i64, end_day: i64, n_customers: u64) -> Vec<Transaction> {
    let mut rng = Rng(0x5EED_C1F0_0400_0001);
    let mut txns = Vec::new();
    let cal_span = 180; // Acquire customers across the first 180 days.

    for cid in 1..=n_customers {
        let acq_offset = (rng.uniform() * cal_span as f64) as i64;
        let first_day = start_day + acq_offset;

        // Heterogeneous latent purchase rate, bimodal dropout probability, and average spend.
        let lambda = 0.008 + 0.055 * rng.uniform().powi(2);
        let p_drop = if rng.uniform() < 0.45 {
            0.03 + 0.05 * rng.uniform()
        } else {
            0.40 + 0.45 * rng.uniform()
        };
        let mean_spend = 25.0 + 95.0 * rng.uniform();

        // Acquisition order.
        let init_amount = (mean_spend * (0.7 + 0.6 * rng.uniform())).max(5.0);
        txns.push(Transaction::new(cid, first_day, init_amount));

        let mut day = first_day;
        loop {
            let gap = rng.exp(lambda).ceil().max(1.0) as i64;
            day += gap;
            if day > end_day {
                break;
            }
            let amount = (mean_spend * (0.65 + 0.7 * rng.uniform())).max(5.0);
            txns.push(Transaction::new(cid, day, amount));

            // Occasional same-day add-on item (aggregated by clv_prep into one order).
            if rng.uniform() < 0.12 {
                txns.push(Transaction::new(cid, day, 12.0));
            }
            // Occasional partial refund on the same day.
            if rng.uniform() < 0.05 {
                txns.push(Transaction::new(cid, day, -4.0));
            }

            if rng.uniform() < p_drop {
                break;
            }
        }
    }

    txns
}

fn synthetic_subscriptions(cohort_start: i64, n_subscribers: usize) -> Vec<Subscription> {
    let mut rng = Rng(0x5EED_5B60_0400_0002);
    let mut subs = Vec::with_capacity(n_subscribers);
    for _ in 0..n_subscribers {
        // Heterogeneous monthly churn probabilities from a mixture of sticky and casual subscribers.
        let theta = if rng.uniform() < 0.55 {
            0.05 + 0.06 * rng.uniform()
        } else {
            0.22 + 0.18 * rng.uniform()
        };
        let mut period = 1_i64;
        let mut end_day = None;
        while period <= 12 {
            if rng.uniform() < theta {
                end_day = Some(cohort_start + period * 30 - 1);
                break;
            }
            period += 1;
        }
        subs.push(Subscription {
            start_day: cohort_start,
            end_day,
        });
    }
    subs
}

fn main() -> Result<(), marketing::Error> {
    println!("=== 1. Data Preparation (clv_prep) ===");
    let start_date = CivilDate::new(2025, 1, 1)?;
    let cal_end_date = CivilDate::new(2025, 9, 10)?; // 36 weeks
    let holdout_end_date = CivilDate::new(2025, 12, 31)?; // +16 weeks holdout

    let start_day = start_date.to_days_since_epoch();
    let holdout_end_day = holdout_end_date.to_days_since_epoch();
    let transactions = synthetic_transactions(start_day, holdout_end_day, 240);

    let cbs_config = CbsConfig::from_date(cal_end_date, TimeUnit::Weeks)?
        .with_holdout_date(holdout_end_date)?
        .with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket);
    let cbs_split = prepare_cbs_split(&transactions, &cbs_config)?;
    println!(
        "Prepared {} calibration customers ({} raw transactions, {} zero-tenure excluded)",
        cbs_split.customers.len(),
        transactions.len(),
        cbs_split.zero_tenure_excluded
    );

    // Quick descriptive RFM snapshot on the same transaction log.
    let rfm_config = RfmConfig::from_date(cal_end_date)?
        .with_window_start_date(start_date)?
        .with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket);
    let rfm_inputs = prepare_rfm_inputs(&transactions, &rfm_config)?;
    let rfm_scores = rfm_inputs.score(5, rfm::Scoring::Independent)?;
    let top_rfm = rfm_scores
        .iter()
        .filter(|s| s.segment().as_deref() == Some("1-1-1"))
        .count();
    println!("RFM '1-1-1' top-tier customers: {top_rfm}");

    // Discrete-opportunity BG/BB preparation (6 bimonthly opportunities of 60 days each).
    let bgbb_config = BgBbConfig::uniform(start_day, 60, 6)?
        .with_negative_amount_policy(NegativeAmountPolicy::NetWithinBucket);
    let bgbb_prep = prepare_bgbb_summaries(&transactions, &bgbb_config)?;
    let bgbb_histories = bgbb_prep.to_bgbb_histories()?;

    // Contractual subscription cohort preparation for sBG (12 monthly renewals).
    let subscriptions = synthetic_subscriptions(start_day, 800);
    let sbg_cohort = prepare_sbg_cohort(&subscriptions, start_day + 360, 30.0)?;
    println!(
        "sBG cohort: {} subscribers across {} renewal periods (final retention {:.1}%)",
        sbg_cohort.cohort_size(),
        sbg_cohort.observed_periods(),
        sbg_cohort
            .retention_rates()
            .last()
            .copied()
            .flatten()
            .unwrap_or(0.0)
            * 100.0
    );

    println!("\n=== 2. Lifetime & Spending Models ===");
    let bgnbd_histories = cbs_split.to_bgnbd_histories()?;
    let bgcnbdk_histories = cbs_split.to_bgcnbdk_histories()?;
    let gg_histories = cbs_split.to_gamma_gamma_histories();

    let bgnbd_fit = bgnbd::fit(&bgnbd_histories)?;
    let bgnbd_params = bgnbd_fit.parameters();
    println!(
        "BG/NBD fit: status={:?}, r={:.3}, alpha={:.3}, a={:.3}, b={:.3}",
        bgnbd_fit.status(),
        bgnbd_params.r,
        bgnbd_params.alpha,
        bgnbd_params.a,
        bgnbd_params.b
    );

    // BG/CNBD-k selects regularity k (k = 1 reduces to BG/NBD; k > 1 captures regular inter-purchase spacing).
    // One order per distinct calendar day in this example.
    let mut dates = std::collections::BTreeMap::new();
    for tx in &transactions {
        if tx.day <= cbs_config.calibration_end {
            dates
                .entry(tx.customer_id)
                .or_insert_with(std::collections::BTreeSet::new)
                .insert(tx.day);
        }
    }
    let logs: Vec<f64> = cbs_split
        .customers
        .iter()
        .map(|row| {
            let days = &dates[&row.calibration.customer_id];
            days.iter()
                .zip(days.iter().skip(1))
                .map(|(a, b)| ((b - a) as f64 / cbs_config.period_days).ln())
                .sum()
        })
        .collect();
    let bgcnbdk_fit = bgcnbdk::fit_selecting_k(&bgcnbdk_histories, &[1, 2], &logs)?;
    println!(
        "BG/CNBD-k fit: selected k={}, r={:.3}, alpha={:.3}, a={:.3}, b={:.3}, AIC={:.2}",
        bgcnbdk_fit.params.k,
        bgcnbdk_fit.params.r,
        bgcnbdk_fit.params.alpha,
        bgcnbdk_fit.params.a,
        bgcnbdk_fit.params.b,
        bgcnbdk_fit.aic
    );

    let bgbb_fit = bgbb::fit(&bgbb_histories)?;
    if let Some(limit_model) = bgbb_fit.limit_model() {
        println!(
            "BG/BB fit: status={:?}, kept limit={limit_model:?}",
            bgbb_fit.status()
        );
    } else {
        let bgbb_params = bgbb_fit.parameters();
        println!(
            "BG/BB fit: status={:?}, alpha={:.3}, beta={:.3}, gamma={:.3}, delta={:.3}",
            bgbb_fit.status(),
            bgbb_params.alpha,
            bgbb_params.beta,
            bgbb_params.gamma,
            bgbb_params.delta
        );
    }

    let sbg_fit = sbg_cohort.fit()?;
    let sbg_params = sbg_fit.parameters();
    println!(
        "sBG fit: status={:?}, alpha={:.3}, beta={:.3}",
        sbg_fit.status(),
        sbg_params.alpha,
        sbg_params.beta
    );

    let gg_fit = gamma_gamma::fit(&gg_histories)?;
    let gg_params = gg_fit.parameters();
    let pop_spend = gamma_gamma::population_mean(gg_params)?;
    println!(
        "Gamma-Gamma fit: status={:?}, p={:.3}, q={:.3}, v={:.3}, population mean spend=${:.2}",
        gg_fit.status(),
        gg_params.p,
        gg_params.q,
        gg_params.v,
        pop_spend
    );

    // Holdout check: compare BG/NBD aggregate predicted holdout purchases against actual holdout purchases.
    let actual_holdout: f64 = cbs_split
        .customers
        .iter()
        .map(|c| f64::from(c.holdout_transactions))
        .sum();
    let predicted_holdout: f64 = cbs_split
        .customers
        .iter()
        .map(|c| {
            let h = c.calibration.to_bgnbd_history()?;
            Ok(bgnbd::predict(bgnbd_params, h, c.holdout_duration)?.expected_purchases)
        })
        .collect::<Result<Vec<_>, marketing::Error>>()?
        .into_iter()
        .sum();
    println!(
        "Holdout check (16 weeks): actual={actual_holdout:.0}, BG/NBD predicted={predicted_holdout:.1}"
    );

    println!("\n=== 3. Unified Discounted Residual CLV (clv_extended) ===");
    let annual_wacc = 0.12;
    let weekly_rate = effective_period_discount_rate(annual_wacc, 52)?;
    let weekly_continuous = continuous_discount_rate(annual_wacc, 52)?;
    let bimonthly_rate = effective_period_discount_rate(annual_wacc, 6)?;
    let monthly_rate = effective_period_discount_rate(annual_wacc, 12)?;

    // Pick a repeat customer from the prepared calibration base.
    let sample = cbs_split
        .customers
        .iter()
        .find(|c| c.calibration.x >= 3)
        .expect("synthetic base has repeat buyers");
    let spend_spec = SpendMarginSpec {
        gamma_gamma: gg_params,
        observed_mean_spend: sample.calibration.monetary_mean,
        profit_margin: 0.35,
        zero_repeat_fallback: ZeroRepeatFallback::PriorMean,
    };

    let bgnbd_h = sample.calibration.to_bgnbd_history()?;
    let bgnbd_52w = bgnbd_clv(
        bgnbd_params,
        bgnbd_h,
        DiscountedHorizon::DiscreteFinite {
            rate_per_period: weekly_rate,
            periods: 52,
        },
        &spend_spec,
    )?;
    let bgnbd_inf = bgnbd_clv(
        bgnbd_params,
        bgnbd_h,
        DiscountedHorizon::ContinuousInfinite {
            continuous_rate: weekly_continuous,
        },
        &spend_spec,
    )?;
    assert!(bgnbd_inf.clv >= bgnbd_52w.clv);

    // Pareto/NBD residual CLV with comparable continuous-time parameters.
    let pareto_params = pareto_nbd::Parameters {
        r: bgnbd_params.r,
        alpha: bgnbd_params.alpha,
        s: 0.85,
        beta: 18.0,
    };
    let pareto_h = sample.calibration.to_pareto_nbd_history()?;
    let pareto_inf = pareto_nbd_clv(
        pareto_params,
        pareto_h,
        DiscountedHorizon::ContinuousInfinite {
            continuous_rate: weekly_continuous,
        },
        &spend_spec,
    )?;

    let bgcnbdk_h = sample.calibration.to_bgcnbdk_history()?;
    let bgcnbdk_52w = bgcnbdk_clv(
        &bgcnbdk_fit.params,
        &bgcnbdk_h,
        weekly_rate,
        52,
        &spend_spec,
    )?;

    let bgbb_customer = bgbb_prep
        .customers
        .iter()
        .find(|c| c.x >= 1)
        .expect("synthetic base has repeat BG/BB buyers");
    let bgbb_h = bgbb_customer.to_bgbb_history()?;
    let bgbb_fc = bgbb_fit.discounted_expected_purchases(bgbb_h, bimonthly_rate)?;
    let bgbb_expected_spend = if let Some(obs_mean) = bgbb_customer.monetary_mean {
        gg_fit.conditional_mean(bgbb_customer.x, obs_mean)?.mean
    } else {
        gg_fit.population_mean()?.mean
    };
    let bgbb_inf_clv =
        clv::discounted_transactions_value(0.35, bgbb_expected_spend, bgbb_fc.value.value)?;

    let sbg_new = sbg_clv(
        sbg_params,
        monthly_rate,
        SbgValuationPoint::BeforeAcquisition,
        45.0,
        5.0,
        120.0,
    )?;
    let sbg_cohort_val = sbg_cohort_value(sbg_params, monthly_rate, 1_000.0, 45.0, 5.0, 120.0)?;
    assert!((sbg_cohort_val.per_customer_net_clv - sbg_new.net_clv).abs() < 1e-9);

    println!(
        "Sample customer (x={}, t_x={:.1}w, T={:.1}w, mean_spend=${:.2}):",
        sample.calibration.x,
        sample.calibration.t_x,
        sample.calibration.t_cal,
        sample.calibration.monetary_mean.unwrap_or(0.0)
    );
    println!(
        "  BG/NBD 52-week CLV=${:.2}, infinite CLV=${:.2}",
        bgnbd_52w.clv, bgnbd_inf.clv
    );
    println!("  Pareto/NBD infinite CLV=${:.2}", pareto_inf.clv);
    println!(
        "  BG/CNBD-k (k={}) 52-week CLV=${:.2}",
        bgcnbdk_fit.params.k, bgcnbdk_52w.clv
    );
    println!(
        "  sBG subscriber net CLV=${:.2} (1,000-customer cohort net value=${:.0})",
        sbg_new.net_clv, sbg_cohort_val.total_net_value
    );
    println!(
        "BG/BB sample customer (n={}, tx={}, x={}, mean_spend=${:.2}):\n  BG/BB infinite CLV=${:.2}{}",
        bgbb_h.opportunities,
        bgbb_h.last_repeat_opportunity,
        bgbb_h.repeat_purchases,
        bgbb_customer.monetary_mean.unwrap_or(0.0),
        bgbb_inf_clv,
        bgbb_fc
            .warning
            .map_or_else(String::new, |limit| format!(" (at model limit {limit:?})"))
    );

    // Growing-margin CLV and exact sensitivities (elasticities).
    let gm_spec = GrowingMarginSpec {
        initial_margin: 45.0,
        retention: 0.85,
        growth_rate: 0.01,
        discount_rate: monthly_rate,
        retention_cost: 5.0,
        acquisition_cost: 120.0,
        timing: Timing::EndOfPeriod,
        horizon: None,
    };
    let gm = growing_margin_clv(&gm_spec)?;
    let elast = clv_elasticities(&gm_spec)?;
    assert!((gm.net_clv - elast.net_clv).abs() < 1e-10);
    println!(
        "Growing-margin CLV=${:.2} | elasticities: retention={:.2}, margin={:.2}, discount={:.2}",
        gm.net_clv, elast.retention_elasticity, elast.margin_elasticity, elast.discount_elasticity
    );

    println!("\n=== 4. Customer-Based Accounting Projections & Valuation (projections) ===");
    let cohorts: Vec<CohortPlan> = (0..4)
        .map(|q| CohortPlan {
            acquisition_period: q * 3,
            initial_customers: 500.0 + 100.0 * (q as f64),
            cac_per_customer: 120.0,
            revenue_per_active: 60.0,
            variable_cost_rate: 0.25,
            retention_cost_per_active: 5.0,
            revenue_growth_rate: 0.005,
            survival: SurvivalModel::ShiftedBetaGeometric {
                alpha: sbg_params.alpha,
                beta: sbg_params.beta,
            },
        })
        .collect();

    let proj_cfg = ProjectionConfig {
        horizon: 24,
        discount_rate: monthly_rate,
        fixed_overhead_per_period: 12_000.0,
        tax_rate: 0.22,
        terminal_growth_rate: Some(0.002),
    };
    let proj = project_cohorts(&cohorts, &proj_cfg)?;
    let ue = unit_economics(&cohorts[0], 24, monthly_rate, 12)?;

    let fcf_stream: Vec<f64> = proj.periods.iter().map(|p| p.free_cash_flow).collect();
    let operating_npv = npv(&fcf_stream, monthly_rate)?;
    assert!((operating_npv - proj.operating_npv).abs() < 1e-6);

    // Single-cohort cash-flow stream has one initial outflow followed by inflows (unique IRR).
    let cohort0_proj = project_cohorts(
        &cohorts[..1],
        &ProjectionConfig {
            horizon: 24,
            discount_rate: monthly_rate,
            fixed_overhead_per_period: 0.0,
            tax_rate: 0.0,
            terminal_growth_rate: None,
        },
    )?;
    let cohort0_cf: Vec<f64> = cohort0_proj
        .periods
        .iter()
        .map(|p| p.free_cash_flow)
        .collect();
    let cohort_irr = irr(&cohort0_cf)?;
    let payback = payback_period(&cohort0_cf, Some(monthly_rate))?;
    let pi = profitability_index(&cohort0_cf, monthly_rate)?;

    println!(
        "24-month projection (4 cohorts): revenue=${:.0}, customer equity NPV=${:.0}, enterprise value=${:.0}",
        proj.total_revenue, proj.customer_equity_npv, proj.enterprise_value
    );
    println!(
        "Cohort 0 cash-flow metrics: operating NPV=${:.0}, monthly IRR={:.2}%, discounted payback={:?} mo, PI={:.2}",
        cohort0_proj.operating_npv,
        cohort_irr * 100.0,
        payback.map(|p| (p * 10.0).round() / 10.0),
        pi
    );
    println!(
        "Cohort 0 unit economics: gross LTV=${:.2}, net LTV=${:.2}, LTV/CAC={:.2}x, payback={:?} mo",
        ue.gross_ltv,
        ue.net_ltv,
        ue.ltv_cac_ratio.unwrap_or(0.0),
        ue.cac_payback_periods_discounted
            .map(|p| (p * 10.0).round() / 10.0)
    );

    Ok(())
}
