// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Release-mode timing sweep of the modules added in 0.4.0 and of the 0.4.0 speedups.
//!
//! Run in release mode to print the timings:
//! `cargo test --locked --release --test timing_04_sweep -- --ignored --nocapture`

use marketing::{
    allocation, attribution, bass, bgbb, bgcnbdk, bgnbd, clustering, clv_extended, clv_prep,
    conjoint, driver, experiment, funnel, gamma_gamma, logistic, markov, measure, panel,
    pareto_nbd, positioning, pricing, projections, reach, recommend, sbg, targeting,
};
use std::hint::black_box;
use std::time::Instant;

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

    fn normal(&mut self) -> f64 {
        let mut s = 0.0;
        for _ in 0..6 {
            s += self.uniform();
        }
        (s - 3.0) * 2.0_f64.sqrt()
    }
}

fn bench<F, R>(label: &str, f: F) -> R
where
    F: FnOnce() -> R,
{
    let t0 = Instant::now();
    let res = f();
    let dt = t0.elapsed();
    eprintln!("  {label:<58} {:>9.3} ms", dt.as_secs_f64() * 1_000.0);
    black_box(&res);
    res
}

#[test]
#[ignore = "0.4.0 release-mode performance sweep; run with cargo test --locked --release --test timing_04_sweep -- --ignored --nocapture"]
fn sweep_04_module_timings() {
    let mut rng = Rng(0x0400_BE4C_5EED_0001);
    eprintln!("\n=== 0.4.0 Release-Mode Performance Sweep ===");

    // 1. clv_prep: 100,000 raw transactions -> CBS split, BG/BB, RFM; 20,000 subscriptions -> sBG cohort.
    let n_txns = 100_000;
    let txns: Vec<clv_prep::Transaction> = (0..n_txns)
        .map(|i| {
            let cid = (i as u64) % 10_000 + 1;
            let day = 20_000 + (rng.uniform() * 360.0) as i64;
            let amt = 15.0 + 150.0 * rng.uniform();
            clv_prep::Transaction::new(cid, day, amt)
        })
        .collect();
    let cbs_cfg = clv_prep::CbsConfig::new(20_250, clv_prep::TimeUnit::Weeks)
        .unwrap()
        .with_holdout_end(20_360);
    let cbs_split = bench("clv_prep::prepare_cbs_split (100k txns, 10k cust)", || {
        clv_prep::prepare_cbs_split(&txns, &cbs_cfg).unwrap()
    });
    let bgbb_cfg = clv_prep::BgBbConfig::uniform(20_000, 60, 6).unwrap();
    bench(
        "clv_prep::prepare_bgbb_summaries (100k txns, 6 opp)",
        || clv_prep::prepare_bgbb_summaries(&txns, &bgbb_cfg).unwrap(),
    );
    let rfm_cfg = clv_prep::RfmConfig::new(20_360);
    bench("clv_prep::prepare_rfm_inputs (100k txns)", || {
        clv_prep::prepare_rfm_inputs(&txns, &rfm_cfg).unwrap()
    });
    let subs: Vec<clv_prep::Subscription> = (0..20_000)
        .map(|_| {
            let end = if rng.uniform() < 0.7 {
                Some(20_000 + 1 + (rng.uniform() * 350.0) as i64)
            } else {
                None
            };
            clv_prep::Subscription {
                start_day: 20_000,
                end_day: end,
            }
        })
        .collect();
    bench(
        "clv_prep::prepare_sbg_cohort (20k subs, 12 periods)",
        || clv_prep::prepare_sbg_cohort(&subs, 20_360, 30.0).unwrap(),
    );

    // 2. bgnbd (0.4.0 speedup), bgcnbdk, sbg (0.4.0 O(1) & certified series), clv_extended.
    let bgnbd_hist = cbs_split.to_bgnbd_histories().unwrap();
    let bg_p = bgnbd::Parameters {
        r: 0.8,
        alpha: 7.5,
        a: 1.4,
        b: 3.2,
    };
    bench("bgnbd::predict (10,000 customers, 1 horizon)", || {
        let mut acc = 0.0;
        for &h in &bgnbd_hist {
            acc += bgnbd::predict(bg_p, h, 26.0).unwrap().expected_purchases;
        }
        acc
    });

    let cnbd_hist: Vec<bgcnbdk::CustomerHistory> = cbs_split
        .to_bgcnbdk_histories()
        .unwrap()
        .into_iter()
        .take(500)
        .collect();
    // One order per distinct calendar day in this example.
    let mut dates = std::collections::BTreeMap::new();
    for tx in &txns {
        if tx.day <= cbs_cfg.calibration_end {
            dates
                .entry(tx.customer_id)
                .or_insert_with(std::collections::BTreeSet::new)
                .insert(tx.day);
        }
    }
    let logs: Vec<f64> = cbs_split
        .customers
        .iter()
        .take(500)
        .map(|row| {
            let days = &dates[&row.calibration.customer_id];
            days.iter()
                .zip(days.iter().skip(1))
                .map(|(a, b)| ((b - a) as f64 / cbs_cfg.period_days).ln())
                .sum()
        })
        .collect();
    let cnbd_fit = bench("bgcnbdk::fit_selecting_k (500 cust, k in {1,2})", || {
        bgcnbdk::fit_selecting_k(&cnbd_hist, &[1, 2], &logs).unwrap()
    });

    let sbg_p = sbg::Parameters {
        alpha: 1.5,
        beta: 4.5,
    };
    bench("sbg::survival O(1) (10,000 calls at t=1_000_000)", || {
        let mut acc = 0.0;
        for t in 1_000_000_u32..1_010_000 {
            acc += sbg::survival(sbg_p, t).unwrap();
        }
        acc
    });
    bench("sbg::discounted_lifetime (d=0.001, certified)", || {
        sbg::discounted_lifetime(sbg_p, 0.001).unwrap()
    });

    let gg_p = gamma_gamma::Parameters {
        p: 3.5,
        q: 6.0,
        v: 120.0,
    };
    let spend_spec = clv_extended::SpendMarginSpec {
        gamma_gamma: gg_p,
        observed_mean_spend: Some(85.0),
        profit_margin: 0.35,
        zero_repeat_fallback: clv_extended::ZeroRepeatFallback::PriorMean,
    };
    bench(
        "clv_extended::bgnbd_clv (1,000 cust, continuous inf)",
        || {
            let mut acc = 0.0;
            for &h in bgnbd_hist.iter().take(1_000) {
                let mut sp = spend_spec;
                if h.repeat_purchases == 0 {
                    sp.observed_mean_spend = None;
                }
                acc += clv_extended::bgnbd_clv(
                    bg_p,
                    h,
                    clv_extended::DiscountedHorizon::ContinuousInfinite {
                        continuous_rate: 0.002,
                    },
                    &sp,
                )
                .unwrap()
                .clv;
            }
            acc
        },
    );
    let pnbd_p = pareto_nbd::Parameters {
        r: 0.8,
        alpha: 7.5,
        s: 1.1,
        beta: 12.0,
    };
    let pnbd_hist = cbs_split.to_pareto_nbd_histories().unwrap();
    bench(
        "clv_extended::pareto_nbd_clv (1,000 cust, cont inf)",
        || {
            let mut acc = 0.0;
            for &h in pnbd_hist.iter().take(1_000) {
                let mut sp = spend_spec;
                if h.repeat_purchases == 0 {
                    sp.observed_mean_spend = None;
                }
                acc += clv_extended::pareto_nbd_clv(
                    pnbd_p,
                    h,
                    clv_extended::DiscountedHorizon::ContinuousInfinite {
                        continuous_rate: 0.002,
                    },
                    &sp,
                )
                .unwrap()
                .clv;
            }
            acc
        },
    );
    bench("clv_extended::bgcnbdk_clv (500 cust, 52 periods)", || {
        let mut acc = 0.0;
        for h in &cnbd_hist {
            let mut sp = spend_spec;
            if h.x == 0 {
                sp.observed_mean_spend = None;
            }
            acc += clv_extended::bgcnbdk_clv(&cnbd_fit.params, h, 0.002, 52, &sp)
                .unwrap()
                .clv;
        }
        acc
    });
    let bgbb_p = bgbb::Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    bench("clv_extended::bgbb_clv (1,000 calls, infinite)", || {
        let mut acc = 0.0;
        for i in 0..1_000_u32 {
            let h = bgbb::History::new(10, 6, (i % 5) + 1);
            acc += clv_extended::bgbb_clv(bgbb_p, h, 0.02, None, &spend_spec)
                .unwrap()
                .clv;
        }
        acc
    });

    // 3. projections & markov.
    let cohorts: Vec<projections::CohortPlan> = (0..60)
        .map(|m| projections::CohortPlan {
            acquisition_period: m,
            initial_customers: 500.0 + 10.0 * (m as f64),
            cac_per_customer: 100.0,
            revenue_per_active: 55.0,
            variable_cost_rate: 0.25,
            retention_cost_per_active: 4.0,
            revenue_growth_rate: 0.003,
            survival: projections::SurvivalModel::ShiftedBetaGeometric {
                alpha: 1.5,
                beta: 6.5,
            },
        })
        .collect();
    let proj_cfg = projections::ProjectionConfig {
        horizon: 120,
        discount_rate: 0.01,
        fixed_overhead_per_period: 15_000.0,
        tax_rate: 0.22,
        terminal_growth_rate: Some(0.002),
    };
    bench(
        "projections::project_cohorts (60 cohorts x 120 periods)",
        || projections::project_cohorts(&cohorts, &proj_cfg).unwrap(),
    );

    let p_markov = markov::TransitionMatrix::from_rows(&[
        [0.70, 0.20, 0.05, 0.05],
        [0.15, 0.60, 0.15, 0.10],
        [0.05, 0.10, 0.55, 0.30],
        [0.00, 0.00, 0.00, 1.00],
    ])
    .unwrap();
    bench("markov::clv_infinite (4-state, 10,000 calls)", || {
        let mut acc = 0.0;
        for _ in 0..10_000 {
            acc += markov::clv_infinite(
                &p_markov,
                &[120.0, 60.0, 20.0, 0.0],
                0.01,
                markov::Timing::EndOfPeriod,
            )
            .unwrap()[0];
        }
        acc
    });

    // 4. pricing, conjoint, bass, reach.
    let vw_rows: Vec<_> = (0..10_000)
        .map(|_| {
            let tc = 5.0 + 10.0 * rng.uniform();
            pricing::VanWestendorpResponse::new(tc, tc + 5.0, tc + 12.0, tc + 20.0)
        })
        .collect();
    bench("pricing::van_westendorp (10,000 respondents)", || {
        pricing::van_westendorp(&vw_rows).unwrap()
    });

    let c_levels = [3, 3, 2, 2];
    let c_profiles = [
        [0, 0, 0, 0],
        [0, 1, 1, 0],
        [0, 2, 0, 1],
        [1, 0, 1, 1],
        [1, 1, 0, 0],
        [1, 2, 1, 1],
        [2, 0, 0, 1],
        [2, 1, 1, 0],
        [2, 2, 0, 1],
        [1, 1, 1, 0],
    ];
    let c_ratings: Vec<[f64; 10]> = (0..500)
        .map(|_| {
            let mut r = [0.0; 10];
            for (j, p) in c_profiles.iter().enumerate() {
                r[j] = 5.0 + p[0] as f64 - 0.5 * p[1] as f64 + 0.8 * p[2] as f64 + rng.normal();
            }
            r
        })
        .collect();
    let c_fit = bench("conjoint::fit_conjoint (500 resp x 10 profiles)", || {
        conjoint::fit_conjoint(&c_levels, &c_profiles, &c_ratings, 0.01).unwrap()
    });
    bench("conjoint::optimize_product (36 combos, 500 resp)", || {
        conjoint::optimize_product(
            &c_fit,
            &[[0, 0, 0, 0], [2, 2, 1, 1]],
            conjoint::ShareRule::Logit { scale: 1.0 },
            &conjoint::ProductObjective::MarketShare,
            None,
            &conjoint::OptimizeOptions {
                top_k: 5,
                max_combinations: 1_000,
                allowed_levels: None,
                new_product_awareness: 1.0,
                new_product_availability: 1.0,
                incumbent_awareness: None,
                incumbent_availability: None,
            },
        )
        .unwrap()
    });

    let bass_true = bass::BassParams {
        p: 0.025,
        q: 0.42,
        m: 50_000.0,
    };
    let bass_series: Vec<f64> = (1..=20)
        .map(|t| bass::incremental(&bass_true, t).unwrap() * (1.0 + 0.03 * rng.normal()))
        .collect();
    bench("bass::fit (20 periods, 100 fits)", || {
        let mut acc = 0.0;
        for _ in 0..100 {
            acc += bass::fit(&bass_series).unwrap().params.m;
        }
        acc
    });

    let attr: Vec<f64> = (0..20).map(|i| 1_000.0 + 200.0 * i as f64).collect();
    let dists: Vec<Vec<f64>> = (0..500)
        .map(|_| (0..20).map(|_| 0.5 + 25.0 * rng.uniform()).collect())
        .collect();
    let demands = vec![10_000.0; 500];
    bench("reach::huff_trade_area (500 zones x 20 stores)", || {
        reach::huff_trade_area(&attr, &dists, &demands, 1.0, 2.0).unwrap()
    });

    // 5. allocation & attribution.
    let alloc_channels: Vec<allocation::ChannelSpec> = (0..20)
        .map(|i| allocation::ChannelSpec {
            curve: allocation::ResponseCurve::Adbudg {
                min: 0.0,
                max: 200.0 + 20.0 * i as f64,
                shape: 0.75 + 0.05 * (i % 5) as f64,
                half_saturation: 10.0 + i as f64,
            },
            unit_cost: 1.0,
            unit_margin: 2.5,
            min_effort: 0.0,
            max_effort: Some(100.0),
        })
        .collect();
    bench("allocation::optimize_fixed_budget (20 ADBUDG ch)", || {
        allocation::optimize_fixed_budget(&alloc_channels, 250.0).unwrap()
    });

    let journeys: Vec<attribution::Journey> = (0..20_000)
        .map(|_| {
            let len = 1 + (rng.next_u64() % 5) as usize;
            let chs: Vec<usize> = (0..len).map(|_| (rng.next_u64() % 8) as usize).collect();
            let conv = rng.uniform() < 0.25;
            attribution::Journey::new(chs, conv, if conv { 50.0 } else { 0.0 })
        })
        .collect();
    bench(
        "attribution::markov_attribution (20k journeys, 8 ch)",
        || attribution::markov_attribution(&journeys, 8, 1).unwrap(),
    );
    bench(
        "attribution::shapley_from_journeys (20k jrny, 8 ch)",
        || attribution::shapley_from_journeys(&journeys, 8).unwrap(),
    );

    // 6. experiment, funnel, targeting.
    let n_exp = 50_000;
    let cx: Vec<f64> = (0..n_exp).map(|_| 50.0 + 15.0 * rng.normal()).collect();
    let cy: Vec<f64> = cx
        .iter()
        .map(|&x| 0.8 * x + 10.0 + 5.0 * rng.normal())
        .collect();
    let tx: Vec<f64> = (0..n_exp).map(|_| 50.0 + 15.0 * rng.normal()).collect();
    let ty: Vec<f64> = tx
        .iter()
        .map(|&x| 0.8 * x + 12.0 + 5.0 * rng.normal())
        .collect();
    bench("experiment::cuped_test (100k obs total)", || {
        experiment::cuped_test(&cy, &cx, &ty, &tx, 0.95).unwrap()
    });
    bench("experiment::lin_ancova_test HC3 (100k obs total)", || {
        experiment::lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, experiment::RobustSe::Hc3).unwrap()
    });

    let surv_a: Vec<_> = (0..25_000)
        .map(|_| funnel::SurvivalObs::new(0.1 + 100.0 * rng.uniform(), rng.uniform() < 0.6))
        .collect();
    let surv_b: Vec<_> = (0..25_000)
        .map(|_| funnel::SurvivalObs::new(0.1 + 120.0 * rng.uniform(), rng.uniform() < 0.5))
        .collect();
    bench("funnel::kaplan_meier (25,000 observations)", || {
        funnel::kaplan_meier(&surv_a, 0.95).unwrap()
    });
    bench("funnel::log_rank_test (25k vs 25k observations)", || {
        funnel::log_rank_test(&surv_a, &surv_b).unwrap()
    });

    let n_tgt = 100_000;
    let scores: Vec<f64> = (0..n_tgt).map(|_| rng.uniform()).collect();
    let outcomes: Vec<bool> = scores.iter().map(|&s| rng.uniform() < s).collect();
    let treated: Vec<bool> = (0..n_tgt).map(|i| i % 2 == 0).collect();
    bench("targeting::auroc_and_gini (100,000 rows)", || {
        targeting::auroc_and_gini(&scores, &outcomes).unwrap()
    });
    bench("targeting::targeting_profit_curve (100,000 rows)", || {
        targeting::targeting_profit_curve(&scores, &outcomes, 5.0, 25.0).unwrap()
    });
    bench("targeting::qini_curve (100,000 rows, 10 bins)", || {
        targeting::qini_curve(&scores, &treated, &outcomes, 10).unwrap()
    });

    // 7. recommend, driver, measure, clustering, positioning, panel, logistic Firth.
    let baskets: Vec<Vec<usize>> = (0..10_000)
        .map(|_| {
            let k = 2 + (rng.next_u64() % 5) as usize;
            (0..k).map(|_| (rng.next_u64() % 50) as usize).collect()
        })
        .collect();
    bench("recommend::mine_pair_rules (10k baskets, 50 items)", || {
        recommend::mine_pair_rules(&baskets, 50, 0.01, 0.05, 1.0).unwrap()
    });
    let ratings: Vec<Vec<(usize, f64)>> = (0..2_000)
        .map(|_| {
            (0..8)
                .map(|j| {
                    (
                        (j * 7 + (rng.next_u64() % 7) as usize) % 60,
                        1.0 + 4.0 * rng.uniform(),
                    )
                })
                .collect()
        })
        .collect();
    bench(
        "recommend::item_similarity_matrix (2k users, 60 items)",
        || {
            recommend::item_similarity_matrix(
                &ratings,
                60,
                recommend::SimilarityMetric::AdjustedCosine,
                5.0,
            )
            .unwrap()
        },
    );

    let n_drv = 2_000;
    let drv_x: Vec<[f64; 8]> = (0..n_drv)
        .map(|_| std::array::from_fn(|_| rng.normal()))
        .collect();
    let drv_y: Vec<f64> = drv_x
        .iter()
        .map(|r| 0.5 * r[0] + 0.3 * r[1] - 0.2 * r[2] + 0.1 * r[3] + 0.4 * rng.normal())
        .collect();
    bench(
        "driver::johnson_relative_weights (2k rows x 8 pred)",
        || driver::johnson_relative_weights(&drv_x, &drv_y).unwrap(),
    );
    bench("driver::shapley_r_squared (2k rows x 8 predictors)", || {
        driver::shapley_r_squared(&drv_x, &drv_y).unwrap()
    });

    let efa_data: Vec<[f64; 12]> = (0..2_000)
        .map(|_| {
            let f1 = rng.normal();
            let f2 = rng.normal();
            let f3 = rng.normal();
            [
                0.8 * f1 + 0.4 * rng.normal(),
                0.8 * f1 + 0.4 * rng.normal(),
                0.7 * f1 + 0.5 * rng.normal(),
                0.7 * f1 + 0.5 * rng.normal(),
                0.8 * f2 + 0.4 * rng.normal(),
                0.8 * f2 + 0.4 * rng.normal(),
                0.7 * f2 + 0.5 * rng.normal(),
                0.7 * f2 + 0.5 * rng.normal(),
                0.8 * f3 + 0.4 * rng.normal(),
                0.8 * f3 + 0.4 * rng.normal(),
                0.7 * f3 + 0.5 * rng.normal(),
                0.7 * f3 + 0.5 * rng.normal(),
            ]
        })
        .collect();
    bench(
        "measure::exploratory_factor_analysis (2k x 12, PAF+V)",
        || {
            measure::exploratory_factor_analysis(
                &efa_data,
                &measure::EfaConfig::new(
                    3,
                    measure::ExtractionMethod::PrincipalAxisFactoring,
                    measure::Rotation::Varimax,
                ),
            )
            .unwrap()
        },
    );

    let cl_pts: Vec<[f64; 6]> = (0..5_000)
        .map(|i| {
            let c = (i % 5) as f64 * 4.0;
            std::array::from_fn(|_| c + rng.normal())
        })
        .collect();
    bench(
        "clustering::kmeans (5,000 pts x 6 dim, k=5, 10 init)",
        || clustering::kmeans(&cl_pts, &clustering::KMeansConfig::new(5)).unwrap(),
    );
    let ward_pts: Vec<[f64; 6]> = cl_pts.iter().take(400).copied().collect();
    bench("clustering::ward_linkage (400 pts x 6 dim)", || {
        clustering::ward_linkage(&ward_pts).unwrap()
    });
    let pos_mat: Vec<[f64; 10]> = (0..50)
        .map(|_| std::array::from_fn(|_| 1.0 + 6.0 * rng.uniform()))
        .collect();
    bench("positioning::perceptual_map (50 brands x 10 attrs)", || {
        positioning::perceptual_map(&pos_mat, &positioning::PerceptualMapConfig::new(3, true))
            .unwrap()
    });

    let panel_obs: Vec<panel::PanelObservation> = (0..500)
        .flat_map(|e| {
            let alpha_e = (e % 10) as f64 * 0.5;
            (0..20).map(move |t| {
                let x1 = (t as f64) * 0.2 + (e % 7) as f64;
                // Its mean differs between the entities, as the comparison needs.
                let x2 = ((e + t * t) % 5) as f64;
                panel::PanelObservation {
                    entity_id: e,
                    y: alpha_e + 1.5 * x1 - 0.8 * x2 + 0.1 * ((e * t) % 11) as f64,
                    x: vec![x1, x2],
                }
            })
        })
        .collect();
    let pdata = panel::PanelData::new(panel_obs).unwrap();
    bench(
        "panel::fixed_effects + random_effects + hausman (10k)",
        || {
            let fe = panel::fixed_effects(&pdata).unwrap();
            let re = panel::random_effects(&pdata).unwrap();
            let h = panel::hausman_test(&fe, &re).unwrap();
            (fe.r_squared, re.r_squared, h.statistic)
        },
    );

    let x_log1: Vec<Option<f64>> = (0..2_000).map(|_| Some(rng.normal())).collect();
    let x_log2: Vec<Option<f64>> = (0..2_000).map(|_| Some(rng.normal())).collect();
    let y_log: Vec<Option<bool>> = (0..2_000)
        .map(|i| {
            let lp = 0.6 * x_log1[i].unwrap() - 0.4 * x_log2[i].unwrap();
            let p = 1.0 / (1.0 + (-lp).exp());
            Some(rng.uniform() < p)
        })
        .collect();
    let cols = [
        logistic::Column {
            name: "x1",
            data: logistic::Data::Numeric(&x_log1),
        },
        logistic::Column {
            name: "x2",
            data: logistic::Data::Numeric(&x_log2),
        },
    ];
    let prep_log = logistic::prepare(&cols, &y_log).unwrap();
    bench("logistic::fit_firth (2,000 rows, 2 predictors)", || {
        logistic::fit_firth(&prep_log).unwrap()
    });

    let ce_spec = marketing::customer_equity::CustomerEquitySpec {
        acquisition: marketing::customer_equity::CeilingCurve::calibrate(0.40, 25.0, 0.20).unwrap(),
        retention: marketing::customer_equity::CeilingCurve::calibrate(0.85, 20.0, 0.60).unwrap(),
        initial_margin: 90.0,
        recurring_margin: 90.0,
        discount_rate: 0.12,
        horizon: marketing::customer_equity::Horizon::Infinite,
        retention_cost_timing:
            marketing::customer_equity::RetentionCostTiming::IncurredBeforeRenewal,
    };
    bench(
        "customer_equity::optimize_constrained_budget (100 calls)",
        || {
            let mut acc = 0.0;
            for i in 0..100 {
                let b = 10_000.0 + (i as f64) * 300.0;
                acc += marketing::customer_equity::optimize_constrained_budget(
                    &ce_spec, 1_000.0, 400.0, b,
                )
                .unwrap()
                .total_customer_equity;
            }
            acc
        },
    );

    let b_profiles: Vec<marketing::bundling::ReservationProfile> = (0..32)
        .map(|i| {
            let v1 = 5.0 + (i as f64) * 1.5;
            let v2 = 55.0 - (i as f64) * 1.3;
            marketing::bundling::ReservationProfile::weighted(v1, v2, 10.0)
        })
        .collect();
    bench(
        "bundling::compare_bundling_strategies (32 unique segments)",
        || {
            marketing::bundling::compare_bundling_strategies(
                &b_profiles,
                marketing::bundling::UnitCosts::additive(8.0, 8.0),
            )
            .unwrap()
        },
    );

    let dec_problem = marketing::decision::DecisionProblem::new(
        vec![0.40, 0.60],
        vec![vec![200_000.0, -100_000.0], vec![0.0, 0.0]],
    )
    .unwrap();
    bench("decision::optimal_test_sample_size (max_n=250)", || {
        marketing::decision::optimal_test_sample_size(
            &dec_problem,
            &[0.35, 0.15],
            2_000.0,
            100.0,
            250,
        )
        .unwrap()
    });

    let g_a: Vec<f64> = (0..2_500).map(|_| 10.0 + rng.normal()).collect();
    let g_b: Vec<f64> = (0..2_500).map(|_| 10.4 + 1.5 * rng.normal()).collect();
    let g_c: Vec<f64> = (0..2_500).map(|_| 10.8 + 2.0 * rng.normal()).collect();
    let g_d: Vec<f64> = (0..2_500).map(|_| 11.1 + 0.8 * rng.normal()).collect();
    bench(
        "experiment::anova_one_way + welch_anova (4 arms, 10k obs)",
        || {
            let a = experiment::anova_one_way(&[&g_a, &g_b, &g_c, &g_d]).unwrap();
            let w = experiment::welch_anova(&[&g_a, &g_b, &g_c, &g_d]).unwrap();
            (a.f_statistic, w.f_statistic)
        },
    );

    let did_obs: Vec<experiment::DidObservation> = (0..20_000)
        .map(|i| {
            let cluster = (i % 100) as u64;
            let treated = cluster >= 50;
            let post = i >= 10_000;
            let base = 20.0
                + (cluster as f64) * 0.1
                + if post { 1.5 } else { 0.0 }
                + if treated && post { 2.5 } else { 0.0 };
            experiment::DidObservation {
                outcome: base + rng.normal(),
                treated,
                post,
                cluster_id: Some(cluster),
            }
        })
        .collect();
    bench(
        "experiment::difference_in_differences CR1 (20k, 100 cl)",
        || {
            experiment::difference_in_differences(
                &did_obs,
                experiment::DidSeMethod::ClusterCr1,
                0.95,
            )
            .unwrap()
        },
    );

    let comp_p = marketing::bgnbd_complaints::ComplaintParams::new(
        0.85, 9.5, 0.75, 4.2, 0.35, 3.8, 0.45, 18.0, 2.2, 1.9,
    )
    .unwrap();
    let comp_h =
        marketing::bgnbd_complaints::ComplaintHistory::new(3, 1, 1, true, 24.0, 52.0).unwrap();
    bench("bgnbd_complaints::predict + DERT (20 calls)", || {
        let mut acc = 0.0;
        for _ in 0..20 {
            let pr = marketing::bgnbd_complaints::predict(&comp_p, &comp_h, 26.0).unwrap();
            let d = marketing::bgnbd_complaints::discounted_expected_purchases(
                &comp_p, &comp_h, None, 0.005,
            )
            .unwrap();
            acc += pr.expected_purchases + d;
        }
        acc
    });
    let mbg_hist: Vec<marketing::bgnbd_complaints::MbgNbdHistory> = bgnbd_hist
        .iter()
        .take(500)
        .map(|h| {
            marketing::bgnbd_complaints::MbgNbdHistory::new(
                h.repeat_purchases,
                h.last_repeat_age,
                h.observed_age,
            )
            .unwrap()
        })
        .collect();
    bench("bgnbd_complaints::fit_mbgnbd (500 customers)", || {
        marketing::bgnbd_complaints::fit_mbgnbd(&mbg_hist).unwrap()
    });

    let trk_weights: Vec<f64> = (0..50_000).map(|_| 0.4 + 2.5 * rng.uniform()).collect();
    let trk_flags: Vec<bool> = (0..50_000).map(|_| rng.uniform() < 0.43).collect();
    bench(
        "tracking::kish + weighted_proportion (50k respondents)",
        || {
            let k = marketing::tracking::kish_summary(&trk_weights).unwrap();
            let wp = marketing::tracking::weighted_proportion(&trk_flags, Some(&trk_weights), 0.95)
                .unwrap();
            (k.effective_sample_size, wp.proportion)
        },
    );

    let cart_data: Vec<[f64; 6]> = (0..2_000)
        .map(|_| std::array::from_fn(|_| rng.normal()))
        .collect();
    let cart_y: Vec<bool> = cart_data
        .iter()
        .map(|r| r[0] + 0.6 * r[1] - 0.5 * r[2] > 0.2)
        .collect();
    let cart_refs: Vec<&[f64]> = cart_data.iter().map(|r| r.as_slice()).collect();
    let cart_cfg = targeting::CartConfig {
        max_depth: 5,
        min_samples_split: 20,
        min_samples_leaf: 10,
        min_impurity_decrease: 0.0,
        criterion: targeting::SplitCriterion::Gini,
    };
    bench(
        "targeting::fit_classification_tree (2k rows, 6 feat, d=5)",
        || targeting::fit_classification_tree(&cart_refs, &cart_y, &cart_cfg).unwrap(),
    );
}
