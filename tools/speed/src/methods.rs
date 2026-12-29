// SPDX-License-Identifier: MIT OR Apache-2.0
//! One case for each method whose time grows with its data, at two sizes four times apart.
//! The digest covers every bit of the result, so `--compare` fails when any output changes.

use crate::{Output, time_case};
use marketing::*;
use std::fmt::Debug;
use study_cases::Rng;

struct Runner<'a> {
    filter: Option<&'a str>,
    repeats: usize,
}

impl Runner<'_> {
    fn run<T: Debug>(&self, name: &str, n: usize, f: impl Fn() -> Result<T, Error>) {
        let case = format!("{name}_{n}");
        if self.filter.is_some_and(|c| c != case && c != name) {
            return;
        }
        let result = f();
        let status = match &result {
            Ok(_) => "Ok".to_owned(),
            Err(e) => format!("{:?}: {e}", e.kind()),
        };
        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        for b in format!("{result:?}").bytes() {
            digest = (digest ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        drop(result);
        // The time is that of the method alone: the digest is worked out once, outside the clock.
        time_case("methods", &case, self.repeats, 1, || {
            let r = std::hint::black_box(f());
            Output {
                status: if r.is_ok() == (status == "Ok") {
                    status.clone()
                } else {
                    "Changed".to_owned()
                },
                extra: format!("{{\"digest\":\"{digest:016x}\"}}"),
                ..Output::default()
            }
        });
    }
}

fn normals(seed: u64, n: usize, mean: f64, sd: f64) -> Vec<f64> {
    let mut g = Rng(seed);
    (0..n).map(|_| mean + sd * g.normal()).collect()
}

fn uniforms(seed: u64, n: usize) -> Vec<f64> {
    let mut g = Rng(seed);
    (0..n).map(|_| g.unit_open()).collect()
}

fn table(seed: u64, rows: usize, cols: usize, mean: f64, sd: f64) -> Vec<Vec<f64>> {
    let mut g = Rng(seed);
    (0..rows)
        .map(|_| (0..cols).map(|_| mean + sd * g.normal()).collect())
        .collect()
}

fn refs(x: &[Vec<f64>]) -> Vec<&[f64]> {
    x.iter().map(|r| &r[..]).collect()
}

fn columns(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    (0..rows[0].len())
        .map(|j| rows.iter().map(|r| r[j]).collect())
        .collect()
}

fn chance(p: f64) -> f64 {
    1. / (1. + (-p).exp())
}

pub fn run(filter: Option<&str>, repeats: usize) {
    let r = Runner { filter, repeats };
    markets(&r);
    series(&r);
    experiments(&r);
    choices(&r);
    customers(&r);
    surveys(&r);
}

fn markets(r: &Runner) {
    for n in [64, 256, 500] {
        let weights: Vec<f64> = uniforms(1, n).iter().map(|u| u * 3.).collect();
        let margins: Vec<f64> = uniforms(2, n).iter().map(|u| 5. + u * 50.).collect();
        for (name, capacity) in [("free", n), ("tenth", (n / 10).max(1))] {
            r.run(&format!("assortment::optimize_{name}"), n, || {
                assortment::optimize_mnl_assortment(&assortment::AssortmentOptimizeInput {
                    preference_weights: &weights,
                    unit_margins: &margins,
                    outside_weight: 1.,
                    capacity,
                })
            });
        }
    }
    for n in [10_000, 40_000, 160_000] {
        let u = uniforms(3, 4 * n);
        let products: Vec<price_index::MatchedProduct> = (0..n)
            .map(|i| {
                let at = |j: usize| price_index::PeriodObservation {
                    price: 1. + 99. * u[4 * i + j],
                    quantity: 1. + (1e3 * u[4 * i + j + 1]).floor(),
                };
                price_index::MatchedProduct {
                    base: Some(at(0)),
                    current: Some(at(2)),
                }
            })
            .collect();
        r.run("price_index::bilateral", n, || {
            price_index::bilateral_indexes(&products)
        });
        let counts: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..4).map(|j| (9. * u[4 * i + j]).floor()).collect())
            .collect();
        let cases: Vec<costing::TdabcCase> = counts
            .iter()
            .map(|c| costing::TdabcCase {
                base_time: 0.37,
                driver_counts: c,
            })
            .collect();
        r.run("costing::tdabc_pool", n, || {
            costing::tdabc_pool(&costing::TdabcPoolInput {
                supplied_cost: 1e6,
                practical_capacity: 1e9,
                driver_unit_times: &[0.1, 0.7, 1.3, 2.9],
                cases: &cases,
            })
        });
        let losses: Vec<f64> = normals(4, n, 100., 30.);
        r.run("risk::cvar", n, || {
            risk::cvar(&risk::CvarInput {
                losses: &losses,
                confidence_level: 0.95,
            })
        });
        r.run("risk::weighted_cvar", n, || {
            risk::weighted_cvar(&risk::WeightedCvarInput {
                losses: &losses,
                weights: &u[..n],
                confidence_level: 0.95,
            })
        });
        let quantiles: Vec<f64> = (1..100).map(|i| f64::from(i) / 100.).collect();
        r.run("risk::exceedance", n, || {
            risk::weighted_exceedance_curve(&risk::WeightedExceedanceInput {
                losses: &losses,
                weights: Some(&u[..n]),
                quantiles: &quantiles,
            })
        });
    }
    for n in [2_000, 8_000, 32_000] {
        let x = table(5, n, 3, 0., 1.);
        let prices: Vec<f64> = uniforms(6, n).iter().map(|u| 10. + 20. * u).collect();
        let u = uniforms(7, n);
        let won: Vec<bool> = (0..n)
            .map(|i| u[i] < chance(3. - 0.15 * prices[i] + 0.5 * x[i][0]))
            .collect();
        let by_column = columns(&x);
        let by_column = refs(&by_column);
        r.run("pricing::fit_bid_response", n, || {
            pricing::fit_bid_response(&pricing::BidResponseFitInput {
                prices: &prices,
                covariates: &by_column,
                won: &won,
            })
        });
        let p = table(8, n, 4, 10., 1.);
        let e = table(9, n, 4, 0., 2.);
        let q: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let total: f64 = p[i].iter().sum();
                (0..4)
                    .map(|j| 100. - 5. * p[i][j] + 0.6 * (total - p[i][j]) + e[i][j])
                    .collect()
            })
            .collect();
        let (p, q) = (columns(&p), columns(&q));
        let (p, q) = (refs(&p), refs(&q));
        r.run("pricing::cross_demand", n, || {
            pricing::linear_cross_demand_fit(&pricing::CrossDemandInput {
                prices: &p,
                quantities: &q,
            })
        });
    }
    for n in [16, 64] {
        // A tree of `n` series below one total and four regions.
        let mut s = vec![0.; (n + 5) * n];
        for j in 0..n {
            s[j] = 1.;
            s[(1 + j % 4) * n + j] = 1.;
            s[(5 + j) * n + j] = 1.;
        }
        let base = normals(10, n + 5, 100., 10.);
        let residuals = normals(11, (n + 5) * 60, 0., 3.);
        r.run("reconciliation::ols", n, || {
            reconciliation::reconcile_forecasts(&reconciliation::ReconciliationInput {
                summing_matrix: &s,
                total_series: n + 5,
                bottom_series: n,
                base_forecasts: &base,
                method: reconciliation::ReconciliationMethod::Ols,
            })
        });
        r.run("reconciliation::shrink", n, || {
            reconciliation::reconcile_forecasts(&reconciliation::ReconciliationInput {
                summing_matrix: &s,
                total_series: n + 5,
                bottom_series: n,
                base_forecasts: &base,
                method: reconciliation::ReconciliationMethod::MinTShrink {
                    residuals: &residuals,
                    n_obs: 60,
                },
            })
        });
    }
}

fn series(r: &Runner) {
    for n in [1_250, 5_000, 20_000] {
        let mut x = normals(20, n, 50., 4.);
        let flat = x.clone();
        for (i, v) in x.iter_mut().enumerate() {
            *v += 6. * ((i * 20 / n) % 3) as f64;
        }
        for (name, series) in [("steps", &x), ("flat", &flat)] {
            for (kind, cost) in [
                ("mean", changepoint::PeltCost::QuadraticMean),
                ("meanvar", changepoint::PeltCost::GaussianMeanVar),
            ] {
                r.run(&format!("changepoint::pelt_{kind}_{name}"), n, || {
                    let scale = if kind == "mean" { 16. } else { 1. };
                    changepoint::pelt_segment(&changepoint::PeltInput {
                        series,
                        cost,
                        penalty: 3. * scale * (n as f64).ln(),
                        min_segment_len: 5,
                    })
                });
            }
        }
    }
    for n in [10_000, 40_000, 160_000] {
        let y = normals(21, n, 100., 10.);
        let f = normals(22, n, 100., 10.);
        let past = normals(23, n, 100., 10.);
        r.run("forecast_accuracy::accuracy", n, || {
            forecast_accuracy::forecast_accuracy(&forecast_accuracy::ForecastAccuracyInput {
                actual: &y,
                forecast: &f,
                in_sample: Some(&past),
                seasonal_period: 7,
            })
        });
        let low: Vec<f64> = f.iter().map(|v| v - 10.).collect();
        let high: Vec<f64> = f.iter().map(|v| v + 10.).collect();
        r.run("conformal::cqr", n, || {
            conformal::cqr_interval(&conformal::CqrInput {
                cal_lower: &low,
                cal_upper: &high,
                cal_y: &y,
                pred_lower: 80.,
                pred_upper: 120.,
                alpha: 0.1,
            })
        });
        let missed: Vec<bool> = uniforms(24, n).iter().map(|u| *u < 0.1).collect();
        r.run("conformal::aci", n, || {
            conformal::aci_trajectory(&conformal::AciTrajectoryInput {
                initial_alpha: 0.1,
                target_alpha: 0.1,
                gamma: 0.005,
                missed_history: &missed,
            })
        });
    }
}

fn experiments(r: &Runner) {
    for n in [10_000, 40_000, 160_000] {
        let (a, b) = (normals(30, n, 10., 3.), normals(31, n, 10.1, 3.));
        let (ax, bx) = (normals(32, n, 9., 3.), normals(33, n, 9., 3.));
        r.run("experiment::welch_t", n, || {
            experiment::welch_t_test(&a, &b, 0.95)
        });
        r.run("experiment::cuped", n, || {
            experiment::cuped_test(&a, &ax, &b, &bx, 0.95)
        });
        r.run("experiment::lin_ancova", n, || {
            experiment::lin_ancova_test(&a, &ax, &b, &bx, 0.95, experiment::RobustSe::Hc3)
        });
        r.run("experiment::msprt", n, || {
            experiment::msprt_normal_trajectory(&experiment::MsprtNormalTrajectoryInput {
                observations: &a,
                null_mean: 10.,
                variance: 9.,
                mixing_variance: 0.1,
                alpha: 0.05,
            })
        });
        r.run("experiment::confidence_sequence", n, || {
            experiment::normal_mixture_confidence_sequence(&experiment::NormalMixtureCsInput {
                observations: &a,
                sub_gaussian_scale: 3.,
                rho: 100.,
                alpha: 0.05,
            })
        });
        r.run("experiment::lee_bounds", n, || {
            experiment::lee_bounds(&experiment::LeeBoundsInput {
                control_invited: 2 * n,
                control_outcomes: &a[..n - n / 10],
                treatment_invited: 2 * n,
                treatment_outcomes: &b,
            })
        });
        let positive = |x: &[f64]| x.iter().map(|v| v.abs()).collect::<Vec<_>>();
        let (ax, bx) = (positive(&ax), positive(&bx));
        r.run("experiment::incremental_roas", n, || {
            experiment::incremental_roas(&experiment::IncrementalRoasInput {
                control_outcomes: &a,
                control_spend: &ax,
                treatment_outcomes: &b,
                treatment_spend: &bx,
                contribution_margin: None,
            })
        });
        let p = uniforms(34, n);
        r.run("experiment::benjamini_hochberg", n, || {
            experiment::benjamini_hochberg_adjust(&p)
        });
        let arms: Vec<experiment::SwitchbackArm> = p
            .iter()
            .map(|p| {
                if *p < 0.5 {
                    experiment::SwitchbackArm::Control
                } else {
                    experiment::SwitchbackArm::Treatment
                }
            })
            .collect();
        r.run("experiment::switchback", n, || {
            experiment::switchback_zero_carryover(&experiment::SwitchbackInput {
                assignments: &arms,
                outcomes: &a,
                carryover_order: 0,
                assignment_probability: 0.5,
            })
        });
        let did: Vec<experiment::DidObservation> = (0..n)
            .map(|i| experiment::DidObservation {
                outcome: a[i],
                treated: (i / 2) % 2 == 0,
                post: i % 2 == 0,
                cluster_id: Some((i / 8) as u64),
            })
            .collect();
        r.run("experiment::did_clustered", n, || {
            experiment::difference_in_differences(&did, experiment::DidSeMethod::ClusterCr1, 0.95)
        });
        let half = n / 5;
        r.run("tracking::ppi_mean", n, || {
            tracking::ppi_mean(&tracking::PpiMeanInput {
                labeled_predictions: &ax[..half],
                labeled_outcomes: &a[..half],
                unlabeled_predictions: &bx,
                confidence_level: 0.95,
            })
        });
        r.run("tracking::weighted_mean", n, || {
            tracking::weighted_mean(&a, Some(&p), 0.95)
        });
    }
    for n in [1_000, 4_000, 16_000] {
        // `n` units over ten periods; starts in period 4, 6 or 8, or never.
        let e = normals(35, 10 * n, 0., 1.);
        let rows: Vec<experiment::StaggeredObservation> = (0..10 * n)
            .map(|i| {
                let (unit, period) = (i / 10, (i % 10) as i64 + 1);
                let cohort = [None, Some(4), Some(6), Some(8)][unit % 4];
                let on = cohort.is_some_and(|c| period >= c);
                experiment::StaggeredObservation {
                    unit_id: unit as u64,
                    period,
                    cohort,
                    outcome: 20. + e[i] + period as f64 + 2. * f64::from(u8::from(on)),
                }
            })
            .collect();
        r.run("experiment::callaway_santanna", n, || {
            experiment::callaway_santanna_att(
                &rows,
                experiment::StaggeredControlGroup::NotYetTreated,
            )
        });
        r.run("experiment::sun_abraham", n, || {
            experiment::sun_abraham_event_study(&rows)
        });
    }
    for n in [10, 40, 100] {
        // `n` donor regions, 90 days before and 30 after.
        let level = normals(36, n, 100., 15.);
        let day = normals(37, 120, 0., 5.);
        let noise = table(38, n, 120, 0., 2.);
        let donors: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..120).map(|t| level[i] + day[t] + noise[i][t]).collect())
            .collect();
        let extra = normals(39, 120, 0., 1.);
        let treated: Vec<f64> = (0..120)
            .map(|t| 0.4 * donors[0][t] + 0.35 * donors[3][t] + 0.25 * donors[7][t] + extra[t])
            .collect();
        let pre: Vec<&[f64]> = donors.iter().map(|d| &d[..90]).collect();
        let post: Vec<&[f64]> = donors.iter().map(|d| &d[90..]).collect();
        r.run("geo_experiment::synthetic_control", n, || {
            geo_experiment::synthetic_control(&geo_experiment::SyntheticControlInput {
                treated_pre: &treated[..90],
                donors_pre: &pre,
                predictor_weights: None,
                treated_post: &treated[90..],
                donors_post: &post,
            })
        });
        r.run("geo_experiment::augmented_scm", n, || {
            geo_experiment::augmented_synthetic_control(&geo_experiment::AugmentedScmInput {
                treated_pre: &treated[..90],
                donors_pre: &pre,
                treated_post: &treated[90..],
                donors_post: &post,
                ridge_lambda: 10.,
            })
        });
        let (controls, one) = (refs(&donors), [&treated[..]]);
        r.run("geo_experiment::synthetic_did", n, || {
            geo_experiment::synthetic_did(&geo_experiment::SdidInput {
                control_outcomes: &controls,
                treated_outcomes: &one,
                pre_periods: 90,
            })
        });
    }
    for n in [50, 200, 800] {
        let spend = normals(40, n, 50., 20.);
        let noise = normals(41, n, 0., 30.);
        let response: Vec<f64> = (0..n).map(|i| 3. * spend[i] + noise[i]).collect();
        r.run("geo_experiment::time_based_regression", n, || {
            geo_experiment::time_based_regression(&geo_experiment::TimeBasedRegressionInput {
                pre_control: &spend,
                pre_treated: &response,
                post_control: &spend[..n / 4],
                post_treated: &response[..n / 4],
                confidence_level: 0.9,
                incremental_cost: Some(1e4),
            })
        });
    }
}

fn choices(r: &Runner) {
    for n in [1_000, 4_000, 16_000] {
        let mut g = Rng(50);
        let tasks: Vec<discrete_choice::ChoiceTask> = (0..n)
            .map(|_| {
                let x: Vec<Vec<f64>> = (0..4)
                    .map(|_| (0..5).map(|_| g.normal()).collect())
                    .collect();
                let score = |x: &[f64]| 0.8 * x[0] - 0.5 * x[1] + 0.3 * x[2];
                let best = (0..4)
                    .map(|j| (score(&x[j]) - (-g.unit_open().ln()).ln(), j))
                    .fold((f64::MIN, 0), |a, b| if b.0 > a.0 { b } else { a })
                    .1;
                discrete_choice::ChoiceTask {
                    alternatives: x
                        .into_iter()
                        .enumerate()
                        .map(|(j, features)| discrete_choice::ChoiceAlternative {
                            features,
                            chosen_count: f64::from(u8::from(j == best)),
                        })
                        .collect(),
                }
            })
            .collect();
        r.run("discrete_choice::conditional_logit", n, || {
            discrete_choice::fit_conditional_logit(&tasks)
        });
        let periods: Vec<stockout::LatentStockoutPeriod> = (0..n)
            .map(|_| {
                let arrivals = 20 + (g.next_u64() % 30) as usize;
                let stock = 4 + (g.next_u64() % 12) as usize;
                let mut period = stockout::LatentStockoutPeriod {
                    arrivals,
                    focal_stock: stock,
                    focal_sales: 0,
                    substitute_sales: 0,
                };
                for _ in 0..arrivals {
                    let u = g.unit_open();
                    let out = period.focal_sales == stock;
                    if !out && u < 0.3 {
                        period.focal_sales += 1;
                    } else if u < if out { 0.35 } else { 0.5 } {
                        period.substitute_sales += 1;
                    }
                }
                period
            })
            .collect();
        r.run("stockout::latent", n, || {
            stockout::fit_latent_stockout(&periods)
        });
        let regimes: Vec<stockout::AvailabilityRegime> = (0..n / 10)
            .map(|_| {
                let mut available: Vec<bool> = (0..8).map(|_| g.unit_open() < 0.8).collect();
                available[(g.next_u64() % 8) as usize] = true;
                let sales = available
                    .iter()
                    .map(|a| f64::from(u8::from(*a)) * (50. * g.unit_open()).floor())
                    .collect();
                stockout::AvailabilityRegime {
                    available,
                    sales,
                    outside_sales: 100.,
                }
            })
            .collect();
        r.run("stockout::availability", n / 10, || {
            stockout::fit_availability_mnl(&regimes)
        });
    }
    for n in [100, 1_000, 10_000] {
        let mut g = Rng(51);
        let uplift: Vec<f64> = (0..n).map(|_| g.normal() + 0.5).collect();
        let whole: Vec<u64> = (0..n).map(|_| 1 + g.next_u64() % 40).collect();
        let costs: Vec<f64> = whole.iter().map(|c| *c as f64).collect();
        r.run("targeting::knapsack", n, || {
            targeting::budgeted_uplift_knapsack(&targeting::UpliftKnapsackInput {
                uplifts: &uplift,
                costs: &whole,
                budget: (4_900_000 / n as u64).min(2_000),
            })
        });
        r.run("targeting::fractional", n, || {
            targeting::fractional_uplift_allocation(&targeting::FractionalUpliftInput {
                uplifts: &uplift,
                costs: &costs,
                budget: 2_000.,
            })
        });
    }
    for n in [10_000, 40_000, 160_000] {
        let mut g = Rng(52);
        let logs: Vec<targeting::OpeObservation> = (0..n)
            .map(|_| targeting::OpeObservation {
                logged_action: (g.next_u64() % 4) as usize,
                policy_action: (g.next_u64() % 4) as usize,
                propensity: 0.1 + 0.5 * g.unit_open(),
                outcome: g.normal(),
                predicted_logged_outcome: Some(0.1 * g.normal()),
                predicted_policy_outcome: Some(0.1 * g.normal()),
            })
            .collect();
        r.run("targeting::policy_ope", n, || {
            targeting::evaluate_policy_ope(&targeting::PolicyOpeInput {
                observations: &logs,
                confidence_level: Some(0.95),
            })
        });
        let rank: Vec<recommend::LoggedRankingObservation> = (0..n)
            .map(|i| recommend::LoggedRankingObservation {
                query_id: (i / 10) as u64,
                clicked: g.unit_open() < 0.2,
                loss: (10. * g.unit_open()).ceil(),
                propensity: 0.05 + 0.9 * g.unit_open(),
            })
            .collect();
        r.run("recommend::ips_ranking", n, || {
            recommend::ips_ranking_evaluation(&recommend::IpsRankingInput {
                observations: &rank,
                propensity_clip_floor: None,
            })
        });
        let scores = uniforms(53, n);
        let u = uniforms(54, 2 * n);
        let outcomes: Vec<bool> = (0..n).map(|i| u[i] < 0.5 * scores[i]).collect();
        let treated: Vec<bool> = (0..n).map(|i| u[n + i] < 0.5).collect();
        r.run("targeting::auroc", n, || {
            targeting::auroc_and_gini(&scores, &outcomes)
        });
        r.run("targeting::qini", n, || {
            targeting::qini_curve(&scores, &treated, &outcomes, 10)
        });
        r.run("targeting::calibration", n, || {
            targeting::calibration_diagnostics(&scores, &outcomes, 10)
        });
        r.run("targeting::profit_curve", n, || {
            targeting::targeting_profit_curve(&scores, &outcomes, 1., 9.)
        });
        let baskets: Vec<Vec<usize>> = (0..n / 4)
            .map(|_| {
                let mut b: Vec<usize> = (0..8)
                    .map(|_| (200. * g.unit_open().powi(2)) as usize)
                    .collect();
                b.sort_unstable();
                b.dedup();
                b
            })
            .collect();
        r.run("recommend::pair_rules", n / 4, || {
            recommend::mine_pair_rules(&baskets, 200, 0.001, 0.01, 1.)
        });
        let ratings: Vec<Vec<(usize, f64)>> = baskets
            .iter()
            .map(|b| b.iter().map(|i| (*i, 1. + (i % 5) as f64)).collect())
            .collect();
        r.run("recommend::similarity", n / 4, || {
            recommend::item_similarity_matrix(
                &ratings,
                200,
                recommend::SimilarityMetric::AdjustedCosine,
                10.,
            )
        });
    }
    for n in [1_000, 4_000, 16_000] {
        let x = table(55, n, 6, 0., 1.);
        let u = uniforms(56, n);
        let y: Vec<bool> = (0..n).map(|i| u[i] < chance(x[i][0] - x[i][1])).collect();
        let rows = refs(&x);
        r.run("targeting::classification_tree", n, || {
            targeting::fit_classification_tree(
                &rows,
                &y,
                &targeting::CartConfig {
                    max_depth: 6,
                    min_samples_split: 20,
                    min_samples_leaf: 10,
                    min_impurity_decrease: 0.,
                    criterion: targeting::SplitCriterion::Gini,
                },
            )
        });
    }
}

fn customers(r: &Runner) {
    for n in [10_000, 40_000, 160_000] {
        let mut g = Rng(60);
        let survival: Vec<funnel::SurvivalObs> = (0..n)
            .map(|_| funnel::SurvivalObs {
                time: g.exp_rate(0.01),
                event: g.unit_open() < 0.6,
            })
            .collect();
        r.run("funnel::kaplan_meier", n, || {
            funnel::kaplan_meier(&survival, 0.95)
        });
        r.run("funnel::log_rank", n, || {
            funnel::log_rank_test(&survival[..n / 2], &survival[n / 2..])
        });
        let risks: Vec<funnel::CompetingRiskObs> = (0..n)
            .map(|_| funnel::CompetingRiskObs {
                time: g.exp_rate(0.01),
                cause: [None, Some(0), Some(1), Some(2)][(g.next_u64() % 4) as usize],
            })
            .collect();
        r.run("funnel::competing_risks", n, || {
            funnel::competing_risks_cif(&funnel::CompetingRisksInput {
                observations: &risks,
                n_causes: 3,
            })
        });
        let journeys: Vec<attribution::Journey> = (0..n)
            .map(|_| {
                let len = 1 + (g.next_u64() % 6) as usize;
                let channels = (0..len).map(|_| (g.next_u64() % 8) as usize).collect();
                attribution::Journey::new(channels, g.unit_open() < 0.3, 100.)
            })
            .collect();
        r.run("attribution::markov", n, || {
            attribution::markov_attribution(&journeys, 8, 2)
        });
        r.run("attribution::shapley", n, || {
            attribution::shapley_from_journeys(&journeys, 8)
        });
        let sales: Vec<clv_prep::Transaction> = (0..n)
            .map(|_| clv_prep::Transaction {
                customer_id: g.next_u64() % (n as u64 / 5),
                day: 20_000 + (g.next_u64() % 700) as i64,
                amount: (10_000. * g.unit_open()).round() / 100.,
            })
            .collect();
        r.run("clv_prep::cbs", n, || {
            clv_prep::prepare_cbs(
                &sales,
                &clv_prep::CbsConfig {
                    calibration_end: 20_700,
                    holdout_end: None,
                    period_days: 7.,
                    aggregation_window_days: 1,
                    negative_amount_policy: clv_prep::NegativeAmountPolicy::Refuse,
                    zero_tenure_policy: clv_prep::ZeroTenurePolicy::Keep,
                },
            )
        });
    }
    for n in [500, 2_000, 8_000] {
        let x = table(61, n, 4, 0., 1.);
        r.run("clustering::kmeans", n, || {
            clustering::kmeans(
                &x,
                &clustering::KMeansConfig {
                    k: 5,
                    max_iter: 100,
                    tol: 1e-6,
                    n_init: 10,
                    seed: 1,
                },
            )
        });
        r.run("clustering::ward", n, || clustering::ward_linkage(&x));
        let labels: Vec<usize> = (0..n).map(|i| i % 5).collect();
        r.run("clustering::silhouette", n, || {
            clustering::mean_silhouette(&x, &labels)
        });
    }
    for n in [4_000, 16_000, 64_000] {
        let x = table(62, n, 4, 0., 1.);
        let e = normals(63, n, 0., 1.);
        let rows: Vec<panel::PanelObservation> = (0..n)
            .map(|i| {
                let y = 2. + (i / 8 % 7) as f64 + x[i][0] - 0.5 * x[i][1] + e[i];
                panel::PanelObservation::new(i / 8, y, x[i].clone())
            })
            .collect();
        let data = panel::PanelData::new(rows).unwrap();
        r.run("panel::pooled_ols", n, || panel::pooled_ols(&data));
        r.run("panel::fixed_effects", n, || panel::fixed_effects(&data));
        r.run("panel::random_effects", n, || panel::random_effects(&data));
    }
    for n in [50, 200] {
        let u = uniforms(64, 2 * n);
        let profiles: Vec<bundling::ReservationProfile> = (0..n)
            .map(|i| bundling::ReservationProfile {
                v1: 100. * u[2 * i],
                v2: 100. * u[2 * i + 1],
                bundle_value: None,
                weight: 1.,
            })
            .collect();
        r.run("bundling::mixed", n, || {
            bundling::optimize_mixed_bundling(
                &profiles,
                bundling::UnitCosts {
                    c1: 10.,
                    c2: 20.,
                    bundle_cost: None,
                },
            )
        });
    }
}

fn surveys(r: &Runner) {
    for n in [500, 2_000, 8_000] {
        let f = table(70, n, 3, 0., 1.);
        let e = table(71, n, 12, 0., 0.7);
        let x: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..12).map(|j| f[i][j % 3] + e[i][j]).collect())
            .collect();
        let y: Vec<f64> = (0..n).map(|i| f[i][0] + 0.5 * f[i][1] + e[i][3]).collect();
        r.run("measure::reliability", n, || measure::scale_reliability(&x));
        r.run("measure::factor_analysis", n, || {
            measure::exploratory_factor_analysis(
                &x,
                &measure::EfaConfig {
                    n_factors: 3,
                    extraction: measure::ExtractionMethod::PrincipalAxisFactoring,
                    rotation: measure::Rotation::Varimax,
                    tolerance: 1e-8,
                    max_iter: 5_000,
                },
            )
        });
        r.run("driver::regression", n, || {
            driver::driver_regression(&x, &y)
        });
        r.run("driver::relative_weights", n, || {
            driver::johnson_relative_weights(&x, &y)
        });
        r.run("driver::shapley", n, || driver::shapley_r_squared(&x, &y));
        let prices: Vec<pricing::VanWestendorpResponse> = uniforms(72, n)
            .iter()
            .map(|u| pricing::VanWestendorpResponse {
                too_cheap: 5. + 5. * u,
                cheap: 10. + 8. * u,
                expensive: 20. + 10. * u,
                too_expensive: 30. + 20. * u,
            })
            .collect();
        r.run("pricing::van_westendorp", n, || {
            pricing::van_westendorp(&prices)
        });
    }
}
