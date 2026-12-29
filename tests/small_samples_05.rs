// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The shares in "How far to trust a small sample" and "Rows that belong together" of the crate documentation, and in
//! the functions that link there. Every test draws samples whose truth is known and counts how often an interval or a
//! p-value misses it at a level of 5%. `error_rates_05.rs` has the shares that are not drawn here.

use marketing::changepoint::{PeltCost, PeltInput, SicPenaltyInput, pelt_segment, sic_penalty};
use marketing::discrete_choice::{
    ChoiceAlternative, ChoiceTask, WtpIndices, fit_conditional_logit,
};
use marketing::driver::{IpaQuadrant, IpaThresholds, driver_regression, importance_performance};
use marketing::experiment::*;
use marketing::geo_experiment::{TimeBasedRegressionInput, time_based_regression};
use marketing::logistic::{Column, Data, fit, fit_firth, prepare};
use marketing::measure::factor_adequacy;
use marketing::panel::{PanelData, PanelObservation, fixed_effects, pooled_ols, random_effects};
use marketing::recommend::evaluate_rule;
use marketing::targeting::{OpeObservation, PolicyOpeInput, evaluate_policy_ope};
use marketing::tracking::*;

struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }

    fn normals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.normal()).collect()
    }

    fn count(&mut self, n: usize, p: f64) -> usize {
        (0..n).filter(|_| self.uniform() < p).count()
    }

    /// What customers spend: the logarithm is normal with a standard deviation of 1.5.
    fn spend(&mut self, n: usize) -> Vec<f64> {
        self.normals(n).iter().map(|v| (1.5 * v).exp()).collect()
    }

    /// Twenty rows of each customer. Half of the variance lies between customers.
    fn repeated(&mut self, customers: usize) -> Vec<f64> {
        let mut rows = Vec::new();
        for _ in 0..customers {
            let own = self.normal();
            rows.extend((0..20).map(|_| 0.5_f64.sqrt() * (own + self.normal())));
        }
        rows
    }
}

/// The mean of [`Random::spend`], `exp(1.5^2 / 2)`.
const MEAN_SPEND: f64 = 3.080_216_848_918_031;

/// The share of samples for which `f` is true, in percent, is `percent` within half a point for its rounding and
/// three standard errors of the simulation. There are enough samples to notice an error of two in a hundred, and
/// 4,000 at least.
#[track_caller]
fn share(percent: f64, f: impl FnMut() -> bool) {
    let samples = 4.0 * percent * (100.0 - percent);
    share_of(samples.max(4_000.0) as u32, percent, f);
}

/// The same for this many samples, where one takes long.
#[track_caller]
fn share_of(samples: u32, percent: f64, mut f: impl FnMut() -> bool) {
    let spread = percent * (100.0 - percent);
    let hits: u32 = (0..samples).map(|_| u32::from(f())).sum();
    let found = 100.0 * f64::from(hits) / f64::from(samples);
    let room = 0.5 + 3.0 * (spread / f64::from(samples)).sqrt();
    assert!((found - percent).abs() < room, "{found}, not {percent}");
}

fn misses(low: f64, high: f64, truth: f64) -> bool {
    low > truth || high < truth
}

#[test]
fn means_of_uneven_amounts() {
    let g = &mut Random(1);
    for (n, percent) in [(10, 28.0), (30, 21.0), (100, 15.0), (1_000, 8.0)] {
        share(percent, || {
            let m = weighted_mean(&g.spend(n), None, 0.95).unwrap();
            misses(m.ci_lower, m.ci_upper, MEAN_SPEND)
        });
    }
    for (n, percent) in [(10, 5.0), (100, 5.0)] {
        share(percent, || {
            let m = weighted_mean(&g.normals(n), None, 0.95).unwrap();
            misses(m.ci_lower, m.ci_upper, 0.0)
        });
    }
    for (many, few, percent) in [(100, 10, 17.0), (10, 10, 2.0)] {
        share(percent, || {
            welch_t_test(&g.spend(many), &g.spend(few), 0.95)
                .unwrap()
                .p_value
                < 0.05
        });
    }
}

#[test]
fn small_or_uneven_groups() {
    let g = &mut Random(2);
    for (errors, percent) in [(RobustSe::Hc2, 8.0), (RobustSe::Hc3, 6.0)] {
        share(percent, || {
            let mut arm = |n: usize| -> (Vec<f64>, Vec<f64>) {
                (0..n)
                    .map(|_| {
                        let before = g.normal();
                        (before + g.normal(), before)
                    })
                    .unzip()
            };
            let ((control, before), (treated, before_treated)) = (arm(100), arm(10));
            lin_ancova_test(&control, &before, &treated, &before_treated, 0.95, errors)
                .unwrap()
                .p_value
                < 0.05
        });
    }
    for (n, percent) in [(3, 14.0), (10, 6.0), (30, 5.0)] {
        share(percent, || {
            let groups: Vec<Vec<f64>> = (0..10).map(|_| g.normals(n)).collect();
            let groups: Vec<&[f64]> = groups.iter().map(|v| &v[..]).collect();
            welch_anova(&groups).unwrap().p_value < 0.05
        });
    }
    for (n, percent) in [(3, 12.0), (10, 7.0), (30, 5.0)] {
        share(percent, || {
            let mut rows = Vec::new();
            for unit in 0..2 * n {
                let level = g.normal();
                rows.extend((0..2).map(|period| StaggeredObservation {
                    unit_id: unit as u64,
                    period,
                    outcome: level + g.normal(),
                    cohort: (unit < n).then_some(1),
                }));
            }
            let r = callaway_santanna_att(&rows, StaggeredControlGroup::NeverTreated).unwrap();
            let cell = r.group_time_effects[0];
            cell.att.abs() > 1.96 * cell.standard_error.unwrap()
        });
    }
}

/// The probability of each number of yes answers among `n`.
fn binomial(n: usize, p: f64) -> Vec<f64> {
    let ln = |m: usize| (1..=m).map(|v| (v as f64).ln()).sum::<f64>();
    (0..=n)
        .map(|k| {
            let paths = ln(n) - ln(k) - ln(n - k);
            (paths + k as f64 * p.ln() + (n - k) as f64 * (1.0 - p).ln()).exp()
        })
        .collect()
}

/// Summed over the pairs of counts. The pairs left out are far too rare to change a digit shown here.
#[test]
fn two_rare_shares() {
    let test = |a: usize, first: usize, b: usize, second: usize| {
        two_proportion_test(a as u64, first as u64, b as u64, second as u64, 0.95).unwrap()
    };
    for (p, first, second, z, g) in [
        (0.01, 100, 10, 7.1, 3.7),
        (0.02, 1_000, 100, 3.7, 9.2),
        (0.05, 30, 30, 2.8, 8.3),
        (0.05, 100, 100, 4.4, 6.5),
    ] {
        let (one, two) = (binomial(first, p), binomial(second, p));
        let mut found = [0.0; 2];
        for (a, pa) in one.iter().enumerate().take(90) {
            for (b, pb) in two.iter().enumerate().take(30) {
                let t = test(a, first, b, second);
                for (sum, p) in found.iter_mut().zip([t.p_value, t.g_p_value]) {
                    *sum += if p < 0.05 { 100.0 * pa * pb } else { 0.0 };
                }
            }
        }
        assert!(
            (found[0] - z).abs() < 0.1 && (found[1] - g).abs() < 0.1,
            "{found:?}"
        );
    }
}

/// The counts that a planned split of 99 to 1 gives a small sample. Counts from 80 on are far too rare to matter.
#[test]
fn a_planned_split_of_99_to_1() {
    for (n, percent) in [(10, 9.6), (100, 7.9), (500, 3.8), (1_000, 3.6)] {
        let found: f64 = (binomial(n, 0.01).iter().enumerate().take(80))
            .filter(|&(k, _)| {
                let counts = [(n - k) as u64, k as u64];
                sample_ratio_mismatch(&counts, &[0.99, 0.01])
                    .unwrap()
                    .p_value
                    < 0.05
            })
            .map(|(_, p)| 100.0 * p)
            .sum();
        assert!((found - percent).abs() < 0.1, "{n}: {found}");
    }
}

#[test]
fn waves_with_few_answers() {
    let g = &mut Random(3);
    // The later cases draw from another stream, so that the earlier ones keep their samples.
    let g2 = &mut Random(23);
    let spread = |v: &[f64]| {
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let squares: f64 = v.iter().map(|x| (x - mean).powi(2)).sum();
        (mean, (squares / (v.len() - 1) as f64).sqrt())
    };
    for (n, percent) in [(3, 12.0), (10, 7.0), (30, 5.0)] {
        share(percent, || {
            let ((a, s), (b, t)) = (spread(&g.normals(n)), spread(&g.normals(n)));
            let n = n as f64;
            compare_waves_mean(a, s, n, b, t, n, 0.0, 0.0, 0.95)
                .unwrap()
                .p_value
                < 0.05
        });
    }
    share(7.0, || {
        let ((a, s), (b, t)) = (spread(&g2.normals(100)), spread(&g2.normals(10)));
        compare_waves_mean(a, s, 100.0, b, t, 10.0, 0.0, 0.0, 0.95)
            .unwrap()
            .p_value
            < 0.05
    });
    // 50% promoters, 30% passives and 20% detractors.
    let ratings = |g: &mut Random, n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| match g.uniform() {
                u if u < 0.5 => 10,
                u if u < 0.8 => 8,
                _ => 3,
            })
            .collect()
    };
    for (n, percent) in [(10, 10.0), (30, 6.0), (100, 6.0)] {
        share(percent, || {
            nps_from_scores(&ratings(g, n), None, 0.95)
                .is_ok_and(|s| misses(s.ci_lower, s.ci_upper, 0.3))
        });
    }
    // A brand that nearly everybody promotes: 90%, 8% and 2%.
    let g3 = &mut Random(24);
    for (n, percent, g) in [(30, 12.0, &mut *g), (100, 7.0, g3)] {
        share(percent, || {
            let up = g.count(n, 0.9);
            let down = g.count(n - up, 0.2);
            let counts = [up, n - up - down, down].map(|c| c as f64);
            nps_from_counts(counts[0], counts[1], counts[2], 0.95)
                .is_ok_and(|s| misses(s.ci_lower, s.ci_upper, 0.88))
        });
    }
    for (n, percent) in [(10, 8.0), (30, 6.0)] {
        share(percent, || {
            let wave = |g: &mut Random| nps_from_scores(&ratings(g, n), None, 0.95);
            match (wave(g), wave(g)) {
                (Ok(a), Ok(b)) => compare_nps_waves(&a, &b, 0.0, 0.0, 0.95).unwrap().p_value < 0.05,
                _ => false,
            }
        });
    }
    share(10.0, || {
        let mut wave = |n: usize| nps_from_scores(&ratings(g2, n), None, 0.95);
        let (Ok(a), Ok(b)) = (wave(100), wave(10)) else {
            return false;
        };
        compare_nps_waves(&a, &b, 0.0, 0.0, 0.95).unwrap().p_value < 0.05
    });
    // One answer in ten counts ten times.
    let weights: Vec<f64> = (0..30).map(|i| if i < 3 { 10.0 } else { 1.0 }).collect();
    share(9.4, || {
        let m = weighted_mean(&g.normals(30), Some(&weights), 0.95).unwrap();
        misses(m.ci_lower, m.ci_upper, 0.0)
    });
    share(9.0, || {
        nps_from_scores(&ratings(g, 30), Some(&weights), 0.95)
            .is_ok_and(|s| misses(s.ci_lower, s.ci_upper, 0.3))
    });
}

#[test]
fn few_checked_predictions() {
    let g = &mut Random(4);
    for (n, percent) in [(3, 24.0), (10, 9.0), (30, 6.0)] {
        share(percent, || {
            let said = g.normals(n);
            let outcomes: Vec<f64> = said.iter().map(|v| v + 0.5 * g.normal()).collect();
            let r = ppi_mean(&PpiMeanInput {
                labeled_predictions: &said,
                labeled_outcomes: &outcomes,
                unlabeled_predictions: &g.normals(1_000),
                confidence_level: 0.95,
            })
            .unwrap();
            misses(r.ci_lower.unwrap(), r.ci_upper.unwrap(), 0.0)
        });
    }
    // One customer in ten buys, and the model says no for everybody.
    // Without a sale among the checked rows there is no interval, which happens in 35% of samples of ten.
    assert!((100.0 * binomial(10, 0.1)[0] - 34.87).abs() < 0.01);
    share(15.0, || {
        let outcomes: Vec<f64> = (0..30).map(|_| g.count(1, 0.1) as f64).collect();
        let r = ppi_mean(&PpiMeanInput {
            labeled_predictions: &[0.0; 30],
            labeled_outcomes: &outcomes,
            unlabeled_predictions: &[0.0; 1_000],
            confidence_level: 0.95,
        })
        .unwrap();
        r.ci_lower
            .is_some_and(|low| misses(low, r.ci_upper.unwrap(), 0.1))
    });
}

#[test]
fn uneven_errors_before_a_campaign() {
    let g = &mut Random(5);
    for (periods, percent) in [(10, 18.0), (30, 12.0)] {
        share(percent, || {
            let control: Vec<f64> = g
                .normals(periods + 10)
                .iter()
                .map(|v| 100.0 + 10.0 * v)
                .collect();
            let errors = g.spend(periods + 10);
            let treated: Vec<f64> = (control.iter().zip(&errors))
                .map(|(x, e)| 50.0 + 1.2 * x + 5.0 * (e - MEAN_SPEND))
                .collect();
            let r = time_based_regression(&TimeBasedRegressionInput {
                pre_control: &control[..periods],
                pre_treated: &treated[..periods],
                post_control: &control[periods..],
                post_treated: &treated[periods..],
                confidence_level: 0.95,
                incremental_cost: None,
            })
            .unwrap();
            misses(r.ci_lower.unwrap(), r.ci_upper.unwrap(), 0.0)
        });
    }
}

/// Eight weeks before a campaign without an effect. What the control does not explain is like the week before.
#[test]
fn campaigns_in_weeks_like_the_week_before() {
    let g = &mut Random(25);
    for (correlation, weeks, percent) in [
        (0.7, 1, 8.0),
        (0.7, 4, 24.0),
        (0.7, 8, 31.0),
        (0.0, 1, 5.0),
        (0.0, 8, 5.0),
    ] {
        share(percent, || {
            let mut value = g.normal();
            let new = f64::sqrt(1.0 - correlation * correlation);
            let (control, treated): (Vec<f64>, Vec<f64>) = (0..8 + weeks)
                .map(|_| {
                    value = correlation * value + new * g.normal();
                    let control = 100.0 + 10.0 * g.normal();
                    (control, 50.0 + 1.2 * control + 5.0 * value)
                })
                .unzip();
            let r = time_based_regression(&TimeBasedRegressionInput {
                pre_control: &control[..8],
                pre_treated: &treated[..8],
                post_control: &control[8..],
                post_treated: &treated[8..],
                confidence_level: 0.95,
                incremental_cost: None,
            })
            .unwrap();
            misses(r.ci_lower.unwrap(), r.ci_upper.unwrap(), 0.0)
        });
    }
}

/// Tests that rely on many rows, each a little above its level.
#[test]
fn formulas_for_many_rows() {
    let g = &mut Random(26);
    // Three stores over four periods: 12 rows less an intercept and a slope.
    const LIMIT: f64 = 2.228_138_851_964_938_5; // Student's t with 10 degrees of freedom, 97.5%
    share(6.6, || {
        let mut rows = Vec::new();
        for store in 0..3 {
            let level = g.normal();
            rows.extend((0..4).map(|_| {
                let x = g.normal();
                PanelObservation::new(store, 10.0 + level + g.normal(), vec![x])
            }));
        }
        let fit = random_effects(&PanelData::new(rows).unwrap()).unwrap();
        assert_eq!(fit.df, 10);
        fit.t_stats[1].abs() > LIMIT
    });
}

/// Runs `share` for each size on four threads.
fn for_sizes(sizes: std::ops::RangeInclusive<usize>, share: fn(usize) -> f64) -> Vec<(usize, f64)> {
    let sizes: Vec<_> = sizes.collect();
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..4)
            .map(|first| {
                let own = sizes.iter().skip(first).step_by(4);
                scope.spawn(move || own.map(|&n| (n, share(n))).collect::<Vec<_>>())
            })
            .collect();
        let mut all: Vec<_> = threads
            .into_iter()
            .flat_map(|thread| thread.join().unwrap())
            .collect();
        all.sort_by_key(|&(n, _)| n);
        all
    })
}

/// Counts with a smaller chance are not asked for. They count as below 0.05, which only makes a share larger.
const RARE: f64 = 1e-11;

/// Three waves of `n` people, half of whom say yes: how often the trend has a p-value below 0.05, in percent.
fn trends_by_chance(n: usize) -> f64 {
    let chances = binomial(n, 0.5);
    let wave = |k: usize, score| TrendWave {
        score,
        successes: k as f64,
        total: n as f64,
    };
    let mut found = 0.0;
    for (a, pa) in chances.iter().enumerate() {
        for (b, pb) in chances.iter().enumerate() {
            for (c, pc) in chances.iter().enumerate() {
                let chance = pa * pb * pc;
                let waves = [wave(a, 1.0), wave(b, 2.0), wave(c, 3.0)];
                if chance < RARE || cochran_armitage_trend(&waves).is_ok_and(|r| r.p_value < 0.05) {
                    found += 100.0 * chance;
                }
            }
        }
    }
    found
}

/// `n` baskets, half of which hold each of two unrelated items: how often the chi-square test has a p-value below 0.05.
fn rules_by_chance(n: usize) -> f64 {
    let mut found = 0.0;
    for (a, pa) in binomial(n, 0.5).iter().enumerate() {
        let (with, without) = (binomial(a, 0.5), binomial(n - a, 0.5));
        for (both, p) in with.iter().enumerate() {
            for (only, q) in without.iter().enumerate() {
                let chance = pa * p * q;
                let [n, a, b, both] = [n, a, both + only, both].map(|v| v as u64);
                if chance < RARE
                    || evaluate_rule(n, a, b, both).is_ok_and(|r| r.chi_square_p_value < 0.05)
                {
                    found += 100.0 * chance;
                }
            }
        }
    }
    found
}

/// Summed over every count, where a very unlikely one counts as a rejection: the largest share, the size where it
/// happens, and the size from which all are below 6%.
#[test]
fn tests_for_counts_at_every_size() {
    let trends = for_sizes(3..=100, trends_by_chance);
    let rules = for_sizes(8..=200, rules_by_chance);
    for (n, percent) in [(3, 5.47), (8, 7.69), (52, 6.19), (100, 5.60)] {
        let found = trends[n - 3].1;
        assert!((found - percent).abs() < 0.01, "{n}: {found}");
    }
    for (n, percent) in [(10, 5.26), (16, 7.06), (19, 6.27), (100, 5.35)] {
        let found = rules[n - 8].1;
        assert!((found - percent).abs() < 0.01, "{n}: {found}");
    }
    for (shares, most, below_from) in [(&trends[2..], 8, 53), (&rules[..], 16, 20)] {
        let largest = shares.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        assert_eq!(largest.0, most, "{largest:?}");
        let last = shares.iter().rfind(|(_, share)| *share >= 6.0).unwrap();
        assert_eq!(last.0 + 1, below_from, "{last:?}");
    }
}

#[test]
fn unrelated_items_with_uneven_answers() {
    let g = &mut Random(6);
    for (n, percent) in [(10, 17.0), (30, 16.0), (100, 13.0)] {
        share(percent, || {
            let rows: Vec<Vec<f64>> = (0..n).map(|_| g.spend(5)).collect();
            factor_adequacy(&rows).is_ok_and(|r| r.bartlett_p_value < 0.05)
        });
    }
    // Twenty rows of each of ten customers.
    share(97.0, || {
        let items: Vec<Vec<f64>> = (0..5).map(|_| g.repeated(10)).collect();
        let rows: Vec<Vec<f64>> = (0..200)
            .map(|r| items.iter().map(|v| v[r]).collect())
            .collect();
        factor_adequacy(&rows).unwrap().bartlett_p_value < 0.05
    });
}

#[test]
fn twenty_rows_of_each_customer() {
    let g = &mut Random(7);
    share(55.0, || {
        let m = weighted_mean(&g.repeated(30), None, 0.95).unwrap();
        misses(m.ci_lower, m.ci_upper, 0.0)
    });
    share(55.0, || {
        welch_t_test(&g.repeated(30), &g.repeated(30), 0.95)
            .unwrap()
            .p_value
            < 0.05
    });
    share(71.0, || {
        msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: &g.repeated(5),
            null_mean: 0.0,
            variance: 1.0,
            mixing_variance: 0.5,
            alpha: 0.05,
        })
        .unwrap()
        .first_rejection_step
        .is_some()
    });
}

/// Four records of every store before and after. Each store has a level and a change of its own.
#[test]
fn stores_that_change_by_themselves() {
    let g = &mut Random(16);
    for (treated, all, percent) in [
        (2, 20, 25.0),
        (3, 20, 14.0),
        (5, 20, 8.0),
        (10, 20, 5.0),
        (3, 6, 8.0),
        (2, 50, 32.0),
    ] {
        share(percent, || {
            let mut rows = Vec::new();
            for store in 0..all {
                let (level, change) = (5.0 * g.normal(), g.normal());
                for post in [false, true] {
                    for _ in 0..4 {
                        let own = level + if post { change } else { 0.0 };
                        rows.push(DidObservation {
                            outcome: 100.0 + own + 0.5 * g.normal(),
                            treated: store < treated,
                            post,
                            cluster_id: Some(store),
                        });
                    }
                }
            }
            difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95)
                .unwrap()
                .p_value
                < 0.05
        });
    }
}

/// A policy that half of the records follow, and a sale of 1 or 0. Three, five and ten sales that follow it are expected.
#[test]
fn a_policy_with_few_sales() {
    let g = &mut Random(17);
    for (records, rate, percent) in [(30, 0.2, 16.0), (500, 0.02, 12.0), (1_000, 0.02, 7.0)] {
        let (mut missed, mut given) = (0, 0);
        for _ in 0..4_000 {
            let observations: Vec<OpeObservation> = (0..records)
                .map(|_| OpeObservation {
                    logged_action: usize::from(g.uniform() < 0.5),
                    policy_action: 0,
                    propensity: 0.5,
                    outcome: f64::from(u8::from(g.uniform() < rate)),
                    predicted_logged_outcome: None,
                    predicted_policy_outcome: None,
                })
                .collect();
            let r = evaluate_policy_ope(&PolicyOpeInput {
                observations: &observations,
                confidence_level: Some(0.95),
            })
            .unwrap();
            if let Some((low, high)) = r.ips_ci_lower.zip(r.ips_ci_upper) {
                given += 1;
                missed += usize::from(misses(low, high, rate));
            }
        }
        let found = 100.0 * missed as f64 / given as f64;
        assert!((found - percent).abs() < 2.0, "{found}, not {percent}");
    }
}

/// Every account has 20 rows, one value of the predictor and a level of its own.
#[test]
fn accounts_with_many_rows() {
    let g = &mut Random(8);
    let mut slope = |accounts: usize, firth: bool| {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for account in 0..accounts {
            let p = 1.0 / (1.0 + g.normal().exp());
            for _ in 0..20 {
                x.push(Some(f64::from(u8::from(2 * account < accounts))));
                y.push(Some(g.uniform() < p));
            }
        }
        let column = Column {
            name: "campaign",
            data: Data::Numeric(&x),
        };
        let ready = prepare(&[column], &y).unwrap();
        let slope = if firth {
            fit_firth(&ready).unwrap().coefficients[1].clone()
        } else {
            fit(&ready).unwrap().coefficients[1].clone()
        };
        slope.coefficient.abs() > 1.96 * slope.std_error
    };
    share(36.0, || slope(6, false));
    share(35.0, || slope(20, false));
    share(35.0, || slope(20, true));
    share_of(800, 35.0, || slope(200, false));
}

/// What a person cares about is a feature and the price, each zero on average.
#[test]
fn choices_of_the_same_persons() {
    let g = &mut Random(9);
    for (persons, tasks, percent) in [(10, 10, 28.0), (100, 1, 5.0)] {
        let (mut with_a_ratio, mut samples) = (0, 0);
        share(percent, || {
            let mut all = Vec::new();
            for _ in 0..persons {
                let taste = [g.normal(), g.normal()];
                for _ in 0..tasks {
                    let offers: Vec<Vec<f64>> = (0..3).map(|_| g.normals(2)).collect();
                    let pull: Vec<f64> = (offers.iter())
                        .map(|o| (o[0] * taste[0] + o[1] * taste[1]).exp())
                        .collect();
                    let mut left = g.uniform() * pull.iter().sum::<f64>();
                    let chosen = pull.iter().position(|v| {
                        left -= v;
                        left < 0.0
                    });
                    let alternatives =
                        offers
                            .into_iter()
                            .enumerate()
                            .map(|(i, features)| ChoiceAlternative {
                                features,
                                chosen_count: f64::from(u8::from(i == chosen.unwrap_or(2))),
                            });
                    all.push(ChoiceTask {
                        alternatives: alternatives.collect(),
                    });
                }
            }
            let fit = fit_conditional_logit(&all).unwrap();
            let indices = WtpIndices {
                feature_index: 0,
                price_index: 1,
            };
            samples += 1;
            with_a_ratio += u32::from(fit.marginal_wtp(indices).is_ok());
            fit.p_values[0] < 0.05
        });
        // The price has no effect, and half of the samples give an amount.
        assert!((0.42..0.58).contains(&(f64::from(with_a_ratio) / f64::from(samples))));
    }
}

#[test]
fn five_drivers_without_effect() {
    let g = &mut Random(10);
    let mut p_values = |n: usize| {
        let x: Vec<Vec<f64>> = (0..n).map(|_| g.normals(5)).collect();
        driver_regression(&x, &g.normals(n)).unwrap().p_values
    };
    share(21.0, || p_values(30).iter().any(|p| *p < 0.05));
    share(22.0, || p_values(100).iter().any(|p| *p < 0.05));
    // With the correction for five tests, one sample in twenty has a finding at most.
    share(4.0, || {
        holm_bonferroni_adjust(&p_values(30))
            .unwrap()
            .iter()
            .any(|p| *p < 0.05)
    });
}

#[test]
fn six_drivers_that_are_alike() {
    let g = &mut Random(11);
    for n in [10, 1_000] {
        let noise = 1.0 / f64::from(n).sqrt();
        let mut measured = || -> Vec<f64> { (0..6).map(|_| 10.0 + noise * g.normal()).collect() };
        let mut to_fix = 0;
        for _ in 0..2_000 {
            let map = importance_performance(&measured(), &measured(), &IpaThresholds::means());
            let named =
                |d: &&marketing::driver::IpaDriver| d.quadrant == IpaQuadrant::ConcentrateHere;
            to_fix += map.unwrap().drivers.iter().filter(named).count();
        }
        let found = to_fix as f64 / 12_000.0;
        assert!((found - 0.25).abs() < 0.02, "{found}");
    }
}

/// 60% of the control arm and 70% of the treated arm answer in truth, so that the treated arm is the one to trim.
/// The shares count the samples that trim the other arm, and those that trim neither because the rates are equal.
#[test]
fn the_trimmed_arm_of_a_small_sample() {
    let g = &mut Random(12);
    for (n, percent) in [(10, 40.0), (30, 25.0), (100, 8.0)] {
        share(percent, || {
            let (control, treated) = (g.count(n, 0.6), g.count(n, 0.7));
            let bounds = lee_bounds(&LeeBoundsInput {
                control_invited: n,
                control_outcomes: &g.normals(control),
                treatment_invited: n,
                treatment_outcomes: &g.normals(treated),
            });
            bounds.is_ok_and(|b| b.trimmed_arm != TrimmedArm::Treatment)
        });
    }
}

/// The size is for the normal test with a known standard deviation. A t-test finds less with few per arm.
#[test]
fn a_planned_size_and_a_t_test() {
    let g = &mut Random(13);
    for (effect, per_arm, percent) in [
        (3.0, 2, 20.0),
        (2.0, 4, 61.0),
        (1.0, 16, 78.0),
        (0.5, 63, 80.0),
    ] {
        let n = sample_size_means(1.0, effect, 0.05, 0.8, 1.0)
            .unwrap()
            .n_control as usize;
        assert_eq!(n, per_arm);
        share(percent, || {
            let treated: Vec<f64> = g.normals(n).iter().map(|v| v + effect).collect();
            welch_t_test(&g.normals(n), &treated, 0.95).unwrap().p_value < 0.05
        });
    }
}

/// The planned power, and the exact one of the best test that calls a prevalence of 5% too high in 5% of samples at
/// most. A Wald test with the error that the estimate comes with has the same power.
#[test]
fn the_power_of_a_randomized_response_survey() {
    let design = RandomizedResponseDesign::Mirrored { p: 0.75 };
    for (n, planned, exact) in [(10, 19.0, 13.0), (30, 35.0, 31.0), (100, 71.0, 66.0)] {
        let power = randomized_response_power(&RandomizedResponsePowerInput {
            design,
            sample_size: n,
            null_prevalence: 0.05,
            alt_prevalence: 0.25,
            alpha: 0.05,
        })
        .unwrap();
        assert!((100.0 * power - planned).abs() < 0.6, "{n}: {power}");
        // A prevalence of 5% gives 27.5% yes answers, and one of 25% gives 37.5%.
        let (none, some) = (binomial(n, 0.275), binomial(n, 0.375));
        let least = (0..=n).find(|&k| none[k..].iter().sum::<f64>() <= 0.05);
        let found: f64 = some[least.unwrap()..].iter().sum();
        assert!((100.0 * found - exact).abs() < 0.6, "{n}: {found}");
        let wald: f64 = (some.iter().enumerate())
            .filter(|&(k, _)| {
                let r = randomized_response_prevalence(&RandomizedResponseInput {
                    yes_count: k,
                    total_count: n,
                    design,
                    confidence_level: 0.95,
                })
                .unwrap();
                r.prevalence_unconstrained - 0.05 > 1.644_853_626_951_472_2 * r.standard_error
            })
            .map(|(_, p)| p)
            .sum();
        assert!((wald - found).abs() < 1e-9, "{n}: {wald}");
    }
}

/// Series of independent normal values, in which nothing changes.
#[test]
fn change_points_in_noise() {
    let g = &mut Random(14);
    let (mean, both) = (PeltCost::QuadraticMean, PeltCost::GaussianMeanVar);
    for (cost, params, least, n, percent) in [
        (mean, 1, 1, 50, 73.0),
        (mean, 2, 1, 50, 10.0),
        (both, 2, 2, 50, 93.0),
        (both, 2, 5, 50, 40.0),
        (both, 3, 2, 50, 40.0),
        (both, 3, 2, 100, 28.5),
        (both, 3, 3, 50, 16.0),
        (both, 3, 5, 50, 8.0),
        (both, 3, 5, 100, 5.0),
        (both, 3, 10, 50, 4.0),
    ] {
        share(percent, || {
            let penalty = sic_penalty(&SicPenaltyInput {
                series_len: n,
                params_per_changepoint: params,
            });
            let found = pelt_segment(&PeltInput {
                series: &g.normals(n),
                cost,
                penalty: penalty.unwrap(),
                min_segment_len: least,
            });
            !found.unwrap().changepoints.is_empty()
        });
    }
}

/// Exact: how often a 95% interval for a share misses it. Counts are whole numbers, so it is never just 5%.
#[test]
fn intervals_for_a_share() {
    for (n, p, percent) in [(100, 0.01, 7.94), (17, 0.01, 15.71), (30, 0.05, 6.08)] {
        let chances = binomial(n, p);
        let missed = |ends: &dyn Fn(u64) -> (f64, f64)| -> f64 {
            (chances.iter().enumerate())
                .filter(|&(k, _)| {
                    let (low, high) = ends(k as u64);
                    misses(low, high, p)
                })
                .map(|(_, chance)| 100.0 * chance)
                .sum()
        };
        let n = n as u64;
        let found = [
            missed(&|k| {
                let r = wilson_interval(k, n, 0.95).unwrap();
                (r.lower, r.upper)
            }),
            missed(&|k| {
                let r = marketing::funnel::wilson_interval(k, n, 0.95).unwrap();
                (r.lower, r.upper)
            }),
            missed(&|k| {
                let r = marketing::funnel::conversion_funnel(&[n, k], 0.95).unwrap();
                let ends = r.steps[0].step_ci.unwrap();
                (ends.lower, ends.upper)
            }),
            missed(&|k| {
                let answers: Vec<bool> = (0..n).map(|i| i < k).collect();
                let r = weighted_proportion(&answers, None, 0.95).unwrap();
                (r.ci_lower, r.ci_upper)
            }),
            missed(&|k| {
                let flat = marketing::beta_binomial::Prior::new(1.0, 1.0).unwrap();
                let r = (flat.update(k, n).unwrap())
                    .credible_interval(0.95)
                    .unwrap();
                (r.lower(), r.upper())
            }),
        ];
        assert!(
            found.iter().all(|f| (f - percent).abs() < 0.01),
            "{found:?}"
        );
    }
}

/// Exact, over every pair of counts in which both waves have both answers.
#[test]
fn a_share_in_two_waves() {
    for (first, second, percent) in [(10, 10, 8.5), (100, 10, 9.3)] {
        let (one, two) = (binomial(first, 0.5), binomial(second, 0.5));
        let mut found = 0.0;
        for (a, pa) in one.iter().enumerate().take(first).skip(1) {
            for (b, pb) in two.iter().enumerate().take(second).skip(1) {
                let (n, m) = (first as f64, second as f64);
                let r = compare_waves_proportion(a as f64 / n, n, b as f64 / m, m, 0.0, 0.0, 0.95);
                if r.unwrap().p_value < 0.05 {
                    found += 100.0 * pa * pb;
                }
            }
        }
        assert!((found - percent).abs() < 0.1, "{found}");
    }
}

/// The likelihood-ratio test of all predictors, for ten rows that have nothing to do with them.
#[test]
fn ten_rows_and_ten_choices() {
    let g = &mut Random(18);
    share(7.0, || {
        let x: Vec<Option<f64>> = g.normals(10).into_iter().map(Some).collect();
        let y: Vec<Option<bool>> = (0..10).map(|_| Some(g.uniform() < 0.5)).collect();
        let column = Column {
            name: "visits",
            data: Data::Numeric(&x),
        };
        prepare(&[column], &y)
            .and_then(|ready| fit(&ready))
            .is_ok_and(|f| f.lr_p_value.is_some_and(|p| p < 0.05))
    });
    share(7.0, || {
        let tasks: Vec<ChoiceTask> = (0..10)
            .map(|_| {
                let first = f64::from(u8::from(g.uniform() < 0.5));
                ChoiceTask {
                    alternatives: [first, 1.0 - first]
                        .map(|chosen_count| ChoiceAlternative {
                            features: g.normals(2),
                            chosen_count,
                        })
                        .to_vec(),
                }
            })
            .collect();
        fit_conditional_logit(&tasks).is_ok_and(|f| f.lr_p_value < 0.05)
    });
}

/// What customers spend, beside another amount of the same kind that has nothing to do with it.
#[test]
fn uneven_amounts_in_a_regression_and_a_policy() {
    let g = &mut Random(19);
    share(7.0, || {
        let x: Vec<Vec<f64>> = g.spend(10).into_iter().map(|v| vec![v]).collect();
        driver_regression(&x, &g.spend(10)).unwrap().p_values[0] < 0.05
    });
    // The policy is what half of 30 customers got.
    share(26.0, || {
        let observations: Vec<OpeObservation> = (g.spend(30).into_iter())
            .map(|outcome| OpeObservation {
                logged_action: usize::from(g.uniform() < 0.5),
                policy_action: 0,
                propensity: 0.5,
                outcome,
                predicted_logged_outcome: None,
                predicted_policy_outcome: None,
            })
            .collect();
        let r = evaluate_policy_ope(&PolicyOpeInput {
            observations: &observations,
            confidence_level: Some(0.95),
        })
        .unwrap();
        misses(r.ips_ci_lower.unwrap(), r.ips_ci_upper.unwrap(), MEAN_SPEND)
    });
    // Ten checked customers and 100 others, and a prediction that is mostly right.
    share(14.0, || {
        let mut told = |n: usize| -> (Vec<f64>, Vec<f64>) {
            (g.spend(n).into_iter())
                .map(|v| (0.8 * v + 0.6 * g.normal(), v))
                .unzip()
        };
        let ((said, outcomes), (others, _)) = (told(10), told(100));
        let r = ppi_mean(&PpiMeanInput {
            labeled_predictions: &said,
            labeled_outcomes: &outcomes,
            unlabeled_predictions: &others,
            confidence_level: 0.95,
        })
        .unwrap();
        misses(r.ci_lower.unwrap(), r.ci_upper.unwrap(), MEAN_SPEND)
    });
}

/// Other customers in every cell, 100 in each of the control arm and ten in each of the treated one.
#[test]
fn a_small_arm_before_and_after() {
    let g = &mut Random(20);
    share(6.0, || {
        let mut rows = Vec::new();
        for (treated, n) in [(false, 100), (true, 10)] {
            for post in [false, true] {
                rows.extend(g.normals(n).into_iter().map(|outcome| DidObservation {
                    outcome,
                    treated,
                    post,
                    cluster_id: None,
                }));
            }
        }
        let r = difference_in_differences(&rows, DidSeMethod::Hc2, 0.95);
        r.unwrap().p_value < 0.05
    });
}

/// Five things that one respondent in twenty says yes to.
#[test]
fn rare_answers_in_five_items() {
    let g = &mut Random(21);
    share(13.0, || {
        let rows: Vec<Vec<f64>> = (0..100)
            .map(|_| (0..5).map(|_| g.count(1, 0.05) as f64).collect())
            .collect();
        factor_adequacy(&rows).is_ok_and(|r| r.bartlett_p_value < 0.05)
    });
}

/// Ten stores over four weeks, each with a level of its own, and a predictor that moves in every store.
#[test]
fn a_panel_of_ten_stores() {
    const LIMIT: f64 = 2.262_157_162_740_992; // Student's t with 9 degrees of freedom, 97.5%
    let g = &mut Random(22);
    for (model, percent) in [(0, 8.0), (1, 8.0), (2, 8.0)] {
        share(percent, || {
            let mut rows = Vec::new();
            for store in 0..10 {
                let level = g.normal();
                rows.extend((0..4).map(|_| {
                    let x = g.normal();
                    PanelObservation::new(store, 10.0 + level + g.normal(), vec![x])
                }));
            }
            let data = PanelData::new(rows).unwrap();
            let t = match model {
                0 => pooled_ols(&data).unwrap().clustered_t_stats[1],
                1 => fixed_effects(&data).unwrap().clustered_t_stats[0],
                _ => random_effects(&data).unwrap().clustered_t_stats[1],
            };
            t.abs() > LIMIT
        });
    }
}
