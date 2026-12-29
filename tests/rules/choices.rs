// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use marketing::ErrorKind;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

fn whole(n: usize) -> BigRational {
    BigRational::from_integer(n.into())
}

fn sum(v: impl IntoIterator<Item = BigRational>) -> BigRational {
    v.into_iter().fold(BigRational::zero(), |a, b| a + b)
}

fn largest(v: &[BigRational]) -> BigRational {
    v.iter().map(|x| x.abs()).max().unwrap()
}

/// The mean and the mean squared distance from it.
fn moments(v: &[BigRational]) -> (BigRational, BigRational) {
    let n = whole(v.len());
    let mean = sum(v.iter().cloned()) / &n;
    let square = |x: &BigRational| (x - &mean) * (x - &mean);
    let spread = sum(v.iter().map(square)) / n;
    (mean, spread)
}

/// Every history of one to four subjects over three times with two causes or no event. A subject who leaves without an event hands its weight in equal parts to those observed later, and the incidence is the weight of the events so far. Between the times both curves are flat.
// checks funnel::competing_risks_cif funnel::CompetingRisksResult::cif_at
// checks funnel::CompetingRisksResult::overall_survival_at
#[test]
fn every_event_order() {
    use marketing::funnel::*;
    let mut count = 0;
    for n in 1..=4usize {
        for mut code in 0..9usize.pow(n as u32) {
            let mut rows = vec![];
            for _ in 0..n {
                let cause = [None, Some(0), Some(1)][code / 3 % 3];
                rows.push((code % 3, cause));
                code /= 9;
            }
            let observations: Vec<_> = rows
                .iter()
                .map(|&(t, cause)| CompetingRiskObs {
                    time: t as f64,
                    cause,
                })
                .collect();
            let r = competing_risks_cif(&CompetingRisksInput {
                observations: &observations,
                n_causes: 2,
            })
            .unwrap();
            let mut weight = vec![1. / n as f64; n];
            let mut incidence = [0.; 2];
            for t in 0..3 {
                for i in 0..n {
                    if let (true, Some(k)) = (rows[i].0 == t, rows[i].1) {
                        incidence[k] += weight[i];
                    }
                }
                // An event at a time comes before a departure at that time.
                for i in 0..n {
                    let later: Vec<_> = (0..n).filter(|&j| rows[j].0 > t).collect();
                    if rows[i] == (t, None) && !later.is_empty() {
                        for &j in &later {
                            weight[j] += weight[i] / later.len() as f64;
                        }
                    }
                }
                for at in [t as f64, t as f64 + 0.5] {
                    for (k, f) in incidence.iter().enumerate() {
                        close(r.cif_at(k, at).unwrap(), *f);
                    }
                    let s = r.overall_survival_at(at).unwrap();
                    close(s, 1. - incidence[0] - incidence[1]);
                }
            }
            assert_eq!(r.n_observations, n as u64);
            let mut hazard = [0.; 2];
            for s in &r.steps {
                let there = rows.iter().filter(|r| r.0 as f64 >= s.time).count();
                for (k, total) in hazard.iter_mut().enumerate() {
                    let now = rows
                        .iter()
                        .filter(|r| r.0 as f64 == s.time && r.1 == Some(k));
                    *total += now.count() as f64 / there as f64;
                    close(s.cumulative_hazards[k], *total);
                }
                assert_eq!(s.at_risk, there as u64);
            }
            for k in 0..2 {
                let events = rows.iter().filter(|r| r.1 == Some(k)).count();
                assert_eq!(r.total_events[k], events as u64);
            }
            let censored = rows.iter().filter(|r| r.1.is_none()).count();
            assert_eq!(r.total_censored, censored as u64);
            assert!(r.cif_at(2, 0.).is_err() && r.cif_at(0, -1.).is_err());
            assert!(r.overall_survival_at(f64::NAN).is_err());
            count += 1;
        }
    }
    report(count);
}

/// Every step balances survival and incidence. Treating all causes as one gives the product-limit survival. Merging two causes adds their incidence. Row order and the unit of time do not matter.
// checks funnel::competing_risks_cif funnel::CompetingRisksResult::cif_at
// checks funnel::CompetingRisksResult::overall_survival_at
#[test]
fn merged_causes() {
    use marketing::funnel::*;
    generated(400, 20_000, |g| {
        let n = 1 + g.n(40) as usize;
        let mut rows: Vec<_> = (0..n)
            .map(|_| CompetingRiskObs {
                time: hostile(g).abs(),
                cause: [None, Some(0), Some(1), Some(2)][g.n(4) as usize],
            })
            .collect();
        let run = |rows: &[CompetingRiskObs], n_causes| {
            competing_risks_cif(&CompetingRisksInput {
                observations: rows,
                n_causes,
            })
            .unwrap()
        };
        let map = |f: &dyn Fn(usize) -> usize, unit: f64| -> Vec<_> {
            rows.iter()
                .map(|r| CompetingRiskObs {
                    time: r.time * unit,
                    cause: r.cause.map(f),
                })
                .collect()
        };
        let r = run(&rows, 3);
        let one = run(&map(&|_| 0, 1.), 1);
        let two = run(&map(&|k| k.min(1), 1.), 2);
        let scaled = run(&map(&|k| k, 0.25), 3);
        let plain: Vec<_> = rows
            .iter()
            .map(|r| SurvivalObs::new(r.time, r.cause.is_some()))
            .collect();
        let survival = kaplan_meier(&plain, 0.95).unwrap();
        let mut before = 1.;
        for s in &r.steps {
            let t = s.time;
            assert_eq!(r.overall_survival_at(t).unwrap(), s.overall_survival);
            close(s.overall_survival, survival.survival_at(t).unwrap());
            close(s.overall_survival + s.total_cif, 1.);
            close(before * (1. - s.total_hazard), s.overall_survival);
            close(one.cif_at(0, t).unwrap(), s.total_cif);
            let f = |k| r.cif_at(k, t).unwrap();
            close(two.cif_at(1, t).unwrap(), f(1) + f(2));
            for k in 0..3 {
                probability(f(k));
                assert_eq!(scaled.cif_at(k, t * 0.25).unwrap(), f(k));
                let share = s.cause_events[k] as f64 / s.at_risk as f64;
                close(s.cause_hazards[k], share);
                close(s.cif_increments[k], before * share);
                assert!(s.cumulative_hazards[k] + 1e-12 >= f(k));
            }
            before = s.overall_survival;
        }
        let last = rows.iter().map(|r| r.time).fold(0., f64::max);
        assert_eq!(r.max_time, last);
        rows.reverse();
        shuffle(g, &mut rows);
        assert_eq!(run(&rows, 3), r);
    });
}

/// The expected loss beyond `z`, counted from the definition of the minimized function.
fn tail_objective(rows: &[(i64, u64)], z: i64, tail: f64) -> f64 {
    let total: u64 = rows.iter().map(|r| r.1).sum();
    let beyond: i64 = rows.iter().map(|r| r.1 as i64 * (r.0 - z).max(0)).sum();
    z as f64 + beyond as f64 / (total as f64 * tail)
}

/// Every set of one to three losses (up to four in the deep run) on four levels with weights zero to three, at each confidence that a count can reach and between them. The value at risk is the first loss whose whole-number share reaches the confidence, and the tail mean is the minimum over all losses. Weights act like repeated rows, in any row order, and a common factor on them changes nothing, also at both ends of the number range. The curve gives the same quantile and the counted share above it.
// checks risk::cvar risk::weighted_cvar risk::weighted_exceedance_curve
#[test]
fn every_tail() {
    use marketing::risk::*;
    let mut count = 0;
    let most = if std::env::var_os("MARKETING_DEEP").is_some() {
        4
    } else {
        3
    };
    for n in 1..=most {
        for mut code in 0..16usize.pow(n as u32) {
            let mut rows = vec![];
            for _ in 0..n {
                rows.push(([-2i64, 0, 1, 7][code % 4], (code / 4 % 4) as u64));
                code /= 16;
            }
            let losses: Vec<_> = rows.iter().map(|r| r.0 as f64).collect();
            let weights: Vec<_> = rows.iter().map(|r| r.1 as f64).collect();
            let total: u64 = rows.iter().map(|r| r.1).sum();
            let weighted = |confidence_level| {
                weighted_cvar(&WeightedCvarInput {
                    losses: &losses,
                    weights: &weights,
                    confidence_level,
                })
            };
            if total == 0 {
                assert!(weighted(0.5).is_err());
                continue;
            }
            let factor = [7., f64::from_bits(1), 2f64.powi(1019)][count % 3];
            let heavy: Vec<_> = weights.iter().map(|w| w * factor).collect();
            let repeated: Vec<_> = rows
                .iter()
                .flat_map(|r| vec![r.0 as f64; r.1 as usize])
                .collect();
            // Twice the confidence as a count out of `total`, so odd steps lie between shares.
            for twice in 1..2 * total {
                let level = twice as f64 / (2 * total) as f64;
                let up_to = |z: i64| -> u64 { rows.iter().filter(|r| r.0 <= z).map(|r| r.1).sum() };
                let mut held: Vec<_> = rows.iter().filter(|r| r.1 > 0).map(|r| r.0).collect();
                held.sort();
                let first = |more: u64| {
                    let mut at = held.iter().filter(|&&z| 2 * up_to(z) >= twice + more);
                    *at.next().unwrap()
                };
                let (var, upper) = (first(0), first(1));
                let mean = held
                    .iter()
                    .map(|&z| tail_objective(&rows, z, 1. - level))
                    .fold(f64::INFINITY, f64::min);
                let plain = cvar(&CvarInput {
                    losses: &repeated,
                    confidence_level: level,
                });
                for r in [weighted(level).unwrap(), plain.unwrap()] {
                    assert_eq!((r.var, r.var_upper), (var as f64, upper as f64));
                    close(r.cvar, mean);
                    close(r.tail_excess, mean - var as f64);
                    assert_eq!(r.flat_minimizer_width, (upper - var) as f64);
                    assert_eq!(r.tail_severity_ratio.is_some(), var > 0);
                    if let Some(v) = r.tail_severity_ratio {
                        close(v * var as f64, mean);
                    }
                    assert_eq!(r.total_weight, total as f64);
                }
                let h = weighted_cvar(&WeightedCvarInput {
                    losses: &losses,
                    weights: &heavy,
                    confidence_level: level,
                })
                .unwrap();
                assert_eq!((h.var, h.var_upper), (var as f64, upper as f64));
                close(h.cvar, mean);
                assert_eq!(h.total_weight, total as f64 * factor);
                for (losses, weights) in [
                    (&losses, Some(&weights[..])),
                    (&losses, Some(&heavy[..])),
                    (&repeated, None),
                ] {
                    let c = weighted_exceedance_curve(&WeightedExceedanceInput {
                        losses,
                        weights,
                        quantiles: &[level, 0.999, level],
                    })
                    .unwrap();
                    assert_eq!(c[0], c[2]);
                    assert_eq!((c[0].quantile, c[0].loss), (level, var as f64));
                    let above = (total - up_to(var)) as f64 / total as f64;
                    close(c[0].exceedance_probability, above);
                    assert_eq!(c[1].loss, *held.last().unwrap() as f64);
                    assert_eq!(c[1].exceedance_probability, 0.);
                }
                count += 1;
            }
        }
    }
    report(count);
}

/// The tail mean lies between the value at risk and the largest loss and rises with the confidence. It is no larger for a sum of two losses than the two tail means together. It follows a shift and a change of unit. Row order and a common factor on the weights do not matter, and equal weights give the unweighted answer at every share.
// checks risk::cvar risk::weighted_cvar risk::weighted_exceedance_curve
#[test]
fn coherent_risk() {
    use marketing::risk::*;
    generated(1000, 100_000, |g| {
        let n = 1 + g.n(12) as usize;
        let a: Vec<_> = (0..n).map(|_| f64::from(g.n(2000)) - 900.).collect();
        let b: Vec<_> = (0..n).map(|_| f64::from(g.n(2000)) - 900.).collect();
        let w: Vec<_> = (0..n)
            .map(|i| if i == 0 { 1. } else { hostile(g).abs() })
            .collect();
        let (low, high) = (g.rate(), g.rate());
        let (low, high) = (low.min(high), low.max(high));
        let run = |losses: &[f64], weights: &[f64], confidence_level| {
            weighted_cvar(&WeightedCvarInput {
                losses,
                weights,
                confidence_level,
            })
            .unwrap()
        };
        let r = run(&a, &w, high);
        let top = (0..n)
            .filter(|&i| w[i] > 0.)
            .map(|i| a[i])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(r.var <= r.var_upper && r.var <= r.cvar && r.cvar <= top + 1e-9);
        let l = run(&a, &w, low);
        assert!(l.var <= r.var && l.cvar <= r.cvar + 1e-9);
        let both: Vec<_> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let sum = run(&both, &w, high).cvar;
        assert!(sum <= r.cvar + run(&b, &w, high).cvar + 1e-9);
        let unit = 2f64.powi(g.n(600) as i32 - 300);
        let turned: Vec<_> = a.iter().map(|x| (x + 5.) * unit).collect();
        let t = run(&turned, &w, high);
        assert_eq!(t.var, (r.var + 5.) * unit);
        close(t.cvar / unit, r.cvar + 5.);
        let heavy: Vec<_> = w.iter().map(|x| x * unit).collect();
        let h = run(&a, &heavy, high);
        assert_eq!((h.var, h.var_upper), (r.var, r.var_upper));
        close(h.cvar, r.cvar);
        let mut order: Vec<_> = (0..n).collect();
        shuffle(g, &mut order);
        let a2: Vec<_> = order.iter().map(|&i| a[i]).collect();
        let w2: Vec<_> = order.iter().map(|&i| w[i]).collect();
        let o = run(&a2, &w2, high);
        assert_eq!((o.var, o.var_upper), (r.var, r.var_upper));
        close(o.cvar, r.cvar);
        let equal = cvar(&CvarInput {
            losses: &a2,
            confidence_level: high,
        })
        .unwrap();
        let same = run(&a, &vec![g.rate(); n], high);
        assert_eq!((equal.var, equal.var_upper), (same.var, same.var_upper));
        close(equal.cvar, same.cvar);
        let share = (1 + g.n(11)) as f64 / 12.;
        let twelve: Vec<_> = (0..12).map(|i| a[i % n]).collect();
        let equal = cvar(&CvarInput {
            losses: &twelve,
            confidence_level: share,
        })
        .unwrap();
        let same = run(&twelve, &[1. / 12.; 12], share);
        assert_eq!((equal.var, equal.var_upper), (same.var, same.var_upper));
        let curve = weighted_exceedance_curve(&WeightedExceedanceInput {
            losses: &a2,
            weights: Some(&w2),
            quantiles: &[high, low],
        })
        .unwrap();
        assert_eq!((curve[0].loss, curve[1].loss), (r.var, l.var));
        let all = sum_of(&w, |_| true);
        for c in curve {
            let above = sum_of(&w, |i| a[i] > c.loss) / &all;
            near(c.exceedance_probability, &above, &above);
        }
    });
}

fn sum_of(w: &[f64], keep: impl Fn(usize) -> bool) -> BigRational {
    sum((0..w.len()).filter(|&i| keep(i)).map(|i| exact(w[i])))
}

/// For every choice of three candidates with uplifts from minus one to two and costs up to three, at each budget, the selection is affordable, no other set has more uplift, and no equal set costs less. Larger generated lists get the same check over all subsets.
// checks targeting::budgeted_uplift_knapsack
#[test]
fn every_selection() {
    use marketing::targeting::*;
    let mut count = 0;
    let mut check = |uplifts: &[i64], costs: &[u64], budget: u64, unit: f64| {
        let scaled: Vec<_> = uplifts.iter().map(|&u| u as f64 * unit).collect();
        let r = budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &scaled,
            costs,
            budget,
        })
        .unwrap();
        let mut best = (0, 0);
        for mask in 0u32..1 << costs.len() {
            let on = |i: &usize| mask >> i & 1 == 1;
            let gain: i64 = (0..costs.len()).filter(on).map(|i| uplifts[i]).sum();
            let cost: u64 = (0..costs.len()).filter(on).map(|i| costs[i]).sum();
            if cost <= budget && (gain > best.0 || gain == best.0 && cost < best.1) {
                best = (gain, cost);
            }
        }
        let picked: Vec<_> = (0..costs.len()).filter(|&i| r.selected[i]).collect();
        assert_eq!(r.selected_indices, picked);
        assert!(picked.iter().all(|&i| uplifts[i] > 0));
        let gain: i64 = picked.iter().map(|&i| uplifts[i]).sum();
        let cost: u64 = picked.iter().map(|&i| costs[i]).sum();
        assert_eq!((gain, cost), best, "{uplifts:?} {costs:?} {budget}");
        assert_eq!(r.total_uplift, gain as f64 * unit);
        assert_eq!((r.total_cost, r.remaining_budget), (cost, budget - cost));
        count += 1;
    };
    for code in 0..4096usize {
        let digit = |k: usize| code / 4usize.pow(k as u32) % 4;
        let uplifts = [0, 1, 2].map(|k| digit(k) as i64 - 1);
        let costs = [3, 4, 5].map(|k| digit(k) as u64);
        for budget in 0..=9 {
            check(&uplifts, &costs, budget, 1.);
        }
    }
    let lists = if std::env::var_os("MARKETING_DEEP").is_some() {
        10_000
    } else {
        200
    };
    for i in 0..lists {
        let g = &mut Draw(i);
        let n = 1 + g.n(9) as usize;
        let uplifts: Vec<_> = (0..n).map(|_| i64::from(g.n(30)) - 6).collect();
        let costs: Vec<_> = (0..n).map(|_| u64::from(g.n(12))).collect();
        let budget = u64::from(g.n(50));
        check(&uplifts, &costs, budget, 2f64.powi(g.n(1000) as i32 - 500));
    }
    report(count);
}

/// The shares stay between zero and one and within the budget. The shadow price proves them best, because budget and surplus priced at it equal the uplift. They are never worse than whole selections. Candidates with equal ratios get equal shares.
// checks targeting::fractional_uplift_allocation
#[test]
fn priced_budget() {
    use marketing::targeting::*;
    generated(2000, 100_000, |g| {
        let n = 1 + g.n(8) as usize;
        let costs: Vec<_> = (0..n).map(|_| u64::from(g.n(6))).collect();
        let uplifts: Vec<_> = costs
            .iter()
            .map(|&c| {
                if g.n(2) == 0 {
                    // Many equal ratios.
                    f64::from(g.n(3)) * c as f64
                } else {
                    f64::from(g.n(40)) - 9.
                }
            })
            .collect();
        let budget = u64::from(g.n(18));
        let (value, price) = (
            2f64.powi(g.n(200) as i32 - 100),
            2f64.powi(g.n(200) as i32 - 100),
        );
        let up: Vec<_> = uplifts.iter().map(|u| u * value).collect();
        let cost: Vec<_> = costs.iter().map(|&c| c as f64 * price).collect();
        let r = fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &up,
            costs: &cost,
            budget: budget as f64 * price,
        })
        .unwrap();
        let p = &r.probabilities;
        let spent: f64 = (0..n).map(|i| p[i] * costs[i] as f64).sum();
        let gain: f64 = (0..n).map(|i| p[i] * uplifts[i]).sum();
        assert!(spent <= budget as f64 + 1e-12);
        close(r.expected_cost / price, spent);
        close(r.expected_uplift / value, gain);
        let shadow = r.marginal_ratio * price / value;
        assert!(shadow >= 0.);
        let surplus: f64 = (0..n)
            .map(|i| (uplifts[i] - shadow * costs[i] as f64).max(0.))
            .sum();
        close(gain, shadow * budget as f64 + surplus);
        // The price is the lowest one at which the better candidates still fit.
        let better = |t: f64| -> u64 {
            let above = |i: &usize| uplifts[*i] > t * costs[*i] as f64 * (1. + 1e-12);
            (0..n).filter(above).map(|i| costs[i]).sum()
        };
        assert!(better(shadow) <= budget);
        assert!(shadow == 0. || better(shadow * (1. - 1e-9)) > budget);
        for i in 0..n {
            probability(p[i]);
            assert!(uplifts[i] > 0. || p[i] == 0.);
            for j in 0..n {
                let tied = uplifts[i] * costs[j] as f64 == uplifts[j] * costs[i] as f64;
                if tied && costs[i] > 0 && costs[j] > 0 {
                    assert_eq!(p[i], p[j]);
                }
            }
        }
        let whole = budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &uplifts,
            costs: &costs,
            budget,
        })
        .unwrap();
        assert!(whole.total_uplift <= gain + 1e-9);
    });
}

/// Weighted by their chance, the estimates over every possible assignment average to the true value of the policy, whatever the outcome model. The standard error is that of the row terms. A model of zeros changes nothing and an exact model leaves only its own mean.
// checks targeting::evaluate_policy_ope
#[test]
fn every_assignment() {
    use marketing::targeting::*;
    generated(400, 20_000, |g| {
        let n = 2 + g.n(4) as usize;
        let chance: Vec<_> = (0..n).map(|_| f64::from(1 + g.n(7)) / 8.).collect();
        let outcome: Vec<_> = (0..n)
            .map(|_| [f64::from(g.n(90)) - 40., f64::from(g.n(90)) - 40.])
            .collect();
        let model: Vec<_> = (0..n)
            .map(|_| [f64::from(g.n(90)) - 40., f64::from(g.n(90)) - 40.])
            .collect();
        let policy: Vec<_> = (0..n).map(|_| g.n(2) as usize).collect();
        let truth = (0..n).map(|i| outcome[i][policy[i]]).sum::<f64>() / n as f64;
        let mean_model = (0..n).map(|i| model[i][policy[i]]).sum::<f64>() / n as f64;
        let mut average = [0.; 2];
        for mask in 0u32..1 << n {
            let action: Vec<_> = (0..n).map(|i| (mask >> i & 1) as usize).collect();
            let p: Vec<_> = (0..n)
                .map(|i| {
                    if action[i] == 1 {
                        chance[i]
                    } else {
                        1. - chance[i]
                    }
                })
                .collect();
            let run = |model: Option<&[[f64; 2]]>, order: &[usize]| {
                let rows: Vec<_> = order
                    .iter()
                    .map(|&i| OpeObservation {
                        logged_action: action[i],
                        policy_action: policy[i],
                        propensity: p[i],
                        outcome: outcome[i][action[i]],
                        predicted_logged_outcome: model.map(|m| m[i][action[i]]),
                        predicted_policy_outcome: model.map(|m| m[i][policy[i]]),
                    })
                    .collect();
                evaluate_policy_ope(&PolicyOpeInput {
                    observations: &rows,
                    confidence_level: Some(0.9),
                })
                .unwrap()
            };
            let order: Vec<_> = (0..n).collect();
            let r = run(Some(&model), &order);
            let likelihood: f64 = p.iter().product();
            average[0] += likelihood * r.ips_value.unwrap_or(0.);
            average[1] += likelihood * r.dr_value.unwrap_or(r.dm_value.unwrap());
            close(r.dm_value.unwrap(), mean_model);
            let hit: Vec<_> = (0..n).filter(|&i| action[i] == policy[i]).collect();
            assert_eq!(
                (r.ips_value.is_some(), r.dr_value.is_some()),
                (!hit.is_empty(), !hit.is_empty())
            );
            assert_eq!((r.matched_count, r.n_observations), (hit.len(), n));
            let w: f64 = hit.iter().map(|&i| 1. / p[i]).sum();
            let w2: f64 = hit.iter().map(|&i| 1. / p[i] / p[i]).sum();
            close(r.effective_sample_size * w2, w * w);
            let term = |base: &dyn Fn(usize, usize) -> f64| -> f64 {
                let v: Vec<_> = (0..n)
                    .map(|i| {
                        let off = outcome[i][action[i]] - base(i, action[i]);
                        let on = if action[i] == policy[i] {
                            off / p[i]
                        } else {
                            0.
                        };
                        base(i, policy[i]) + on
                    })
                    .collect();
                let m = v.iter().sum::<f64>() / n as f64;
                let s: f64 = v.iter().map(|x| (x - m) * (x - m)).sum();
                (s / (n * (n - 1)) as f64).sqrt()
            };
            let sides = [
                (
                    r.ips_value.unwrap_or(0.),
                    r.ips_standard_error,
                    r.ips_ci_lower,
                    r.ips_ci_upper,
                ),
                (
                    r.dr_value.unwrap_or(0.),
                    r.dr_standard_error,
                    r.dr_ci_lower,
                    r.dr_ci_upper,
                ),
            ];
            let errors = [term(&|_, _| 0.), term(&|i, a| model[i][a])];
            for ((value, se, low, high), error) in sides.into_iter().zip(errors) {
                // Neither an empty sum nor equal terms have an error.
                assert_eq!(se.is_some(), !hit.is_empty() && error > 1e-9);
                assert_eq!(
                    (low.is_some(), high.is_some()),
                    (se.is_some(), se.is_some())
                );
                if let (Some(se), Some(low), Some(high)) = (se, low, high) {
                    assert!((se - error).abs() <= 1e-9 * (1. + error));
                    // The 95 percent point of the normal distribution.
                    close(high - value, 1.6448536269514722 * se);
                    close(value - low, high - value);
                }
            }
            if mask == 5 {
                let zero = run(Some(&vec![[0.; 2]; n]), &order);
                assert_eq!(zero.dr_value, zero.ips_value);
                assert_eq!(zero.ips_value, r.ips_value);
                assert_eq!(zero.dr_standard_error, zero.ips_standard_error);
                let right = run(Some(&outcome), &order);
                assert_eq!(right.dr_value, right.dm_value.filter(|_| !hit.is_empty()));
                close(right.dm_value.unwrap(), truth);
                // Two separate predictions for a row that followed the policy.
                let apart: Vec<_> = order
                    .iter()
                    .map(|&i| OpeObservation {
                        logged_action: policy[i],
                        policy_action: policy[i],
                        propensity: p[i],
                        outcome: outcome[i][0],
                        predicted_logged_outcome: Some(model[i][0]),
                        predicted_policy_outcome: Some(model[i][1]),
                    })
                    .collect();
                let apart = evaluate_policy_ope(&PolicyOpeInput {
                    observations: &apart,
                    confidence_level: None,
                })
                .unwrap();
                let sum: f64 = order
                    .iter()
                    .map(|&i| model[i][1] + (outcome[i][0] - model[i][0]) / p[i])
                    .sum();
                close(apart.dr_value.unwrap(), sum / n as f64);
                let bare = run(None, &order);
                assert_eq!((bare.ips_value, bare.dr_value), (r.ips_value, None));
                let back: Vec<_> = order.iter().rev().copied().collect();
                let turned = run(Some(&model), &back);
                assert_eq!(turned.ips_value.is_some(), !hit.is_empty());
                close(turned.ips_value.unwrap_or(0.), r.ips_value.unwrap_or(0.));
                close(turned.dr_value.unwrap_or(0.), r.dr_value.unwrap_or(0.));
            }
        }
        for v in average {
            close(v, truth);
        }
    });
}

/// The estimate, both variances and the standard error agree with exact fractions, also for large whole numbers that differ by one rounding step. There is no standard error when the errors of the checked rows lie within a billionth of the largest number they come from. Exact predictions leave the mean prediction alone. Shifting all predictions keeps the estimate. Row order does not matter.
// checks tracking::ppi_mean
#[test]
fn prediction_correction() {
    use marketing::tracking::*;
    generated(1500, 100_000, |g| {
        let level = [0., 0., 2f64.powi(53) - 2., 1e9][g.n(4) as usize];
        let mut unit = 2f64.powi(g.n(200) as i32 - 100);
        if level > 1e10 {
            unit = unit.max(1.);
        }
        let step = if level > 1e10 { 1. } else { 0.25 };
        let mut draw = |n: usize, most: u32| -> Vec<f64> {
            (0..n)
                .map(|_| (level + f64::from(g.n(most)) * step) * unit)
                .collect()
        };
        let n = draw(1, 1).len() + 1;
        let most = if level > 1e10 { 2 } else { 40 };
        let (f, y) = (draw(n + 4, most), draw(n + 4, most));
        let rest = draw(n + 6, most);
        let run = |f: &[f64], y: &[f64], rest: &[f64]| {
            ppi_mean(&PpiMeanInput {
                labeled_predictions: f,
                labeled_outcomes: y,
                unlabeled_predictions: rest,
                confidence_level: 0.9,
            })
            .unwrap()
        };
        let r = run(&f, &y, &rest);
        let of = |v: &[f64]| -> Vec<_> { v.iter().map(|&x| exact(x)).collect() };
        let gaps: Vec<_> = of(&f).iter().zip(of(&y)).map(|(a, b)| a - b).collect();
        let (gap, gap_spread) = moments(&gaps);
        let (mean, spread) = moments(&of(&rest));
        let size = largest(&of(&[&f[..], &y[..], &rest[..]].concat()));
        near(r.estimate, &(&mean - &gap), &size);
        near(r.imputed_mean, &mean, &size);
        near(r.rectifier, &gap, &size);
        assert_eq!(r.audit_correction, -r.rectifier);
        near(r.classical_mean, &moments(&of(&y)).0, &size);
        near(r.rectifier_variance, &gap_spread, &gap_spread);
        near(r.imputed_variance, &spread, &spread);
        let (a, b) = (gap_spread / whole(y.len()), spread / whole(rest.len()));
        let total = &a + &b;
        // Checked rows that all have the same error, or errors within a billionth of the numbers they come from, do not
        // show how much the errors vary.
        let (low, high) = (gaps.iter().min().unwrap(), gaps.iter().max().unwrap());
        let floor = largest(&of(&[&f[..], &y[..]].concat())) / whole(1_000_000_000);
        let varies = high - low > floor;
        assert_eq!(r.standard_error.is_some(), varies);
        assert_eq!(r.half_width.is_some(), varies);
        let known = r.standard_error.unwrap_or(0.);
        if r.standard_error.is_some() {
            near(known * known, &total, &total);
        }
        // Nor are there shares of an error that is not known.
        assert_eq!(r.rectifier_variance_share.is_some(), varies);
        assert_eq!(r.imputed_variance_share.is_some(), varies);
        if let (Some(p), Some(q)) = (r.rectifier_variance_share, r.imputed_variance_share) {
            near(p, &(&a / &total), &BigRational::one());
            near(q, &(&b / &total), &BigRational::one());
        }
        // The 95 percent point of the normal distribution.
        close(r.z_critical, 1.6448536269514722);
        let half = r.half_width.unwrap_or(0.);
        close(half / unit, r.z_critical * known / unit);
        assert_eq!(r.ci_lower, r.half_width.map(|half| r.estimate - half));
        assert_eq!(r.ci_upper, r.half_width.map(|half| r.estimate + half));
        let right = run(&y, &y, &rest);
        assert_eq!((right.estimate, right.rectifier), (right.imputed_mean, 0.));
        if level < 1e10 {
            let up = |v: &[f64]| -> Vec<_> { v.iter().map(|x| x + 8. * unit).collect() };
            let moved = run(&up(&f), &y, &up(&rest));
            near(
                moved.estimate,
                &exact(r.estimate),
                &size.clone().max(exact(unit)),
            );
            assert_eq!(moved.imputed_variance, r.imputed_variance);
        }
        let back = |v: &[f64]| -> Vec<_> { v.iter().rev().copied().collect() };
        let turned = run(&back(&f), &back(&y), &back(&rest));
        near(turned.estimate, &exact(r.estimate), &size);
        near(
            turned.standard_error.unwrap_or(0.),
            &exact(known),
            &exact(known),
        );
    });
}

/// Over every count of yes answers, weighted by its chance, the estimate averages to the true share. The reported share has the highest likelihood on a grid. Answers under a mirrored question count the same after swapping yes and no together with the trait. The interval maps back to the interval for the answers.
// checks tracking::randomized_response_prevalence
#[test]
fn every_answer_count() {
    use marketing::tracking::*;
    generated(200, 10_000, |g| {
        let n = 1 + g.n(20) as usize;
        let (a, b) = (f64::from(g.n(16)) / 16., f64::from(g.n(17)) / 16.);
        let design = match g.n(4) {
            0 if a != 0.5 => RandomizedResponseDesign::Mirrored { p: a },
            1 if a != 0.5 => RandomizedResponseDesign::Disguised { p: a },
            2 => RandomizedResponseDesign::Forced {
                p_forced_yes: a,
                p_forced_no: (1. - a) * b * 0.9375,
            },
            _ => RandomizedResponseDesign::UnrelatedQuestion {
                p_sensitive: 1. - a,
                p_unrelated_yes: b,
            },
        };
        let run = |yes_count, design| {
            randomized_response_prevalence(&RandomizedResponseInput {
                yes_count,
                total_count: n,
                design,
                confidence_level: 0.9,
            })
            .unwrap()
        };
        // The chance of a yes from someone with and without the trait.
        let (with, without) = match design {
            RandomizedResponseDesign::Mirrored { p }
            | RandomizedResponseDesign::Disguised { p } => (p, 1. - p),
            RandomizedResponseDesign::Forced {
                p_forced_yes: y,
                p_forced_no: n,
            } => (1. - n, y),
            RandomizedResponseDesign::UnrelatedQuestion {
                p_sensitive: s,
                p_unrelated_yes: q,
            } => (s + (1. - s) * q, (1. - s) * q),
        };
        let truth = f64::from(g.n(17)) / 16.;
        let yes = truth * with + (1. - truth) * without;
        let (mut average, mut total) = (0., 0.);
        for k in 0..=n {
            let r = run(k, design);
            let rate = k as f64 / n as f64;
            close(r.design_c, with - without);
            close(r.design_d, without);
            let f = r.prevalence_unconstrained;
            close(f * (with - without) + without, rate);
            let ways: f64 = (0..k).map(|i| (n - i) as f64 / (k - i) as f64).product();
            let p = ways * yes.powi(k as i32) * (1. - yes).powi((n - k) as i32);
            average += p * f;
            total += p;
            assert_eq!(r.in_bounds, (0. ..=1.).contains(&f));
            assert_eq!(r.prevalence_mle, f.clamp(0., 1.));
            let likelihood = |f: f64| {
                let p = (f * with + (1. - f) * without).clamp(0., 1.);
                p.powi(k as i32) * (1. - p).powi((n - k) as i32)
            };
            let best = likelihood(r.prevalence_mle);
            for i in 0..=64 {
                assert!(likelihood(f64::from(i) / 64.) <= best * (1. + 1e-12) + 1e-300);
            }
            let error = r.standard_error * (with - without).abs();
            close(error * error * n as f64, rate * (1. - rate));
            if let (true, Some(i)) = (r.in_bounds, r.fisher_information_per_obs) {
                // Information and error are inverse at the estimate.
                if 0 < k && k < n {
                    close(i * n as f64 * r.standard_error * r.standard_error, 1.);
                }
            }
            let answers = marketing::funnel::wilson_interval(k as u64, n as u64, 0.9).unwrap();
            let mut ends = [answers.lower, answers.upper].map(|p| (p - without) / (with - without));
            ends.sort_by(f64::total_cmp);
            let (low, high) = (r.unconstrained_ci_lower, r.unconstrained_ci_upper);
            for (x, y) in [(low, ends[0]), (high, ends[1])] {
                assert!((x - y).abs() * (with - without).abs() <= 1e-12);
            }
            assert!(low <= f + 1e-12 && f <= high + 1e-12);
            let inside = high > 0. && low < 1.;
            assert_eq!(r.ci_lower, inside.then(|| low.max(0.)));
            assert_eq!(r.ci_upper, inside.then(|| high.min(1.)));
            if let RandomizedResponseDesign::Mirrored { p } = design {
                let other = run(n - k, design);
                close(other.prevalence_unconstrained, 1. - f);
                let other = run(n - k, RandomizedResponseDesign::Mirrored { p: 1. - p });
                close(other.prevalence_unconstrained, f);
                close(other.standard_error, r.standard_error);
            }
        }
        close(total, 1.);
        close(average, truth);
    });
}

/// The power is the chance that the estimate passes the critical value. It does not fall when the sample grows. It is above one half exactly when the alternative lies beyond that value. Counting the trait as its opposite keeps it.
// checks tracking::randomized_response_power
#[test]
fn survey_power() {
    use marketing::tracking::*;
    use statrs::distribution::{ContinuousCDF, Normal};
    let normal = Normal::new(0., 1.).unwrap();
    generated(2000, 100_000, |g| {
        let p = [g.rate(), 0.75, 1., 0.][g.n(4) as usize];
        if (p - 0.5).abs() < 1e-9 {
            return;
        }
        let n = 1 + g.n(2000) as usize;
        let (null, other) = (f64::from(g.n(101)) / 100., f64::from(g.n(101)) / 100.);
        let alpha = g.rate();
        let run = |p, n, null, other, alpha| {
            randomized_response_power(&RandomizedResponsePowerInput {
                design: RandomizedResponseDesign::Mirrored { p },
                sample_size: n,
                null_prevalence: null,
                alt_prevalence: other,
                alpha,
            })
        };
        let r = run(p, n, null, other, alpha);
        if null == other {
            assert_eq!(r.unwrap_err().kind(), ErrorKind::InvalidInput);
            return;
        }
        let error = |f: f64| {
            let yes = p * f + (1. - p) * (1. - f);
            (yes * (1. - yes) / n as f64).sqrt() / (2. * p - 1.).abs()
        };
        if error(other) == 0. {
            assert_eq!(r.unwrap_err().kind(), ErrorKind::NotIdentified);
            return;
        }
        let r = r.unwrap();
        probability(r);
        let gap = (other - null).abs();
        let critical = normal.inverse_cdf(1. - alpha) * error(null);
        close(r, normal.cdf((gap - critical) / error(other)));
        assert_eq!(r > 0.5, gap > critical);
        close(run(1. - p, n, null, other, alpha).unwrap(), r);
        close(run(p, n, 1. - null, 1. - other, alpha).unwrap(), r);
        assert!(run(p, n + 50, null, other, alpha).unwrap() >= r - 1e-12);
        assert!(run(p, n, null, other, alpha * 0.5).unwrap() <= r + 1e-12);
        let design = RandomizedResponseDesign::Disguised { p };
        let same = randomized_response_power(&RandomizedResponsePowerInput {
            design,
            sample_size: n,
            null_prevalence: null,
            alt_prevalence: other,
            alpha,
        });
        assert_eq!(same.unwrap(), r);
    });
}

/// Every list of three baskets over three items, with several thresholds. The itemsets are exactly the subsets that enough baskets hold, and the rules are exactly their splits with enough confidence. Counts come from looking at every basket. Repeated items and basket order do not matter.
// checks recommend::mine_itemset_rules
#[test]
fn every_basket() {
    use marketing::recommend::*;
    let items = |mask: usize| -> Vec<usize> { (0..4).filter(|i| mask >> i & 1 == 1).collect() };
    let check = |masks: &[usize], config: &AprioriConfig| {
        let n = masks.len();
        let held = |set: usize| masks.iter().filter(|&&m| m & set == set).count();
        let enough = |set: usize| {
            let share = held(set) as f64 / n as f64;
            set.count_ones() as usize <= config.max_itemset_len
                && held(set) >= config.min_count
                && share >= config.min_support
        };
        // Items twice and in reverse.
        let baskets: Vec<Vec<_>> = masks
            .iter()
            .map(|&m| items(m).into_iter().rev().chain(items(m)).collect())
            .collect();
        let r = mine_itemset_rules(&baskets, config).unwrap();
        assert_eq!(r.n_baskets, n);
        let mut sets: Vec<_> = (1..16).filter(|&s| enough(s)).map(items).collect();
        sets.sort_by_key(|s| (s.len(), s.clone()));
        let found: Vec<_> = r
            .frequent_itemsets
            .iter()
            .map(|s| s.items.clone())
            .collect();
        assert_eq!(found, sets);
        for s in &r.frequent_itemsets {
            let mask: usize = s.items.iter().map(|i| 1 << i).sum();
            assert_eq!(s.count, held(mask));
            assert_eq!(s.support, s.count as f64 / n as f64);
        }
        let mut expected = vec![];
        for set in (1..16).filter(|&s| enough(s)) {
            for then in 1..set {
                let when = set & !then;
                let split = then & set == then && when != 0;
                let short = then.count_ones() as usize <= config.max_consequent_len;
                let confidence = held(set) as f64 / held(when) as f64;
                if split && short && confidence >= config.min_confidence {
                    expected.push((items(when), items(then)));
                }
            }
        }
        expected.sort();
        let mut rules: Vec<_> = r
            .rules
            .iter()
            .map(|r| (r.antecedent.clone(), r.consequent.clone()))
            .collect();
        rules.sort();
        assert_eq!(rules, expected);
        for v in &r.rules {
            let mask = |s: &[usize]| s.iter().map(|i| 1 << i).sum::<usize>();
            let (x, y) = (mask(&v.antecedent), mask(&v.consequent));
            assert_eq!(v.antecedent_count, held(x));
            assert_eq!(v.consequent_count, held(y));
            assert_eq!(v.joint_count, held(x | y));
            close(v.support * n as f64, held(x | y) as f64);
            close(v.confidence * held(x) as f64, held(x | y) as f64);
            close(v.lift * held(y) as f64, v.confidence * n as f64);
        }
        for pair in r.rules.windows(2) {
            let key = |r: &MultiItemRule| (r.lift, r.confidence, r.support);
            let (a, b) = (key(&pair[0]), key(&pair[1]));
            assert!(a >= b);
            if a == b {
                let names = |r: &MultiItemRule| (r.antecedent.clone(), r.consequent.clone());
                assert!(names(&pair[0]) < names(&pair[1]));
            }
        }
        r
    };
    let mut count = 0;
    let base = AprioriConfig {
        min_support: 1e-9,
        min_confidence: 0.,
        max_consequent_len: 3,
        ..Default::default()
    };
    for code in 0..512usize {
        let masks = [code % 8, code / 8 % 8, code / 64];
        for config in [
            base,
            AprioriConfig {
                min_support: 2. / 3.,
                min_confidence: 2. / 3.,
                ..base
            },
            AprioriConfig {
                min_count: 2,
                min_confidence: 1.,
                max_consequent_len: 1,
                ..base
            },
            AprioriConfig {
                max_itemset_len: 2,
                min_confidence: 0.5,
                ..base
            },
        ] {
            check(&masks, &config);
            count += 1;
        }
    }
    let lists = if std::env::var_os("MARKETING_DEEP").is_some() {
        20_000
    } else {
        300
    };
    for i in 0..lists {
        let g = &mut Draw(i);
        let n = 1 + g.n(12) as usize;
        let mut masks: Vec<_> = (0..n).map(|_| (g.n(16) | g.n(16)) as usize).collect();
        let config = AprioriConfig {
            // Shares that a count can reach exactly.
            min_support: f64::from(1 + g.n(n as u32)) / n as f64,
            min_confidence: f64::from(g.n(7)) / 6.,
            min_count: 1 + g.n(3) as usize,
            max_itemset_len: 2 + g.n(3) as usize,
            max_consequent_len: 1 + g.n(3) as usize,
            ..base
        };
        let r = check(&masks, &config);
        shuffle(g, &mut masks);
        assert_eq!(check(&masks, &config), r);
        count += 1;
    }
    report(count);
}

/// Averaged over every pattern of seen positions, the weighted loss is the full loss of all relevant ones, and clipping at the lowest chance changes nothing. Totals, query sums and the standard error agree with exact fractions. Row order does not matter.
// checks recommend::ips_ranking_evaluation
#[test]
fn every_view() {
    use marketing::recommend::*;
    generated(300, 10_000, |g| {
        let n = 1 + g.n(6) as usize;
        let unit = 2f64.powi(g.n(200) as i32 - 100);
        let rows: Vec<_> = (0..n)
            .map(|_| {
                (
                    u64::from(g.n(3)) * 7,
                    (f64::from(g.n(60)) - 20.) * unit,
                    f64::from(1 + g.n(8)) / 8.,
                    g.n(3) > 0,
                )
            })
            .collect();
        let run = |mask: u32, clip: Option<f64>, order: &[usize]| {
            let observations: Vec<_> = order
                .iter()
                .map(|&i| LoggedRankingObservation {
                    query_id: rows[i].0,
                    clicked: rows[i].3 && mask >> i & 1 == 1,
                    loss: rows[i].1,
                    propensity: rows[i].2,
                })
                .collect();
            ips_ranking_evaluation(&IpsRankingInput {
                observations: &observations,
                propensity_clip_floor: clip,
            })
            .unwrap()
        };
        let mut ids: Vec<_> = rows.iter().map(|r| r.0).collect();
        ids.sort();
        ids.dedup();
        let queries = ids.len();
        let lowest = rows.iter().map(|r| r.2).fold(1., f64::min);
        let order: Vec<_> = (0..n).collect();
        let mut turned = order.clone();
        shuffle(g, &mut turned);
        let mut average = BigRational::zero();
        for mask in 0..1u32 << n {
            let mut chance = 1.;
            for (i, r) in rows.iter().enumerate() {
                chance *= if mask >> i & 1 == 1 { r.2 } else { 1. - r.2 };
            }
            let floor = f64::from(1 + mask % 8) / 8.;
            for (clip, tau) in [(None, 0.), (Some(floor), floor)] {
                let r = run(mask, clip, &order);
                let clicked = |i: &usize| rows[*i].3 && mask >> i & 1 == 1;
                let part = |i: usize, plain: bool| {
                    let weight = if plain { 1. } else { rows[i].2.max(tau) };
                    if clicked(&i) {
                        exact(rows[i].1) / exact(weight)
                    } else {
                        BigRational::zero()
                    }
                };
                let size = exact(500. * unit);
                assert_eq!(r.weighted_contributions.len(), n);
                for (i, &share) in r.weighted_contributions.iter().enumerate() {
                    near(share, &part(i, false), &size);
                }
                let mut sums = vec![];
                for (q, id) in r.per_query_losses.iter().zip(&ids) {
                    let own: Vec<_> = (0..n).filter(|&i| rows[i].0 == *id).collect();
                    assert_eq!((q.query_id, q.observation_count), (*id, own.len()));
                    assert_eq!(q.clicked_count, own.iter().filter(|i| clicked(i)).count());
                    let total = sum(own.iter().map(|&i| part(i, false)));
                    near(q.ips_loss, &total, &size);
                    near(
                        q.naive_loss,
                        &sum(own.iter().map(|&i| part(i, true))),
                        &size,
                    );
                    sums.push(total);
                }
                let (mean, spread) = moments(&sums);
                near(r.ips_loss, &mean, &size);
                near(r.total_weighted_loss, &(mean * whole(queries)), &size);
                let plain = sum((0..n).map(|i| part(i, true)));
                near(r.total_naive_loss, &plain, &size);
                near(r.naive_loss, &(plain / whole(queries)), &size);
                near(
                    r.position_bias_gap,
                    &(exact(r.ips_loss) - exact(r.naive_loss)),
                    &size,
                );
                // Queries with one and the same loss have no spread, and so no error. Losses of
                // both signs that cancel on paper after a division can keep a last digit each.
                let known = queries > 1 && spread > whole(0);
                match r.query_standard_error {
                    Some(e) if known => {
                        near(e * e, &(spread / whole(queries - 1)), &(&size * &size));
                    }
                    Some(e) => {
                        let mixed = |s: f64| (0..n).any(|i| clicked(&i) && rows[i].1 * s > 0.);
                        assert!(queries > 1 && mixed(1.) && mixed(-1.), "{rows:?}");
                        near(e, &whole(0), &size);
                    }
                    None => assert!(!known),
                }
                assert_eq!((r.query_count, r.observation_count), (queries, n));
                assert_eq!(r.per_query_losses.len(), queries);
                assert_eq!(r.clicked_count, (0..n).filter(clicked).count());
                let clipped = |i: &usize| rows[*i].2 < tau;
                assert_eq!(r.clipped_count, (0..n).filter(clipped).count());
                let both = (0..n).filter(|i| clipped(i) && clicked(i)).count();
                assert_eq!(r.clipped_clicked_count, both);
                assert_eq!(r.max_weight, clip.map(|t| 1. / t));
                if clip.is_none() {
                    average += exact(chance) * exact(r.ips_loss);
                }
            }
            if mask % 8 == 3 {
                let r = run(mask, None, &order);
                let kept = run(mask, Some(lowest), &order);
                assert_eq!(kept.weighted_contributions, r.weighted_contributions);
                assert_eq!((kept.ips_loss, kept.clipped_count), (r.ips_loss, 0));
                let t = run(mask, None, &turned);
                assert_eq!(t.per_query_losses, r.per_query_losses);
                near(t.ips_loss, &exact(r.ips_loss), &exact(r.ips_loss.abs()));
            }
        }
        let full = sum(rows.iter().filter(|r| r.3).map(|r| exact(r.1)));
        near(
            average.to_f64().unwrap(),
            &(full / whole(queries)),
            &exact(500. * unit),
        );
    });
}

/// Assigned and unused parts add up to what was supplied, by case, by driver and by base time, in exact fractions. Splitting a case in two keeps the totals. Doubling the cost doubles only the costs. Case order does not matter.
// checks costing::tdabc_pool
#[test]
fn supplied_capacity() {
    use marketing::costing::*;
    generated(1500, 100_000, |g| {
        let (n, k) = (g.n(5) as usize, g.n(4) as usize);
        let cost = hostile(g).abs();
        let mut capacity = [g.amount(), g.amount() * 2f64.powi(60), 10.][g.n(3) as usize];
        let times: Vec<_> = (0..k).map(|_| hostile(g).abs()).collect();
        let base: Vec<_> = (0..n).map(|_| hostile(g).abs()).collect();
        let counts: Vec<Vec<_>> = (0..n)
            .map(|_| (0..k).map(|_| f64::from(2 * g.n(4))).collect())
            .collect();
        let planned =
            |i: usize| -> f64 { base[i] + (0..k).map(|j| times[j] * counts[i][j]).sum::<f64>() };
        let planned: f64 = (0..n).map(planned).sum();
        // Often the pool is used exactly to its limit.
        if planned > 0. && g.n(3) == 0 {
            capacity = planned;
        }
        let run = |cost, base: &[f64], counts: &[Vec<f64>]| {
            let cases: Vec<_> = base
                .iter()
                .zip(counts)
                .map(|(&base_time, c)| TdabcCase {
                    base_time,
                    driver_counts: c,
                })
                .collect();
            tdabc_pool(&TdabcPoolInput {
                supplied_cost: cost,
                practical_capacity: capacity,
                driver_unit_times: &times,
                cases: &cases,
            })
            .unwrap()
        };
        let r = run(cost, &base, &counts);
        let same = |x: f64, y: BigRational| near(x, &y, &y);
        let rate = exact(cost) / exact(capacity);
        same(r.capacity_cost_rate, rate.clone());
        let part = |i: usize, j: usize| exact(times[j]) * exact(counts[i][j]);
        let mut used = BigRational::zero();
        for (i, &own) in base.iter().enumerate() {
            let time = exact(own) + sum((0..k).map(|j| part(i, j)));
            same(r.cases[i].assigned_cost, &rate * &time);
            same(r.cases[i].assigned_time, time.clone());
            used += time;
        }
        let first = sum(base.iter().map(|&b| exact(b)));
        same(r.base_cost_total, &rate * &first);
        same(r.base_time_total, first);
        for j in 0..k {
            let time = sum((0..n).map(|i| part(i, j)));
            same(r.driver_cost_totals[j], &rate * &time);
            same(r.driver_time_totals[j], time);
        }
        assert_eq!((r.cases.len(), r.driver_time_totals.len()), (n, k));
        same(r.used_capacity, used.clone());
        same(r.assigned_cost_total, &rate * &used);
        same(r.utilization_ratio, &used / exact(capacity));
        let gap = exact(capacity) - &used;
        near(r.unused_capacity, &gap, &(exact(capacity) + &used));
        let left = exact(cost) - &rate * &used;
        near(
            r.unused_capacity_cost,
            &left,
            &(exact(cost) + &rate * &used),
        );
        // Away from the exact limit the flag follows the exact totals.
        if gap.abs() > exact(1e-12) * &used {
            assert_eq!(r.over_capacity, gap.is_negative());
        } else if exact(r.used_capacity) == exact(capacity) {
            assert!(!r.over_capacity && r.unused_capacity == 0.);
        }
        let double = run(2. * cost, &base, &counts);
        assert_eq!(double.used_capacity, r.used_capacity);
        assert_eq!(double.assigned_cost_total, 2. * r.assigned_cost_total);
        let (mut base, mut counts) = (base, counts);
        base.reverse();
        counts.reverse();
        if n > 0 {
            base[0] *= 0.5;
            counts[0].iter_mut().for_each(|c| *c *= 0.5);
            base.push(base[0]);
            counts.push(counts[0].clone());
        }
        let split = run(cost, &base, &counts);
        same(split.used_capacity, used.clone());
        same(split.assigned_cost_total, rate * used);
        same(split.base_time_total, exact(r.base_time_total));
    });
}
