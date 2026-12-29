// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

/// Every assortment problem with up to three products on a grid, and every problem with four and five products from a list in which several products tie at the best profit, is compared with all subsets in integer arithmetic. The reported set has the largest profit, then the fewest products, then the first indices. The tie flag is true exactly when a second set reaches that profit.
// checks assortment::optimize_mnl_assortment assortment::mnl_assortment_profit
#[test]
fn every_assortment() {
    use marketing::assortment::*;
    let mut count = 0;
    let grid = |weights: &[i64], margins: &[i64]| -> Vec<(i64, i64)> {
        let row = |&v| margins.iter().map(move |&m| (v, m));
        weights.iter().flat_map(row).collect()
    };
    // At a profit of 1 the first four products all gain 6: weight * (margin - 1).
    let level = vec![(1, 7), (2, 4), (3, 3), (6, 2), (3, 1), (2, -1)];
    for (n, kinds) in [
        (1, grid(&[1, 2, 3, 6], &[-1, 0, 1, 2, 3, 4, 6])),
        (2, grid(&[1, 2, 3, 6], &[-1, 0, 1, 2, 3, 4, 6])),
        (3, grid(&[1, 2, 3], &[-1, 0, 1, 2, 3, 4])),
        (4, level.clone()),
        (5, level),
    ] {
        for code in 0..kinds.len().pow(n) {
            let (mut v, mut m, mut rest) = (vec![], vec![], code);
            for _ in 0..n {
                let (weight, margin) = kinds[rest % kinds.len()];
                v.push(weight);
                m.push(margin);
                rest /= kinds.len();
            }
            let vf: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            let mf: Vec<f64> = m.iter().map(|&x| x as f64).collect();
            for outside in [1i64, 6, 12, 18] {
                // Profit as a fraction, gain / total, for every set.
                let sets: Vec<(Vec<usize>, i64, i64)> = (0u32..1 << n)
                    .map(|mask| {
                        let set: Vec<usize> =
                            (0..n as usize).filter(|i| mask >> i & 1 == 1).collect();
                        let gain: i64 = set.iter().map(|&i| v[i] * m[i]).sum();
                        let total = outside + set.iter().map(|&i| v[i]).sum::<i64>();
                        let profit = mnl_assortment_profit(&AssortmentProfitInput {
                            preference_weights: &vf,
                            unit_margins: &mf,
                            outside_weight: outside as f64,
                            selected_indices: &set,
                        });
                        close(profit.unwrap(), gain as f64 / total as f64);
                        (set, gain, total)
                    })
                    .collect();
                for capacity in 0..=n as usize {
                    let (mut top, mut bottom) = (0, 1);
                    let mut best: Vec<&Vec<usize>> = vec![];
                    for (set, gain, total) in sets.iter().filter(|s| s.0.len() <= capacity) {
                        match (gain * bottom).cmp(&(top * total)) {
                            std::cmp::Ordering::Greater => {
                                (top, bottom) = (*gain, *total);
                                best = vec![set];
                            }
                            std::cmp::Ordering::Equal => best.push(set),
                            std::cmp::Ordering::Less => {}
                        }
                    }
                    best.sort_by_key(|set| (set.len(), *set));
                    let r = optimize_mnl_assortment(&AssortmentOptimizeInput {
                        preference_weights: &vf,
                        unit_margins: &mf,
                        outside_weight: outside as f64,
                        capacity,
                    })
                    .unwrap();
                    let case = format!("weights {v:?}, margins {m:?}, {outside}, {capacity}");
                    close(r.expected_profit, top as f64 / bottom as f64);
                    assert_eq!(&r.selected_indices, best[0], "{case}");
                    assert_eq!(r.has_tie_within_tolerance, best.len() > 1, "{case}");
                    let total = outside + best[0].iter().map(|&i| v[i]).sum::<i64>();
                    close(r.outside_share, outside as f64 / total as f64);
                    close(r.capture_rate, 1. - r.outside_share);
                    for (k, &i) in best[0].iter().enumerate() {
                        close(r.purchase_shares[k], v[i] as f64 / total as f64);
                        close(
                            r.product_expected_profits[k],
                            (v[i] * m[i]) as f64 / total as f64,
                        );
                    }
                    count += 1;
                }
            }
        }
    }
    report(count);
}

/// A common unit for the attraction weights leaves the chosen set and the shares unchanged, a unit for margins scales the profit, and the order of the products only renames them. A larger shelf never earns less.
// checks assortment::optimize_mnl_assortment assortment::mnl_assortment_profit
#[test]
fn assortment_units() {
    use marketing::assortment::*;
    generated(400, 20_000, |g| {
        let n = 1 + g.n(9) as usize;
        let v: Vec<f64> = (0..n).map(|_| g.amount()).collect();
        let m: Vec<f64> = (0..n).map(|_| g.amount() - 200.).collect();
        let outside = g.amount();
        let solve = |v: &[f64], m: &[f64], outside, capacity| {
            optimize_mnl_assortment(&AssortmentOptimizeInput {
                preference_weights: v,
                unit_margins: m,
                outside_weight: outside,
                capacity,
            })
            .unwrap()
        };
        let mut last = 0.;
        for capacity in 0..=n {
            let r = solve(&v, &m, outside, capacity);
            assert!(r.selected_indices.len() <= capacity && r.expected_profit >= last);
            last = r.expected_profit;
        }
        let capacity = g.n(n as u32 + 1) as usize;
        let r = solve(&v, &m, outside, capacity);
        let direct = mnl_assortment_profit(&AssortmentProfitInput {
            preference_weights: &v,
            unit_margins: &m,
            outside_weight: outside,
            selected_indices: &r.selected_indices,
        });
        within(r.expected_profit, direct.unwrap(), 1e-13);
        let (a, b) = (g.unit(), g.unit());
        let scaled = solve(
            &v.iter().map(|x| x * a).collect::<Vec<_>>(),
            &m.iter().map(|x| x * b).collect::<Vec<_>>(),
            outside * a,
            capacity,
        );
        assert_eq!(scaled.selected_indices, r.selected_indices);
        within(scaled.expected_profit, r.expected_profit * b, 1e-13);
        within(scaled.outside_share, r.outside_share, 1e-13);
        let mut order: Vec<usize> = (0..n).collect();
        shuffle(g, &mut order);
        let moved = solve(
            &order.iter().map(|&i| v[i]).collect::<Vec<_>>(),
            &order.iter().map(|&i| m[i]).collect::<Vec<_>>(),
            outside,
            capacity,
        );
        within(moved.expected_profit, r.expected_profit, 1e-13);
        if !r.has_tie_within_tolerance {
            let mut back: Vec<usize> = moved.selected_indices.iter().map(|&i| order[i]).collect();
            back.sort_unstable();
            assert_eq!(back, r.selected_indices);
        }
    });
}

/// On a fixed grid of lists of three products, each sold in the base period, the current period or both, the Laspeyres and Paasche indexes equal ratios of plain sums and lie between the smallest and largest price change. Price times volume gives the change in value, exchanging the periods inverts the Fisher index, and new or ended products do not move the matched indexes.
// checks price_index::bilateral_indexes
#[test]
fn price_index_grid() {
    use marketing::price_index::*;
    let seen = |price, quantity| Some(PeriodObservation { price, quantity });
    let mut rows = vec![];
    for (p0, p1) in [(1., 1.), (2., 3.), (5., 1.), (1e-9, 3e-9), (1e9, 7e8)] {
        for (q0, q1) in [(1., 1.), (4., 0.), (0., 2.), (3., 8.), (1e6, 1e-6)] {
            rows.push(MatchedProduct {
                base: seen(p0, q0),
                current: seen(p1, q1),
            });
        }
    }
    let matched = rows.len();
    for (p, q) in [(2., 5.), (1e6, 0.), (3., 1e6)] {
        rows.push(MatchedProduct {
            base: seen(p, q),
            current: None,
        });
        rows.push(MatchedProduct {
            base: None,
            current: seen(p, q),
        });
    }
    let mut count = 0;
    for a in 0..rows.len() {
        for b in 0..rows.len() {
            for c in [0, 6, 9, 15, 23, 25, 26, 29] {
                let list = [rows[a], rows[b], rows[c]];
                let both: Vec<_> = list
                    .iter()
                    .filter_map(|r| Some((r.base?, r.current?)))
                    .collect();
                let sum = |f: &dyn Fn(PeriodObservation, PeriodObservation) -> f64| {
                    both.iter().map(|&(x, y)| f(x, y)).sum::<f64>()
                };
                let v00 = sum(&|x, _| x.price * x.quantity);
                let v10 = sum(&|x, y| y.price * x.quantity);
                let v01 = sum(&|x, y| x.price * y.quantity);
                let v11 = sum(&|_, y| y.price * y.quantity);
                count += 1;
                let result = bilateral_indexes(&list);
                if [a, b, c].iter().all(|&i| i >= matched) || v00 == 0. || v11 == 0. {
                    assert_eq!(
                        result.unwrap_err().kind(),
                        marketing::ErrorKind::NotIdentified
                    );
                    continue;
                }
                let r = result.unwrap();
                for (x, y) in [
                    (r.laspeyres_price, v10 / v00),
                    (r.paasche_price, v11 / v01),
                    (r.laspeyres_volume, v01 / v00),
                    (r.paasche_volume, v11 / v10),
                    (r.fisher_price * r.fisher_volume, v11 / v00),
                    (r.fisher_price * r.fisher_price, v10 / v00 * v11 / v01),
                    (r.matched_value_ratio, v11 / v00),
                ] {
                    within(x, y, 1e-12);
                }
                let changes = || both.iter().map(|(x, y)| y.price / x.price);
                let low = changes().fold(f64::INFINITY, f64::min) * (1. - 1e-12);
                let high = changes().fold(0., f64::max) * (1. + 1e-12);
                for index in [r.laspeyres_price, r.paasche_price, r.fisher_price] {
                    assert!(low <= index && index <= high);
                }
                let ended = list.iter().filter(|r| r.current.is_none());
                let new = list.iter().filter(|r| r.base.is_none());
                assert_eq!(
                    (r.matched_count, r.exit_count, r.entrant_count),
                    (both.len(), ended.clone().count(), new.clone().count())
                );
                let ended: f64 = ended
                    .filter_map(|r| r.base)
                    .map(|x| x.price * x.quantity)
                    .sum();
                let new: f64 = new
                    .filter_map(|r| r.current)
                    .map(|x| x.price * x.quantity)
                    .sum();
                within(r.gross_value_ratio, (v11 + new) / (v00 + ended), 1e-12);
                let back = bilateral_indexes(&list.map(|r| MatchedProduct {
                    base: r.current,
                    current: r.base,
                }))
                .unwrap();
                within(back.fisher_price * r.fisher_price, 1., 1e-12);
                within(back.laspeyres_price * r.paasche_price, 1., 1e-12);
                assert_eq!(bilateral_indexes(&[list[2], list[0], list[1]]).unwrap(), r);
                // Another currency in the current period, another package size in both.
                let units = |x: PeriodObservation, money: f64| PeriodObservation {
                    price: x.price * money * 4.,
                    quantity: x.quantity / 4.,
                };
                let other = bilateral_indexes(&list.map(|r| MatchedProduct {
                    base: r.base.map(|x| units(x, 1.)),
                    current: r.current.map(|x| units(x, 1024.)),
                }))
                .unwrap();
                within(other.fisher_price, r.fisher_price * 1024., 1e-14);
                within(other.fisher_volume, r.fisher_volume, 1e-14);
            }
        }
    }
    report(count);
}

/// Predicted choice depends on differences between alternatives only. A number that all of them share, such as a date in milliseconds, changes nothing, and both prediction methods agree.
// checks discrete_choice::ConditionalLogitFit::predict_task_probabilities
// checks discrete_choice::ConditionalLogitFit::predict_shares
#[test]
fn shared_offsets() {
    use marketing::discrete_choice::*;
    generated(500, 20_000, |g| {
        let k = 1 + g.n(3) as usize;
        // Known without error, so that the statistics follow from the signs.
        let coefficients: Vec<f64> = (0..k).map(|_| g.between(-1., 1.)).collect();
        let fit = ConditionalLogitFit {
            standard_errors: vec![0.; k],
            z_statistics: (coefficients.iter())
                .map(|b| if *b == 0. { 0. } else { b.signum() * f64::MAX })
                .collect(),
            p_values: (coefficients.iter()).map(|b| f64::from(*b == 0.)).collect(),
            covariance: vec![0.; k * k],
            coefficients,
            log_likelihood: 0.,
            null_log_likelihood: 0.,
            lr_statistic: 0.,
            lr_p_value: 0.,
            mcfadden_r_squared: 0.,
            n_tasks: 0,
            total_choices: 0.,
            iterations: 0,
        };
        let plain: Vec<Vec<f64>> = (0..1 + g.n(4))
            .map(|_| (0..k).map(|_| f64::from(g.n(20))).collect())
            .collect();
        let run = |offset: f64| {
            let features: Vec<Vec<f64>> = plain
                .iter()
                .map(|x| x.iter().map(|x| x + offset).collect())
                .collect();
            let views: Vec<&[f64]> = features.iter().map(|x| &x[..]).collect();
            let shares = fit.predict_shares(&views).unwrap();
            let task = ChoiceTask {
                alternatives: features
                    .into_iter()
                    .map(|features| ChoiceAlternative {
                        features,
                        chosen_count: 0.,
                    })
                    .collect(),
            };
            (shares, fit.predict_task_probabilities(&task).unwrap())
        };
        let (shares, _) = run(0.);
        for offset in [0., 2_026., 1.7e12, -1e15] {
            let (one, other) = run(offset);
            for ((x, y), z) in one.iter().zip(&other).zip(&shares) {
                within(*x, *z, 1e-12);
                within(*y, *z, 1e-12);
            }
        }
    });
}

/// For random tasks, the conditional logit fit is a maximum of the likelihood written out directly: no nearby point is better. The order of tasks and alternatives, a shift of a whole task and splitting a task in two change nothing, and a new unit for a feature rescales its coefficient, standard error and willingness to pay.
// checks discrete_choice::fit_conditional_logit
// checks discrete_choice::ConditionalLogitFit::predict_task_probabilities
// checks discrete_choice::ConditionalLogitFit::predict_shares
// checks discrete_choice::ConditionalLogitFit::marginal_wtp
#[test]
fn conditional_logit_maximum() {
    use marketing::discrete_choice::*;
    fn shares(b: &[f64], task: &ChoiceTask) -> Vec<f64> {
        let e: Vec<f64> = task
            .alternatives
            .iter()
            .map(|a| {
                a.features
                    .iter()
                    .zip(b)
                    .map(|(x, b)| x * b)
                    .sum::<f64>()
                    .exp()
            })
            .collect();
        let total: f64 = e.iter().sum();
        e.iter().map(|x| x / total).collect()
    }
    let direct = |b: &[f64], tasks: &[ChoiceTask]| -> f64 {
        let of = |t: &ChoiceTask| {
            let p = shares(b, t);
            let terms = t.alternatives.iter().zip(p);
            terms.map(|(a, p)| a.chosen_count * p.ln()).sum::<f64>()
        };
        tasks.iter().map(of).sum()
    };
    generated(150, 5_000, |g| {
        let k = 1 + g.n(3) as usize;
        // Every alternative is chosen at least once, so a finite maximum exists.
        let tasks: Vec<ChoiceTask> = (0..k + 1 + g.n(4) as usize)
            .map(|_| ChoiceTask {
                alternatives: (0..2 + g.n(3))
                    .map(|_| ChoiceAlternative {
                        features: (0..k).map(|_| g.between(-3., 3.)).collect(),
                        chosen_count: f64::from(1 + g.n(20)),
                    })
                    .collect(),
            })
            .collect();
        let fit = fit_conditional_logit(&tasks).unwrap();
        let best = direct(&fit.coefficients, &tasks);
        within(fit.log_likelihood, best, 1e-11);
        within(fit.null_log_likelihood, direct(&vec![0.; k], &tasks), 1e-12);
        for step in [1., 0.1, 1e-3] {
            for _ in 0..4 {
                let near_by: Vec<f64> = fit
                    .coefficients
                    .iter()
                    .map(|b| b + g.between(-step, step))
                    .collect();
                assert!(direct(&near_by, &tasks) <= best + 1e-11 * best.abs());
            }
        }
        for t in &tasks {
            let views: Vec<&[f64]> = t.alternatives.iter().map(|a| &a.features[..]).collect();
            let p = fit.predict_task_probabilities(t).unwrap();
            let q = fit.predict_shares(&views).unwrap();
            close(p.iter().sum(), 1.);
            for ((p, q), d) in p.iter().zip(q).zip(shares(&fit.coefficients, t)) {
                within(*p, d, 1e-12);
                within(q, d, 1e-12);
            }
        }
        // One task becomes two halves, everything moves place, and each task shifts.
        let mut other = tasks.clone();
        for a in &mut other[0].alternatives {
            a.chosen_count /= 2.;
        }
        other.push(other[0].clone());
        shuffle(g, &mut other);
        let units: Vec<f64> = (0..k).map(|_| g.unit()).collect();
        for t in &mut other {
            shuffle(g, &mut t.alternatives);
            let shift: Vec<f64> = (0..k).map(|_| f64::from(g.n(9)) - 4.).collect();
            for a in &mut t.alternatives {
                for ((x, s), u) in a.features.iter_mut().zip(&shift).zip(&units) {
                    *x = (*x + s) * u;
                }
            }
        }
        let moved = fit_conditional_logit(&other).unwrap();
        within(moved.log_likelihood, fit.log_likelihood, 1e-11);
        for (i, unit) in units.iter().enumerate() {
            assert!((moved.coefficients[i] * unit - fit.coefficients[i]).abs() < 1e-8);
            within(
                moved.standard_errors[i] * unit,
                fit.standard_errors[i],
                1e-8,
            );
        }
        if k > 1 {
            let at = |fit: &ConditionalLogitFit| {
                fit.marginal_wtp(WtpIndices {
                    feature_index: 0,
                    price_index: 1,
                })
            };
            let (f, p) = (fit.coefficients[0], fit.coefficients[1]);
            if p >= 0. {
                assert_eq!(
                    at(&fit).unwrap_err().kind(),
                    marketing::ErrorKind::NotIdentified
                );
            } else if p < -1e-3 {
                let w = at(&fit).unwrap();
                within(w.wtp, -f / p, 1e-14);
                // The delta method on the reported covariance.
                let c = &fit.covariance;
                let variance = (c[0] + w.wtp * (w.wtp * c[k + 1] + 2. * c[1])) / (p * p);
                within(w.standard_error, variance.sqrt(), 1e-9);
                let m = at(&moved).unwrap();
                let unit = units[1] / units[0];
                assert!((m.wtp / unit - w.wtp).abs() <= 1e-7 * (1. + w.wtp.abs()));
            }
        }
    });
}

/// The willingness to pay is the price rise that cancels the gain in utility, on a grid of signs and sizes. A price coefficient of zero or above is refused.
// checks discrete_choice::marginal_wtp
#[test]
fn willingness_grid() {
    use marketing::discrete_choice::*;
    let sizes = [0., 1e-200, 1e-9, 0.3, 1., 7., 1e9, 1e200];
    let mut count = 0;
    for gain in sizes.iter().flat_map(|&x| [x, -x]) {
        for price in sizes.iter().flat_map(|&x| [x, -x]) {
            let r = marginal_wtp(&MarginalWtpInput {
                feature_coef: gain,
                price_coef: price,
            });
            count += 1;
            if price >= 0. {
                assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
            } else if (gain / price).is_infinite() {
                assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::OutOfRange);
            } else if gain == 0. || (gain / price).is_normal() {
                within(r.unwrap() * price, -gain, 1e-15);
            }
        }
    }
    report(count);
}

/// Shares of a tier menu are proportional to exponentiated utility and add to one with the outside option. A common utility shift and the order of tiers change nothing, and splitting off one tier leaves the ratios of the others unchanged.
// checks discrete_choice::evaluate_price_tiers
#[test]
fn tier_menus() {
    use marketing::discrete_choice::*;
    generated(1_000, 50_000, |g| {
        let mut tiers: Vec<TierSpec> = (0..1 + g.n(6))
            .map(|_| TierSpec {
                utility: g.between(-8., 8.),
                price: g.amount(),
                unit_cost: g.amount(),
            })
            .collect();
        let outside = (g.n(3) > 0).then(|| g.between(-8., 8.));
        let run = |tiers: &[TierSpec], outside_utility| {
            evaluate_price_tiers(&PriceTiersInput {
                tiers,
                outside_utility,
            })
            .unwrap()
        };
        let r = run(&tiers, outside);
        let total =
            outside.map_or(0., f64::exp) + tiers.iter().map(|t| t.utility.exp()).sum::<f64>();
        let (mut revenue, mut profit) = (0., 0.);
        for (i, t) in tiers.iter().enumerate() {
            let share = t.utility.exp() / total;
            within(r.tier_shares[i], share, 1e-13);
            within(r.tier_revenues[i], share * t.price, 1e-13);
            close(r.tier_margins[i], t.price - t.unit_cost);
            close(r.tier_contributions[i], share * (t.price - t.unit_cost));
            revenue += share * t.price;
            profit += share * (t.price - t.unit_cost);
        }
        within(r.expected_revenue, revenue, 1e-13);
        close(r.expected_contribution, profit);
        close(r.outside_share + r.capture_rate, 1.);
        close(r.tier_shares.iter().sum(), r.capture_rate);
        assert_eq!(r.outside_share == 0., outside.is_none());
        // Far outside the range of exp itself.
        let shift = [-1e6, -1024., 1024., 1e6][g.n(4) as usize];
        let far: Vec<TierSpec> = tiers
            .iter()
            .map(|t| TierSpec {
                utility: t.utility + shift,
                ..*t
            })
            .collect();
        let s = run(&far, outside.map(|u| u + shift));
        within(s.expected_revenue, r.expected_revenue, 1e-9);
        if tiers.len() > 1 {
            let fewer = run(&tiers[1..], outside);
            let left = 1. - r.tier_shares[0];
            for (x, y) in fewer.tier_shares.iter().zip(&r.tier_shares[1..]) {
                close(x * left, *y);
            }
        }
        shuffle(g, &mut tiers);
        within(
            run(&tiers, outside).expected_revenue,
            r.expected_revenue,
            1e-13,
        );
    });
}

/// For all small counts, the diversion ratio is the share the substitute gains divided by the share the focal product had. No change gives zero, and a substitute that takes every focal buyer gives one. Counting visits in another unit changes nothing.
// checks stockout::stockout_diversion
#[test]
fn every_small_diversion() {
    use marketing::stockout::*;
    let mut count = 0;
    for visits in 1..7u32 {
        for focal in 0..=visits {
            for substitute in 0..=visits - focal {
                for outage in 1..7u32 {
                    for taken in 0..=outage {
                        for unit in [1., 1e-200, 1e200] {
                            let n = |x: u32| f64::from(x) * unit;
                            let r = stockout_diversion(&StockoutDiversionInput {
                                full_focal_sales: n(focal),
                                full_substitute_sales: n(substitute),
                                full_visits: n(visits),
                                outage_substitute_sales: n(taken),
                                outage_visits: n(outage),
                            });
                            count += 1;
                            if focal == 0 {
                                assert_eq!(
                                    r.unwrap_err().kind(),
                                    marketing::ErrorKind::NotIdentified
                                );
                                continue;
                            }
                            let r = r.unwrap();
                            let gain = f64::from(taken * visits) - f64::from(substitute * outage);
                            close(r.diversion_ratio, gain / f64::from(outage * focal));
                            close(r.substitute_share_change, gain / f64::from(outage * visits));
                            close(r.full_focal_share, f64::from(focal) / f64::from(visits));
                            if taken * visits == (substitute + focal) * outage {
                                close(r.diversion_ratio, 1.);
                            }
                        }
                    }
                }
            }
        }
    }
    report(count);
}

/// The availability fit is a maximum of the choice likelihood written out directly. Sales of each product, and of the outside option, equal the sales the fit expects. The order of regimes and products changes nothing. Under every availability mask, removing a product spreads its share in proportion to the others.
// checks stockout::fit_availability_mnl stockout::AvailabilityMnlFit::predict_shares
// checks stockout::AvailabilityMnlFit::predict_regime_shares
// checks stockout::AvailabilityMnlFit::single_stockout_impacts
#[test]
fn availability_maximum() {
    use marketing::stockout::*;
    fn shares(u: &[f64], open: &[bool]) -> (Vec<f64>, f64) {
        let e: Vec<f64> = u
            .iter()
            .zip(open)
            .map(|(u, &open)| if open { u.exp() } else { 0. })
            .collect();
        let total = 1. + e.iter().sum::<f64>();
        (e.iter().map(|x| x / total).collect(), 1. / total)
    }
    let direct = |u: &[f64], regimes: &[AvailabilityRegime]| -> f64 {
        let of = |r: &AvailabilityRegime| {
            let (p, outside) = shares(u, &r.available);
            let sold = r.sales.iter().zip(p).filter(|(s, _)| **s > 0.);
            r.outside_sales * outside.ln() + sold.map(|(s, p)| s * p.ln()).sum::<f64>()
        };
        regimes.iter().map(of).sum()
    };
    generated(200, 5_000, |g| {
        let n = 1 + g.n(4) as usize;
        let mut regimes: Vec<AvailabilityRegime> = (0..1 + g.n(5))
            .map(|i| {
                let available: Vec<bool> = (0..n).map(|_| i == 0 || g.n(3) > 0).collect();
                AvailabilityRegime {
                    sales: available
                        .iter()
                        .map(|&a| if a { f64::from(1 + g.n(200)) } else { 0. })
                        .collect(),
                    available,
                    outside_sales: f64::from(1 + g.n(200)),
                }
            })
            .collect();
        let fit = fit_availability_mnl(&regimes).unwrap();
        let best = direct(&fit.utilities, &regimes);
        within(fit.log_likelihood, best, 1e-11);
        for step in [1., 0.1, 1e-3] {
            for _ in 0..4 {
                let near_by: Vec<f64> = fit
                    .utilities
                    .iter()
                    .map(|u| u + g.between(-step, step))
                    .collect();
                assert!(direct(&near_by, &regimes) <= best + 1e-11 * best.abs());
            }
        }
        let predicted = fit.predict_regime_shares(&regimes).unwrap();
        let visits: Vec<f64> = regimes
            .iter()
            .map(|r| r.outside_sales + r.sales.iter().sum::<f64>())
            .collect();
        for j in 0..n {
            let sold: f64 = regimes.iter().map(|r| r.sales[j]).sum();
            let expected: f64 = predicted
                .iter()
                .zip(&visits)
                .map(|(p, v)| p.product_shares[j] * v)
                .sum();
            within(expected, sold, 1e-8);
        }
        for mask in 0u32..1 << n {
            let open: Vec<bool> = (0..n).map(|j| mask >> j & 1 == 1).collect();
            let r = fit.predict_shares(&open).unwrap();
            let (p, outside) = shares(&fit.utilities, &open);
            within(r.outside_share, outside, 1e-13);
            close(r.outside_share + r.capture_rate, 1.);
            for (x, y) in r.product_shares.iter().zip(p) {
                within(*x, y, 1e-13);
            }
        }
        let full = fit.predict_shares(&vec![true; n]).unwrap();
        for (i, r) in fit.single_stockout_impacts().unwrap().iter().enumerate() {
            let gone = full.product_shares[i];
            assert_eq!(r.product_index, i);
            within(r.full_share, gone, 1e-13);
            within(
                r.lost_share,
                r.outage_outside_share - full.outside_share,
                1e-8,
            );
            close(r.inside_diversion_ratio + r.outside_diversion_ratio, 1.);
            within(
                r.outage_outside_share * (1. - gone),
                full.outside_share,
                1e-10,
            );
            for k in 0..n {
                let to = fit.diversion_matrix[i * n + k];
                if k == i {
                    assert_eq!((to, r.outage_shares[k]), (0., 0.));
                } else {
                    within(
                        r.outage_shares[k] * (1. - gone),
                        full.product_shares[k],
                        1e-10,
                    );
                    within(
                        to,
                        (r.outage_shares[k] - full.product_shares[k]) / gone,
                        1e-8,
                    );
                }
            }
        }
        shuffle(g, &mut regimes);
        let mut order: Vec<usize> = (0..n).collect();
        shuffle(g, &mut order);
        let unit = g.unit();
        for r in &mut regimes {
            r.available = order.iter().map(|&j| r.available[j]).collect();
            r.sales = order.iter().map(|&j| r.sales[j] * unit).collect();
            r.outside_sales *= unit;
        }
        let moved = fit_availability_mnl(&regimes).unwrap();
        within(moved.log_likelihood, fit.log_likelihood * unit, 1e-11);
        for (k, &j) in order.iter().enumerate() {
            close(moved.utilities[k], fit.utilities[j]);
            let error = fit.standard_errors[j] / unit.sqrt();
            within(moved.standard_errors[k], error, 1e-8);
        }
    });
}

/// The latent stockout likelihood equals a direct walk over arrivals, one customer at a time, that changes the choice shares when the last focal unit is sold. No nearby point is better, the expected split adds up to the observed sales, and the order of periods changes nothing.
// checks stockout::fit_latent_stockout stockout::LatentStockoutFit::predict_period_demand
#[test]
fn latent_stockout_walk() {
    use marketing::stockout::*;
    // The chance of the observed sales, summed over every order of the arrivals.
    fn chance(p: [f64; 3], t: &LatentStockoutPeriod) -> f64 {
        let (a, b) = (t.focal_sales, t.substitute_sales);
        let mut at = vec![vec![0.; b + 2]; a + 2];
        at[0][0] = 1.;
        for _ in 0..t.arrivals {
            let mut next = vec![vec![0.; b + 2]; a + 2];
            for i in 0..=a {
                for j in 0..=b {
                    let [focal, substitute] = if i < t.focal_stock {
                        [p[0], p[1]]
                    } else {
                        [0., p[2]]
                    };
                    next[i + 1][j] += at[i][j] * focal;
                    next[i][j + 1] += at[i][j] * substitute;
                    next[i][j] += at[i][j] * (1. - focal - substitute);
                }
            }
            at = next;
        }
        at[a][b]
    }
    let direct = |p: [f64; 3], periods: &[LatentStockoutPeriod]| -> f64 {
        periods.iter().map(|t| chance(p, t).ln()).sum()
    };
    // Points of a grid of shares that no neighbour beats, moved to the top of their peak.
    fn peaks(height: &dyn Fn([f64; 3]) -> f64) -> Vec<([f64; 3], f64)> {
        let share = |k: usize| k as f64 / 20.;
        let mut at = vec![f64::NEG_INFINITY; 8_000];
        for (k, v) in at.iter_mut().enumerate() {
            let (a, b, c) = (k / 400, k / 20 % 20, k % 20);
            if a * b * c > 0 && a + b < 20 {
                *v = height([share(a), share(b), share(c)]);
            }
        }
        let steps = [399, 400, 401]
            .into_iter()
            .flat_map(|k| [k - 20, k, k + 20]);
        let steps: Vec<usize> = steps.chain([19, 20, 21, 1]).collect();
        (421..7_579)
            .filter(|&k| at[k].is_finite())
            .filter(|&k| {
                steps
                    .iter()
                    .all(|&s| at[k] > at[k - s] && at[k] >= at[k + s])
            })
            .map(|k| {
                let mut top = ([share(k / 400), share(k / 20 % 20), share(k % 20)], at[k]);
                let mut step = 0.02;
                while step > 1e-7 {
                    let before = top.1;
                    for j in [0, 1, 2, 0, 1, 2] {
                        for by in [step, -step] {
                            let mut p = top.0;
                            p[j] += by;
                            let inside = p.iter().all(|&v| v > 0. && v < 1.) && p[0] + p[1] < 1.;
                            if inside && height(p) > top.1 {
                                top = (p, height(p));
                            }
                        }
                    }
                    if top.1 <= before {
                        step /= 2.;
                    }
                }
                top
            })
            .collect()
    }
    // The usual errors of the shares: from the curvature at the top.
    fn errors(height: &dyn Fn([f64; 3]) -> f64, p: [f64; 3]) -> [f64; 3] {
        let h = 1e-4;
        let at = |i: usize, a: f64, j: usize, b: f64| {
            let mut p = p;
            p[i] += a * h;
            p[j] += b * h;
            height(p)
        };
        let bend = |i: usize, j: usize| {
            let sides = at(i, 1., j, 1.) - at(i, 1., j, -1.) - at(i, -1., j, 1.);
            -(sides + at(i, -1., j, -1.)) / (4. * h * h)
        };
        let cross = |i: usize, j: usize| {
            let (a, b) = ([1, 0, 0][i], [2, 2, 1][i]);
            let (c, d) = ([1, 0, 0][j], [2, 2, 1][j]);
            bend(a, c) * bend(b, d) - bend(a, d) * bend(b, c)
        };
        let whole = bend(0, 0) * cross(0, 0) - bend(0, 1) * cross(0, 1) + bend(0, 2) * cross(0, 2);
        [0, 1, 2].map(|i| (cross(i, i) / whole).sqrt())
    }
    let mut refused = 0;
    generated(100, 3_000, |g| {
        let mut periods = vec![];
        for kind in 0..3 + g.n(5) {
            let arrivals = 6 + g.n(25) as usize;
            let part = |g: &mut Draw, n: usize| 1 + g.n(n as u32 / 2) as usize;
            let focal = part(g, arrivals);
            // One open period and one outage at least, the rest of any kind.
            let stock = match if kind < 2 { kind } else { g.n(3) } {
                0 => focal + 1 + g.n(9) as usize,
                1 => 0,
                _ => focal,
            };
            let focal_sales = focal.min(stock);
            periods.push(LatentStockoutPeriod {
                arrivals,
                focal_stock: stock,
                focal_sales,
                substitute_sales: part(g, arrivals - focal_sales),
            });
        }
        let fit = match fit_latent_stockout(&periods) {
            Ok(fit) => fit,
            Err(e) => {
                assert_eq!(e.kind(), marketing::ErrorKind::NotIdentified);
                // Two peaks about equally high, and a share of the lower one outside the interval of the higher.
                let height = |p| direct(p, &periods);
                let mut peaks = peaks(&height);
                peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
                let (best, top) = peaks[0];
                let error = errors(&height, best);
                let rival = |(p, ll): &([f64; 3], f64)| {
                    let far = |j: usize| (p[j] - best[j]).abs() > 1.96 * error[j];
                    top - ll <= 1.92 && (far(0) || far(1) || far(2))
                };
                assert!(
                    peaks[1..].iter().any(rival),
                    "{periods:?} {e} {peaks:?} {error:?}"
                );
                refused += 1;
                return;
            }
        };
        let p = [
            fit.focal_full_share,
            fit.substitute_full_share,
            fit.substitute_outage_share,
        ];
        let best = direct(p, &periods);
        within(fit.log_likelihood, best, 1e-10);
        for step in [0.1, 0.01, 1e-4] {
            for _ in 0..4 {
                let q = p.map(|x| x + g.between(-step, step));
                if q.iter().all(|&x| x > 0.) && q[0] + q[1] < 1. && q[2] < 1. {
                    assert!(direct(q, &periods) <= best + 1e-10 * best.abs());
                }
            }
        }
        close(fit.diversion_ratio, (p[2] - p[1]) / p[0]);
        let total = |f: &dyn Fn(&LatentStockoutPeriod) -> usize| -> f64 {
            periods.iter().map(f).sum::<usize>() as f64
        };
        let arrivals = total(&|t| t.arrivals);
        let substitutes = fit.expected_pre_substitute_sales + fit.expected_post_substitute_sales;
        within(
            fit.expected_pre_focal_sales,
            total(&|t| t.focal_sales),
            1e-9,
        );
        within(substitutes, total(&|t| t.substitute_sales), 1e-9);
        within(
            fit.expected_pre_arrivals + fit.expected_post_arrivals,
            arrivals,
            1e-9,
        );
        // The shares that explain the split best are the shares of the split.
        within(
            fit.expected_pre_focal_sales / fit.expected_pre_arrivals,
            p[0],
            1e-6,
        );
        assert_eq!(
            [
                fit.outage_periods,
                fit.censored_stockout_periods,
                fit.full_assortment_periods
            ]
            .map(|n| n as f64),
            [
                total(&|t| (t.focal_stock == 0) as usize),
                total(&|t| (t.focal_stock > 0 && t.focal_sales == t.focal_stock) as usize),
                total(&|t| (t.focal_sales < t.focal_stock) as usize)
            ]
        );
        let demand = fit.predict_period_demand(&periods).unwrap();
        for (i, (d, t)) in demand.iter().zip(&periods).enumerate() {
            assert_eq!((d.period_index, d.observed_focal_sales), (i, t.focal_sales));
            within(
                d.unconstrained_focal_demand,
                t.arrivals as f64 * p[0],
                1e-14,
            );
            close(
                d.expected_minus_sold,
                t.arrivals as f64 * p[0] - t.focal_sales as f64,
            );
        }
        shuffle(g, &mut periods);
        let moved = fit_latent_stockout(&periods).unwrap();
        assert!((moved.focal_full_share - p[0]).abs() < 1e-8);
        assert!((moved.substitute_outage_share - p[2]).abs() < 1e-8);
        within(moved.log_likelihood, best, 1e-10);
    });
    // Two peaks for so few periods are rare: one walk in 3,000.
    assert!(refused < 10, "{refused}");
}

/// The recommended bid solves its first-order condition on a dense grid from hopeless to certain deals. No price on a grid around it earns more, and money and volume units only rescale it.
// checks pricing::optimal_bid_price pricing::evaluate_bid_grid
#[test]
fn optimal_bid_grid() {
    use marketing::pricing::*;
    let mut logits: Vec<f64> = (-14_000..14_000).map(|i| f64::from(i) / 20.).collect();
    for power in 3..308 {
        logits.extend([-1., 1.].map(|sign| sign * 1.7 * 10f64.powi(power)));
    }
    for logit in &logits {
        // With slope -1, no cost and one unit, the contribution u solves u + ln(u) = logit - 1.
        let r = optimal_bid_price(&OptimalBidInput {
            base_logit: *logit,
            price_slope: -1.,
            unit_cost: 0.,
            quantity: 1.,
        })
        .unwrap();
        let (u, z) = (r.expected_contribution, logit - 1.);
        if z > -700. {
            assert!((u + u.ln() - z).abs() <= 1e-14 * z.abs().max(1.), "{logit}");
        } else {
            assert!((0. ..1e-300).contains(&u));
        }
        within(r.price, 1. + u, 1e-15);
    }
    generated(400, 20_000, |g| {
        let (cost, quantity) = (g.amount() - 100., g.amount());
        let base_logit = g.between(-20., 20.);
        let slope = -g.between(1e-3, 3.);
        let input = OptimalBidInput {
            base_logit,
            price_slope: slope,
            unit_cost: cost,
            quantity,
        };
        let r = optimal_bid_price(&input).unwrap();
        within(r.unit_margin, r.price - cost, 1e-9);
        let mut candidate_prices: Vec<f64> = (0..200)
            .map(|i| cost + r.unit_margin * f64::from(i) / 50.)
            .collect();
        candidate_prices.push(r.price);
        for (point, p) in evaluate_bid_grid(&BidGridInput {
            base_logit,
            price_slope: slope,
            unit_cost: cost,
            quantity,
            candidate_prices: &candidate_prices,
        })
        .unwrap()
        .iter()
        .zip(&candidate_prices)
        {
            let win = 1. / (1. + (-(base_logit + slope * p)).exp());
            if win > 1e-300 {
                within(point.win_probability, win, 1e-12);
            } else {
                assert!((0. ..1.1e-300).contains(&point.win_probability));
            }
            close(point.unit_margin, p - cost);
            close(point.expected_contribution / quantity, (p - cost) * win);
            close(point.price_elasticity, -slope * p * (1. - win));
            assert!(point.expected_contribution <= r.expected_contribution * (1. + 1e-9) + 1e-300);
            if *p == r.price && win > 1e-300 {
                within(point.win_probability, r.win_probability, 1e-10);
                within(point.expected_contribution, r.expected_contribution, 1e-9);
                close(point.price_elasticity, r.price_elasticity);
            }
        }
        let (money, volume) = (g.unit(), g.unit());
        let other = optimal_bid_price(&OptimalBidInput {
            price_slope: slope / money,
            unit_cost: cost * money,
            quantity: quantity * volume,
            ..input
        })
        .unwrap();
        close(other.price / money, r.price);
        within(other.win_probability, r.win_probability, 1e-12);
        // A hopeless deal earns almost nothing, below the range where a number keeps its digits.
        if r.win_probability > 1e-150 {
            let earned = other.expected_contribution / money / volume;
            within(earned, r.expected_contribution, 1e-12);
        }
    });
}

/// The bid-response fit is a maximum of the win likelihood written out directly, expects as many wins as were seen, and does not depend on the order of quotes. A new price unit rescales the slope. Its predictions and its optimal bid use the same curve.
// checks pricing::fit_bid_response pricing::BidResponseFit::win_probability
// checks pricing::BidResponseFit::predict_win_probabilities
// checks pricing::BidResponseFit::expected_contribution pricing::BidResponseFit::optimal_bid
#[test]
fn bid_response_maximum() {
    use marketing::pricing::*;
    generated(150, 5_000, |g| {
        let k = g.n(3) as usize;
        let mut rows: Vec<(f64, Vec<f64>, bool)> = vec![];
        // Enough quotes were both won and lost at the same terms, so a finite maximum exists.
        for i in 0..k + 4 + g.n(20) as usize {
            let row = (
                g.amount() / 100.,
                (0..k).map(|_| g.between(-2., 2.)).collect::<Vec<_>>(),
                g.n(2) == 0,
            );
            if i < k + 3 {
                rows.push((row.0, row.1.clone(), !row.2));
            }
            rows.push(row);
        }
        let run = |rows: &[(f64, Vec<f64>, bool)]| {
            let prices: Vec<f64> = rows.iter().map(|r| r.0).collect();
            let won: Vec<bool> = rows.iter().map(|r| r.2).collect();
            let columns: Vec<Vec<f64>> = (0..k)
                .map(|j| rows.iter().map(|r| r.1[j]).collect())
                .collect();
            let covariates: Vec<&[f64]> = columns.iter().map(|c| &c[..]).collect();
            let fit = fit_bid_response(&BidResponseFitInput {
                prices: &prices,
                covariates: &covariates,
                won: &won,
            })
            .unwrap();
            let p = fit.predict_win_probabilities(&prices, &covariates).unwrap();
            (fit, p)
        };
        let direct = |b: &[f64]| -> f64 {
            let term = |(price, x, won): &(f64, Vec<f64>, bool)| {
                let eta =
                    b[0] + b[1] * price + x.iter().zip(&b[2..]).map(|(x, b)| x * b).sum::<f64>();
                -(if *won { -eta } else { eta }).exp().ln_1p()
            };
            rows.iter().map(term).sum()
        };
        let (fit, p) = run(&rows);
        let mut b = vec![fit.intercept, fit.price_slope];
        b.extend(&fit.covariate_slopes);
        let best = direct(&b);
        within(fit.log_likelihood, best, 1e-10);
        assert_eq!(fit.price_sensitivity, -fit.price_slope);
        for step in [1., 0.1, 1e-3] {
            for _ in 0..4 {
                let near_by: Vec<f64> = b.iter().map(|b| b + g.between(-step, step)).collect();
                assert!(direct(&near_by) <= best + 1e-10 * best.abs());
            }
        }
        let wins = rows.iter().filter(|r| r.2).count();
        assert_eq!((fit.n_bids, fit.n_wins), (rows.len(), wins));
        within(p.iter().sum(), wins as f64, 1e-7);
        let quote = &rows[0];
        let (unit_cost, quantity) = (g.amount() / 100., g.amount());
        for (row, p) in rows.iter().zip(&p) {
            assert_eq!(fit.win_probability(row.0, &row.1).unwrap(), *p);
            let earned = fit.expected_contribution(&BidQuote {
                price: row.0,
                unit_cost,
                quantity,
                covariates: &row.1,
            });
            close(earned.unwrap(), quantity * (row.0 - unit_cost) * p);
        }
        let bid = fit.optimal_bid(&BidDeal {
            unit_cost,
            quantity,
            covariates: &quote.1,
        });
        if fit.price_slope < 0. {
            let bid = bid.unwrap();
            let win = fit.win_probability(bid.price, &quote.1).unwrap();
            within(win, bid.win_probability, 1e-9);
            for factor in [0., 0.5, 0.99, 1.01, 2.] {
                let other = fit.expected_contribution(&BidQuote {
                    price: unit_cost + factor * bid.unit_margin,
                    unit_cost,
                    quantity,
                    covariates: &quote.1,
                });
                assert!(other.unwrap() <= bid.expected_contribution * (1. + 1e-9));
            }
        } else {
            assert_eq!(bid.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
        }
        let unit = [1. / 1024., 128., 1e6][g.n(3) as usize];
        let mut other = rows.clone();
        shuffle(g, &mut other);
        for r in &mut other {
            r.0 *= unit;
        }
        let (moved, _) = run(&other);
        within(moved.log_likelihood, best, 1e-10);
        assert!((moved.price_slope * unit - fit.price_slope).abs() < 1e-7);
        assert!((moved.intercept - fit.intercept).abs() < 1e-7);
        within(
            moved.standard_errors[1] * unit,
            fit.standard_errors[1],
            1e-6,
        );
    });
}

/// The demand fit leaves residuals that add to zero and are unrelated to every price, and it returns a demand system without noise within rounding. Fit quality and standard errors follow from those residuals. The order of weeks changes nothing.
// checks pricing::linear_cross_demand_fit pricing::LinearCrossDemandFit::predict_quantities
#[test]
fn cross_demand_residuals() {
    use marketing::pricing::*;
    let run = |rows: &[(Vec<f64>, Vec<f64>)]| {
        let m = rows[0].0.len();
        let prices: Vec<Vec<f64>> = (0..m)
            .map(|j| rows.iter().map(|r| r.0[j]).collect())
            .collect();
        let sold: Vec<Vec<f64>> = (0..m)
            .map(|j| rows.iter().map(|r| r.1[j]).collect())
            .collect();
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &prices.iter().map(|c| &c[..]).collect::<Vec<_>>(),
            quantities: &sold.iter().map(|c| &c[..]).collect::<Vec<_>>(),
        })
        .unwrap()
    };
    generated(300, 10_000, |g| {
        let m = 1 + g.n(4) as usize;
        // From the fewest weeks allowed, m + 2, upwards.
        let mut rows: Vec<(Vec<f64>, Vec<f64>)> = (0..m + 2 + g.n(12) as usize)
            .map(|_| {
                let draw = |g: &mut Draw| (0..m).map(|_| g.amount()).collect();
                (draw(g), draw(g))
            })
            .collect();
        let n = rows.len() as f64;
        let fit = run(&rows);
        let guess: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| fit.predict_quantities(&r.0).unwrap())
            .collect();
        for i in 0..m {
            let error: Vec<f64> = rows
                .iter()
                .zip(&guess)
                .map(|(r, q)| r.1[i] - q[i])
                .collect();
            assert!(error.iter().sum::<f64>().abs() < 1e-6);
            for j in 0..m {
                let product: f64 = rows.iter().zip(&error).map(|(r, e)| r.0[j] * e).sum();
                assert!(product.abs() < 1e-3, "{product}");
            }
            let mean = rows.iter().map(|r| r.1[i]).sum::<f64>() / n;
            let total: f64 = rows.iter().map(|r| (r.1[i] - mean).powi(2)).sum();
            let left: f64 = error.iter().map(|e| e * e).sum();
            assert!((fit.r_squared[i] - (1. - left / total)).abs() < 1e-9);
            let degrees = n - m as f64 - 1.;
            assert!((fit.residual_stds[i] - (left / degrees).sqrt()).abs() < 1e-7);
            if m == 1 {
                let centre = rows.iter().map(|r| r.0[0]).sum::<f64>() / n;
                let spread: f64 = rows.iter().map(|r| (r.0[0] - centre).powi(2)).sum();
                let error = fit.residual_stds[0] / spread.sqrt();
                within(fit.slope_standard_errors[0].unwrap_or(0.), error, 1e-9);
            }
            for j in 0..m {
                let at = i * m + j;
                let Some(t) = fit.t_statistics[at] else {
                    // The weeks lie on one plane as far as the stored numbers show.
                    assert!(fit.residual_stds[i] == 0. && fit.p_values[at].is_none());
                    continue;
                };
                let (error, p) = (
                    fit.slope_standard_errors[at].unwrap(),
                    fit.p_values[at].unwrap(),
                );
                within(t * error, fit.slopes[at], 1e-12);
                // Student's t has a plain tail with one and with two degrees of freedom.
                if degrees == 1. {
                    let tail = 1. - 2. * t.abs().atan() / std::f64::consts::PI;
                    close(p, tail);
                } else if degrees == 2. {
                    close(p, 1. - t.abs() / (2. + t * t).sqrt());
                }
                probability(p);
            }
        }
        shuffle(g, &mut rows);
        let moved = run(&rows);
        for (x, y) in moved.slopes.iter().zip(&fit.slopes) {
            assert!((x - y).abs() < 1e-9 * (1. + y.abs()));
        }
        // Without noise the same weeks return the system that made them.
        let a: Vec<f64> = (0..m).map(|_| g.amount()).collect();
        let b: Vec<f64> = (0..m * m).map(|_| g.between(-3., 3.)).collect();
        for r in &mut rows {
            r.1 = (0..m)
                .map(|i| a[i] + (0..m).map(|j| b[i * m + j] * r.0[j]).sum::<f64>())
                .collect();
        }
        let exact = run(&rows);
        for (x, y) in exact.slopes.iter().zip(&b) {
            assert!((x - y).abs() < 1e-7);
        }
        let new: Vec<f64> = (0..m).map(|_| g.amount()).collect();
        for (i, q) in exact.predict_quantities(&new).unwrap().iter().enumerate() {
            let truth = a[i] + (0..m).map(|j| b[i * m + j] * new[j]).sum::<f64>();
            assert!((q - truth).abs() < 1e-5);
        }
    });
}

/// Predicted quantities are the intercept plus one term per price, for signs, zeros, very large and very small values. A price list of the wrong length, a price that is not finite and a quantity too large for a number are refused.
// checks pricing::LinearCrossDemandFit::predict_quantities
#[test]
fn predicted_quantities() {
    use marketing::ErrorKind::*;
    use marketing::pricing::*;
    let fit = |intercepts: &[f64], slopes: &[f64]| LinearCrossDemandFit {
        n_products: intercepts.len(),
        n_observations: 9,
        intercepts: intercepts.to_vec(),
        slopes: slopes.to_vec(),
        // A perfect plane, which has no statistics.
        slope_standard_errors: vec![None; slopes.len()],
        t_statistics: vec![None; slopes.len()],
        p_values: vec![None; slopes.len()],
        r_squared: vec![],
        residual_stds: vec![],
    };
    // Row i of the slopes belongs to the quantity of product i.
    let two = fit(&[100., 50.], &[-4., 1., 2., -8.]);
    assert_eq!(two.predict_quantities(&[0., 0.]).unwrap(), [100., 50.]);
    assert_eq!(two.predict_quantities(&[10., 3.]).unwrap(), [63., 46.]);
    assert_eq!(two.predict_quantities(&[-1., 0.5]).unwrap(), [104.5, 44.]);
    for bad in [
        &[][..],
        &[1.],
        &[1., 2., 3.],
        &[f64::NAN, 1.],
        &[1., f64::INFINITY],
    ] {
        assert_eq!(
            two.predict_quantities(bad).unwrap_err().kind(),
            InvalidInput
        );
    }
    let huge = fit(&[0.], &[-1e200]);
    assert_eq!(
        huge.predict_quantities(&[1e200]).unwrap_err().kind(),
        OutOfRange
    );
    generated(500, 20_000, |g| {
        let m = 1 + g.n(5) as usize;
        let whole = |g: &mut Draw| f64::from(g.n(2_001)) - 1_000.;
        let a: Vec<f64> = (0..m).map(|_| whole(g)).collect();
        let b: Vec<f64> = (0..m * m).map(|_| whole(g)).collect();
        let p: Vec<f64> = (0..m).map(|_| whole(g)).collect();
        // Whole numbers of this size add up without rounding, in every unit.
        let (money, volume) = (g.unit(), g.unit());
        let q = fit(
            &a.iter().map(|x| x * volume).collect::<Vec<_>>(),
            &b.iter().map(|x| x * volume / money).collect::<Vec<_>>(),
        )
        .predict_quantities(&p.iter().map(|x| x * money).collect::<Vec<_>>())
        .unwrap();
        for i in 0..m {
            let truth = a[i] + (0..m).map(|j| b[i * m + j] * p[j]).sum::<f64>();
            assert_eq!(q[i], truth * volume);
        }
    });
}

/// At the reported prices no owner gains by moving its prices, one product or its whole range. The marginal costs implied by that outcome are the ones that went in, partial ownership included. The order of products only renames them, and a new currency rescales prices. The refusal comes only where a product would sell less than nothing.
// checks pricing::bertrand_linear_equilibrium pricing::bertrand_implied_marginal_costs
#[test]
fn bertrand_best_replies() {
    use marketing::pricing::*;
    generated(400, 20_000, |g| {
        let m = 1 + g.n(4) as usize;
        let mut b = vec![0.; m * m];
        for i in 0..m {
            for j in 0..m {
                b[i * m + j] = g.between(0., 1.);
            }
            // Own price matters more than all other prices together.
            b[i * m + i] = -g.between(4., 9.);
        }
        let a: Vec<f64> = (0..m).map(|_| g.between(100., 900.)).collect();
        let c: Vec<f64> = (0..m).map(|_| g.between(0., 10.)).collect();
        let owner: Vec<u32> = (0..m).map(|_| g.n(2)).collect();
        let partial = g.n(2) == 0;
        let mut h = vec![1.; m * m];
        for i in 0..m {
            for j in 0..i {
                let share = if partial {
                    g.rate()
                } else {
                    f64::from(u8::from(owner[i] == owner[j]))
                };
                (h[i * m + j], h[j * m + i]) = (share, share);
            }
        }
        let r = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &a,
            slopes: &b,
            marginal_costs: &c,
            ownership: &h,
        });
        let Ok(r) = r else {
            // Repeated best replies end where a product sells less than nothing.
            assert_eq!(r.unwrap_err().kind(), marketing::ErrorKind::NotIdentified);
            let mut p = c.clone();
            for _ in 0..2_000 {
                for j in 0..m {
                    let other = (0..m)
                        .filter(|k| *k != j)
                        .map(|k| b[j * m + k] * p[k] + h[j * m + k] * b[k * m + j] * (p[k] - c[k]));
                    let own = b[j * m + j];
                    p[j] = (a[j] + other.sum::<f64>() - own * c[j]) / (-2. * own);
                }
            }
            let sold = |k: usize| a[k] + (0..m).map(|j| b[k * m + j] * p[j]).sum::<f64>();
            assert!((0..m).any(|k| sold(k) < 0.));
            return;
        };
        let profit = |p: &[f64], k: usize| {
            (p[k] - c[k]) * (a[k] + (0..m).map(|j| b[k * m + j] * p[j]).sum::<f64>())
        };
        for j in 0..m {
            // What the owner of product j collects.
            let value = |p: &[f64]| (0..m).map(|k| h[j * m + k] * profit(p, k)).sum::<f64>();
            let best = value(&r.prices);
            for step in [20., 1., 0.01] {
                for sign in [-1., 1.] {
                    let mut p = r.prices.clone();
                    p[j] += sign * step;
                    assert!(value(&p) <= best + 1e-9 * best.abs());
                    if !partial {
                        for k in 0..m {
                            if owner[k] == owner[j] {
                                p[k] = r.prices[k] + g.between(-step, step);
                            }
                        }
                        assert!(value(&p) <= best + 1e-9 * best.abs());
                    }
                }
            }
            within(r.profits[j], profit(&r.prices, j), 1e-9);
            within(r.revenues[j], r.prices[j] * r.quantities[j], 1e-14);
            within(r.markups[j], r.prices[j] - c[j], 1e-9);
            within(
                r.lerner_indices[j].unwrap(),
                r.markups[j] / r.prices[j],
                1e-9,
            );
        }
        within(r.total_profit, r.profits.iter().sum(), 1e-13);
        within(r.total_revenue, r.revenues.iter().sum(), 1e-13);
        let back = bertrand_implied_marginal_costs(&BertrandImpliedCostsInput {
            prices: &r.prices,
            quantities: &r.quantities,
            slopes: &b,
            ownership: &h,
        })
        .unwrap();
        for j in 0..m {
            assert!((back.marginal_costs[j] - c[j]).abs() < 1e-9);
            within(back.implied_intercepts[j], a[j], 1e-10);
            within(back.implied_profits[j], r.profits[j], 1e-9);
        }
        let mut order: Vec<usize> = (0..m).collect();
        shuffle(g, &mut order);
        let unit = g.unit();
        let square = |x: &[f64], unit: f64| -> Vec<f64> {
            let cells = order
                .iter()
                .flat_map(|&i| order.iter().map(move |&j| (i, j)));
            cells.map(|(i, j)| x[i * m + j] * unit).collect()
        };
        let moved = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &order.iter().map(|&i| a[i]).collect::<Vec<_>>(),
            slopes: &square(&b, 1. / unit),
            marginal_costs: &order.iter().map(|&i| c[i] * unit).collect::<Vec<_>>(),
            ownership: &square(&h, 1.),
        })
        .unwrap();
        for (k, &i) in order.iter().enumerate() {
            within(moved.prices[k], r.prices[i] * unit, 1e-11);
            within(moved.quantities[k], r.quantities[i], 1e-10);
        }
    });
}
