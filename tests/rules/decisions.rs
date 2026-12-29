// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
/// For every three-level score assignment and every nonconstant outcome vector on four rows, AUROC counts tied pairs by halves. The best cutoff is the first maximum of integer profit.
// checks targeting::auroc_and_gini targeting::calibration_diagnostics targeting::lift_table
// checks targeting::targeting_profit_curve
#[test]
fn cutoff_grid() {
    use marketing::targeting::*;
    let mut count = 0;
    for mut code in 0..81 {
        let mut p = [0.; 4];
        for v in &mut p {
            *v = [0., 0.3, 0.9][code % 3];
            code /= 3;
        }
        for bits in 1u32..15 {
            let y = [1, 2, 4, 8].map(|mask| bits & mask != 0);
            let mut pairs = 0;
            let mut sum = 0.;
            for i in 0..4 {
                for j in 0..4 {
                    if y[i] && !y[j] {
                        pairs += 1;
                        sum += if p[i] > p[j] {
                            1.
                        } else if p[i] == p[j] {
                            0.5
                        } else {
                            0.
                        };
                    }
                }
            }
            let a = auroc_and_gini(&p, &y).unwrap();
            close(a.auroc, sum / f64::from(pairs));
            close(a.gini, 2. * a.auroc - 1.);
            let t = targeting_profit_curve(&p, &y, 0.1, 0.2).unwrap();
            let (mut best, mut contacts) = (0, 0);
            for threshold in [0.9, 0.3, 0.] {
                let mut net = 0;
                let mut n = 0;
                for i in 0..4 {
                    if p[i] >= threshold {
                        n += 1;
                        net += if y[i] { 1 } else { -1 };
                    }
                }
                if net > best {
                    best = net;
                    contacts = n;
                }
            }
            assert_eq!(t.empirical_optimal.contacted, contacts);
            let l = lift_table(&p, &y, 2).unwrap();
            assert_eq!(l.total_positives, bits.count_ones() as usize);
            let c = calibration_diagnostics(&p, &y, 2).unwrap();
            close(
                c.binned_brier_score,
                c.reliability - c.resolution + c.uncertainty,
            );
            close(
                c.brier_score,
                c.binned_brier_score + c.within_bin_variance - 2. * c.within_bin_covariance,
            );
            count += 1;
        }
    }
    report(count);
}

/// Rescaling costs preserves the threshold. Qini and RFM counts reconcile. Tree batch and row predictions agree for duplicate features.
// checks targeting::CartTree::predict_probabilities targeting::CartTree::predict_probability
// checks targeting::fit_classification_tree targeting::minimum_profitable_probability
// checks targeting::qini_curve targeting::rfm_cell_response
#[test]
fn ranked_responses() {
    use marketing::targeting::*;
    generated(128, 10_000, |g| {
        let x = g.amount();
        close(minimum_profitable_probability(x, 2. * x).unwrap(), 0.5);
        let y = [true, false, true, true, false, false, true, false];
        let t = [true, true, false, false, true, true, false, false];
        let scores = [x, x, x, x, 0., 0., -0., -0.];
        let q = qini_curve(&scores, &t, &y, 2).unwrap();
        close(
            q.overall_uplift,
            q.overall_treated_rate - q.overall_control_rate,
        );
        assert_eq!(q.n_treated + q.n_control, y.len());
        let r = rfm_cell_response(
            &["A", "A", "A", "A", "B", "B", "B", "B"],
            &y,
            x,
            x * 2.,
            0.95,
        )
        .unwrap();
        assert_eq!(r.total_positives, 4);
        let a = scores.map(|z| [z, z]);
        let rows: Vec<_> = a.iter().map(|r| r.as_slice()).collect();
        let tree = fit_classification_tree(
            &rows,
            &y,
            &CartConfig {
                min_samples_leaf: 1,
                min_samples_split: 2,
                ..Default::default()
            },
        )
        .unwrap();
        for (row, p) in rows.iter().zip(tree.predict_probabilities(&rows).unwrap()) {
            probability(p);
            assert_eq!(tree.predict_probability(row).unwrap(), p);
        }
    });
}

/// The first equal payoff wins. Perfect signals recover perfect information. Costly uninformative tests are skipped.
// checks decision::DecisionProblem::new decision::DecisionProblem::validate decision::bayes_update
// checks decision::binomial_evsi decision::evpi decision::evsi decision::optimal_test_sample_size
// checks decision::prior_analysis
#[test]
fn information() {
    use marketing::decision::*;
    generated(128, 4096, |g| {
        let x = g.amount();
        let p = DecisionProblem::new(vec![0.5, 0.5], vec![vec![x, 0.], vec![0., x]]).unwrap();
        p.validate().unwrap();
        let a = prior_analysis(&p).unwrap();
        assert_eq!(a.optimal_action, 0);
        close(evpi(&p).unwrap(), x * 0.5);
        close(a.evpi, x * 0.5);
        let signals = [vec![1., 0.], vec![0., 1.]];
        let b = bayes_update(&p.priors, &signals).unwrap();
        assert_eq!(b.posteriors, signals.clone().map(Some));
        close(evsi(&p, &signals, 0.).unwrap().evsi, a.evpi);
        close(binomial_evsi(&p, &[0.5, 0.5], 2, 0.).unwrap().evsi, 0.);
        assert_eq!(
            optimal_test_sample_size(&p, &[0.5, 0.5], 1., 1., 4)
                .unwrap()
                .optimal_sample_size,
            0
        );
    });
}

/// An action that is never worse, and better in a state that can happen, is chosen at any level, gap and number of states. The expected value of perfect information and of a sample is then 0, and no test is paid for.
// checks decision::binomial_evsi decision::evpi decision::evsi decision::optimal_test_sample_size
// checks decision::prior_analysis
#[test]
fn a_better_action_wins() {
    use marketing::decision::*;
    generated(128, 4096, |g| {
        let (p, best) = never_worse(g);
        let a = prior_analysis(&p).unwrap();
        assert_eq!((a.optimal_action, a.evpi), (best, 0.));
        assert_eq!(evpi(&p).unwrap(), 0.);
        for (i, &loss) in a.expected_opportunity_losses.iter().enumerate() {
            assert!(if i == best { loss == 0. } else { loss > 0. });
        }
        let signals = 1 + g.n(3) as usize;
        let rows: Vec<Vec<f64>> = p.priors.iter().map(|_| shares(g, signals)).collect();
        assert_eq!(evsi(&p, &rows, 0.).unwrap().evsi, 0.);
        let rates: Vec<f64> = p
            .priors
            .iter()
            .map(|_| f64::from(g.n(101)) / 100.)
            .collect();
        let size = 1 + g.n(12);
        assert_eq!(binomial_evsi(&p, &rates, size, 0.).unwrap().evsi, 0.);
        let test = optimal_test_sample_size(&p, &rates, 0., 0., size).unwrap();
        assert_eq!((test.optimal_sample_size, test.engs), (0, 0.));
    });
}

/// Priors and likelihood rows typed with nine decimals may miss 1 by the last one, each by itself. Each list counts as shares of its total. The value of a sample is that of exact fractions, also with payoffs of both signs, and it is the expected value with the sample less the prior payoff, but for the last digits of the largest payoff. A signal that says nothing is worth exactly 0.
// checks decision::evsi decision::prior_analysis decision::binomial_evsi decision::bayes_update
// checks decision::optimal_test_sample_size
#[test]
fn typed_probabilities_are_shares() {
    use marketing::decision::*;
    use num_rational::BigRational;
    generated(256, 8192, |g| {
        let states = 2 + g.n(7) as usize;
        let level = level(g);
        let both_signs = g.n(2) == 0;
        let payoffs: Vec<Vec<f64>> = (0..2 + g.n(3))
            .map(|a| match a {
                0 => vec![if both_signs { 0. } else { level }; states],
                _ => (0..states)
                    .map(|_| {
                        let near = level + gap(g, level) * (f64::from(g.n(5)) - 2.);
                        if both_signs && g.n(2) == 0 {
                            -near
                        } else {
                            near
                        }
                    })
                    .collect(),
            })
            .collect();
        let last_digits =
            16. * f64::EPSILON * payoffs.iter().flatten().fold(0., |max, u| u.abs().max(max));
        let missed = g.n(3);
        let p = DecisionProblem::new(typed_shares(g, states, missed), payoffs).unwrap();
        let near = |x: f64, y: f64| assert!((x - y).abs() <= last_digits, "{x:?} {y:?}");
        let prior = prior_analysis(&p).unwrap();
        near(prior.expected_payoffs[0], p.payoffs[0][0]);

        let signals = 2 + g.n(3) as usize;
        let rows: Vec<_> = (0..states)
            .map(|_| {
                let missed = g.n(3);
                typed_shares(g, signals, missed)
            })
            .collect();
        let rates: Vec<f64> = (0..states).map(|_| g.rate()).collect();
        let size = 1 + g.n(9);
        let told = evsi(&p, &rows, 0.).unwrap();
        for r in [&told, &binomial_evsi(&p, &rates, size, 0.).unwrap()] {
            near(
                r.expected_value_with_sample_info - r.prior_expected_payoff,
                r.evsi,
            );
            let after: f64 = (r.signal_probabilities.iter())
                .zip(&r.posterior_expected_payoff_by_signal)
                .map(|(w, payoff)| w * payoff.unwrap_or(0.))
                .sum();
            near(after, r.expected_value_with_sample_info);
            assert!((0. ..=r.evpi).contains(&r.evsi));
        }
        let search = optimal_test_sample_size(&p, &rates, 0., 0., size).unwrap();
        let test = binomial_evsi(&p, &rates, search.optimal_sample_size, 0.).unwrap();
        near(search.evsi, test.evsi);

        // The same in exact fractions.
        let sum = |list: &[f64]| list.iter().map(|&v| exact(v)).sum::<BigRational>();
        let best = |weights: &[BigRational]| {
            (p.payoffs.iter())
                .map(|row| {
                    let products = row.iter().zip(weights).map(|(&u, w)| exact(u) * w);
                    products.sum::<BigRational>()
                })
                .max()
                .unwrap()
        };
        let priors: Vec<_> = p
            .priors
            .iter()
            .map(|&v| exact(v) / sum(&p.priors))
            .collect();
        let mut value = -best(&priors);
        for k in 0..signals {
            let joint: Vec<_> = (priors.iter().zip(&rows))
                .map(|(prior, row)| prior * exact(row[k]) / sum(row))
                .collect();
            value += best(&joint);
        }
        near(told.evsi, num_traits::ToPrimitive::to_f64(&value).unwrap());

        // The same row in every state, and a single signal whose total each state misses by itself.
        let same = vec![rows[0].clone(); states];
        let single: Vec<_> = (0..states)
            .map(|_| vec![f64::from(999_999_999 + g.n(3)) / 1e9])
            .collect();
        for rows in [same, single] {
            assert_eq!(evsi(&p, &rows, 0.).unwrap().evsi, 0.);
            let posteriors = bayes_update(&p.priors, &rows).unwrap().posteriors;
            for posterior in posteriors.iter().flatten() {
                for (after, before) in posterior.iter().zip(&priors) {
                    let before = num_traits::ToPrimitive::to_f64(before).unwrap();
                    assert!((after - before).abs() <= 4. * f64::EPSILON);
                }
            }
        }
    });
}

/// Every number of a result follows from the fields beside it. The probabilities of the signals times the payoffs after them give the expected value with the sample, and that less the prior payoff the value of the sample. The states after a signal add up to 1, and times the payoffs of the chosen action they give the payoff after it. That holds to 10 millionths of the value of the sample, or of a millionth of the largest payoff where that is more. Equal rows are worth exactly 0, however rare a signal is.
// checks decision::evsi decision::prior_analysis decision::binomial_evsi decision::bayes_update
#[test]
fn a_result_adds_up_from_its_fields() {
    use marketing::decision::*;
    generated(256, 8192, |g| {
        let states = 1 + g.n(12) as usize;
        let (level, whole) = (level(g), g.n(3) == 0);
        let payoffs: Vec<Vec<f64>> = (0..2 + g.n(3))
            .map(|_| {
                (0..states)
                    .map(|_| {
                        if whole {
                            return f64::from(g.n(9)) - 4.;
                        }
                        let sign = if g.n(3) == 0 { -1. } else { 1. };
                        sign * (level + gap(g, level) * f64::from(g.n(5)))
                    })
                    .collect()
            })
            .collect();
        let most = payoffs.iter().flatten().fold(0., |max, u| u.abs().max(max));
        let missed = g.n(3);
        let p = DecisionProblem::new(typed_shares(g, states, missed), payoffs).unwrap();
        // The last signal is rare: from 1e-16 down to the smallest double.
        let signals = 1 + g.n(4) as usize;
        let mut rows: Vec<Vec<f64>> = (0..states)
            .map(|_| {
                let missed = g.n(3);
                let mut row = typed_shares(g, signals, missed);
                row.push(match g.n(3) {
                    0 => 0.,
                    1 => f64::from(1 + g.n(9)) * 5e-324,
                    _ => f64::from(1 + g.n(9)) * 10f64.powi(-(17 + g.n(307) as i32)),
                });
                row
            })
            .collect();
        let equal = g.n(3) == 0;
        if equal {
            rows = vec![rows[0].clone(); states];
        }
        let size = 1 + g.n(9);
        let rates: Vec<f64> = (0..states).map(|_| g.rate()).collect();
        let binomial: Vec<Vec<f64>> = Vec::new();
        for (told, rows) in [
            (evsi(&p, &rows, 0.).unwrap(), &rows),
            (binomial_evsi(&p, &rates, size, 0.).unwrap(), &binomial),
        ] {
            let near = |x: f64, y: f64| {
                let allowed = 1e-5 * told.evsi.max(1e-6 * most);
                assert!((x - y).abs() <= allowed, "{x:?} {y:?} {allowed:?}");
            };
            let total: f64 = told.signal_probabilities.iter().sum();
            assert!((total - 1.).abs() <= 1e-15);
            let after: f64 = (told.signal_probabilities.iter())
                .zip(&told.posterior_expected_payoff_by_signal)
                .map(|(w, payoff)| w * payoff.unwrap_or(0.))
                .sum();
            near(after, told.expected_value_with_sample_info);
            let gain = told.expected_value_with_sample_info - told.prior_expected_payoff;
            near(gain, told.evsi);
            if rows.is_empty() {
                continue;
            }
            assert!(!equal || told.evsi == 0., "{}", told.evsi);
            let b = bayes_update(&p.priors, rows).unwrap();
            assert_eq!(b.signal_probabilities, told.signal_probabilities);
            for (k, posterior) in b.posteriors.iter().enumerate() {
                let action = told.optimal_action_by_signal[k];
                assert_eq!(posterior.is_some(), action.is_some());
                let (Some(posterior), Some(action)) = (posterior, action) else {
                    continue;
                };
                assert!((posterior.iter().sum::<f64>() - 1.).abs() <= 1e-15);
                let payoff = posterior.iter().zip(&p.payoffs[action]);
                near(
                    payoff.map(|(w, u)| w * u).sum(),
                    told.posterior_expected_payoff_by_signal[k].unwrap(),
                );
            }
        }
    });
}

/// Numbers of nine decimals that add up to 1, or to one unit of the last decimal less or more.
fn typed_shares(g: &mut Draw, n: usize, missed: u32) -> Vec<f64> {
    let mut left = 999_999_999 + missed;
    let mut shares: Vec<f64> = (1..n)
        .map(|_| {
            let part = g.n(left + 1);
            left -= part;
            f64::from(part) / 1e9
        })
        .collect();
    shares.push(f64::from(left) / 1e9);
    shuffle(g, &mut shares);
    shares
}

/// The order of the states changes no digit of the choice, the losses and the value of information. The chosen action has the largest expected payoff in exact arithmetic and the smallest loss.
// checks decision::evsi decision::prior_analysis
#[test]
fn the_order_of_states_does_not_matter() {
    use marketing::decision::*;
    generated(128, 4096, |g| {
        let n = 2 + g.n(200) as usize;
        let level = level(g);
        let payoffs: Vec<Vec<f64>> = (0..2 + g.n(3))
            .map(|_| {
                (0..n)
                    .map(|_| level + gap(g, level) * f64::from(g.n(3)))
                    .collect()
            })
            .collect();
        let p = DecisionProblem::new(shares(g, n), payoffs).unwrap();
        let signals = 1 + g.n(3) as usize;
        let rows: Vec<Vec<f64>> = (0..n).map(|_| shares(g, signals)).collect();
        let mut order: Vec<usize> = (0..n).collect();
        shuffle(g, &mut order);
        let q = DecisionProblem::new(
            order.iter().map(|&s| p.priors[s]).collect(),
            (p.payoffs.iter())
                .map(|row| order.iter().map(|&s| row[s]).collect())
                .collect(),
        )
        .unwrap();
        let moved: Vec<Vec<f64>> = order.iter().map(|&s| rows[s].clone()).collect();

        let a = prior_analysis(&p).unwrap();
        assert_eq!(a, prior_analysis(&q).unwrap());
        let (x, y) = (evsi(&p, &rows, 0.).unwrap(), evsi(&q, &moved, 0.).unwrap());
        assert_eq!(x.optimal_action_by_signal, y.optimal_action_by_signal);
        assert_eq!(x.evsi.to_bits(), y.evsi.to_bits());
        assert_eq!(
            x.posterior_expected_payoff_by_signal,
            y.posterior_expected_payoff_by_signal
        );

        let losses = &a.expected_opportunity_losses;
        assert!(losses.iter().all(|&loss| loss >= a.evpi));
        let sums: Vec<_> = (p.payoffs.iter())
            .map(|row| {
                let products = row
                    .iter()
                    .zip(&p.priors)
                    .map(|(&u, &w)| exact(u) * exact(w));
                products.sum::<num_rational::BigRational>()
            })
            .collect();
        let first =
            (0..sums.len()).rfold(0, |best, i| if sums[i] >= sums[best] { i } else { best });
        assert_eq!(a.optimal_action, first);
    });
}

/// From cents to 1e15, of both signs.
fn level(g: &mut Draw) -> f64 {
    let sign = if g.n(2) == 0 { 1. } else { -1. };
    sign * g.amount() * 10f64.powi(g.n(13) as i32)
}

/// A difference that still shows next to the level: from a few of its last digits up to a hundredth of it.
fn gap(g: &mut Draw, level: f64) -> f64 {
    level.abs() * 10f64.powi(-2 - g.n(14) as i32) * f64::from(1 + g.n(9))
}

/// Positive numbers that add up to 1.
fn shares(g: &mut Draw, n: usize) -> Vec<f64> {
    if g.n(2) == 0 {
        return vec![1. / n as f64; n];
    }
    let parts: Vec<f64> = (0..n).map(|_| g.amount()).collect();
    let total: f64 = parts.iter().sum();
    parts.iter().map(|part| part / total).collect()
}

/// A problem of up to a few thousand states, and the action that is never worse than any other.
fn never_worse(g: &mut Draw) -> (marketing::decision::DecisionProblem, usize) {
    let n = [2 + g.n(8), 2 + g.n(300), 2 + g.n(4000)][g.n(3) as usize] as usize;
    let (level, actions) = (level(g), 2 + g.n(3) as usize);
    let best = g.n(actions as u32) as usize;
    let gaps: Vec<f64> = (0..actions).map(|_| gap(g, level)).collect();
    // In blocks the rounding of a long sum goes one way.
    let in_blocks = g.n(2) == 0;
    let top: Vec<f64> = (0..n)
        .map(|_| match in_blocks {
            true => level,
            false => level + gap(g, level) * f64::from(g.n(2)),
        })
        .collect();
    let mut payoffs = Vec::new();
    for (a, &gap) in gaps.iter().enumerate() {
        let sure = g.n(n as u32) as usize;
        let row = top.iter().enumerate().map(|(s, &u)| {
            let worse = a != best && (s == sure || if in_blocks { s < n / 2 } else { g.n(2) == 0 });
            if worse { u - gap } else { u }
        });
        payoffs.push(row.collect());
    }
    let problem = marketing::decision::DecisionProblem::new(shares(g, n), payoffs).unwrap();
    (problem, best)
}

/// Count and proportion routes select the first computed tie. Fitted linear and constant elasticity curves recover synthetic quantities. Cross-price diagonal and questionnaire counts agree.
// checks pricing::ConstantElasticityFit::optimal_price
// checks pricing::ConstantElasticityFit::predict_quantity pricing::CrossPriceElasticity::elasticity
// checks pricing::CrossPriceElasticity::own_elasticities pricing::LinearDemandFit::point_elasticity
// checks pricing::LinearDemandFit::predict_quantity
// checks pricing::LinearDemandFit::profit_maximizing_price
// checks pricing::LinearDemandFit::revenue_maximizing_price pricing::VanWestendorpResponse::new
// checks pricing::constant_elasticity_fit pricing::cross_price_elasticity pricing::gabor_granger
// checks pricing::gabor_granger_from_counts pricing::lerner_optimal_price
// checks pricing::linear_demand_fit pricing::van_westendorp
#[test]
fn prices() {
    use marketing::pricing::*;
    generated(128, 10_000, |g| {
        let x = g.amount();
        let a = gabor_granger(&[x, 2. * x], &[1., 0.5], Some(0.)).unwrap();
        let b = gabor_granger_from_counts(&[x, 2. * x], &[2, 1], &[2, 2], Some(0.)).unwrap();
        assert_eq!(a.revenue_maximizing_price, x);
        assert_eq!(a.revenue_maximizing_index, b.revenue_maximizing_index);
        let v = VanWestendorpResponse::new(x, 2. * x, 3. * x, 4. * x);
        assert_eq!(van_westendorp(&[v; 4]).unwrap().n_respondents, 4);
        let p = [1., 2., 3., 4., 5.];
        let l = linear_demand_fit(&p, &p.map(|q| x * (6. - q))).unwrap();
        close(l.predict_quantity(2.).unwrap(), 4. * x);
        close(l.point_elasticity(2.).unwrap(), -0.5);
        close(l.revenue_maximizing_price().unwrap(), 3.);
        close(l.profit_maximizing_price(1.).unwrap(), 3.5);
        let q = p.map(|v| x / (v * v));
        let e = constant_elasticity_fit(&p, &q).unwrap();
        close(e.predict_quantity(2.).unwrap(), q[1]);
        close(
            e.optimal_price(x).unwrap(),
            lerner_optimal_price(x, -2.).unwrap(),
        );
        let c = cross_price_elasticity(&p.map(|v| [v, 6. - v]), &q.map(|v| [v, v * 2.])).unwrap();
        for (i, own) in c.own_elasticities().iter().enumerate() {
            assert_eq!(c.elasticity(i, i), Some(*own));
        }
    });
}

/// Kish size survives exact common rescaling. Equal weights give ordinary means. Identical waves give zero changes. Counts and scores agree on NPS.
// checks tracking::cochran_armitage_trend tracking::compare_nps_waves tracking::compare_waves_mean
// checks tracking::compare_waves_proportion tracking::kish_summary tracking::nps_from_counts
// checks tracking::nps_from_scores tracking::weighted_mean tracking::weighted_proportion
#[test]
fn waves() {
    use marketing::tracking::*;
    generated(256, 10_000, |g| {
        let x = g.amount();
        let w = [0., x, g.amount(), x];
        let k = kish_summary(&w).unwrap();
        close(
            k.effective_sample_size,
            kish_summary(&w.map(|v| v * 8.))
                .unwrap()
                .effective_sample_size,
        );
        close(
            weighted_proportion(&[false, true, true, false], Some(&[x; 4]), 0.95)
                .unwrap()
                .proportion,
            0.5,
        );
        close(
            weighted_mean(&[0., x, 2. * x], Some(&[x; 3]), 0.95)
                .unwrap()
                .mean,
            x,
        );
        let a = nps_from_counts(2., 1., 1., 0.95).unwrap();
        let b = nps_from_scores(&[0, 7, 9, 10], None, 0.95).unwrap();
        close(a.nps, b.nps);
        for c in [
            compare_nps_waves(&a, &a, 0., 0., 0.95),
            compare_waves_proportion(0.5, x + 2., 0.5, x + 2., 0., 0., 0.95),
            compare_waves_mean(x, 1., 10., x, 1., 10., 0., 0., 0.95),
        ] {
            let c = c.unwrap();
            close(c.difference, 0.);
            close(c.p_value, 1.);
        }
        let rows = [1., 2., 3.].map(|v| TrendWave {
            score: v,
            successes: v,
            total: 4.,
        });
        let trend = cochran_armitage_trend(&rows).unwrap();
        assert!(trend.z_statistic > 0.);
        assert!(cochran_armitage_trend(&rows.map(|t| TrendWave { score: x, ..t })).is_err());
    });
}

/// Equal groups give zero effects. ANOVA partitions variation. Multiple testing bounds probabilities. Rounded sample sizes attain the requested detectable effect.
// checks experiment::anova_one_way experiment::benjamini_hochberg_adjust
// checks experiment::bonferroni_adjust experiment::cuped_test experiment::difference_in_differences
// checks experiment::holm_bonferroni_adjust experiment::lin_ancova_test
// checks experiment::minimum_detectable_effect_means
// checks experiment::minimum_detectable_effect_proportions experiment::sample_ratio_mismatch
// checks experiment::sample_size_means experiment::sample_size_proportions
// checks experiment::two_proportion_test experiment::welch_anova experiment::welch_t_test
#[test]
fn experimental_contrasts() {
    use marketing::experiment::*;
    generated(64, 4096, |g| {
        let x = g.amount();
        let a = [0., x, 0., 2. * x, 3. * x];
        let z = [0., 1., 2., 3., 4.];
        let t = two_proportion_test(2, 10, 2, 10, 0.95).unwrap();
        close(t.difference, 0.);
        close(
            sample_ratio_mismatch(&[5, 5], &[0.5, 0.5]).unwrap().p_value,
            1.,
        );
        close(welch_t_test(&a, &a, 0.95).unwrap().difference, 0.);
        close(cuped_test(&a, &z, &a, &z, 0.95).unwrap().difference, 0.);
        for se in [RobustSe::Hc2, RobustSe::Hc3] {
            close(
                lin_ancova_test(&a, &z, &a, &z, 0.95, se).unwrap().estimate,
                0.,
            );
        }
        let p = [g.rate(), 0.1, 0.1, 1., 0.];
        for adj in [
            bonferroni_adjust(&p),
            holm_bonferroni_adjust(&p),
            benjamini_hochberg_adjust(&p),
        ] {
            let q = adj.unwrap();
            assert_eq!(q[1], q[2]);
            for (u, v) in q.into_iter().zip(p) {
                probability(u);
                assert!(u + 1e-15 >= v);
            }
        }
        let m = sample_size_means(x, x * 0.25, 0.05, 0.8, 1.).unwrap();
        assert!(
            minimum_detectable_effect_means(x, m.n_control, m.n_treatment, 0.05, 0.8).unwrap()
                <= x * 0.25 + 1e-10
        );
        let b = sample_size_proportions(0.2, 0.05, 0.05, 0.8, 1.).unwrap();
        assert!(
            minimum_detectable_effect_proportions(0.2, b.n_control, b.n_treatment, 0.05, 0.8)
                .unwrap()
                <= 0.05 + 1e-10
        );
        let r = anova_one_way(&[&a, &z]).unwrap();
        close(r.ss_total, r.ss_between + r.ss_within);
        probability(welch_anova(&[&a, &z]).unwrap().p_value);
        let mut rows = vec![];
        for treated in [false, true] {
            for post in [false, true] {
                for y in [0., 1., 2.] {
                    rows.push(DidObservation {
                        outcome: y + if treated && post { x } else { 0. },
                        treated,
                        post,
                        cluster_id: None,
                    });
                }
            }
        }
        close(
            difference_in_differences(&rows, DidSeMethod::Hc2, 0.95)
                .unwrap()
                .estimate,
            x,
        );
    });
}

/// Wilson endpoints agree with experiment. Step conversion reconciles. Survival cannot rise, hazard cannot fall and identical groups have zero log-rank statistic.
// checks funnel::KaplanMeierResult::cumulative_hazard_at funnel::KaplanMeierResult::rmst
// checks funnel::KaplanMeierResult::survival_at funnel::SurvivalObs::new funnel::conversion_funnel
// checks funnel::kaplan_meier funnel::log_rank_test funnel::wilson_interval
// checks experiment::wilson_interval
#[test]
fn event_times() {
    use marketing::funnel::*;
    generated(256, 10_000, |g| {
        let n = 2 + u64::from(g.n(500));
        let k = u64::from(g.n(n as u32 + 1));
        let a = wilson_interval(k, n, 0.95).unwrap();
        let b = marketing::experiment::wilson_interval(k, n, 0.95).unwrap();
        close(a.lower, b.lower);
        close(a.upper, b.upper);
        close(
            conversion_funnel(&[n, n, k], 0.95)
                .unwrap()
                .overall_conversion_rate,
            k as f64 / n as f64,
        );
        let x = g.amount();
        let rows = [
            SurvivalObs::new(x, true),
            SurvivalObs::new(x, false),
            SurvivalObs::new(2. * x, true),
        ];
        let m = kaplan_meier(&rows, 0.95).unwrap();
        assert!(m.survival_at(x).unwrap() >= m.survival_at(2. * x).unwrap());
        assert!(m.cumulative_hazard_at(x).unwrap() <= m.cumulative_hazard_at(2. * x).unwrap());
        close(m.rmst(x).unwrap(), x);
        close(log_rank_test(&rows, &rows).unwrap().statistic, 0.);
    });
}

/// One-period investment returns agree with bracketed IRR and zero NPV. Project totals reconcile and unit value deducts acquisition cost.
// checks projections::CohortPlan::gross_margin_rate projections::ProjectionConfig::new
// checks projections::irr projections::irr_in_bracket projections::npv projections::payback_period
// checks projections::profitability_index projections::project_cohorts projections::unit_economics
#[test]
fn cash() {
    use marketing::projections::*;
    generated(128, 10_000, |g| {
        let x = g.amount();
        let r = g.rate();
        let f = [-x, x * (1. + r)];
        close(npv(&f, r).unwrap(), 0.);
        close(irr(&f).unwrap(), r);
        close(irr_in_bracket(&f, 0., 2.).unwrap(), r);
        close(profitability_index(&f, r).unwrap(), 1.);
        close(payback_period(&f, None).unwrap().unwrap(), 1. / (1. + r));
        let c = CohortPlan {
            acquisition_period: 0,
            initial_customers: 10.,
            cac_per_customer: x,
            revenue_per_active: x,
            variable_cost_rate: 0.2,
            retention_cost_per_active: 0.,
            revenue_growth_rate: 0.,
            survival: SurvivalModel::ConstantRetention(r),
        };
        close(c.gross_margin_rate(), 0.8);
        let u = unit_economics(&c, 12, 0.1, 12).unwrap();
        close(u.net_ltv, u.gross_ltv - x);
        let p = project_cohorts(&[c], &ProjectionConfig::new(12, 0.1)).unwrap();
        close(
            p.total_free_cash_flow,
            p.periods.iter().map(|v| v.free_cash_flow).sum(),
        );
    });
}

/// Typed cash flows pay back in the first period whose balance in whole steps reaches zero after it was below, however many
/// large ones add up before it, and never when one step is still missing. The part of that period is what was still due
/// over what came in, in whole steps. A project whose balance never falls below zero has nothing to pay back.
// checks projections::payback_period
#[test]
fn a_payback_waits_for_the_last_step() {
    use marketing::projections::payback_period;
    let (mut early, mut never, mut large) = (0, 0, 0);
    generated(20_000, 1_000_000, |g| {
        let per_unit = 10i64.pow(g.n(7));
        // A cash flow has at most 15 digits.
        let size = 10i64.pow(g.n(13)) * i64::from(1 + g.n(1_000));
        let n = 1 + g.n(12) as usize;
        let mut steps = vec![-size; n];
        steps.push(i64::from(g.n(5)) - 2);
        let back = n + g.n(3) as usize;
        steps.extend(vec![n as i64 * size / back as i64; back]);
        steps.push(i64::from(g.n(7)) - 3);
        let flows: Vec<f64> = (steps.iter())
            .map(|&v| v as f64 / per_unit as f64)
            .collect();
        let (mut balance, mut below, mut period) = (0i128, false, None);
        for (t, &v) in steps.iter().enumerate() {
            let due = -balance;
            balance += i128::from(v);
            large = large.max(balance.abs());
            if balance < 0 {
                below = true;
            } else if below {
                let received = i128::from(v);
                let steps = (t as i128 - 1) * received + due;
                period = Some((t as f64, steps as f64 / received as f64));
                break;
            }
        }
        let show = || format!("{flows:?}");
        let answer = payback_period(&flows, None).unwrap();
        match period {
            Some((t, exact)) => {
                early += 1;
                let answer = answer.unwrap_or_else(|| panic!("{}", show()));
                assert!(t - 1. <= answer && answer <= t, "{answer} {t} {}", show());
                let off = (answer - exact).abs();
                assert!(
                    off <= 4. * f64::EPSILON * exact,
                    "{answer} {exact} {}",
                    show()
                );
            }
            None => {
                never += 1;
                assert_eq!(answer, if below { None } else { Some(0.) }, "{}", show());
            }
        }
    });
    assert!(early > 1_000 && never > 1_000, "{early} {never}");
    assert!(large > 1 << 53);
    // Three equal payments of a loan leave one or two cents for the last one.
    for (loan, part) in [(1e6, 333_333.33), (4e6, 1_333_333.33)] {
        for (last, periods) in [(0.01, 4.), (0.02, 3.5)] {
            let flows = [-loan, part, part, part, last];
            assert_eq!(payback_period(&flows, None).unwrap(), Some(periods));
            assert_eq!(payback_period(&flows, Some(0.)).unwrap(), Some(periods));
        }
    }
}

/// Decimal costs and margins choose the first maximum of the exact profit in cents. Reversing rows preserves that cutoff.
// checks targeting::targeting_profit_curve
#[test]
fn decimal_cutoffs() {
    use marketing::targeting::targeting_profit_curve;
    generated(512, 100_000, |g| {
        let cents = 1 + g.n(100_000);
        let cost = f64::from(cents) / 100.;
        let margin = match g.n(4) {
            0 => g.amount(),
            n => f64::from(n * cents) / 100.,
        };
        let exact = |v: f64| (v * 100.).round() as i64;
        let mut p = [0.; 6].map(|_| f64::from(g.n(5)) / 4.);
        let mut y = [false; 6].map(|_| g.n(2) == 0);
        let mut best = 0;
        let mut chosen = 0;
        for i in (0..=4).rev() {
            let mut net = 0;
            let mut n = 0;
            for j in 0..6 {
                if p[j] >= f64::from(i) / 4. {
                    n += 1;
                    net -= exact(cost);
                    if y[j] {
                        net += exact(margin);
                    }
                }
            }
            if net > best {
                best = net;
                chosen = n;
            }
        }
        for _ in 0..2 {
            let curve = targeting_profit_curve(&p, &y, cost, margin).unwrap();
            assert_eq!(curve.empirical_optimal.contacted, chosen);
            p.reverse();
            y.reverse();
        }
    });
}
