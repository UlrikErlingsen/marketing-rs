// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use marketing::ErrorKind::InvalidInput;

// Exercise the same questions on both sides of serialization.
#[cfg(feature = "serde")]
fn copies<T: serde::Serialize + serde::de::DeserializeOwned + PartialEq>(fit: T) -> [T; 2] {
    let saved = serde_json::to_vec(&fit).unwrap();
    let restored = serde_json::from_slice(&saved).unwrap();
    assert!(fit == restored);
    [fit, restored]
}

#[cfg(not(feature = "serde"))]
fn copies<T>(fit: T) -> [T; 1] {
    [fit]
}

/// With equal counts the two alternatives split demand equally. The variance can be finite even when squaring the rounded standard error overflows.
// checks discrete_choice::fit_conditional_logit discrete_choice::ConditionalLogitFit::predict_shares
// checks discrete_choice::ConditionalLogitFit::predict_task_probabilities
#[test]
fn large_standard_error() {
    use marketing::discrete_choice::*;
    generated(24, 128, |g| {
        // At equal shares with levels +/-x and n choices the
        // information is n*x^2. Trade four times the count for
        // half the feature size, keeping the information fixed.
        let unit = 2f64.powi(g.n(18) as i32);
        let x = 3.044854853209483e-155 / unit;
        let mut levels = [-x, x];
        shuffle(g, &mut levels);
        let task = ChoiceTask {
            alternatives: levels
                .map(|v| ChoiceAlternative {
                    features: vec![v],
                    chosen_count: 3. * unit * unit,
                })
                .to_vec(),
        };
        let fit = fit_conditional_logit(std::slice::from_ref(&task)).unwrap();
        for f in copies(fit) {
            within(f.standard_errors[0], 2.0f64.powi(512), 1e-14);
            assert_eq!(f.predict_task_probabilities(&task).unwrap(), [0.5, 0.5]);
            assert_eq!(f.predict_shares(&[&[x], &[-x]]).unwrap(), [0.5, 0.5]);
        }
    });
}

/// A tiny contrast between choices can leave the z-statistic below the smallest normal number. Rounding before the final division must not invalidate the fit.
// checks discrete_choice::fit_conditional_logit discrete_choice::ConditionalLogitFit::predict_task_probabilities
#[test]
fn tiny_statistic() {
    use marketing::discrete_choice::*;
    generated(12, 64, |g| {
        let task = |rows: Vec<([f64; 2], f64)>| ChoiceTask {
            alternatives: rows
                .into_iter()
                .map(|(x, n)| ChoiceAlternative {
                    features: x.to_vec(),
                    chosen_count: n,
                })
                .collect(),
        };
        // At the first two levels, equal counts give equal shares to
        // working precision. The third pair has a contrast about 10^-223
        // as large. The last task changes the units of the standardized
        // features without contributing information about either one.
        let u = 1e-40 * 2f64.powi(g.n(20) as i32);
        let d = (8 + g.n(24)) as f64 * 1e-224 * u;
        let mut tasks = [
            task(vec![([u, 0.], 1e-200), ([-u, 0.], 1e-200)]),
            task(vec![([0., 1.], 1e-200), ([0., -1.], 2e-200)]),
            task(vec![([d, 0.], 2e-200), ([-d, 0.], 1e-200)]),
            task(vec![([0., 0.], 1e-220); 512 << g.n(4)]),
        ];
        let query = tasks[0].clone();
        shuffle(g, &mut tasks);
        for f in copies(fit_conditional_logit(&tasks).unwrap()) {
            assert_eq!(f.predict_task_probabilities(&query).unwrap(), [0.5, 0.5]);
            for (shift, ok) in [(0.99e-9, true), (1.01e-9, false)] {
                let mut changed = f.clone();
                changed.z_statistics[0] = shift * f64::MIN_POSITIVE;
                assert_eq!(changed.predict_task_probabilities(&query).is_ok(), ok);
            }
        }
    });
}

/// Changing price and quantity units preserves the t-statistic. A change to a p-value outside the probability range is never rounding.
// checks pricing::linear_cross_demand_fit pricing::LinearCrossDemandFit::predict_quantities
#[test]
fn demand_statistics() {
    use marketing::pricing::*;
    generated(48, 512, |g| {
        let p = g.unit();
        let q = g.unit();
        let mut order = [0, 1, 2, 3];
        shuffle(g, &mut order);
        let x = order.map(|i| [1., 2., 3., 4.][i] * p);
        let y = order.map(|i| [20., 17., 16., 17.][i] * q);
        // Centred cross product -5, price sum of squares 5 and
        // residuals (1,-1,-1,1) give t = -sqrt(5/2).
        let fit = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&x],
            quantities: &[&y],
        })
        .unwrap();
        for f in copies(fit) {
            let predict = |f: &LinearCrossDemandFit| f.predict_quantities(&[2.5 * p]);
            within(predict(&f).unwrap()[0], 17.5 * q, 1e-12);
            within(f.t_statistics[0].unwrap(), -2.5f64.sqrt(), 1e-12);
            for (shift, ok) in [(0.99e-9, true), (1.01e-9, false)] {
                let mut changed = f.clone();
                changed.t_statistics[0] = f.t_statistics[0].map(|t| t * (1. + shift));
                assert_eq!(predict(&changed).is_ok(), ok);
            }
            for bad in [1.0f64.next_up(), 0.0f64.next_down(), f64::NAN] {
                let mut changed = f.clone();
                changed.p_values[0] = Some(bad);
                assert_eq!(predict(&changed).unwrap_err().kind(), InvalidInput);
            }
        }
    });
}

/// Swapping features and changing units preserves the probabilities and scales willingness to pay. All three questions use the same check.
// checks discrete_choice::ConditionalLogitFit::predict_shares discrete_choice::ConditionalLogitFit::predict_task_probabilities
// checks discrete_choice::ConditionalLogitFit::marginal_wtp
#[test]
fn choice_statistics() {
    use marketing::discrete_choice::*;
    generated(48, 512, |g| {
        let mut cols = [0, 1];
        shuffle(g, &mut cols);
        let mut rows = [0, 1, 2];
        shuffle(g, &mut rows);
        let x = 2f64.powi(g.n(997) as i32 - 498);
        let y = 2f64.powi(g.n(997) as i32 - 498);
        let task = ChoiceTask {
            alternatives: rows
                .map(|i| ChoiceAlternative {
                    features: cols.map(|j| [[0., 0.], [x, 0.], [0., y]][i][j]).to_vec(),
                    chosen_count: [20., 40., 10.][i],
                })
                .to_vec(),
        };
        let pair = WtpIndices {
            feature_index: cols[0],
            price_index: cols[1],
        };
        let fit = fit_conditional_logit(std::slice::from_ref(&task)).unwrap();
        for f in copies(fit) {
            let check = |f: &ConditionalLogitFit| {
                for (&j, p) in rows
                    .iter()
                    .zip(f.predict_task_probabilities(&task).unwrap())
                {
                    within(p, [2., 4., 1.][j] / 7., 1e-9);
                }
                // The log odds are ln(2) and -ln(2).
                within(f.marginal_wtp(pair).unwrap().wtp, y / x, 1e-9);
            };
            check(&f);
            let mut last = f.clone();
            last.covariance[1] = last.covariance[1].next_up();
            last.standard_errors[0] = last.standard_errors[0].next_down();
            last.p_values[0] = last.p_values[0].next_up();
            last.z_statistics[0] = last.z_statistics[0].next_down();
            check(&last);
            for (shift, ok) in [(0.99e-9, true), (1.01e-9, false)] {
                let mut changed = f.clone();
                changed.covariance[0] *= (1.0_f64 + shift).powi(2);
                assert_eq!(changed.predict_task_probabilities(&task).is_ok(), ok);
                let mut changed = f.clone();
                changed.covariance[2] += shift * f.standard_errors[0] * f.standard_errors[1];
                assert_eq!(changed.marginal_wtp(pair).is_ok(), ok);
                let mut changed = f.clone();
                changed.p_values[0] *= 1. + shift;
                assert_eq!(changed.predict_shares(&[&[0., 0.]]).is_ok(), ok);
            }
            // Two coefficients cannot vary together more than fully. Both entries change, so they stay symmetric.
            for sign in [-1., 1.] {
                for (above, ok) in [(0., true), (0.99e-9, true), (1.01e-9, false), (0.5, false)] {
                    let mut changed = f.clone();
                    let largest = f.standard_errors[0] * f.standard_errors[1];
                    changed.covariance[1] = sign * (1. + above) * largest;
                    changed.covariance[2] = changed.covariance[1];
                    assert_eq!(changed.predict_task_probabilities(&task).is_ok(), ok);
                    assert_eq!(changed.predict_shares(&[&[0., 0.]]).is_ok(), ok);
                    match changed.marginal_wtp(pair) {
                        Ok(_) => assert!(ok),
                        Err(e) => assert!(!ok && e.kind() == InvalidInput),
                    }
                }
            }
            for i in 0..2 {
                let mut changed = f.clone();
                changed.covariance[i * 3] *= 2.;
                assert_eq!(
                    changed.predict_shares(&[&[0., 0.]]).unwrap_err().kind(),
                    InvalidInput
                );
                assert_eq!(
                    changed
                        .predict_task_probabilities(&task)
                        .unwrap_err()
                        .kind(),
                    InvalidInput
                );
                assert_eq!(changed.marginal_wtp(pair).unwrap_err().kind(), InvalidInput);
            }
        }
    });
}

/// Full shares and substitution follow from counts when all products were available. Diversion from a product to itself is exactly zero.
// checks stockout::AvailabilityMnlFit::predict_shares stockout::AvailabilityMnlFit::predict_regime_shares
// checks stockout::AvailabilityMnlFit::single_stockout_impacts
#[test]
fn saved_availability() {
    use marketing::stockout::*;
    generated(32, 256, |g| {
        let mut counts = [1., 2., 4.];
        shuffle(g, &mut counts);
        let regimes = [AvailabilityRegime {
            available: vec![true; 3],
            sales: counts.to_vec(),
            outside_sales: 1.,
        }];
        let fit = fit_availability_mnl(&regimes).unwrap();
        for f in copies(fit) {
            let mask = [true; 3];
            let check = |f: &AvailabilityMnlFit, ok| {
                let p = f.predict_shares(&mask);
                assert_eq!(p.is_ok(), ok);
                assert_eq!(f.predict_regime_shares(&regimes).is_ok(), ok);
                assert_eq!(f.single_stockout_impacts().is_ok(), ok);
                if let Ok(p) = p {
                    for (s, n) in p.product_shares.iter().zip(counts) {
                        within(*s, n / 8., 1e-9);
                    }
                }
            };
            check(&f, true);
            for (shift, ok) in [(0.99e-9, true), (1.01e-9, false)] {
                let mut changed = f.clone();
                changed.full_outside_share *= 1. + shift;
                check(&changed, ok);
            }
            for i in 0..3 {
                let mut changed = f.clone();
                changed.diversion_matrix[i * 4] = f64::from_bits(1);
                check(&changed, false);
            }
        }
    });
}

/// The full shares in a latent stockout fit form a partition. Changing the number of prospective arrivals scales the demand.
// checks stockout::LatentStockoutFit::predict_period_demand
#[test]
fn saved_latent() {
    use marketing::stockout::*;
    generated(16, 128, |g| {
        let period = |focal_stock, focal_sales, substitute_sales| LatentStockoutPeriod {
            arrivals: 10,
            focal_stock,
            focal_sales,
            substitute_sales,
        };
        let mut periods = [period(10, 4, 3), period(0, 0, 5), period(3, 3, 4)];
        shuffle(g, &mut periods);
        let fit = fit_latent_stockout(&periods).unwrap();
        for f in copies(fit) {
            let p = f.predict_period_demand(&periods).unwrap();
            let mut double = periods;
            for row in &mut double {
                row.arrivals *= 2;
            }
            let q = f.predict_period_demand(&double).unwrap();
            for (a, b) in p.iter().zip(q) {
                assert_eq!(
                    2. * a.unconstrained_focal_demand,
                    b.unconstrained_focal_demand
                );
            }
            for (shift, ok) in [(0.99e-9, true), (1.01e-9, false)] {
                let mut changed = f.clone();
                changed.substitute_full_share += shift;
                assert_eq!(changed.predict_period_demand(&periods).is_ok(), ok);
            }
            let mut changed = f;
            changed.focal_full_share = 0.;
            changed.outside_full_share = 0.;
            changed.substitute_full_share = 1.0f64.next_up();
            assert_eq!(
                changed.predict_period_demand(&[]).unwrap_err().kind(),
                InvalidInput
            );
        }
    });
}

/// A censor between events removes a subject from the next risk set. An absent cause contributes exactly zero even when other causes have events.
// checks funnel::CompetingRisksResult::cif_at funnel::CompetingRisksResult::overall_survival_at
#[test]
fn saved_curve() {
    use marketing::funnel::*;
    generated(48, 512, |g| {
        let scale = g.unit();
        let base = f64::from(g.n(128));
        let t = |i: f64| (base + i) * scale;
        let mut causes = [0, 1, 2];
        shuffle(g, &mut causes);
        let [a, b, c] = causes;
        let mut rows = [
            (0., Some(a)),
            (0., None),
            (1., None),
            (2., Some(b)),
            (3., None),
            (3., None),
        ]
        .map(|(i, cause)| CompetingRiskObs { time: t(i), cause });
        shuffle(g, &mut rows);
        let curve = competing_risks_cif(&CompetingRisksInput {
            observations: &rows,
            n_causes: 3,
        })
        .unwrap();
        for r in copies(curve) {
            let check = |r: &CompetingRisksResult, ok| {
                let s = r.overall_survival_at(t(2.));
                assert_eq!(s.is_ok(), ok);
                for (j, p) in [(a, 1. / 6.), (b, 5. / 18.), (c, 0.)] {
                    let result = r.cif_at(j, t(2.));
                    assert_eq!(result.is_ok(), ok);
                    if let Ok(v) = result {
                        close(v, p);
                    }
                }
                if let Ok(v) = s {
                    close(v, 5. / 9.);
                }
            };
            check(&r, true);
            let mut last = r.clone();
            last.steps[0].overall_survival = last.steps[0].overall_survival.next_down();
            last.steps[1].cumulative_incidence[b] = last.steps[1].cumulative_incidence[b].next_up();
            check(&last, true);
            for (shift, ok) in [(0.99e-9, true), (1.01e-9, false)] {
                let mut changed = r.clone();
                changed.steps[1].cumulative_hazards[b] += shift;
                check(&changed, ok);
            }
            for i in 0..2 {
                let mut changed = r.clone();
                changed.steps[i].cause_hazards[c] = f64::from_bits(1);
                check(&changed, false);
                let mut changed = r.clone();
                changed.steps[i].cif_increments[c] = f64::from_bits(1);
                check(&changed, false);
            }
            let mut changed = r;
            changed.steps[1].cause_events[c] = u64::MAX;
            check(&changed, false);
        }
    });
}

/// One stored part-worth that is not a finite number makes every question about its respondent, or about the pooled answer, invalid, whichever levels the profile has.
// checks conjoint::RespondentPartWorths::utility conjoint::ConjointFit::pooled_utility
// checks conjoint::ConjointFit::respondent_utilities
#[test]
fn damaged_part_worths() {
    use marketing::conjoint::*;
    generated(200, 10_000, |g| {
        let levels = [2 + g.n(2) as usize, 2 + g.n(2) as usize];
        let profiles: Vec<[usize; 2]> = (0..levels[0])
            .flat_map(|a| (0..levels[1]).map(move |b| [a, b]))
            .collect();
        let ratings: Vec<f64> = profiles.iter().map(|_| g.amount()).collect();
        let mut fit = fit_conjoint(&levels, &profiles, &[ratings], 0.).unwrap();
        let bad = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][g.n(3) as usize];
        let a = g.n(2) as usize;
        let l = g.n(levels[a] as u32) as usize;
        for profile in &profiles {
            let own = fit.respondents[0].utility(profile).unwrap();
            assert_eq!(fit.respondent_utilities(profile).unwrap(), [own]);
            close(fit.pooled_utility(profile).unwrap(), own);
        }
        fit.respondents[0].part_worths[a][l] = bad;
        fit.pooled_part_worths[a][l] = bad;
        for profile in &profiles {
            for r in [
                fit.respondents[0].utility(profile),
                fit.pooled_utility(profile),
                fit.respondent_utilities(profile).map(|u| u[0]),
            ] {
                assert_eq!(r.unwrap_err().kind(), InvalidInput);
            }
        }
    });
}
