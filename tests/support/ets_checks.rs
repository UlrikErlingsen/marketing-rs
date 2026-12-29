#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn penalty_only_candidate_never_qualifies() {
        let m = Model { trend: Trend::None, seasonal_period: None };
        let s = State { level: 0., trend: None, seasons: vec![], phase: 0 };
        let candidate = Solution {
            point: Point { z: [0.5; 4], cost: 1e100 },
            termination: Termination::Converged,
            evaluations: 10,
        };
        let f = finish(&[1., 2., 1., 3.], m, &s, candidate, 1.).unwrap();
        assert!(!f.diagnostics.finite_objective);
        assert!(f.forecast(0).is_err());
    }
    #[test]
    fn altered_private_diagnostics_cannot_bypass_forecast_guards() {
        let m = Model { trend: Trend::None, seasonal_period: None };
        let s = State { level: 0., trend: None, seasons: vec![], phase: 0 };
        let candidate = Solution {
            point: Point { z: [0.5; 4], cost: 1e100 },
            termination: Termination::Converged,
            evaluations: 10,
        };
        let mut f = finish(&[1., 2., 1., 3.], m, &s, candidate, 1.).unwrap();
        f.diagnostics.reasons.clear();
        assert!(f.forecast(1).is_err());
    }
}

#[cfg(test)]
mod coordinate_tests {
    use super::*;
    #[test]
    fn fit_transform_uses_only_present_coordinates_and_innovation_beta() {
        for trend in [Trend::None, Trend::Additive, Trend::DampedAdditive] {
            for season in [None, Some(3)] {
                let m = Model { trend, seasonal_period: season };
                for z in [[0.; 4], [0.5; 4], [1.; 4], [0.1, 0.2, 0.3, 0.4]] {
                    let p = decode(z, m);
                    p.validate(m).unwrap();
                    let a = EPS + RANGE * z[0];
                    assert_eq!(p.alpha, a);
                    let mut i = 1;
                    if m.has_trend() {
                        assert_eq!(p.beta, Some(a * (EPS + RANGE * z[i])));
                        i += 1;
                    } else {
                        assert_eq!(p.beta, None);
                    }
                    if season.is_some() {
                        assert_eq!(p.gamma, Some((1. - a) * (EPS + RANGE * z[i])));
                        i += 1;
                    } else {
                        assert_eq!(p.gamma, None);
                    }
                    assert_eq!(p.phi, if trend == Trend::DampedAdditive { Some(0.8 + 0.18 * z[i]) } else { None });
                    assert_eq!(i + usize::from(trend == Trend::DampedAdditive), m.dimensions());
                }
            }
        }
    }
    #[test]
    fn correct_finite_cost_does_not_hide_nonstationarity_or_solver_failure() {
        let m = Model { trend: Trend::None, seasonal_period: None };
        let s = State { level: 0., trend: None, seasons: vec![], phase: 0 };
        let y = [1., 2., 1., 3.];
        let z = [0.5; 4];
        let cost = Objective::new(&y, m, &s).unwrap().evaluate(z).unwrap();
        for termination in [Termination::Converged, Termination::WorkLimit] {
            let solution = Solution { point: Point { z, cost }, termination, evaluations: 10 };
            let f = finish(&y, m, &s, solution, 1.).unwrap();
            assert!(f.diagnostics.finite_objective);
            assert!(f.diagnostics.reasons.contains(&FitReason::Nonstationary));
            assert!(f.forecast(0).is_err());
            if termination == Termination::WorkLimit {
                assert!(f.diagnostics.reasons.contains(&FitReason::WorkLimit));
            }
        }
    }
}

#[cfg(test)]
mod bound_policy_tests {
    use super::*;
    #[test]
    fn frozen_bound_distance_controls_interior_score_admission() {
        let m = Model { trend: Trend::None, seasonal_period: None };
        let s = State { level: 0., trend: None, seasons: vec![], phase: 0 };
        let y = [1., 2., 1., 3.];
        for (distance, bounded) in [(0.5e-5, true), (1e-5, true), (1.5e-5, false)] {
            let z = [distance; 4];
            let cost = Objective::new(&y, m, &s).unwrap().evaluate(z).unwrap();
            let candidate = Solution { point: Point { z, cost }, termination: Termination::Converged, evaluations: 10 };
            let fit = finish(&y, m, &s, candidate, 1.).unwrap();
            assert_eq!(fit.diagnostics.bound_limited, [bounded]);
            assert_eq!(fit.diagnostics.score.is_none(), bounded);
        }
    }
    #[test]
    fn flat_tolerance_is_eight_n_epsilon_times_the_scale() {
        assert_eq!(flat_tolerance(1, 1.), 8. * f64::EPSILON);
        assert_eq!(flat_tolerance(13, 5.), 520. * f64::EPSILON);
        assert_eq!(flat_tolerance(1_000_000, 1.), 8e6 * f64::EPSILON);
        assert_eq!(flat_tolerance(12, 0.1), 96. * f64::EPSILON * 0.1);
    }
    /// Whether the errors `y`, with every state at zero and alpha at one half, leave alpha open.
    fn alpha_open(y: &[f64], scale: f64) -> bool {
        let m = Model { trend: Trend::None, seasonal_period: None };
        let s = State { level: 0., trend: None, seasons: vec![], phase: 0 };
        let mut r = filter_within(y, m, decode([0.5; 4], m), &s, 0.).unwrap();
        // The rule reads the errors, so put the wanted ones in place of the filter's.
        r.residuals.copy_from_slice(y);
        leaves_forecast_open(&r, None, &[0.5], &[false], scale).unwrap()
    }
    #[test]
    fn errors_at_the_tolerance_are_rounding_and_the_last_must_exceed_it() {
        let t = flat_tolerance(4, 5.);
        let above = t.next_up();
        // An earlier error equal to the tolerance is rounding, in any sign and position.
        for y in [[t, 0., 0., 5.], [0., -t, 0., 5.], [0., 0., t, 5.], [t, -t, t, 5.], [0., 0., 0., -2.]] {
            assert!(alpha_open(&y, 5.), "{y:?}");
        }
        // Two real errors settle alpha, wherever the first is.
        for y in [[above, 0., 0., 5.], [0., -above, 0., 5.], [0., 0., above, 5.], [3., 0., 0., 5.]] {
            assert!(!alpha_open(&y, 5.), "{y:?}");
        }
        // Without a last error above the tolerance no coefficient moves the forecast.
        for last in [0., t, -t] {
            assert!(!alpha_open(&[0., 0., 0., last], 5.), "{last}");
        }
        for last in [above, -above] {
            assert!(alpha_open(&[0., 0., 0., last], 5.), "{last}");
        }
    }
    #[test]
    fn a_direction_that_leaves_a_bound_is_not_open() {
        // Eight periods at the level, then 2 and 5: the last error is 5 - 2 (alpha + beta), so the best
        // fit is the corner where both are largest. Moving one down and the other up is not allowed there.
        let m = Model { trend: Trend::Additive, seasonal_period: None };
        let s = State { level: 0., trend: Some(0.), seasons: vec![], phase: 0 };
        let y = [0., 0., 0., 0., 0., 0., 0., 0., 2., 5.];
        for (z, bound, open) in [
            ([1., 1., 0., 0.], [true, true], false),
            ([0., 0., 0., 0.], [true, true], false),
            ([1., 0., 0., 0.], [true, true], true),
            ([1., 0.5, 0., 0.], [true, false], true),
            ([0.5, 0.5, 0., 0.], [false, false], true),
        ] {
            let r = filter_within(&y, m, decode(z, m), &s, 0.).unwrap();
            assert_eq!(leaves_forecast_open(&r, s.trend, &z[..2], &bound, 5.).unwrap(), open, "{z:?}");
        }
    }
    #[test]
    fn the_smallest_singular_vector_of_two_columns() {
        // Columns (3, 0) and (3, 4): the matrix has the singular values sqrt(17 -+ sqrt(145)).
        let mut factor = [[0.; 4]; 4];
        for row in [[3., 3., 0., 0.], [0., 4., 0., 0.]] {
            add_row(&mut factor, row, 2);
        }
        let (size, v) = smallest_singular(&factor, 0b11);
        assert!((size - (17. - 145f64.sqrt()).sqrt()).abs() < 1e-14, "{size}");
        let image = [3. * v[0] + 3. * v[1], 4. * v[1]];
        assert!((image[0].hypot(image[1]) - size).abs() < 1e-14);
        assert!((v[0].hypot(v[1]) - 1.).abs() < 1e-14);
        assert_eq!(smallest_singular(&factor, 0b10).1, [0., 1., 0., 0.]);
    }
    #[test]
    fn both_fits_find_the_open_coefficients() {
        for (season, seasons) in [(None, vec![]), (Some(4), vec![0.; 4])] {
            for scale in [1., 1000., 0.01] {
                let m = Model { trend: Trend::Additive, seasonal_period: season };
                let mut y = vec![10. * scale; 8];
                y.extend([12. * scale, 11. * scale]);
                let s = State { level: 10. * scale, trend: Some(0.), seasons: seasons.clone(), phase: 0 };
                for fit in [fit_as_given, fit_centred] {
                    let f = fit(&y, m, &s, FitOptions::default()).unwrap();
                    assert!(f.diagnostics.reasons.contains(&FitReason::Unidentified), "{season:?} {scale}");
                }
            }
        }
    }
    #[test]
    fn finish_measures_errors_against_the_scale_it_is_given() {
        // Zero initial level: every error before the last equals its observation.
        let m = Model { trend: Trend::None, seasonal_period: None };
        let s = State { level: 0., trend: None, seasons: vec![], phase: 0 };
        let y = [0., 2e-14, 0., 5.];
        let z = [0.5; 4];
        // 2e-14 is below 8 * 4 * EPSILON * 5 = 3.6e-14 and above 8 * 4 * EPSILON = 7.1e-15.
        for (scale, unidentified) in [(5., true), (1., false)] {
            let cost = Objective::new(&y, m, &s).unwrap().evaluate(z).unwrap();
            let solution = Solution { point: Point { z, cost }, termination: Termination::Converged, evaluations: 10 };
            let f = finish(&y, m, &s, solution, scale).unwrap();
            assert_eq!(f.diagnostics.reasons.contains(&FitReason::Unidentified), unidentified);
        }
    }
}

#[cfg(test)]
mod scale_repair_tests {
    use super::*;
    use num_bigint::BigInt;
    use num_traits::{ToPrimitive, Zero};

    fn level_only() -> Model {
        Model {
            trend: Trend::None,
            seasonal_period: None,
        }
    }
    fn fit_of(y: &[f64], level: f64) -> Fit {
        let s = State {
            level,
            trend: None,
            seasons: vec![],
            phase: 0,
        };
        fit_as_given(y, level_only(), &s, FitOptions::default()).unwrap()
    }
    const WEEKLY: [f64; 16] = [
        120., 135., 128., 142., 150., 138., 160., 155., 149., 170., 165., 172., 168., 181., 175.,
        190.,
    ];

    #[test]
    fn the_centred_fit_needs_a_gain_above_the_margin() {
        // n = 64, l = -256: margin 4 * 64 * eps * 256 = 2^-36 exactly.
        let margin = 2f64.powi(-36);
        assert!(!centred_wins(-256., -256. + margin, 64));
        assert!(centred_wins(-256., (-256. + margin).next_up(), 64));
        assert!(!centred_wins(-256., -256., 64));
        assert!(!centred_wins(-256., -256. - margin, 64));
        // A positive log likelihood uses its magnitude.
        assert!(!centred_wins(256., 256. + margin, 64));
        assert!(centred_wins(256., (256. + margin).next_up(), 64));
    }
    #[test]
    fn the_margin_has_a_floor_of_n_where_the_log_likelihood_is_small() {
        // n = 64, l = -10: max(|l|, n) = 64, margin 4 * 64 * eps * 64 = 2^-38.
        let floor = 2f64.powi(-38);
        assert!(!centred_wins(-10., -10. + floor, 64));
        assert!(centred_wins(-10., (-10. + floor).next_up(), 64));
        // Without the floor the margin would be 4 * 64 * eps * 10 = 5.7e-13.
        assert!(!centred_wins(-10., -10. + floor / 2., 64));
        assert!(!centred_wins(0., floor, 64));
        assert!(centred_wins(0., floor.next_up(), 64));
    }
    #[test]
    fn rounding_sized_gains_keep_the_fit_as_given() {
        // An intermittent history at +1e6 (64 periods): the centred fit gains 2.9e-12.
        assert!(!centred_wins(-258.81629176848367, -258.81629176848077, 64));
        // Two ordinary fits whose centred gains are 2.3e-13 and 1.4e-14.
        assert!(!centred_wins(-569.3639542733855, -569.3639542733853, 392));
        assert!(!centred_wins(-84.31711680195109, -84.31711680195107, 96));
    }
    #[test]
    fn work_admission_counts_both_fits_and_admits_what_one_fit_admitted() {
        let one_fit = |n: usize, k: usize, b: usize| {
            (4..=MAX_EVALUATIONS).contains(&b)
                && n.checked_mul(b + 1 + 4 * k)
                    .is_some_and(|w| w <= MAX_WORK / 2)
        };
        for k in 1..=4 {
            for b in [0, 3, 4, 5, 100, 4000, 20_000, 20_001, usize::MAX] {
                let limit = (MAX_WORK / 2) / (b.saturating_add(1 + 4 * k)).max(1);
                for n in [
                    1,
                    2,
                    1000,
                    limit.saturating_sub(1),
                    limit,
                    limit + 1,
                    limit + 2,
                    usize::MAX / 2,
                    usize::MAX,
                ] {
                    assert_eq!(admitted(n, k, b), one_fit(n, k, b), "{n} {k} {b}");
                }
            }
        }
        // One level coefficient, the default budget: 49,937 observations are admitted
        // (two fits of 49,937 * 4,005 visits each), 49,938 are not.
        assert!(admitted(49_937, 1, 4000));
        assert!(!admitted(49_938, 1, 4000));
    }
    #[test]
    fn the_power_of_two_is_the_largest_at_or_below_the_radius() {
        for (radius, s) in [
            (70., 64.),
            (64., 64.),
            (1., 1.),
            (1.5, 1.),
            (0.75, 0.5),
            (f64::MAX, 2f64.powi(1023)),
        ] {
            assert_eq!(power_of_two_scale(radius), s);
        }
        assert_eq!(
            power_of_two_scale(f64::MIN_POSITIVE / 8.),
            f64::MIN_POSITIVE
        );
        assert_eq!(power_of_two_scale(f64::MIN_POSITIVE), f64::MIN_POSITIVE);
    }
    #[test]
    fn the_larger_likelihood_beyond_the_margin_is_chosen_and_errors_fall_back() {
        let a = fit_of(&WEEKLY, 120.);
        let ll = a.result.log_likelihood.unwrap();
        let mut c = a.clone();
        c.diagnostics.evaluations = 1;
        c.result.log_likelihood = Some(ll + 1e-6);
        assert_eq!(
            choose(Ok(a.clone()), Ok(c.clone()), 16)
                .unwrap()
                .diagnostics
                .evaluations,
            1
        );
        c.result.log_likelihood = Some(ll + 1e-14);
        assert_eq!(
            choose(Ok(a.clone()), Ok(c.clone()), 16)
                .unwrap()
                .diagnostics
                .evaluations,
            a.diagnostics.evaluations
        );
        assert_eq!(
            choose(Err(input("first")), Ok(c.clone()), 16)
                .unwrap()
                .diagnostics
                .evaluations,
            1
        );
        assert_eq!(
            choose(Ok(a.clone()), Err(input("second")), 16)
                .unwrap()
                .diagnostics
                .evaluations,
            a.diagnostics.evaluations
        );
        assert_eq!(
            choose(Err(input("first")), Err(input("second")), 16)
                .unwrap_err()
                .to_string(),
            "first"
        );
        // A fit without a log likelihood never wins over one with it.
        let mut none = a.clone();
        none.result.log_likelihood = None;
        none.diagnostics.evaluations = 2;
        let chosen = |x: &Fit, y: &Fit| {
            choose(Ok(x.clone()), Ok(y.clone()), 16)
                .unwrap()
                .diagnostics
                .evaluations
        };
        assert_eq!(chosen(&none, &c), 1);
        assert_eq!(chosen(&c, &none), 1);
        assert_eq!(chosen(&none, &none), 2);
    }

    // The centred fit is the fit of the centred, power-of-two scaled series,
    // converted: differences exactly, locations with one rounding.
    #[test]
    fn every_field_of_the_centred_fit_comes_back_to_the_callers_units() {
        let shift = 1e6;
        let trend_model = Model {
            trend: Trend::DampedAdditive,
            seasonal_period: Some(4),
        };
        let cases = [
            (
                level_only(),
                WEEKLY.iter().map(|v| v + shift).collect::<Vec<_>>(),
                State {
                    level: 120. + shift,
                    trend: None,
                    seasons: vec![],
                    phase: 0,
                },
            ),
            (
                trend_model,
                WEEKLY.iter().map(|v| v + shift).collect::<Vec<_>>(),
                State {
                    level: 120. + shift,
                    trend: Some(4.5),
                    seasons: vec![3., -1., -2.5, 0.5],
                    phase: 1,
                },
            ),
        ];
        for (m, y, s) in cases {
            let centre = s.level;
            let centred: Vec<f64> = y.iter().map(|v| v - centre).collect();
            let radius = centred
                .iter()
                .chain(s.trend.iter())
                .chain(&s.seasons)
                .map(|v| v.abs())
                .fold(0., f64::max);
            let k = power_of_two_scale(radius);
            assert_eq!(k, 64.);
            let inner_y: Vec<f64> = centred.iter().map(|v| v / k).collect();
            let inner_s = State {
                level: 0.,
                trend: s.trend.map(|t| t / k),
                seasons: s.seasons.iter().map(|v| v / k).collect(),
                phase: s.phase,
            };
            let inner = fit_as_given(&inner_y, m, &inner_s, FitOptions::default()).unwrap();
            let outer = fit_centred(&y, m, &s, FitOptions::default()).unwrap();
            let (a, b) = (&inner.result, &outer.result);
            assert_eq!(a.parameters, b.parameters);
            for (u, v) in a.residuals.iter().zip(&b.residuals) {
                assert_eq!(u * k, *v);
            }
            for (u, v) in a.fitted.iter().zip(&b.fitted) {
                assert_eq!(centre + k * u, *v);
            }
            for (u, v) in a.updates.iter().zip(&b.updates) {
                assert_eq!(centre + k * u.level, v.level);
                assert_eq!(u.trend.map(|t| t * k), v.trend);
                assert_eq!(u.season.map(|t| t * k), v.season);
                assert_eq!(u.phase, v.phase);
            }
            assert_eq!(centre + k * a.final_state.level, b.final_state.level);
            assert_eq!(a.final_state.trend.map(|t| t * k), b.final_state.trend);
            let seasons: Vec<f64> = a.final_state.seasons.iter().map(|v| v * k).collect();
            assert_eq!(seasons, b.final_state.seasons);
            assert_eq!(a.final_state.phase, b.final_state.phase);
            // The sum of squares and variance scale exactly by k^2.
            assert_eq!(a.sse * k * k, b.sse);
            assert_eq!(a.variance * k * k, b.variance);
            let (variance, ll) = likelihood(b.sse, y.len()).unwrap();
            assert_eq!(b.variance, variance);
            assert_eq!(b.log_likelihood, ll);
            // Dimensionless diagnostics are those of the centred fit.
            let (d, e) = (&inner.diagnostics, &outer.diagnostics);
            assert_eq!(d.termination, e.termination);
            assert_eq!(d.evaluations, e.evaluations);
            assert_eq!(d.coordinates, e.coordinates);
            assert_eq!(d.finite_objective, e.finite_objective);
            assert_eq!(d.bound_limited, e.bound_limited);
            assert_eq!(d.score, e.score);
            assert_eq!(d.reasons, e.reasons);
            assert_eq!(
                e.mean_negative_log_likelihood,
                -ll.unwrap() / y.len() as f64
            );
        }
    }

    // A history flat to within rounding in the caller's units, far from zero: the
    // earlier errors (multiples of 2^-32, the spacing near 2^20) are below the
    // caller-unit tolerance 8 * n * eps * 2^20, but far above the tolerance of the
    // centred units, whose scale is about 5. The flat-history test is made in the
    // caller's units.
    #[test]
    fn the_flat_history_test_of_the_centred_fit_uses_the_callers_scale() {
        let c = 2f64.powi(20);
        let u = 2f64.powi(-32);
        let mut y: Vec<f64> = (0..11)
            .map(|i| c + [0., 1., -1., 2., 0., -2., 1., 0., -1., 1., 0.][i] * u)
            .collect();
        y.push(c + 5.);
        let s = State {
            level: c,
            trend: None,
            seasons: vec![],
            phase: 0,
        };
        let outer = fit_centred(&y, level_only(), &s, FitOptions::default()).unwrap();
        assert!(
            outer.diagnostics.reasons.contains(&FitReason::Unidentified),
            "{:?}",
            outer.diagnostics
        );
        let tolerance = flat_tolerance(y.len(), c + 5.);
        let (last, before) = outer.result.residuals.split_last().unwrap();
        assert!(before.iter().all(|e| e.abs() <= tolerance) && last.abs() > tolerance);
        // In the centred units alone the same errors are not rounding.
        let centred: Vec<f64> = y.iter().map(|v| (v - c) / 4.).collect();
        let inner = fit_as_given(
            &centred,
            level_only(),
            &State {
                level: 0.,
                trend: None,
                seasons: vec![],
                phase: 0,
            },
            FitOptions::default(),
        )
        .unwrap();
        assert!(!inner.diagnostics.reasons.contains(&FitReason::Unidentified));
        let f = fit_smoothing(&y, level_only(), &s, FitOptions::default()).unwrap();
        assert!(f.diagnostics.reasons.contains(&FitReason::Unidentified));
    }

    // The reverse: flat within the tolerance of the centred units (whose scale,
    // in caller units, is 2 here) but not within the caller-unit tolerance
    // (scale 1). The first error is 144 eps, above 8 * 12 * eps * 1 = 96 eps.
    #[test]
    fn a_reason_found_only_in_the_centred_units_is_dropped() {
        let delta = 144. * f64::EPSILON;
        let mut y = vec![-1. + delta; 11];
        y.push(1.);
        let s = State {
            level: -1.,
            trend: None,
            seasons: vec![],
            phase: 0,
        };
        let centred: Vec<f64> = y.iter().map(|v| (v + 1.) / 2.).collect();
        let zero = State {
            level: 0.,
            trend: None,
            seasons: vec![],
            phase: 0,
        };
        let inner = fit_as_given(&centred, level_only(), &zero, FitOptions::default()).unwrap();
        assert!(inner.diagnostics.reasons.contains(&FitReason::Unidentified));
        let outer = fit_centred(&y, level_only(), &s, FitOptions::default()).unwrap();
        assert_eq!(outer.result.residuals[0], delta);
        assert!(
            !outer.diagnostics.reasons.contains(&FitReason::Unidentified),
            "{:?}",
            outer.diagnostics
        );
    }

    // The caller's scale, not the caller's scale divided by s, sizes the flat
    // test of the centred fit. A last jump of 1,000 on 2^20 gives s = 512; the
    // earlier errors are multiples of 2^-32, the spacing near 2^20, so they lie
    // above the tolerance at scale / 512 and below the one at the caller's scale.
    #[test]
    fn the_flat_history_test_of_the_centred_fit_does_not_divide_the_scale_by_s() {
        let c = 2f64.powi(20);
        let u = 2f64.powi(-32);
        let mut y: Vec<f64> = [0., 1., -1., 2., 0., -2., 1., 0., -1., 1., 0.]
            .iter()
            .map(|k| c + k * u)
            .collect();
        y.push(c + 1000.);
        let s = State {
            level: c,
            trend: None,
            seasons: vec![],
            phase: 0,
        };
        let scale = magnitude(&y, &s);
        assert_eq!(scale, c + 1000.);
        assert_eq!(power_of_two_scale(1000.), 512.);
        let outer = fit_centred(&y, level_only(), &s, FitOptions::default()).unwrap();
        let (last, before) = outer.result.residuals.split_last().unwrap();
        let largest = before.iter().fold(0., |m: f64, e| m.max(e.abs()));
        assert!(
            largest > flat_tolerance(y.len(), scale / 512.)
                && largest <= flat_tolerance(y.len(), scale)
                && last.abs() > flat_tolerance(y.len(), scale),
            "{largest} {last}"
        );
        assert!(
            outer.diagnostics.reasons.contains(&FitReason::Unidentified),
            "{:?}",
            outer.diagnostics
        );
    }

    // The documented limit of comparing reported values. Weekly sales of 119 to
    // 177 on top of one billion, with a trend: the fit as given rounds at the
    // size of the offset, fails its objective check and reports a log likelihood
    // above the centred fit's, although exactly the centred coefficients give the
    // smaller sum of squares. The refused fit as given is kept.
    #[test]
    fn a_higher_reported_value_keeps_the_refused_fit_as_given() {
        let m = Model {
            trend: Trend::Additive,
            seasonal_period: None,
        };
        let y: Vec<f64> = [
            119., 126., 123., 128., 127., 127., 126., 127., 141., 144., 129., 144., 152., 152.,
            132., 162., 150., 153., 153., 151., 167., 160., 155., 175., 177., 176.,
        ]
        .iter()
        .map(|v| v + 1e9)
        .collect();
        let s = State {
            level: 1e9 + 124.,
            trend: Some(0.6875),
            seasons: vec![],
            phase: 0,
        };
        let n = y.len();
        let a = fit_as_given(&y, m, &s, FitOptions::default()).unwrap();
        let c = fit_centred(&y, m, &s, FitOptions::default()).unwrap();
        let (la, lc) = (
            a.result.log_likelihood.unwrap(),
            c.result.log_likelihood.unwrap(),
        );
        assert!(la > lc, "{la} {lc}");
        assert_eq!(a.diagnostics.reasons, vec![FitReason::InvalidObjective]);
        assert!(c.diagnostics.successful(), "{:?}", c.diagnostics);
        let sa = exact_sse(&y, a.parameters(), &s);
        let sc = exact_sse(&y, c.parameters(), &s);
        assert!(sa.add(&sc.neg()).to_f64() > 0.);
        let chosen = choose(Ok(a), Ok(c), n).unwrap();
        assert_eq!(chosen.result.log_likelihood, Some(la));
        assert!(chosen.forecast(1).is_err());
    }

    // -----------------------------------------------------------------------
    // The sample behind the margin. Exact binary arithmetic: m * 2^e.
    #[derive(Clone)]
    struct Dyadic {
        m: BigInt,
        e: i64,
    }
    impl Dyadic {
        fn of(x: f64) -> Self {
            if x == 0. {
                return Dyadic {
                    m: BigInt::zero(),
                    e: 0,
                };
            }
            let bits = x.to_bits();
            let exponent = ((bits >> 52) & 0x7ff) as i64;
            let fraction = bits & ((1 << 52) - 1);
            let (mantissa, e) = if exponent == 0 {
                (fraction, -1074)
            } else {
                (fraction | (1 << 52), exponent - 1075)
            };
            let m = BigInt::from(mantissa);
            Dyadic {
                m: if x < 0. { -m } else { m },
                e,
            }
        }
        fn add(&self, o: &Self) -> Self {
            let e = self.e.min(o.e);
            Dyadic {
                m: (&self.m << (self.e - e) as usize) + (&o.m << (o.e - e) as usize),
                e,
            }
        }
        fn neg(&self) -> Self {
            Dyadic {
                m: -&self.m,
                e: self.e,
            }
        }
        fn mul(&self, o: &Self) -> Self {
            Dyadic {
                m: &self.m * &o.m,
                e: self.e + o.e,
            }
        }
        fn to_f64(&self) -> f64 {
            if self.m.is_zero() {
                return 0.;
            }
            let shift = (self.m.bits() as i64 - 64).max(0);
            (&self.m >> shift as usize).to_f64().unwrap() * 2f64.powi((self.e + shift) as i32)
        }
    }
    // The sum of squared errors of the recursion at fixed coefficients, exactly.
    fn exact_sse(y: &[f64], p: Parameters, s: &State) -> Dyadic {
        let d = Dyadic::of;
        let (alpha, phi) = (d(p.alpha), d(p.phi.unwrap_or(1.)));
        let (beta, gamma) = (p.beta.map(d), p.gamma.map(d));
        let mut level = d(s.level);
        let mut trend = d(s.trend.unwrap_or(0.));
        let mut seasons: Vec<Dyadic> = s.seasons.iter().map(|v| d(*v)).collect();
        let mut phase = s.phase;
        let mut sse = d(0.);
        for &v in y {
            let b = phi.mul(&trend);
            let base = level.add(&b);
            let season = seasons.get(phase).cloned().unwrap_or(d(0.));
            let e = d(v).add(&base.add(&season).neg());
            sse = sse.add(&e.mul(&e));
            level = base.add(&alpha.mul(&e));
            if let Some(beta) = &beta {
                trend = b.add(&beta.mul(&e));
            }
            if let Some(gamma) = &gamma {
                seasons[phase] = season.add(&gamma.mul(&e));
                phase = (phase + 1) % seasons.len();
            }
        }
        sse
    }
    struct Stream(u64);
    impl Stream {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn below(&mut self, k: u64) -> u64 {
            self.next() % k
        }
        // A multiple of 1/256 in [-4, 4).
        fn noise(&mut self) -> f64 {
            (self.below(2048) as f64 - 1024.) / 256.
        }
    }
    // A synthetic ordinary history and its initial states, computed in binary64
    // the way a caller would: the first cycle's mean, the change of the cycle
    // means and the first cycle's deviations.
    fn ordinary_history(id: u64) -> (Vec<f64>, usize, State) {
        let mut r = Stream(0x5eed_0000 + id);
        let family = id % 6;
        let period = if family == 3 { 12 } else { 4 };
        let n = [16usize, 24, 36, 52][r.below(4) as usize].max(2 * period);
        let base = [0., 12., 100., 250., 1000.][r.below(5) as usize];
        let slope = (r.below(9) as f64 - 4.) / 8.;
        let shape: Vec<f64> = (0..period).map(|_| r.noise() * 2.).collect();
        let mut y = Vec::with_capacity(n);
        let mut price = 19.99 + r.below(50) as f64;
        for t in 0..n {
            let tt = t as f64;
            y.push(match family {
                0 => base + r.noise(),
                1 => base + slope * tt + r.noise(),
                2 => base + shape[t % period] + r.noise(),
                3 => base + slope * tt + shape[t % period] + r.noise(),
                4 => {
                    if r.below(3) == 0 {
                        (1 + r.below(12)) as f64
                    } else {
                        0.
                    }
                }
                _ => {
                    if r.below(8) == 0 {
                        price += (r.below(41) as f64 - 20.) / 100.;
                    }
                    price
                }
            });
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let first = mean(&y[..period]);
        let second = mean(&y[period..2 * period]);
        let s = State {
            level: first,
            trend: Some((second - first) / period as f64),
            seasons: y[..period].iter().map(|v| v - first).collect(),
            phase: 0,
        };
        (y, period, s)
    }
    fn form(m: Model, s: &State) -> State {
        State {
            level: s.level,
            trend: m.has_trend().then(|| s.trend.unwrap()),
            seasons: if m.seasonal_period.is_some() {
                s.seasons.clone()
            } else {
                vec![]
            },
            phase: 0,
        }
    }

    // Run with `cargo test --release --lib -- --ignored --nocapture centred_margin_sample`.
    // For 600 synthetic ordinary histories in all six forms, as given and shifted
    // by one million, both fits are made. Where both answer, the true gain of the
    // centred fit, (n/2) ln(SSE_as_given / SSE_centred), is formed from the exact
    // sums of squares at the two fits' coefficients, and each reported log
    // likelihood is compared with the one its exact sum of squares gives. Errors
    // are counted in units of n eps max(|l_as_given|, n), the margin being 4 units.
    // It also counts the fits where the fit as given is refused and the centred
    // fit qualifies, and how many of those return a qualified fit.
    #[test]
    #[ignore = "measures the sample behind the margin; run optimized explicitly"]
    fn centred_margin_sample() {
        #[derive(Default, Debug)]
        struct Count {
            fits: usize,
            both: usize,
            gain_error: f64,
            as_given_error: f64,
            centred_error: f64,
            chosen: usize,
            same_coefficients: usize,
            lower: usize,
            lowest: f64,
            replaced: usize,
            refused_centred_qualified: usize,
            recovered: usize,
            lost: usize,
        }
        let mut count = [Count::default(), Count::default()];
        for id in 0..600 {
            let (y0, period, s0) = ordinary_history(id);
            for trend in [Trend::None, Trend::Additive, Trend::DampedAdditive] {
                for seasonal in [None, Some(period)] {
                    let m = Model {
                        trend,
                        seasonal_period: seasonal,
                    };
                    for (i, shift) in [0., 1e6].into_iter().enumerate() {
                        let c = &mut count[i];
                        let y: Vec<f64> = y0.iter().map(|v| v + shift).collect();
                        let mut s = form(m, &s0);
                        s.level += shift;
                        let n = y.len();
                        let a = fit_as_given(&y, m, &s, FitOptions::default());
                        let b = fit_centred(&y, m, &s, FitOptions::default());
                        let qualified = |f: &Result<Fit, Error>| {
                            f.as_ref().is_ok_and(|f| f.forecast(1).is_ok())
                        };
                        let ll = |f: &Result<Fit, Error>| {
                            f.as_ref().ok().and_then(|f| f.result.log_likelihood)
                        };
                        let (a_qualified, la) = (qualified(&a), ll(&a));
                        c.fits += 1;
                        c.refused_centred_qualified += usize::from(!a_qualified && qualified(&b));
                        if let (Ok(fa), Ok(fb), Some(la), Some(lb)) = (&a, &b, la, ll(&b)) {
                            c.both += 1;
                            let unit = n as f64 * f64::EPSILON * la.abs().max(n as f64);
                            let sa = exact_sse(&y, fa.parameters(), &s);
                            let sb = exact_sse(&y, fb.parameters(), &s);
                            let gain =
                                n as f64 / 2. * (sa.add(&sb.neg()).to_f64() / sb.to_f64()).ln_1p();
                            let exact =
                                |sse: &Dyadic| likelihood(sse.to_f64(), n).unwrap().1.unwrap();
                            c.gain_error = c.gain_error.max(((lb - la) - gain).abs() / unit);
                            c.as_given_error = c.as_given_error.max((la - exact(&sa)).abs() / unit);
                            c.centred_error = c.centred_error.max((lb - exact(&sb)).abs() / unit);
                            if centred_wins(la, lb, n) {
                                c.chosen += 1;
                                if fa.parameters() == fb.parameters() {
                                    c.same_coefficients += 1;
                                } else if gain < 0. {
                                    c.lower += 1;
                                    c.lowest = c.lowest.min(gain / unit);
                                    assert!(
                                        fa.forecast(1).is_err() && fb.forecast(1).is_err(),
                                        "{id} {m:?} {shift}"
                                    );
                                }
                            }
                        }
                        let chosen = choose(a, b, n);
                        let chosen_qualified = qualified(&chosen);
                        c.lost += usize::from(a_qualified && !chosen_qualified);
                        c.recovered += usize::from(!a_qualified && chosen_qualified);
                        c.replaced +=
                            usize::from(a_qualified && chosen_qualified && la != ll(&chosen));
                    }
                }
            }
        }
        for (shift, c) in ["as given", "shifted by 1e6"].iter().zip(&count) {
            eprintln!("{shift}: {c:?}");
        }
        // The centred fit reports its log likelihood to within one unit, so a
        // selection means a true centred value above the as-given report by more
        // than three units. As given, every selection is truly higher.
        assert!(count.iter().all(|c| c.centred_error <= 1.), "{count:?}");
        assert_eq!(count[0].lower, 0);
        // Far from zero, the as-given report can be too low by more than that; a
        // selection that is not truly higher then only occurs between two
        // refused fits, and by less than the margin.
        assert!(count[1].lowest >= -4., "{:?}", count[1]);
        assert_eq!((count[0].lost, count[1].lost), (0, 0));
    }
}

#[cfg(test)]
mod stability_tests {
    use super::stability_exact::{exact_inside, keys};
    use super::*;

    fn aaa(period: usize) -> Model {
        Model { trend: Trend::Additive, seasonal_period: Some(period) }
    }
    fn aada(period: usize) -> Model {
        Model { trend: Trend::DampedAdditive, seasonal_period: Some(period) }
    }

    #[test]
    fn no_key_outside_the_region_is_called_inside() {
        for key in keys() {
            let (a, b, g, p) = key.coefficients();
            let decided = stability::decays(a, b, g, p, key.period);
            assert!(!decided || key.inside, "{}", key.name);
        }
    }

    #[test]
    fn keys_with_a_margin_are_proven_inside() {
        // Every inside key except those one double from the boundary has room
        // for the rounding of the test.
        let mut proven = 0;
        for key in keys().into_iter().filter(|k| k.inside && !k.name.starts_with("edge-in") && !k.name.starts_with("control")) {
            let (a, b, g, p) = key.coefficients();
            assert!(stability::decays(a, b, g, p, key.period), "{}", key.name);
            proven += 1;
        }
        assert_eq!(proven, 48);
    }

    #[test]
    fn points_on_and_just_outside_the_circle_are_outside() {
        // a = b = g = 1/2, phi = 1, period 5: P has the factor z^2 - z + 1.
        assert!(!stability::decays(0.5, 0.5, 0.5, 1., 5));
        assert!(!stability::decays(0.5f64.next_up(), 0.5, 0.5, 1., 5));
        assert!(!stability::decays(0.5, 0.5, 0.5, 1., 11));
        for key in keys().into_iter().filter(|k| k.name.starts_with("edge-out")) {
            let (a, b, g, p) = key.coefficients();
            assert!(!key.inside && !stability::decays(a, b, g, p, key.period), "{}", key.name);
        }
    }

    #[test]
    fn the_test_agrees_with_exact_arithmetic_on_a_sample() {
        // Deterministic points across the fitter's domain; none lies within
        // reach of the test's rounding of the boundary.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut inside, mut outside) = (0, 0);
        for i in 0..400 {
            let period = [2, 3, 4, 5, 7, 12, 13, 24, 52][i % 9];
            let z = [unit(), unit(), unit(), unit()];
            let m = if i % 2 == 0 { aaa(period) } else { aada(period) };
            let p = decode(z, m);
            let expected = exact_inside(p.alpha, p.beta.unwrap(), p.gamma.unwrap(), p.damping(), period);
            assert_eq!(decays_at(p, m), expected, "{p:?} at period {period}");
            if expected { inside += 1 } else { outside += 1 }
        }
        assert!(inside > 100 && outside > 100, "{inside} inside, {outside} outside");
    }

    #[test]
    fn inputs_outside_the_valid_domain_are_never_inside() {
        let ok = (0.3, 0.05, 0.2, 0.9);
        assert!(stability::decays(ok.0, ok.1, ok.2, ok.3, 4));
        for (a, b, g, p) in [
            (0., 0.05, 0.2, 0.9),
            (0.3, 0., 0.2, 0.9),
            (0.3, 0.05, 0., 0.9),
            (0.3, 0.05, 0.2, 0.),
            (0.3, 0.05, 0.2, 1f64.next_up()),
            (-0.3, 0.05, 0.2, 0.9),
            (f64::NAN, 0.05, 0.2, 0.9),
            (0.3, f64::NAN, 0.2, 0.9),
            (0.3, 0.05, f64::INFINITY, 0.9),
            (0.3, 0.05, 0.2, f64::NAN),
        ] {
            assert!(!stability::decays(a, b, g, p, 4), "{a} {b} {g} {p}");
        }
        assert!(!stability::decays(ok.0, ok.1, ok.2, ok.3, 1));
        assert!(!stability::decays(ok.0, ok.1, ok.2, ok.3, 0));
        // Period 2, the smallest, has no repeated middle coefficient.
        assert!(stability::decays(ok.0, ok.1, ok.2, ok.3, 2));
    }

    #[test]
    fn huge_coefficients_decide_nothing() {
        // Outside the fitter's domain, but finite: the intervals overflow and
        // the test must not call the point inside.
        assert!(!stability::decays(1e300, 1e300, 1e300, 1., 3));
        assert!(!stability::decays(1e-300, 1e-300, 1e-300, 1., 3));
    }

    #[test]
    fn the_corner_of_smallest_gains_is_inside_at_admitted_periods() {
        let periods = (2..=200).chain((201..MAX_PERIOD).step_by(997)).chain([MAX_PERIOD]);
        for period in periods {
            for m in [aaa(period), aada(period)] {
                assert!(decays_at(decode([0.; 4], m), m), "{m:?}");
            }
        }
    }

    // The point at fraction s of the segment from `anchor` to `start`, as the
    // start repair forms it.
    fn along(anchor: [f64; 4], start: [f64; 4], s: f64) -> [f64; 4] {
        std::array::from_fn(|i| anchor[i] + s * (start[i] - anchor[i]))
    }

    #[test]
    fn an_outside_start_moves_halfway_to_the_inside_point_nearest_it() {
        let width = 2f64.powi(-(START_BISECTIONS as i32));
        for period in [7, 12, 52, 168, 365] {
            for m in [aaa(period), aada(period)] {
                let inside = |z: [f64; 4]| decays_at(decode(z, m), m);
                for start in STARTS {
                    let z = inside_start(start, m).expect("an inside start");
                    assert!(inside(z), "{m:?} {start:?}");
                    if period >= 52 && m.trend == Trend::Additive {
                        assert!(!inside(start), "every start is outside for AAA at period {period}");
                    }
                    if inside(start) {
                        assert_eq!(z, start);
                        continue;
                    }
                    // The anchor is the start with its trend coordinate at 0; only
                    // that coordinate moves.
                    let anchor = [start[0], 0., start[2], start[3]];
                    assert!(inside(anchor), "{m:?} {start:?}");
                    assert_eq!([z[0], z[2], z[3]], [start[0], start[2], start[3]]);
                    // lo is the bisection's last inside fraction, a multiple of
                    // the width: proven inside, while lo plus the width is not.
                    let lo = (2. * z[1] / start[1] / width).round() * width;
                    assert!(lo > 0. && lo < 1., "{m:?} {start:?}: {lo}");
                    assert!(inside(along(anchor, start, lo)), "{m:?} {start:?}");
                    assert!(!inside(along(anchor, start, lo + width)), "{m:?} {start:?}");
                    // The start is the point halfway from the anchor to lo.
                    assert_eq!(z, along(anchor, start, 0.5 * lo), "{m:?} {start:?}");
                }
            }
        }
    }

    #[test]
    fn the_repaired_starts_stay_apart() {
        // Up to period 500 every start's trend-only anchor is proven inside, so
        // each repaired start keeps its own alpha and gamma coordinates (and phi
        // for AAdA), and no two of the four come closer than the starts do in
        // those coordinates. At longer periods an AAA start whose anchor is not
        // proven inside falls back to the smaller gains; the four starts stay
        // distinct and proven inside.
        for period in [7, 12, 52, 168, 365, 500, 1000, MAX_PERIOD] {
            for m in [aaa(period), aada(period)] {
                let starts: Vec<[f64; 4]> = STARTS.iter().map(|&s| inside_start(s, m).unwrap()).collect();
                for (i, a) in starts.iter().enumerate() {
                    assert!(decays_at(decode(*a, m), m));
                    for b in &starts[i + 1..] {
                        let apart = (0..m.dimensions()).map(|j| (a[j] - b[j]).abs()).fold(0., f64::max);
                        let least = if period <= 500 { 0.15 } else { 0. };
                        assert!(apart > least, "{m:?}: {a:?} and {b:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_start_never_proven_inside_is_dropped_without_evaluations() {
        // No admitted period reaches this: the corner is inside at every one.
        // Period 1 is never admitted, and the test calls nothing inside there.
        let m = aaa(1);
        for start in STARTS {
            assert_eq!(inside_start(start, m), None);
        }
        let s = State { level: 0., trend: Some(0.), seasons: vec![0.], phase: 0 };
        let y = [1., 2., 1., 3., 2., 4.];
        let solution = solve(&mut Objective::new(&y, m, &s).unwrap(), 100);
        assert_eq!(solution.evaluations, 0);
        assert!(solution.point.cost.is_infinite());
        assert!(finish(&y, m, &s, solution, 4.).is_err());
    }

    // Daily counts of 100 with 110 every 24 days: the search ends at the smallest alpha, and the cost falls from there.
    #[test]
    fn a_search_that_leaves_a_limit_and_runs_out_says_so() {
        let y: Vec<f64> = (0..365).map(|t| if t % 24 == 0 { 110. } else { 100. }).collect();
        let m = Model { trend: Trend::Additive, seasonal_period: None };
        let s = State { level: 100., trend: Some(0.), seasons: vec![], phase: 0 };
        let end = Diagnostics {
            termination: Termination::Converged,
            evaluations: 100,
            coordinates: vec![0., 0.373_789_344_904_819_3],
            mean_negative_log_likelihood: 0.,
            finite_objective: true,
            bound_limited: vec![true, false],
            score: None,
            reasons: vec![FitReason::BoundLimited],
        };
        for (limit, termination) in [(3, Termination::WorkLimit), (1_000, Termination::Converged)] {
            let fit = as_given_from(&y, m, &s, FitOptions { max_evaluations: limit }, Some(&end)).unwrap();
            assert_eq!(fit.diagnostics.termination, termination);
            assert!(fit.diagnostics.evaluations <= 100 + limit);
            let unfinished = fit.diagnostics.reasons.first() == Some(&FitReason::WorkLimit);
            assert_eq!(unfinished, limit == 3);
            assert!(!fit.diagnostics.reasons.contains(&FitReason::BoundLimited) || unfinished);
        }
    }

    #[test]
    fn the_four_other_forms_never_run_the_test() {
        for (trend, season) in [(Trend::None, None), (Trend::Additive, None), (Trend::DampedAdditive, None), (Trend::None, Some(52))] {
            let m = Model { trend, seasonal_period: season };
            assert!(!stability_tested(m));
            for start in STARTS {
                assert_eq!(inside_start(start, m), Some(start));
                assert!(decays_at(decode(start, m), m));
            }
        }
        assert!(stability_tested(aaa(4)) && stability_tested(aada(4)));
    }

    #[test]
    fn an_outside_point_has_no_finite_cost() {
        let m = aaa(52);
        let s = State { level: 0., trend: Some(0.), seasons: vec![0.; 52], phase: 0 };
        let y: Vec<f64> = (0..104).map(|t| ((t * 7) % 11) as f64).collect();
        let mut objective = Objective::new(&y, m, &s).unwrap();
        let outside = STARTS[1];
        assert!(!exact_inside_at(outside, m));
        assert_eq!(objective.evaluate(outside), None);
        let inside = inside_start(outside, m).unwrap();
        assert!(objective.evaluate(inside).is_some_and(f64::is_finite));
    }

    fn exact_inside_at(z: [f64; 4], m: Model) -> bool {
        let p = decode(z, m);
        exact_inside(p.alpha, p.beta.unwrap(), p.gamma.unwrap(), p.damping(), m.seasonal_period.unwrap())
    }

    // The trend coordinate u at which AAA, period 7, alpha coordinate 0.7 and
    // gamma coordinate 0.3 crosses the boundary, as the largest exact-inside u.
    fn boundary_u() -> f64 {
        let m = aaa(7);
        let (mut lo, mut hi) = (0.5, 0.75);
        assert!(exact_inside_at([0.7, lo, 0.3, 0.], m) && !exact_inside_at([0.7, hi, 0.3, 0.], m));
        while hi - lo > 1e-12 {
            let mid = 0.5 * (lo + hi);
            if exact_inside_at([0.7, mid, 0.3, 0.], m) { lo = mid } else { hi = mid }
        }
        lo
    }

    #[test]
    fn a_fit_within_the_score_step_of_the_boundary_is_stability_limited() {
        let m = aaa(7);
        let s = State { level: 10., trend: Some(0.), seasons: vec![1., -1., 0., 2., -2., 0.5, -0.5], phase: 0 };
        let y: Vec<f64> = (0..70).map(|t| 10. + ((t * 5) % 7) as f64 - 3. + ((t * 3) % 4) as f64 * 0.25).collect();
        let u = boundary_u();
        // Inside, but u + 1e-5 is outside: the score would cross the boundary.
        // Then inside with the whole score stencil, u + 1e-5 still inside.
        for (offset, limited) in [(-4e-6, true), (-9e-6, true), (-2e-5, false)] {
            let z = [0.7, u + offset, 0.3, 0.];
            assert!(exact_inside_at(z, m));
            let cost = Objective::new(&y, m, &s).unwrap().evaluate(z).unwrap();
            let solution = Solution { point: Point { z, cost }, termination: Termination::Converged, evaluations: 10 };
            let fit = finish(&y, m, &s, solution, 1.).unwrap();
            let d = &fit.diagnostics;
            assert_eq!(d.reasons.contains(&FitReason::StabilityLimited), limited, "{offset}");
            assert_eq!(d.score.is_none(), limited, "{offset}");
            if limited {
                let e = fit.forecast(0).unwrap_err();
                assert!(format!("{e:?}").contains("within the score step of the boundary"), "{e:?}");
            }
        }
    }

    #[test]
    fn every_point_of_the_score_is_checked() {
        let z = [0.3, 0.4, 0.5, 0.6];
        for k in [3, 4] {
            // The points visited are exactly those the score evaluates.
            let mut visited = Vec::new();
            assert!(all_score_points(z, k, |x| {
                visited.push(x);
                true
            }));
            let mut expected = Vec::new();
            for i in 0..k {
                for h in [SCORE_STEP, SCORE_STEP / 2.] {
                    let (mut plus, mut minus) = (z, z);
                    plus[i] += h;
                    minus[i] -= h;
                    expected.extend([plus, minus]);
                }
            }
            assert_eq!(visited, expected);
            assert_eq!(visited.len(), 4 * k);
            // Rejecting any one of them, on either side and at either step, fails.
            for reject in expected {
                assert!(!all_score_points(z, k, |x| x != reject), "{reject:?}");
            }
        }
    }

    #[test]
    fn an_outside_fitted_point_never_gives_a_forecast() {
        let m = aaa(52);
        let s = State { level: 0., trend: Some(0.), seasons: vec![0.; 52], phase: 0 };
        let y: Vec<f64> = (0..104).map(|t| ((t * 7) % 11) as f64).collect();
        let z = STARTS[1];
        assert!(!exact_inside_at(z, m));
        // The cost an unconstrained objective would give there.
        let p = decode(z, m);
        let sse = filter(&y, m, p, &s).unwrap().sse();
        let cost = 0.5 * ((2. * std::f64::consts::PI).ln() + 1. + (sse / y.len() as f64).ln());
        let solution = Solution { point: Point { z, cost }, termination: Termination::Converged, evaluations: 10 };
        let mut fit = finish(&y, m, &s, solution, 1.).unwrap();
        assert!(fit.diagnostics.reasons.contains(&FitReason::StabilityLimited));
        assert!(fit.forecast(1).is_err());
        // Even with every other diagnostic forced to pass, the forecast checks
        // the coefficients itself.
        fit.diagnostics.reasons.clear();
        fit.diagnostics.termination = Termination::Converged;
        fit.diagnostics.finite_objective = true;
        fit.diagnostics.bound_limited = vec![false; 3];
        fit.diagnostics.score = Some(vec![0.; 3]);
        assert!(fit.forecast(1).is_err());
    }

    #[test]
    fn a_flat_history_keeps_its_own_message_when_also_stability_limited() {
        let m = aaa(52);
        let s = State { level: 0., trend: Some(0.), seasons: vec![0.; 52], phase: 0 };
        let y: Vec<f64> = (0..104).map(|t| ((t * 7) % 11) as f64).collect();
        let solution = Solution { point: Point { z: STARTS[1], cost: 1. }, termination: Termination::Converged, evaluations: 10 };
        let mut fit = finish(&y, m, &s, solution, 1.).unwrap();
        let stability = fit.forecast(1).unwrap_err().to_string();
        assert!(stability.contains("within the score step of the boundary"), "{stability}");
        fit.diagnostics.reasons = vec![FitReason::StabilityLimited, FitReason::Unidentified];
        let flat = fit.forecast(1).unwrap_err().to_string();
        assert!(flat.contains("cannot determine the smoothing coefficients"), "{flat}");
    }

    #[test]
    fn a_start_is_repaired_with_thirty_bisections_and_one_more_test() {
        let (anchor, start) = ([0.8, 0., 0.4, 0.2], [0.8, 0.6, 0.4, 0.2]);
        let width = 2f64.powi(-30);
        // Nothing inside: the bisection tries 1/2, 1/4, ..., 2^-30, then the
        // anchor itself as the halfway point, and returns the anchor.
        let mut tried = Vec::new();
        let found = repaired_start(anchor, start, |z| {
            tried.push(z);
            false
        });
        assert_eq!(found, anchor);
        assert_eq!(tried.len(), 31);
        for (i, z) in tried.iter().take(30).enumerate() {
            assert_eq!(*z, along(anchor, start, 0.5f64.powi(i as i32 + 1)));
        }
        assert_eq!(tried[30], anchor);
        // Everything inside: lo reaches 1 - 2^-30 and the start is halfway there.
        let mut calls = 0;
        let found = repaired_start(anchor, start, |_| {
            calls += 1;
            true
        });
        assert_eq!(calls, 31);
        assert_eq!(found, along(anchor, start, 0.5 * (1. - width)));
        // Inside only between the fractions 0.4 and 0.6 (and at the anchor):
        // lo reaches 0.6 within the width, the halfway point 0.3 is not inside,
        // so the start is the point at lo itself.
        let fraction = |z: [f64; 4]| z[1] / start[1];
        let inside = |z: [f64; 4]| z == anchor || (0.4..=0.6).contains(&fraction(z));
        let found = repaired_start(anchor, start, inside);
        assert!(inside(found));
        assert!((fraction(found) - 0.6).abs() <= width, "{found:?}");
        assert_eq!([found[0], found[2], found[3]], [anchor[0], anchor[2], anchor[3]]);
    }

    #[test]
    fn seasonal_trend_coefficients_with_a_gain_missing_are_never_inside() {
        for m in [aaa(4), aada(4)] {
            for (beta, gamma) in [(None, Some(0.1)), (Some(0.1), None), (None, None)] {
                let p = Parameters { alpha: 0.2, beta, gamma, phi: Some(0.9) };
                assert!(!decays_at(p, m));
            }
        }
    }

    // A history simulated from AAA with large trend gains, from exact
    // operations: two years daily with a weekly season, whose likelihood is
    // largest outside the region.
    fn growing(offset: f64) -> (Vec<f64>, State) {
        let mut r: u64 = 3 * 7919 + 728 * 31 + 7;
        let mut int = |k: i64| {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((r >> 33) % (2 * k as u64 + 1)) as i64 - k
        };
        for _ in 0..3 {
            int(0);
        }
        let level = 100. + int(20) as f64;
        let trend = int(4) as f64 / 8.;
        let seasons: Vec<f64> = (0..7).map(|_| int(24) as f64 / 2.).collect();
        let (mut l, mut b, mut s) = (level, trend, seasons.clone());
        let mut y = Vec::new();
        for t in 0..728 {
            let e = int(8) as f64 / 4.;
            let base = l + b;
            y.push(offset + base + s[t % 7] + e);
            l = base + 0.75 * e;
            b += 0.5 * e;
            s[t % 7] += 0.125 * e;
        }
        (y, State { level: offset + level, trend: Some(trend), seasons, phase: 0 })
    }

    #[test]
    fn both_fits_stop_inside_and_qualify_only_inside() {
        for offset in [0., 1e6] {
            let (y, s) = growing(offset);
            for m in [aaa(7), aada(7)] {
                let fits = [
                    fit_as_given(&y, m, &s, FitOptions::default()).unwrap(),
                    fit_centred(&y, m, &s, FitOptions::default()).unwrap(),
                ];
                for (name, fit) in ["as given", "centred"].iter().zip(&fits) {
                    let p = fit.result.parameters;
                    let (beta, gamma) = (p.beta.unwrap(), p.gamma.unwrap());
                    assert!(exact_inside(p.alpha, beta, gamma, p.phi.unwrap_or(1.), 7), "{name} {offset}");
                    let z: [f64; 4] = std::array::from_fn(|i| fit.diagnostics.coordinates.get(i).copied().unwrap_or(0.));
                    let limited = !all_score_points(z, m.dimensions(), |x| decays_at(decode(x, m), m));
                    assert_eq!(fit.diagnostics.reasons.contains(&FitReason::StabilityLimited), limited, "{name} {offset}");
                    if limited {
                        assert!(fit.diagnostics.score.is_none() && fit.forecast(1).is_err(), "{name} {offset}");
                    }
                }
                let chosen = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
                assert!(fits.iter().any(|f| f.result.parameters == chosen.result.parameters));
            }
        }
    }
}

/// The slopes of the likelihood against `tools/reference/ets_scores/generate.py`, which takes them at 50 digits. The limits
/// lie on the bounds of the coordinates, where a fit gives no score.
#[cfg(test)]
#[rustfmt::skip]
mod slope_tests {
    use super::*;

    /// Form, periods, seasonal period, seed, coordinates and slopes of the mean cost.
    type Limit = (&'static str, usize, usize, u64, &'static [f64], &'static [f64]);
    /// The same at the end of a fit, and the derivatives of the slopes, row by row.
    type Ended = (&'static str, usize, usize, u64, &'static [f64], &'static [f64], &'static [f64]);
    const FITS: [Ended; 12] = [
        ("ANN", 60, 0, 1, &[0.23945672988891634], &[1.3713645297511e-8], &[2.5063293]),
        ("AAN", 60, 0, 4, &[0.20009984350685384, 0.05422980880683523], &[9.2533865800737e-8, 1.0844466872558e-7], &[2.4877668, 3.8384267, 3.8384267, 13.527839]),
        ("AAdN", 60, 0, 6, &[0.2279208398401779, 0.07137650532190243, 0.8106151867174624], &[2.8386544109314e-8, 2.8354061125153e-8, -8.548269858412e-9], &[2.9586552, 2.2188106, 0.080447328, 2.2188106, 3.582497, 0.2355368, 0.080447328, 0.2355368, 0.083089335]),
        ("ANA", 60, 4, 1, &[0.1631853716367504, 0.3550815351075463], &[9.0123359827086e-9, -3.4568741543595e-8], &[4.4518085, 0.65149946, 0.65149946, 1.7465836]),
        ("AAA", 60, 4, 2, &[0.1331051695543547, 0.04398073864535432, 0.20711911900641206], &[1.5968138250284e-8, 7.8361188119915e-9, -1.628146455334e-8], &[3.9183864, 2.3734977, 0.36467189, 2.3734977, 7.0553829, 0.056952885, 0.36467189, 0.056952885, 0.97720474]),
        ("AAdA", 60, 4, 4, &[0.13639146558622972, 0.5429564756786769, 0.18019665823470973, 0.2735855945197312], &[5.4330952973361e-9, 4.1437283303322e-9, 3.4812021945913e-8, 4.3844816523158e-9], &[10.046838, 1.6087179, 0.80865363, 0.4295074, 1.6087179, 0.29069314, 0.15620174, 0.092074624, 0.80865363, 0.15620174, 1.5260269, 0.031959297, 0.4295074, 0.092074624, 0.031959297, 0.057923751]),
        ("ANN", 1095, 0, 1, &[0.27015674591064454], &[-2.0788815178965e-8], &[2.047565]),
        ("AAN", 1095, 0, 1, &[0.4283705077422947, 0.002317290420654293], &[3.0529760818657e-8, 1.4036800344411e-7], &[1.6383173, 1.4006158, 1.4006158, 171.30215]),
        ("AAdN", 1095, 0, 1, &[0.40934448743894053, 0.022330748906050454, 0.9203435317943696], &[1.1510763203461e-8, -1.467118505641e-9, -1.4541573794538e-9], &[1.66662, 1.3982901, 0.011409746, 1.3982901, 7.6994848, 0.4515783, 0.011409746, 0.4515783, 0.039725981]),
        ("ANA", 1095, 7, 1, &[0.20790872834404917, 0.2935786295187399], &[-4.6467200588155e-8, 6.0853493905986e-9], &[2.5685558, -0.2938006, -0.2938006, 1.6811093]),
        ("AAA", 1095, 7, 1, &[0.33224269110510535, 0.0026961781327786904, 0.325791697767139], &[-8.7737492631775e-9, -2.9136125499665e-8, -4.0799462037356e-9], &[2.305308, 1.3912444, -0.34019898, 1.3912444, 10.491288, 0.28296478, -0.34019898, 0.28296478, 1.1853895]),
        ("AAdA", 1095, 7, 1, &[0.28489275196754593, 0.06767382074498984, 0.29871055550513137, 0.6184584757863474], &[-3.9756126347665e-9, 9.2168000191859e-9, 3.8698362904417e-8, 1.3684886487624e-9], &[2.665406, 1.4197186, -0.33650156, 0.037056969, 1.4197186, 2.1164439, 0.24092698, 0.15723743, -0.33650156, 0.24092698, 1.4039876, 0.0064450004, 0.037056969, 0.15723743, 0.0064450004, 0.022245557]),
    ];
    const LIMITS: [Limit; 12] = [
        ("ANN", 60, 0, 1, &[0.0], &[-19.62851251433]),
        ("AAN", 60, 0, 4, &[0.25, 1.0], &[0.16025258345857, 0.24444670077533]),
        ("AAdN", 60, 0, 6, &[0.0, 0.5, 1.0], &[-114.61432216864, -0.019385190771473, -0.016019239477139]),
        ("ANA", 60, 4, 1, &[0.5, 0.0], &[0.47287690711499, -1.8172529753176]),
        ("AAA", 60, 4, 2, &[0.125, 0.0, 1.0], &[-0.08882693673682, -0.027045484394553, 0.31849351021146]),
        ("AAdA", 60, 4, 4, &[0.25, 0.0, 0.0, 0.0], &[-0.32962942464778, -0.31262925085048, -0.87679035426024, -2.1790498436622e-5]),
        ("ANN", 1095, 0, 1, &[1.0], &[0.49687916856225]),
        ("AAN", 1095, 0, 1, &[0.0, 0.0], &[-327.59189995854, -8.038157010956]),
        ("AAdN", 1095, 0, 1, &[0.5, 0.0, 0.0], &[0.090047314376042, 0.013334612821344, -3.7237201895859e-6]),
        ("ANA", 1095, 7, 1, &[0.0, 1.0], &[-0.72291787229385, 0.34846334220372]),
        ("AAA", 1095, 7, 1, &[0.0, 0.5, 0.0], &[-4469.7434858286, -0.85197803297356, -31.486870436701]),
        ("AAdA", 1095, 7, 1, &[0.25, 0.125, 0.0, 1.0], &[0.4231212571685, 0.13692223313714, -33.205867719352, 0.013946990726276]),
    ];

    /// Whole numbers around 1000 whose level, trend and seasons wander.
    fn history(form: &str, n: usize, period: usize, seed: u64) -> (Vec<f64>, Model, State) {
        let mut state = seed;
        let mut pick = |k: u64| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut v = state;
            v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            i32::try_from((v ^ (v >> 31)) % k).unwrap()
        };
        let trend = match form {
            "ANN" | "ANA" => Trend::None,
            "AAN" | "AAA" => Trend::Additive,
            _ => Trend::DampedAdditive,
        };
        let (mut level, mut slope, mut seasons) = (1000, 0, vec![0; period.max(1)]);
        let y = (0..n)
            .map(|t| {
                level += pick(3) - 1;
                if trend != Trend::None {
                    slope = slope * 7 / 8 + 8 * (pick(3) - 1);
                    level += slope / 16;
                }
                if period > 0 {
                    seasons[t % period] += pick(3) - 1;
                }
                f64::from(level + seasons[t % period.max(1)] + pick(9) - 4)
            })
            .collect();
        let m = Model { trend, seasonal_period: (period > 0).then_some(period) };
        let s = State { level: 1000., trend: (trend != Trend::None).then_some(0.), seasons: vec![0.; period], phase: 0 };
        (y, m, s)
    }

    #[test]
    fn the_score_of_a_fit_is_the_exact_slope() {
        for (form, n, period, seed, at, slopes, bends) in FITS {
            let (y, m, s) = history(form, n, period, seed);
            let fit = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
            assert_eq!(fit.status(), crate::FitStatus::InteriorMaximum, "{form} {n}");
            let (d, k) = (fit.diagnostics(), at.len());
            let score = d.score.as_ref().unwrap();
            assert_eq!((d.coordinates.len(), score.len()), (k, k));
            for i in 0..k {
                // The search can end a few units further in the last digits.
                let moved: f64 = (0..k).map(|j| bends[k * i + j] * (d.coordinates[j] - at[j])).sum();
                assert!((d.coordinates[i] - at[i]).abs() < 1e-6, "{form} {n}: {:?}", d.coordinates);
                assert!((score[i] - slopes[i] - moved).abs() < 1e-11, "{form} {n}: {score:?} is not {slopes:?}");
            }
        }
    }

    #[test]
    fn the_slope_at_a_limit_is_exact() {
        for (form, n, period, seed, at, slopes) in LIMITS {
            let (y, m, s) = history(form, n, period, seed);
            let scale = magnitude(&y, &s);
            let y: Vec<f64> = y.iter().map(|v| v / scale).collect();
            let s = State { level: s.level / scale, ..s };
            let mut z = [0.; 4];
            z[..at.len()].copy_from_slice(at);
            let found = Objective::new(&y, m, &s).unwrap().slopes(z).unwrap();
            for (i, expected) in slopes.iter().enumerate() {
                let near = 1e-11 * expected.abs().max(1.);
                assert!((found.slope(i) - expected).abs() < near, "{form} {n} {i}: {} is not {expected}", found.slope(i));
            }
        }
    }
}
