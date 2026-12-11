use super::*;
fn candidate() -> Fit {
    Fit {
        parameters: Parameters {
            p: 2.,
            q: 3.,
            v: 4.,
        },
        log_likelihood: Some(-2.),
        search_log_likelihood: Some(-2.),
        status: FitStatus::InteriorMaximum,
        limit_model: None,
        diagnostics: Diagnostics {
            bounds: [crate::Bound::Interior; 3],
            finite_objective: true,
            gradient: Some([0.; 3]),
            total_weight: 1.,
            monetary_scale: 1.,
        },
    }
}
#[test]
fn optimizer_penalty_cannot_establish_convergence() {
    let solution = optimizer::Solution {
        x: [0.; 3],
        cost: 1e100,
        converged: true,
    };
    let fit = finish_fit(solution, 1., 1., &[History::new(1, 2.)], |_| f64::NAN).unwrap();
    assert!(!fit.converged());
    assert!(!fit.diagnostics.finite_objective);
    assert!(fit.population_mean().is_err());
    assert!(fit.conditional_mean(1, 2.).is_err());
}
#[test]
fn polishing_preserves_failed_and_bounded_candidates() {
    for solution in [
        optimizer::Solution {
            x: [0.; 3],
            cost: 5.,
            converged: false,
        },
        optimizer::Solution {
            x: [BOUNDS.0, 0., 0.],
            cost: 5.,
            converged: true,
        },
        optimizer::Solution {
            x: [0., BOUNDS.1, 0.],
            cost: 5.,
            converged: true,
        },
    ] {
        let expected = (solution.x, solution.cost, solution.converged);
        let result = polish(solution, &[], &|_| {
            panic!("ineligible candidate was polished")
        });
        assert_eq!((result.x, result.cost, result.converged), expected);
    }
}
#[test]
fn checked_fit_refuses_each_invalid_diagnostic() {
    assert!(candidate().population_mean().is_ok());
    let mutations: &[fn(&mut Fit)] = &[
        |f| f.status = FitStatus::BoxLimited,
        |f| f.status = FitStatus::NotIdentified,
        |f| f.status = FitStatus::AtModelLimit(ModelLimit::CommonSpendRate),
        |f| f.status = FitStatus::AtModelLimit(ModelLimit::NoSpendVariation),
        |f| f.status = FitStatus::AtModelLimit(ModelLimit::NoDropout),
        |f| f.status = FitStatus::Stalled(StallReason::SolverExhausted),
        |f| f.status = FitStatus::Stalled(StallReason::Nonstationary),
        |f| f.status = FitStatus::Stalled(StallReason::UnstableScore),
        |f| f.status = FitStatus::Stalled(StallReason::NonfiniteObjective),
        |f| f.diagnostics.finite_objective = false,
        |f| f.log_likelihood = None,
        |f| f.log_likelihood = Some(f64::NAN),
        |f| f.parameters.p = 0.,
        |f| f.diagnostics.total_weight = 0.,
        |f| f.diagnostics.total_weight = f64::INFINITY,
        |f| f.diagnostics.monetary_scale = 0.,
        |f| f.diagnostics.monetary_scale = f64::INFINITY,
    ];
    for mutate in mutations {
        let mut fit = candidate();
        mutate(&mut fit);
        assert!(fit.population_mean().is_err());
        assert!(fit.conditional_mean(1, 2.).is_err());
    }
    // The finite-difference gradient is a diagnostic only: the status decides, so an interior maximum answers
    // whatever the gradient holds.
    let diagnostic_only: &[fn(&mut Fit)] = &[
        |f| f.diagnostics.gradient = None,
        |f| f.diagnostics.gradient = Some([f64::NAN; 3]),
        |f| f.diagnostics.gradient = Some([1.; 3]),
    ];
    for mutate in diagnostic_only {
        let mut fit = candidate();
        mutate(&mut fit);
        assert_eq!(fit.population_mean(), candidate().population_mean());
        assert_eq!(
            fit.conditional_mean(1, 2.),
            candidate().conditional_mean(1, 2.)
        );
    }
}
#[test]
fn a_candidate_at_a_bound_is_not_converged() {
    for x in [
        [BOUNDS.0, 0., 0.],
        [0., BOUNDS.1, 0.],
        [0., 0., BOUNDS.1 - 1e-6],
    ] {
        let solution = optimizer::Solution {
            x,
            cost: 1.,
            converged: true,
        };
        let fit = finish_fit(solution, 1., 1., &[History::new(1, 2.)], |_| 1.).unwrap();
        assert!(!fit.converged());
        assert!(fit.diagnostics.finite_objective);
        // With two different averages the identification rule does not decide, and a point at a bound is still
        // not an interior maximum.
        let two = [History::new(1, 2.), History::new(3, 5.)];
        let fit = finish_fit(solution, 1., 2., &two, |_| 1.).unwrap();
        assert_ne!(fit.status(), FitStatus::InteriorMaximum, "{x:?}");
        assert!(fit.diagnostics.finite_objective);
    }
    // A candidate 2e-5 inside the wall on one history: a wall check alone leaves it converged, whereas the
    // identification rule marks it NotIdentified because one history has no maximum.
    let interior = optimizer::Solution {
        x: [0., 0., BOUNDS.1 - 2e-5],
        cost: 1.,
        converged: true,
    };
    let fit = finish_fit(interior, 1., 1., &[History::new(1, 2.)], |_| 1.).unwrap();
    assert_eq!(fit.status(), FitStatus::NotIdentified);
    assert!(!fit.converged());
}
#[test]
fn a_fitted_rate_outside_the_binary64_range_is_refused() {
    let solution = |v: f64| optimizer::Solution {
        x: [0., 0., v],
        cost: 1.,
        converged: true,
    };
    let rows = [History::new(1, 1e300)];
    // e^11.5 * 1e305 overflows; e^-11.5 * 1e-320 underflows to zero.
    for (v, scale) in [(11.5, 1e305), (-11.5, 1e-320)] {
        let error = finish_fit(solution(v), scale, 1., &rows, |_| 1.).unwrap_err();
        assert!(error.to_string().contains("rescale the amounts"), "{error}");
    }
    assert!(finish_fit(solution(11.5), 1e300, 1., &rows, |_| 1.).is_ok());
}
#[test]
fn split_and_scale_are_exact_across_the_range() {
    for x in [
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        f64::MIN_POSITIVE / 3.,
        0.1,
        1.,
        3.,
        1e300,
        f64::MAX,
        -2.5,
    ] {
        let (s, e) = split(x);
        assert!((1. ..2.).contains(&s.abs()), "{x}: {s}");
        assert_eq!(scale(s, e), x, "{x}");
    }
    // One rounding only, also into the subnormal range.
    assert_eq!(scale(1.5, -1074), f64::from_bits(2));
    assert_eq!(scale(1.25, -1074), f64::from_bits(1));
    assert_eq!(scale(3., 2000), f64::INFINITY);
    assert_eq!(scale(3., -3000), 0.);
}
#[test]
fn omega_chi_and_the_deviance_series_match_their_definitions() {
    // omega(z) = ln Gamma(z) - (z - 1/2) ln z + z - ln sqrt(2 pi), from 40-digit values
    // rounded to binary64.
    for (z, want) in [
        (0.5, 0.15342640972002736),
        (1., 0.08106146679532726),
        (6.999999999, 0.011896709947589013),
        (7., 0.01189670994589177),
        (1e6, 8.333333333333056e-8),
    ] {
        // omega enters the log density as an absolute term, and each step of the
        // recurrence below 7 adds about one rounding: an absolute bound.
        assert!((omega(z) - want).abs() <= 4. * f64::EPSILON, "{z}");
    }
    // Subnormal shapes, where 1/z overflows: omega is about -ln(z)/2 - ln sqrt(2 pi).
    for (z, want) in [
        (f64::from_bits(1), 371.30109742748596),
        (f64::from_bits(1 << 14), 366.4490671635663),
    ] {
        assert!((omega(z) - want).abs() <= 4. * f64::EPSILON * want, "{z:e}");
    }
    // chi(z) = digamma(z) - ln z.
    for (z, want) in [
        (1., -0.5772156649015329),
        (9.5, -0.053553922203545615),
        (10., -0.05083250392732458),
        (1e6, -5.000000833333334e-7),
    ] {
        assert!(
            (chi(z) - want).abs() <= 8. * f64::EPSILON * want.abs(),
            "{z}"
        );
    }
    // y - ln(1 + y).
    for (y, want) in [
        (-0.5, 0.19314718055994531),
        (-0.25, 0.03768207245178093),
        (-1e-8, 5.000000033333334e-17),
        (1e-8, 4.999999966666667e-17),
        (0.25, 0.026856448685790246),
        (0.5, 0.09453489189183562),
    ] {
        let got = deviance_series(y);
        assert!(
            (got - want).abs() <= 4. * f64::EPSILON * want,
            "{y}: {got:e}"
        );
    }
    assert_eq!(deviance_series(0.), 0.);
}
