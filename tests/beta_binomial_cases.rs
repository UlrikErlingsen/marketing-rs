#[path = "support/refused.rs"]
mod refused;
use marketing::beta_binomial::{MAX_EXACT_COUNT, Prior};
use refused::Refused;

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:.17e} != {expected:.17e}"
    );
}

#[test]
fn invalid_shapes() {
    for value in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            Prior::new(value, 1.0),
            Refused("Beta shapes must be positive and finite")
        );
        assert_eq!(
            Prior::new(1.0, value),
            Refused("Beta shapes must be positive and finite")
        );
    }
    assert_eq!(
        Prior::new(f64::MAX, f64::MAX),
        Refused("requested computation exceeds supported binary64 precision or range")
    );
}

#[test]
fn count_validation() {
    let p = Prior::new(1.0, 1.0).unwrap();
    assert_eq!(p.update(4, 3), Refused("successes must not exceed trials"));
    assert_eq!(
        p.update(0, MAX_EXACT_COUNT + 1),
        Refused("count exceeds the exact binary64 integer range")
    );
    let post = p.update(0, 0).unwrap();
    assert_eq!(
        post.update(2, 1),
        Refused("successes must not exceed trials")
    );
    assert_eq!(
        post.predictive(MAX_EXACT_COUNT + 1),
        Refused("count exceeds the exact binary64 integer range")
    );
    let future = post.predictive(3).unwrap();
    assert_eq!(
        future.log_pmf(4),
        Refused("successes must not exceed trials")
    );
    assert_eq!(future.pmf(4), Refused("successes must not exceed trials"));
}

#[test]
fn coverage_validation() {
    let p = Prior::new(1.0, 1.0).unwrap().update(0, 0).unwrap();
    for coverage in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            p.credible_interval(coverage),
            Refused("coverage must be finite and strictly between zero and one")
        );
    }
}

#[test]
fn update_and_zero_observations() {
    let prior = Prior::new(2.5, 7.5).unwrap();
    let unchanged = prior.update(0, 0).unwrap();
    assert_eq!(
        (unchanged.alpha(), unchanged.beta()),
        (prior.alpha(), prior.beta())
    );
    let post = prior.update(3, 10).unwrap();
    assert_eq!((post.alpha(), post.beta()), (5.5, 14.5));
    assert_eq!(prior.update(0, 10).unwrap().beta(), 17.5);
    assert_eq!(prior.update(10, 10).unwrap().beta(), 7.5);
    assert_eq!(post.update(2, 8).unwrap(), prior.update(5, 18).unwrap());
    // Each group has its own posterior. Neither operation changes the prior.
    assert_eq!(prior.update(10, 10).unwrap().alpha(), 12.5);
    assert_eq!(prior.update(0, 10).unwrap().alpha(), 2.5);
}

#[test]
fn moment_units_and_zero_future() {
    let p = Prior::new(2.0, 3.0).unwrap().update(0, 0).unwrap();
    let rate = p.moments().unwrap();
    close(rate.mean(), 2.0 / 5.0, 1e-16);
    close(rate.variance(), 1.0 / 25.0, 1e-16);
    let future = p.predictive(10).unwrap();
    assert_eq!(future.trials(), 10);
    close(future.moments().unwrap().mean(), 4.0, 1e-15);
    close(future.moments().unwrap().variance(), 6.0, 2e-15);
    assert_ne!(future.moments().unwrap().variance(), rate.variance());
    let zero = p.predictive(0).unwrap();
    assert_eq!(zero.pmf(0).unwrap(), 1.0);
    assert_eq!(zero.log_pmf(0).unwrap(), 0.0);
    assert_eq!(zero.moments().unwrap().mean(), 0.0);
    assert_eq!(zero.moments().unwrap().variance(), 0.0);
    assert_eq!(zero.pmf(1), Refused("successes must not exceed trials"));
}

#[test]
fn exact_uniform_identity_and_count_boundary() {
    let post = Prior::new(1.0, 1.0).unwrap().update(0, 0).unwrap();
    for n in [0, 1, 2, 100, 1_000_000, MAX_EXACT_COUNT] {
        let d = post.predictive(n).unwrap();
        for k in [0, n / 2, n] {
            assert_eq!(d.pmf(k).unwrap(), 1.0 / (n as f64 + 1.0));
            assert_eq!(d.log_pmf(k).unwrap(), -(n as f64 + 1.0).ln());
        }
    }
    // The maximum count itself is exact, but adding it can exceed the shape range.
    assert!(post.predictive(MAX_EXACT_COUNT).unwrap().moments().is_ok());
    assert!(post.update(MAX_EXACT_COUNT, MAX_EXACT_COUNT).is_ok());
}

#[test]
fn scalar_probabilities_normalize_and_reproduce_count_moments() {
    for (a, b, n) in [
        (2.0, 3.0, 40),
        (0.5, 0.5, 80),
        (0.2, 7.0, 100),
        (40.0, 2.5, 60),
    ] {
        let p = Prior::new(a, b)
            .unwrap()
            .update(0, 0)
            .unwrap()
            .predictive(n)
            .unwrap();
        let reflected = Prior::new(b, a)
            .unwrap()
            .update(0, 0)
            .unwrap()
            .predictive(n)
            .unwrap();
        let mut mass = 0.0;
        let mut mean = 0.0;
        for k in 0..=n {
            let value = p.pmf(k).unwrap();
            close(value, reflected.pmf(n - k).unwrap(), 2e-14);
            mass += value;
            mean += k as f64 * value;
        }
        close(mass, 1.0, 1e-12);
        close(mean, p.moments().unwrap().mean(), 1e-10);
        let variance: f64 = (0..=n)
            .map(|k| (k as f64 - mean).powi(2) * p.pmf(k).unwrap())
            .sum();
        close(variance, p.moments().unwrap().variance(), 1e-9);
    }
}

#[test]
fn analytic_beta_intervals_check_both_tails() {
    // Beta(a,1) has CDF x^a. Beta(1,b) has survival (1-x)^b.
    for (a, b) in [(1.0, 1.0), (2.0, 1.0), (0.5, 1.0), (1.0, 8.0)] {
        let p = Prior::new(a, b).unwrap().update(0, 0).unwrap();
        for coverage in [0.5, 0.95, 0.999] {
            let ci = p.credible_interval(coverage).unwrap();
            assert_eq!(ci.coverage(), coverage);
            let tail = (1.0 - coverage) / 2.0;
            if b == 1.0 {
                close(ci.lower().powf(a), tail, tail * 2e-9);
                close(1.0 - ci.upper().powf(a), tail, tail * 2e-9);
            } else {
                close(1.0 - (1.0 - ci.lower()).powf(b), tail, tail * 2e-9);
                close((1.0 - ci.upper()).powf(b), tail, tail * 2e-9);
            }
        }
    }
}

#[test]
fn interval_tails_checked_with_independent_integer_beta_polynomial() {
    // For Beta(2,3), CDF(x) = 6x^2 - 8x^3 + 3x^4.
    let p = Prior::new(2.0, 3.0).unwrap().update(0, 0).unwrap();
    let ci = p.credible_interval(0.95).unwrap();
    let cdf = |x: f64| x * x * (6.0 + x * (-8.0 + 3.0 * x));
    close(cdf(ci.lower()), 0.025, 1e-10);
    close(cdf(ci.upper()), 0.975, 1e-10);
}

#[test]
fn unsupported_arithmetic_is_explicit() {
    let p = Prior::new(f64::MAX / 4.0, 1.0).unwrap();
    assert_eq!(
        p.update(1, 1),
        Refused("requested computation exceeds supported binary64 precision or range")
    );
    assert_eq!(
        p.update(0, 0).unwrap().moments(),
        Refused("requested computation exceeds supported binary64 precision or range")
    );
    let tiny = Prior::new(f64::from_bits(1), 1.0)
        .unwrap()
        .update(0, 0)
        .unwrap();
    assert_eq!(
        tiny.credible_interval(0.95),
        Refused("requested computation exceeds supported binary64 precision or range")
    );
    let edge = Prior::new(0.01, 0.01).unwrap().update(0, 0).unwrap();
    assert_eq!(
        edge.credible_interval(0.999),
        Refused("requested computation exceeds supported binary64 precision or range")
    );
}

#[test]
fn integer_shape_predictive_matches_exact_rationals_at_large_counts() {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    for n in [129_u64, 1000, 1_000_000, 1_000_000_000_000, MAX_EXACT_COUNT] {
        let d = Prior::new(2.0, 3.0)
            .unwrap()
            .update(0, 0)
            .unwrap()
            .predictive(n)
            .unwrap();
        for k in [0, 1, n / 3, n / 2, n - 1, n] {
            // Beta(2,3) gives this polynomial ratio, evaluated as exact integers.
            let numerator = BigInt::from(12)
                * BigInt::from(k + 1)
                * BigInt::from(n - k + 1)
                * BigInt::from(n - k + 2);
            let denominator = (1..=4).map(|j| BigInt::from(n + j)).product::<BigInt>();
            let exact = BigRational::new(numerator, denominator).to_f64().unwrap();
            close(d.log_pmf(k).unwrap(), exact.ln(), 2e-12);
            close(d.pmf(k).unwrap() / exact, 1.0, 2e-12);
        }
    }
}

#[test]
fn one_future_trial_is_bernoulli_and_underflow_keeps_log_mass() {
    let p = Prior::new(2.0, 3.0).unwrap().update(4, 10).unwrap();
    let d = p.predictive(1).unwrap();
    close(d.pmf(1).unwrap(), p.moments().unwrap().mean(), 1e-15);
    close(d.pmf(0).unwrap(), 1.0 - p.moments().unwrap().mean(), 1e-15);
    close(d.moments().unwrap().variance(), 0.24, 1e-15);
    let tail = Prior::new(1000.0, 1000.0)
        .unwrap()
        .update(0, 0)
        .unwrap()
        .predictive(10_000)
        .unwrap();
    assert!(tail.log_pmf(0).unwrap().is_finite());
    assert!(tail.log_pmf(0).unwrap() < -745.0);
    assert_eq!(tail.pmf(0).unwrap(), 0.0);
}

#[test]
fn precision_budget_refuses_unresolved_subtractions() {
    let p = Prior::new(1e16, 1e16).unwrap().update(0, 0).unwrap();
    assert_eq!(
        p.predictive(1_000_000).unwrap().log_pmf(500_000),
        Refused("requested computation exceeds supported binary64 precision or range")
    );
    assert_eq!(
        p.credible_interval(0.95),
        Refused("requested computation exceeds supported binary64 precision or range")
    );
    // A fixed small prior still supports large exact counts. There is no
    // blanket campaign-size ceiling inherited from the precision budget.
    assert!(
        Prior::new(0.5, 2.5)
            .unwrap()
            .update(0, 0)
            .unwrap()
            .predictive(MAX_EXACT_COUNT)
            .unwrap()
            .log_pmf(MAX_EXACT_COUNT / 2)
            .unwrap()
            .is_finite()
    );
}

#[test]
fn arcsine_intervals_have_independently_checked_tail_coverage() {
    let p = Prior::new(0.5, 0.5).unwrap().update(0, 0).unwrap();
    let cdf = |x: f64| 2.0 * x.sqrt().asin() / std::f64::consts::PI;
    for coverage in [0.1, 0.8, 0.95, 0.999] {
        let ci = p.credible_interval(coverage).unwrap();
        let tail = (1.0 - coverage) / 2.0;
        close(cdf(ci.lower()), tail, tail * 1e-8);
        close(cdf(1.0 - ci.upper()), tail, tail * 1e-8);
    }
}

#[test]
fn returned_upper_endpoint_must_resolve_the_tail() {
    // Beta(1,b) has an analytic survival function. Endpoint subtraction can
    // lose tail precision even when the endpoint is strictly below one.
    for b in [0.16, 0.17, 0.18, 0.19, 0.2, 0.21] {
        let p = Prior::new(1.0, b).unwrap().update(0, 0).unwrap();
        match p.credible_interval(0.95) {
            Ok(ci) => {
                let actual = (1.0 - ci.upper()).powf(b);
                close(actual, 0.025, 0.025 * 1e-8);
            }
            Err(e)
                if e.to_string()
                    == "requested computation exceeds supported binary64 precision or range" => {}
            result => panic!("unexpected interval result {result:?}"),
        }
    }
}

#[test]
fn predictive_moments_do_not_require_representable_rate_variance() {
    let p = Prior::new(1.0, 1e200).unwrap().update(0, 0).unwrap();
    assert_eq!(
        p.moments(),
        Refused("requested computation exceeds supported binary64 precision or range")
    );
    let count = p.predictive(1_000_000_000_000).unwrap().moments().unwrap();
    close(count.mean() / 1e-188, 1.0, 1e-14);
    close(count.variance() / 1e-188, 1.0, 1e-14);
}
