//! Tests of the names, constructors, and validation contracts added or changed in 0.3.0.

#[test]
fn network_term_lookup_follows_node_ids_with_gaps() {
    use marketing::networks::{BuildSettings, build};
    let posts: [&[&str]; 4] = [&["a", "b"], &["b", "c"], &["b", "c"], &["c", "d"]];
    let mut settings = BuildSettings::default();
    settings.min_term_posts = 2;
    let network = build(&posts, settings).unwrap();
    // "a" (rank 0) and "d" (rank 3) are filtered out, so the retained IDs are 1 and 2.
    let nodes: Vec<u32> = network.terms.iter().map(|t| t.node).collect();
    assert_eq!(nodes, [1, 2]);
    assert_eq!(network.term(1).unwrap().token, "b");
    assert_eq!(network.term(2).unwrap().token, "c");
    assert!(network.term(0).is_none());
    assert!(network.term(3).is_none());
    assert!(network.term(u32::MAX).is_none());
    // The index lookup that the module example used before names the wrong term here.
    assert_eq!(network.terms[1].token, "c");
}

#[test]
fn logistic_from_design_fits_the_same_bits_as_prepare() {
    use marketing::logistic::{Column, Data, Prepared, fit, prepare};
    let visits = [
        Some(0.),
        Some(1.),
        Some(2.),
        Some(3.),
        Some(4.),
        Some(1.),
        Some(5.),
        Some(2.),
    ];
    let region = [
        Some("north"),
        Some("south"),
        Some("north"),
        None,
        Some("south"),
        Some("north"),
        Some("south"),
        Some("south"),
    ];
    let outcomes = [
        Some(false),
        Some(true),
        Some(false),
        Some(true),
        Some(true),
        Some(true),
        Some(false),
        Some(false),
    ];
    let columns = [
        Column {
            name: "visits",
            data: Data::Numeric(&visits),
        },
        Column {
            name: "region",
            data: Data::Categorical(&region),
        },
    ];
    let prepared = prepare(&columns, &outcomes).unwrap();
    let rebuilt = Prepared::from_design(
        prepared.design().to_vec(),
        prepared.terms().to_vec(),
        prepared.outcomes().to_vec(),
    )
    .unwrap();
    let a = fit(&prepared).unwrap();
    let b = fit(&rebuilt).unwrap();
    assert_eq!(a.coefficients.len(), b.coefficients.len());
    for (x, y) in a.coefficients.iter().zip(&b.coefficients) {
        assert_eq!(x.term, y.term);
        assert_eq!(x.coefficient.to_bits(), y.coefficient.to_bits());
        assert_eq!(x.std_error.to_bits(), y.std_error.to_bits());
    }
    assert_eq!(a.log_likelihood.to_bits(), b.log_likelihood.to_bits());
    assert!(rebuilt.definitions().is_empty());
    assert_eq!(rebuilt.valid_indices(), (0..8).collect::<Vec<_>>());
}

#[test]
fn logistic_from_design_refuses_misaligned_parts() {
    use marketing::logistic::Prepared;
    let names = || vec!["const".to_string(), "x".to_string()];
    let rows = || vec![vec![1., 0.], vec![1., 1.]];
    assert!(Prepared::from_design(rows(), names(), vec![true, false]).is_ok());
    assert!(Prepared::from_design(rows(), names(), vec![true]).is_err());
    assert!(
        Prepared::from_design(vec![vec![1., 0.], vec![1.]], names(), vec![true, false]).is_err()
    );
    assert!(
        Prepared::from_design(
            vec![vec![1., 0.], vec![1., 2.], vec![1.]],
            names(),
            vec![true, false, true]
        )
        .is_err()
    );
    assert!(
        Prepared::from_design(
            vec![vec![1., f64::NAN], vec![1., 1.]],
            names(),
            vec![true, false]
        )
        .is_err()
    );
    assert!(Prepared::from_design(vec![vec![], vec![]], vec![], vec![true, false]).is_err());
    let wide: Vec<String> = (0..65).map(|i| format!("x{i}")).collect();
    assert!(Prepared::from_design(vec![vec![0.; 65]; 2], wide, vec![true, false]).is_err());
    let max: Vec<String> = (0..64).map(|i| format!("x{i}")).collect();
    assert!(Prepared::from_design(vec![vec![0.; 64]; 2], max, vec![true, false]).is_ok());
}

#[test]
fn bgnbd_single_horizon_predictor_matches_predict_bit_for_bit() {
    use marketing::bgnbd::{self, History, Parameters, Predictor};
    let cases = [
        (
            Parameters {
                r: 0.8,
                alpha: 7.5,
                a: 1.4,
                b: 3.2,
            },
            History {
                repeat_purchases: 3,
                last_repeat_age: 8.0,
                observed_age: 12.0,
                weight: 1.0,
            },
        ),
        (
            Parameters {
                r: 0.35,
                alpha: 5.2,
                a: 0.9,
                b: 2.6,
            },
            History {
                repeat_purchases: 0,
                last_repeat_age: 0.0,
                observed_age: 35.0,
                weight: 1.0,
            },
        ),
        // a + b close to r + 1: the near-one series.
        (
            Parameters {
                r: 2.0,
                alpha: 3.0,
                a: 1.5,
                b: 1.5,
            },
            History {
                repeat_purchases: 2,
                last_repeat_age: 5.0,
                observed_age: 9.0,
                weight: 1.0,
            },
        ),
    ];
    let horizons = [
        0.0,
        1e-300,
        0.5,
        4.0,
        52.0,
        4.0,
        1e6,
        f64::MAX,
        -1.0,
        f64::NAN,
        f64::INFINITY,
    ];
    for (p, h) in cases {
        let mut predictor = Predictor::new(p, h).unwrap();
        for horizon in horizons.iter().chain(horizons.iter().rev()) {
            let cached = predictor.predict(*horizon);
            let scalar = bgnbd::predict(p, h, *horizon);
            match (cached, scalar) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(
                        a.probability_active.to_bits(),
                        b.probability_active.to_bits()
                    );
                    assert_eq!(
                        a.expected_if_active.to_bits(),
                        b.expected_if_active.to_bits()
                    );
                    assert_eq!(
                        a.expected_purchases.to_bits(),
                        b.expected_purchases.to_bits()
                    );
                }
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
                (a, b) => panic!("{horizon}: {a:?} against {b:?}"),
            }
        }
    }
}

#[test]
fn cost_ratio_refusals_tell_range_from_input() {
    use marketing::ErrorKind;
    use marketing::cost_metrics::safe_ratio;
    assert_eq!(
        safe_ratio(f64::NAN, 1., 1.).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        safe_ratio(1., 0., 1.).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        safe_ratio(1., -1., 1.).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        safe_ratio(f64::MAX, 0.5, 1.).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        safe_ratio(1e-300, 1e10, 1.).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        safe_ratio(1e300, 1., 1e10).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    assert!(safe_ratio(1., 2., 1.).is_ok());
}

#[test]
fn infinite_multiple_refusals_have_three_kinds() {
    use marketing::ErrorKind;
    use marketing::clv::infinite_multiple;
    assert_eq!(
        infinite_multiple(1.5, 0.1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        infinite_multiple(0.5, -1.5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Retention above one plus the rate: the series diverges.
    assert_eq!(
        infinite_multiple(1.0, 0.0).unwrap_err().kind(),
        ErrorKind::NotConvergent
    );
    assert_eq!(
        infinite_multiple(0.9, -0.2).unwrap_err().kind(),
        ErrorKind::NotConvergent
    );
    // Rounding one plus the rate would move the value: the documented precision refusal.
    assert_eq!(
        infinite_multiple(0.9999999999999999, 1e-17)
            .unwrap_err()
            .kind(),
        ErrorKind::InsufficientPrecision
    );
    // The message names the sum that diverges.
    assert_eq!(
        infinite_multiple(1.0, 0.0).unwrap_err().to_string(),
        "The infinite-horizon retention multiple does not converge for these inputs."
    );
}

#[test]
fn finite_and_window_multiples_report_a_value_below_normal() {
    use marketing::ErrorKind;
    use marketing::clv::{Window, finite_multiple, window_multiple};
    // 0.5^1050 is a subnormal number, below the smallest normal number.
    let below = window_multiple(
        0.5,
        0.,
        Window {
            first: 1050,
            last: 1050,
        },
    )
    .unwrap_err();
    assert_eq!(below.kind(), ErrorKind::BelowNormal);
    let value = below.value().unwrap();
    assert!(value > 0. && value < f64::MIN_POSITIVE, "{value:e}");
    assert!((value / 0.5f64.powi(1050) - 1.).abs() < 1e-3, "{value:e}");
    // Retention one over a long horizon at a negative rate overflows.
    let over = finite_multiple(1., -0.5, u32::MAX).unwrap_err();
    assert_eq!(over.kind(), ErrorKind::OutOfRange);
    assert_eq!(over.value(), None);
    // The period-zero sum of n payments is the window from 0 to n - 1.
    let n = 12;
    let from_now = window_multiple(
        0.8,
        0.01,
        Window {
            first: 0,
            last: n - 1,
        },
    )
    .unwrap();
    let later = finite_multiple(0.8, 0.01, n - 1).unwrap();
    assert!((from_now - (1. + later)).abs() <= 4. * f64::EPSILON * from_now);
}

#[test]
fn sbg_refusals_carry_kinds() {
    use marketing::ErrorKind;
    use marketing::sbg::{self, Parameters};
    // A nonfinite sum of the shapes is refused as InvalidInput.
    let wide = Parameters {
        alpha: f64::MAX,
        beta: f64::MAX,
    };
    assert_eq!(wide.validate().unwrap_err().kind(), ErrorKind::InvalidInput);
    assert_eq!(
        sbg::survival(wide, 0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Survival below the resolvable range gives the computed value rather than refusing.
    let p = Parameters {
        alpha: 1e3,
        beta: 1e-3,
    };
    let mut period = 1;
    let error = loop {
        match sbg::survival(p, period) {
            Ok(_) => period *= 2,
            Err(e) => break e,
        }
    };
    assert_eq!(error.kind(), ErrorKind::BelowNormal, "{error}");
    let value = error.value().unwrap();
    assert!((0. ..f64::MIN_POSITIVE).contains(&value), "{value:e}");
    assert_eq!(
        error.to_string(),
        "Insufficient precision for the sBG probability."
    );
}

#[test]
fn bgbb_forecast_over_its_work_budget_is_a_work_limit() {
    use marketing::ErrorKind;
    use marketing::bgbb::{self, History, Parameters};
    let p = Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    let h = History {
        opportunities: 6,
        last_repeat_opportunity: 4,
        repeat_purchases: 3,
        weight: 1.,
    };
    assert!(bgbb::predict(p, h, 999_000).is_ok());
    let error = bgbb::predict(p, h, 1_000_000).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::WorkLimit);
}

// A history built with the time since the last purchase in place of the age at the last purchase is valid
// input, so the crate cannot refuse it; it computes a different answer. These tests keep that warning true.
#[test]
fn bgnbd_wrong_reading_of_the_last_purchase_still_computes() {
    use marketing::bgnbd::{self, History, Parameters};
    let p = Parameters {
        r: 0.8,
        alpha: 7.5,
        a: 1.4,
        b: 3.2,
    };
    let right = History::new(3, 8.0, 12.0);
    // 12 - 8 = 4: the time since the last purchase, entered where the age belongs.
    let wrong = History::new(3, 12.0 - 8.0, 12.0);
    assert!(wrong.validate().is_ok());
    let a = bgnbd::predict(p, right, 6.0).unwrap();
    let b = bgnbd::predict(p, wrong, 6.0).unwrap();
    assert!(
        b.probability_active < a.probability_active - 0.1,
        "{a:?} {b:?}"
    );
}

#[test]
fn pareto_nbd_wrong_reading_of_the_last_purchase_still_computes() {
    use marketing::pareto_nbd::{self, History, Parameters};
    let p = Parameters {
        r: 0.7,
        alpha: 9.5,
        s: 0.8,
        beta: 12.5,
    };
    let right = History::new(4, 30.0, 40.0);
    let wrong = History::new(4, 40.0 - 30.0, 40.0);
    assert!(wrong.validate().is_ok());
    let a = pareto_nbd::predict(p, right, 10.0).unwrap();
    let b = pareto_nbd::predict(p, wrong, 10.0).unwrap();
    assert!(
        b.probability_active < a.probability_active - 0.1,
        "{a:?} {b:?}"
    );
}

#[test]
fn bgbb_wrong_reading_of_the_last_purchase_still_computes() {
    use marketing::bgbb::{self, History, Parameters};
    let p = Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    let right = History::new(6, 5, 3);
    // 6 - 5 = 1 opportunity since the last purchase, entered where the opportunity of the purchase belongs.
    let wrong = History::new(6, 6 - 5, 1);
    assert!(wrong.validate().is_ok());
    let a = bgbb::predict(p, right, 5).unwrap();
    let b = bgbb::predict(p, wrong, 5).unwrap();
    assert_ne!(
        a.expected_purchases.to_bits(),
        b.expected_purchases.to_bits()
    );
}

#[test]
fn history_constructors_set_weight_one() {
    use marketing::{bgbb, bgnbd, exponential_gamma, gamma_gamma, pareto_nbd};
    let h = bgnbd::History::new(3, 8.0, 12.0);
    assert_eq!(
        (
            h.repeat_purchases,
            h.last_repeat_age,
            h.observed_age,
            h.weight
        ),
        (3, 8.0, 12.0, 1.0)
    );
    assert_eq!(h.with_weight(2.5).weight, 2.5);
    let h = pareto_nbd::History::new(3, 8.0, 12.0).with_weight(0.);
    assert_eq!(
        (
            h.repeat_purchases,
            h.last_repeat_age,
            h.observed_age,
            h.weight
        ),
        (3, 8.0, 12.0, 0.0)
    );
    let h = bgbb::History::new(6, 4, 2);
    assert_eq!(
        (
            h.opportunities,
            h.last_repeat_opportunity,
            h.repeat_purchases,
            h.weight
        ),
        (6, 4, 2, 1.0)
    );
    let h = exponential_gamma::History::new(3.5, true).with_weight(4.);
    assert_eq!((h.t, h.cancelled, h.weight), (3.5, true, 4.));
    assert_eq!(gamma_gamma::History::new(2, 30.).with_weight(3.).weight, 3.);
}

// total_log_likelihood sums the total as the fit sums it. Pareto/NBD documents that at the fit's parameters it
// equals Fit::log_likelihood bit for bit. BG/NBD documents that only when the fit keeps the search on the caller's
// times and no limit model; on other rows the two can differ, and on these rows the test checks that they agree.
// validate_histories runs the fit's checks before the search.
// Synthetic 12-row cohort, observation ages in weeks rounded to one decimal.
fn bgnbd_rows() -> Vec<marketing::bgnbd::History> {
    use marketing::bgnbd::History;
    [
        (0, 0., 39.),
        (3, 34.2, 38.8),
        (1, 5.5, 38.8),
        (0, 0., 38.7),
        (4, 32.3, 38.7),
        (0, 0., 38.6),
        (5, 37.4, 38.6),
        (3, 20.1, 38.4),
        (1, 11.6, 38.1),
        (6, 35.9, 38.0),
        (0, 0., 37.9),
        (2, 9.4, 37.6),
    ]
    .iter()
    .enumerate()
    .map(|(i, &(x, tx, t))| History::new(x, tx, t).with_weight(1. + (i % 3) as f64))
    .collect()
}

#[test]
fn bgnbd_total_log_likelihood_equals_the_fit() {
    use marketing::bgnbd;
    let rows = bgnbd_rows();
    let fit = bgnbd::fit(&rows).unwrap();
    let total = bgnbd::total_log_likelihood(fit.parameters(), &rows).unwrap();
    assert_eq!(total.to_bits(), fit.log_likelihood().to_bits());
    assert!(bgnbd::validate_histories(&rows).is_ok());
    assert!(bgnbd::validate_histories(&[]).is_err());
    let zero: Vec<_> = rows.iter().map(|h| h.with_weight(0.)).collect();
    assert_eq!(
        bgnbd::validate_histories(&zero).unwrap_err().to_string(),
        bgnbd::fit(&zero).unwrap_err().to_string()
    );
    let mut bad = rows.clone();
    bad[1].last_repeat_age = 50.;
    assert_eq!(
        bgnbd::validate_histories(&bad).unwrap_err().to_string(),
        bgnbd::fit(&bad).unwrap_err().to_string()
    );
}

#[test]
fn pareto_nbd_total_log_likelihood_equals_the_fit() {
    use marketing::pareto_nbd::{self, History};
    let rows: Vec<History> = bgnbd_rows()
        .iter()
        .map(|h| {
            History::new(h.repeat_purchases, h.last_repeat_age, h.observed_age)
                .with_weight(h.weight)
        })
        .collect();
    let fit = pareto_nbd::fit(&rows).unwrap();
    let total = pareto_nbd::total_log_likelihood(fit.parameters(), &rows).unwrap();
    assert_eq!(total.to_bits(), fit.search_log_likelihood().to_bits());
    assert!(pareto_nbd::validate_histories(&rows).is_ok());
    let none: Vec<_> = rows
        .iter()
        .map(|h| History::new(0, 0., h.observed_age))
        .collect();
    assert_eq!(
        pareto_nbd::validate_histories(&none)
            .unwrap_err()
            .to_string(),
        pareto_nbd::fit(&none).unwrap_err().to_string()
    );
    // The total at given parameters does not need a repeat purchase.
    assert!(pareto_nbd::total_log_likelihood(fit.parameters(), &none).is_ok());
}

#[test]
fn bgbb_total_log_likelihood_equals_the_fit() {
    use marketing::bgbb::{self, History};
    let rows: Vec<History> = [
        (6, 6, 4),
        (6, 5, 3),
        (6, 0, 0),
        (6, 2, 1),
        (6, 6, 6),
        (6, 4, 2),
        (6, 0, 0),
        (6, 3, 3),
        (6, 1, 1),
    ]
    .iter()
    .enumerate()
    .map(|(i, &(n, tx, x))| History::new(n, tx, x).with_weight(10. + i as f64))
    .collect();
    let fit = bgbb::fit(&rows).unwrap();
    let total = bgbb::total_log_likelihood(fit.parameters(), &rows).unwrap();
    assert_eq!(total.to_bits(), fit.search_log_likelihood().to_bits());
    assert!(bgbb::validate_histories(&rows).is_ok());
    assert!(bgbb::validate_histories(&[History::new(2, 3, 1)]).is_err());
}

#[test]
fn exponential_gamma_total_log_likelihood_equals_the_fit() {
    use marketing::exponential_gamma::{self, History};
    let rows: Vec<History> = [
        (1.5, true),
        (4., false),
        (0.5, true),
        (8., false),
        (2.2, true),
        (6., false),
        (3.1, true),
    ]
    .iter()
    .enumerate()
    .map(|(i, &(t, c))| History::new(t, c).with_weight(1. + i as f64 / 4.))
    .collect();
    let fit = exponential_gamma::fit(&rows).unwrap();
    let total = exponential_gamma::total_log_likelihood(fit.parameters(), &rows).unwrap();
    assert_eq!(total.to_bits(), fit.log_likelihood().to_bits());
    assert!(exponential_gamma::validate_histories(&rows).is_ok());
    let tiny: Vec<_> = rows
        .iter()
        .map(|h| History::new(h.t * 1e-310, h.cancelled))
        .collect();
    assert!(exponential_gamma::validate_histories(&tiny).is_err());
}

#[test]
fn gamma_gamma_total_log_likelihood_equals_the_fit() {
    use marketing::gamma_gamma::{self, History};
    let rows: Vec<History> = [
        (1, 20.),
        (2, 35.5),
        (4, 18.2),
        (1, 60.),
        (3, 41.),
        (6, 22.4),
        (2, 28.9),
        (5, 33.3),
    ]
    .iter()
    .enumerate()
    .map(|(i, &(x, m))| History::new(x, m).with_weight(1. + (i % 2) as f64))
    .collect();
    let fit = gamma_gamma::fit(&rows).unwrap();
    let total = gamma_gamma::total_log_likelihood(fit.parameters(), &rows).unwrap();
    assert_eq!(
        Some(total.to_bits()),
        fit.search_log_likelihood().map(f64::to_bits)
    );
    assert!(gamma_gamma::validate_histories(&rows).is_ok());
    assert!(gamma_gamma::validate_histories(&[History::new(0, 1.)]).is_err());
}

// No public path makes an unqualified fit forecast through its checked methods. The fits below come from data
// whose likelihood has no interior maximum, so each ends unqualified; every checked method then refuses with
// FitNotQualified and the fit's status. The fields are private, so a fit cannot be edited into a qualified one
// (the compile_fail examples on each Fit type), and no fit derives Deserialize.
fn not_qualified<T: std::fmt::Debug>(r: Result<T, marketing::Error>, status: marketing::FitStatus) {
    let e = r.unwrap_err();
    assert_eq!(e.kind(), marketing::ErrorKind::FitNotQualified, "{e}");
    assert_eq!(e.fit_status(), Some(status));
}

#[test]
fn unqualified_fits_of_all_six_models_refuse_every_checked_method() {
    use marketing::{FitStatus, bgbb, bgnbd, exponential_gamma, gamma_gamma, pareto_nbd, sbg};
    let h = bgnbd::History::new(0, 0., 10.).with_weight(100.);
    let f = bgnbd::fit(&[h]).unwrap();
    assert_eq!(f.status(), FitStatus::NotIdentified);
    assert!(!f.is_qualified() && !f.converged() && f.log_covariance().is_none());
    not_qualified(f.predict(h, 1.), f.status());

    let h = bgbb::History::new(6, 0, 0).with_weight(100.);
    let f = bgbb::fit(&[h]).unwrap();
    assert!(!f.is_qualified() && !f.converged(), "{:?}", f.status());
    not_qualified(f.predict(h, 1), f.status());
    not_qualified(f.discounted_expected_purchases(h, 0.1), f.status());

    // Two periods at risk whose exact maximum lies outside the box: BoxLimited.
    let f = sbg::fit(&[1_000_000_000, 500_000_000, 250_000_001]).unwrap();
    assert_eq!(f.status(), FitStatus::BoxLimited);
    assert!(!f.is_qualified() && !f.converged() && f.log_covariance().is_none());
    let s = f.status();
    not_qualified(f.survival(1), s);
    not_qualified(f.retention(1), s);
    not_qualified(f.expected_lifetime(), s);
    not_qualified(f.duration_probability(1), s);
    not_qualified(f.discounted_lifetime(0.1), s);
    not_qualified(f.discounted_remaining_lifetime(0.1, 1), s);
    not_qualified(f.discounted_series(0.1, None, 2e-14, 4096), s);

    // Cancellation at t = 0 where the box wall beats the local maximum: BoxLimited.
    let rows = [
        exponential_gamma::History::new(0., true),
        exponential_gamma::History::new(1., true).with_weight(2.),
        exponential_gamma::History::new(5., true),
    ];
    let f = exponential_gamma::fit(&rows).unwrap();
    assert_eq!(f.status(), FitStatus::BoxLimited);
    assert!(!f.is_qualified() && !f.converged());
    let s = f.status();
    not_qualified(f.survival(1.), s);
    not_qualified(f.retention(1., 1.), s);
    not_qualified(f.expected_remaining_lifetime(1.), s);
    not_qualified(f.median_remaining_lifetime(1.), s);
    not_qualified(f.discounted_remaining_lifetime(1., 0.1), s);

    let f = gamma_gamma::fit(&[gamma_gamma::History::new(1, 10.); 8]).unwrap();
    assert!(!f.is_qualified() && !f.converged(), "{:?}", f.status());
    not_qualified(f.population_mean(), f.status());
    not_qualified(f.conditional_mean(2, 10.), f.status());

    // Extreme sub-microsecond burst mixed with long-horizon customers drives alpha below exp(-16)
    // while keeping both purchase and dropout heterogeneity finite: BoxLimited.
    let rows = [
        pareto_nbd::History::new(6, 1e-10, 1.0).with_weight(10.),
        pareto_nbd::History::new(4, 1e-9, 1.0).with_weight(10.),
        pareto_nbd::History::new(1, 0.2, 1.0).with_weight(10.),
        pareto_nbd::History::new(2, 0.8, 1.0).with_weight(10.),
        pareto_nbd::History::new(0, 0.0, 1.0).with_weight(30.),
    ];
    let f = pareto_nbd::fit(&rows).unwrap();
    assert!(!f.is_qualified() && !f.converged(), "{:?}", f.status());
    not_qualified(f.predict(rows[0], 1.), f.status());
    not_qualified(f.discounted_expected_purchases(rows[0], 0.05), f.status());
}

#[test]
fn limit_model_fits_are_qualified_not_converged_and_carry_warnings() {
    use marketing::{
        FitStatus, ModelLimit, bgbb, bgnbd, exponential_gamma, gamma_gamma, pareto_nbd, sbg,
    };

    let f = bgnbd::fit(&[bgnbd::History::new(2, 8., 12.)]).unwrap();
    assert_eq!(f.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
    assert!(f.is_qualified() && !f.converged() && f.log_covariance().is_none());
    let pred = f.predict(bgnbd::History::new(2, 8., 12.), 10.).unwrap();
    assert_eq!(pred.warning, Some(ModelLimit::NoDropout));

    let f = pareto_nbd::fit(&[
        pareto_nbd::History::new(2, 12., 12.).with_weight(20.),
        pareto_nbd::History::new(5, 12., 12.).with_weight(20.),
    ])
    .unwrap();
    assert_eq!(f.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
    assert!(f.is_qualified() && !f.converged() && f.limit_model().is_some());
    let pred = f
        .predict(pareto_nbd::History::new(2, 12., 12.), 10.)
        .unwrap();
    assert_eq!(pred.warning, Some(ModelLimit::NoDropout));
    let dert = f
        .discounted_expected_purchases(pareto_nbd::History::new(2, 12., 12.), 0.05)
        .unwrap();
    assert_eq!(dert.warning, Some(ModelLimit::NoDropout));

    let f = bgbb::fit(&[
        bgbb::History::new(4, 4, 4).with_weight(20.),
        bgbb::History::new(6, 6, 6).with_weight(20.),
    ])
    .unwrap();
    assert_eq!(f.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
    assert!(f.is_qualified() && !f.converged());
    let pred = f.predict(bgbb::History::new(6, 6, 6), 5).unwrap();
    assert_eq!(pred.warning, Some(ModelLimit::NoDropout));
    let dert = f
        .discounted_expected_purchases(bgbb::History::new(6, 6, 6), 0.25)
        .unwrap();
    assert_eq!(dert.warning, Some(ModelLimit::NoDropout));

    let f = sbg::fit(&[100, 100, 100]).unwrap();
    assert_eq!(f.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
    assert!(f.is_qualified() && !f.converged() && f.log_covariance().is_none());
    assert_eq!(f.survival(3).unwrap().warning, Some(ModelLimit::NoDropout));

    let rows: Vec<_> = [1., 2., 3., 4.]
        .iter()
        .map(|&t| exponential_gamma::History::new(t, false))
        .collect();
    let f = exponential_gamma::fit(&rows).unwrap();
    assert_eq!(f.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
    assert!(f.is_qualified() && !f.converged());
    assert_eq!(f.survival(1.).unwrap().warning, Some(ModelLimit::NoDropout));

    // Underdispersed spend averages across customers: common-spend-rate limit beats the full model.
    let rows = [
        gamma_gamma::History::new(5, 10.0),
        gamma_gamma::History::new(5, 10.5),
        gamma_gamma::History::new(5, 9.5),
        gamma_gamma::History::new(5, 10.2),
        gamma_gamma::History::new(5, 9.8),
        gamma_gamma::History::new(5, 10.1),
    ];
    let f = gamma_gamma::fit(&rows).unwrap();
    assert_eq!(
        f.status(),
        FitStatus::AtModelLimit(ModelLimit::CommonSpendRate)
    );
    assert!(f.is_qualified() && !f.converged());
    let mean = f.population_mean().unwrap();
    assert_eq!(mean.warning, Some(ModelLimit::CommonSpendRate));
    assert!(mean.mean.is_finite() && mean.mean > 0.);
}

#[test]
fn logistic_categorical_missing_entries_encode_as_all_zero_dummies() {
    use marketing::logistic::{Column, Data, prepare};
    let region = [
        Some("east"),
        Some("west"),
        None,
        Some("east"),
        Some("north"),
        Some("west"),
    ];
    let outcomes = [
        Some(true),
        Some(false),
        Some(true),
        Some(false),
        Some(true),
        Some(false),
    ];
    let columns = [Column {
        name: "region",
        data: Data::Categorical(&region),
    }];
    let prepared = prepare(&columns, &outcomes).unwrap();
    // Sorted levels: baseline "east", dummies for "north" and "west".
    assert_eq!(prepared.terms(), ["const", "region_north", "region_west"]);
    // Row 0 ("east", baseline) and row 2 (None) both have [1.0, 0.0, 0.0].
    assert_eq!(prepared.design()[0], [1.0, 0.0, 0.0]);
    assert_eq!(prepared.design()[2], [1.0, 0.0, 0.0]);
    assert_eq!(prepared.design()[4], [1.0, 1.0, 0.0]);
    assert_eq!(prepared.design()[1], [1.0, 0.0, 1.0]);
}

#[test]
fn bgnbd_purchase_rate_spread_flag_on_regular_and_model_drawn_bases() {
    use marketing::bgnbd::{self, History};
    use serde_json::Value;

    let load_base = |file: &str, name: &str| -> Vec<History> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/bgnbd_customer_bases")
            .join(file);
        let parsed: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let base = parsed
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["name"].as_str() == Some(name))
            .unwrap();
        base["histories"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                History::new(
                    row[0].as_u64().unwrap() as u32,
                    row[1].as_f64().unwrap(),
                    row[2].as_f64().unwrap(),
                )
            })
            .collect()
    };

    let regular = load_base("regular_bases.json", "r00");
    let regular_fit = bgnbd::fit(&regular).unwrap();
    assert!(
        regular_fit.purchase_rate_spread_not_identified(),
        "r00 regular-buyer fit should flag purchase_rate_spread_not_identified (r = {:e})",
        regular_fit.parameters().r
    );

    let drawn = load_base("bases.json", "m00");
    let drawn_fit = bgnbd::fit(&drawn).unwrap();
    assert!(
        !drawn_fit.purchase_rate_spread_not_identified(),
        "m00 model-drawn fit should not flag purchase_rate_spread_not_identified (r = {:e})",
        drawn_fit.parameters().r
    );
}
