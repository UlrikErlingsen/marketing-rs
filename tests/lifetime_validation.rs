//! The BG/NBD repeat history below is the seeded history of `tests/fixtures/bgnbd_synthetic_history`, written by
//! `tools/reference/bgnbd_synthetic_history/generate.py`.
use marketing::{bgbb, bgnbd, sbg};

fn seeded_repeat_history() -> bgnbd::History {
    let key: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/bgnbd_synthetic_history/key.json")).unwrap();
    let h = &key["history"];
    bgnbd::History {
        repeat_purchases: h["x"].as_u64().unwrap().try_into().unwrap(),
        last_repeat_age: h["tx"].as_f64().unwrap(),
        observed_age: h["t"].as_f64().unwrap(),
        weight: h["weight"].as_f64().unwrap(),
    }
}

#[test]
fn impossible_fixed_probability_histories_refuse_conditional_activity() {
    let h = bgbb::History {
        opportunities: 3,
        last_repeat_opportunity: 2,
        repeat_purchases: 1,
        weight: 1.,
    };
    assert_eq!(
        bgbb::history_probability_no_heterogeneity(h, 0., 0.2).unwrap(),
        0.
    );
    assert!(bgbb::probability_active_next_opportunity_no_heterogeneity(h, 0., 0.2).is_err());
}

#[test]
fn bgnbd_refuses_unrepresentable_likelihoods_and_time_combinations() {
    let h = bgnbd::History {
        repeat_purchases: 1,
        last_repeat_age: 1.,
        observed_age: 10.,
        weight: 1.,
    };
    let p = bgnbd::Parameters {
        r: f64::MAX,
        alpha: 4.,
        a: 2.,
        b: 3.,
    };
    assert!(bgnbd::log_likelihood(p, h).is_err());
    let p = bgnbd::Parameters {
        r: 1.,
        alpha: 1e308,
        a: 2.,
        b: 3.,
    };
    let h = bgnbd::History {
        repeat_purchases: 1,
        last_repeat_age: 1e308,
        observed_age: 1e308,
        weight: 1.,
    };
    assert!(bgnbd::predict(p, h, 0.).is_err());
    assert!(bgnbd::predict(p, h, 1.).is_err());
}

#[test]
fn bgnbd_scaled_ratios_keep_the_normalizer_range() {
    let h = bgnbd::History {
        repeat_purchases: 1,
        last_repeat_age: 1.,
        observed_age: 1.,
        weight: 1.,
    };
    // At one repeat at the observation boundary, the two dropout paths
    // sum to one. With r = alpha = z, the log density is exactly
    // -(z + 1) ln(1 + 1/z), within 1/z of -1.
    let p = bgnbd::Parameters {
        r: 1e305,
        alpha: 1e305,
        a: 2.,
        b: 3.,
    };
    let ll = bgnbd::log_likelihood(p, h).unwrap();
    assert!((ll + 1.).abs() <= 2. * f64::EPSILON, "{ll}");
    // The scaled ratio alone would still be near -1 in both cases, but
    // the corresponding log gamma normalizer exceeds the binary64 range.
    for extreme in [
        bgnbd::Parameters {
            r: 1e306,
            alpha: 1e306,
            ..p
        },
        bgnbd::Parameters {
            a: 5e305,
            b: 5e305,
            ..p
        },
    ] {
        assert!(bgnbd::log_likelihood(extreme, h).is_err());
    }
}

#[test]
fn bgnbd_tiny_observation_time_survives_the_shape_multiplier() {
    let p = bgnbd::Parameters {
        r: 1e300,
        alpha: 1e300,
        a: 2.,
        b: 3.,
    };
    for t in [1e-17, 1e-31, 1e-150] {
        for x in [0, 1] {
            let h = bgnbd::History {
                repeat_purchases: x,
                last_repeat_age: if x == 0 { 0. } else { t },
                observed_age: t,
                weight: 1.,
            };
            // Both cases reduce to -(r+x) ln(1+t/r). The relative
            // difference from -t is less than 2/r for these inputs.
            let ll = bgnbd::log_likelihood(p, h).unwrap();
            assert!(
                (ll / t + 1.).abs() <= 2. * f64::EPSILON,
                "x={x} t={t:e} ll={ll:e}"
            );
        }
    }
}

#[test]
fn sbg_refuses_parameter_overflow_and_nonfinite_calculated_values() {
    let p = sbg::Parameters {
        alpha: 1e308,
        beta: 1e308,
    };
    assert!(sbg::survival(p, 1).is_err());
    assert!(sbg::retention(p, 1).is_err());
    // Versions 0.2.1 and 0.2.2 refused these smallest normal shapes, because
    // beta + 1 - 1 lost the shape and gave 0/0. The guarded renewal shift keeps
    // it, so the calls now return their true values: survival and retention
    // beta / (alpha + beta) = 0.5 exactly, and the likelihood within 1e-14 of
    // -17779.225181362597, computed at 60 digits from the beta-geometric
    // probabilities.
    let p = sbg::Parameters {
        alpha: f64::MIN_POSITIVE,
        beta: f64::MIN_POSITIVE,
    };
    assert_eq!(sbg::survival(p, 1).unwrap(), 0.5);
    assert_eq!(sbg::retention(p, 1).unwrap(), 0.5);
    let ll = sbg::log_likelihood(p, &[100, 50, 25]).unwrap();
    let want = -17779.225181362597_f64;
    assert!((ll - want).abs() <= 1e-14 * want.abs(), "{ll}");
    assert!(
        sbg::expected_lifetime(sbg::Parameters {
            alpha: 1. + f64::EPSILON,
            beta: f64::MAX
        })
        .is_err()
    );
}

#[test]
fn invalid_parameters_histories_horizons_and_weights_are_errors() {
    let p = bgnbd::Parameters {
        r: 0.8,
        alpha: 7.5,
        a: 1.4,
        b: 3.2,
    };
    let h = seeded_repeat_history();
    for v in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(bgnbd::predict(bgnbd::Parameters { r: v, ..p }, h, 1.).is_err());
        assert!(sbg::survival(sbg::Parameters { alpha: v, beta: 3. }, 1).is_err());
        assert!(
            bgbb::Parameters {
                alpha: v,
                beta: 1.,
                gamma: 1.,
                delta: 3.
            }
            .validate()
            .is_err()
        );
    }
    for horizon in [-1., f64::NAN, f64::INFINITY] {
        assert!(bgnbd::predict(p, h, horizon).is_err());
    }
    // Since 0.2.1, a = 1 answers with the continuous limit of the forecast and no longer refuses.
    let at = |a: f64| {
        bgnbd::predict(bgnbd::Parameters { a, ..p }, h, 1.)
            .unwrap()
            .expected_if_active
    };
    assert!(at(1. + 1e-6) < at(1.) && at(1.) < at(1. - 1e-6));
    assert!((at(1. - 1e-6) - at(1. + 1e-6)) < 1e-5 * at(1.));
    assert_eq!(
        bgnbd::predict(bgnbd::Parameters { a: 1., ..p }, h, 0.)
            .unwrap()
            .expected_purchases,
        0.
    );
    for bad in [
        bgnbd::History {
            last_repeat_age: -1.,
            ..h
        },
        // A last purchase after the end of observation.
        bgnbd::History {
            last_repeat_age: h.observed_age + 1.,
            ..h
        },
        bgnbd::History {
            observed_age: 0.,
            ..h
        },
        bgnbd::History { weight: -1., ..h },
    ] {
        assert!(bgnbd::fit(&[bad]).is_err());
    }
    assert!(bgnbd::fit(&[]).is_err());
    assert!(bgnbd::fit(&[bgnbd::History { weight: 0., ..h }]).is_err());
    for cohort in [&[][..], &[0, 0, 0], &[10, 9], &[10, 11, 9]] {
        assert!(sbg::fit(cohort).is_err());
    }
    assert!(
        sbg::retention(
            sbg::Parameters {
                alpha: 2.,
                beta: 3.
            },
            0
        )
        .is_err()
    );
    assert_eq!(
        sbg::expected_lifetime(sbg::Parameters {
            alpha: 1.,
            beta: 3.
        })
        .unwrap(),
        None
    );
    for bad in [
        bgbb::History {
            opportunities: 0,
            last_repeat_opportunity: 0,
            repeat_purchases: 0,
            weight: 1.,
        },
        bgbb::History {
            opportunities: 3,
            last_repeat_opportunity: 2,
            repeat_purchases: 3,
            weight: 1.,
        },
        bgbb::History {
            opportunities: 3,
            last_repeat_opportunity: 4,
            repeat_purchases: 2,
            weight: 1.,
        },
        bgbb::History {
            opportunities: 3,
            last_repeat_opportunity: 2,
            repeat_purchases: 1,
            weight: f64::NAN,
        },
    ] {
        assert!(bgbb::fit(&[bad]).is_err());
    }
    assert!(bgbb::fit(&[]).is_err());
    let h = bgbb::History {
        opportunities: 3,
        last_repeat_opportunity: 2,
        repeat_purchases: 1,
        weight: 1.,
    };
    for q in [-1., 1.1, f64::NAN] {
        assert!(bgbb::probability_active_next_opportunity_no_heterogeneity(h, 0.5, q).is_err());
    }
}

#[test]
fn degenerate_no_purchase_or_no_churn_fits_cannot_forecast() {
    let h = bgnbd::History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 10.,
        weight: 100.,
    };
    let fit = bgnbd::fit(&[h]).unwrap();
    assert!(!fit.converged());
    assert!(fit.predict(h, 1.).is_err());
    let fit = sbg::fit(&[100, 100, 100]).unwrap();
    assert!(!fit.converged());
    // Nobody leaves: the fit keeps the limit model of no churn, and its checked forecast answers from that model
    // with a warning that names the limit, not from the search's point.
    let forecast = fit.survival(1).unwrap();
    assert_eq!(forecast.value, 1.);
    assert_eq!(forecast.warning, Some(marketing::ModelLimit::NoDropout));
    let h = bgbb::History {
        opportunities: 6,
        last_repeat_opportunity: 0,
        repeat_purchases: 0,
        weight: 100.,
    };
    let fit = bgbb::fit(&[h]).unwrap();
    assert!(!fit.is_qualified());
    assert!(fit.predict(h, 1).is_err());
}

#[test]
fn individual_equations_ignore_frequency_weights_and_zero_repeat_activity_is_one() {
    let p = bgnbd::Parameters {
        r: 0.8,
        alpha: 7.5,
        a: 1.4,
        b: 3.2,
    };
    let h = bgnbd::History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 10.,
        weight: 1.,
    };
    let a = bgnbd::predict(p, h, 10.).unwrap();
    let b = bgnbd::predict(p, bgnbd::History { weight: 17., ..h }, 10.).unwrap();
    assert_eq!(a.probability_active, 1.);
    assert_eq!(a.expected_purchases, b.expected_purchases);
    assert_eq!(
        bgnbd::log_likelihood(p, h).unwrap(),
        bgnbd::log_likelihood(p, bgnbd::History { weight: 17., ..h }).unwrap()
    );
    let p = bgbb::Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    let h = bgbb::History {
        opportunities: 6,
        last_repeat_opportunity: 6,
        repeat_purchases: 3,
        weight: 1.,
    };
    assert!(
        bgbb::predict(p, h, 1)
            .unwrap()
            .probability_active_next_opportunity
            < 1.
    );
    assert_eq!(bgbb::predict(p, h, 0).unwrap().expected_purchases, 0.);
    assert_eq!(
        bgbb::log_likelihood(p, h).unwrap(),
        bgbb::log_likelihood(p, bgbb::History { weight: 20., ..h }).unwrap()
    );
}

#[test]
fn overflowing_weighted_likelihood_cannot_be_a_successful_fit() {
    let h = bgnbd::History {
        repeat_purchases: 1,
        last_repeat_age: 1.,
        observed_age: 10.,
        weight: f64::MAX,
    };
    assert!(bgnbd::fit(&[h]).is_err());
    let h = bgbb::History {
        opportunities: 3,
        last_repeat_opportunity: 2,
        repeat_purchases: 1,
        weight: f64::MAX,
    };
    assert!(bgbb::fit(&[h]).is_err());
}

#[test]
fn zero_purchase_bgbb_history_requires_zero_last_purchase_time() {
    let h = bgbb::History {
        opportunities: 3,
        last_repeat_opportunity: 2,
        repeat_purchases: 0,
        weight: 1.,
    };
    let p = bgbb::Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    assert!(h.validate().is_err());
    assert!(bgbb::log_likelihood(p, h).is_err());
    assert!(bgbb::predict(p, h, 1).is_err());
    assert!(bgbb::fit(&[h]).is_err());
    assert!(bgbb::history_probability_no_heterogeneity(h, 0.5, 0.2).is_err());
    assert!(bgbb::probability_active_next_opportunity_no_heterogeneity(h, 0.5, 0.2).is_err());
}

#[test]
fn zero_repeat_bgnbd_history_requires_zero_last_purchase_time() {
    let p = bgnbd::Parameters {
        r: 0.8,
        alpha: 7.5,
        a: 1.4,
        b: 3.2,
    };
    let h = bgnbd::History {
        repeat_purchases: 0,
        last_repeat_age: 1.,
        observed_age: 10.,
        weight: 1.,
    };
    assert_eq!(
        h.validate().unwrap_err().to_string(),
        "BG/NBD: tx must be 0 when x = 0."
    );
    assert!(bgnbd::log_likelihood(p, h).is_err());
    assert!(bgnbd::predict(p, h, 1.).is_err());
    assert!(bgnbd::fit(&[h]).is_err());
    for tx in [0., -0.] {
        let valid = bgnbd::History {
            last_repeat_age: tx,
            ..h
        };
        assert!(valid.validate().is_ok());
        assert_eq!(bgnbd::predict(p, valid, 1.).unwrap().probability_active, 1.);
    }
}

#[test]
fn bgbb_tiny_beta_with_every_opportunity_bought_answers() {
    // Summed from left to right, beta + n - x rounds to zero when beta is below
    // about 1.1e-16 times n and every opportunity has a purchase; that gave an
    // error. Each shape is now beta plus an exact integer, so these histories
    // answer. With alpha = gamma = delta = 1 and beta -> 0 the likelihood tends
    // to 1 / (1 + n) when n = tx = x (only the path that stays alive counts), and
    // to 1 / 12 for n = 5, tx = x = 2 (the dropout path right after
    // opportunity 2: B(3, beta) / B(1, beta) -> 1 times B(2, 3) / B(1, 1)). The
    // corrections are of relative order beta = 1e-17.
    let p = bgbb::Parameters {
        alpha: 1.,
        beta: 1e-17,
        gamma: 1.,
        delta: 1.,
    };
    for (n, tx, x, likelihood) in [(1, 1, 1, 0.5), (5, 5, 5, 1. / 6.), (5, 2, 2, 1. / 12.)] {
        let h = bgbb::History {
            opportunities: n,
            last_repeat_opportunity: tx,
            repeat_purchases: x,
            weight: 1.,
        };
        let ll = bgbb::log_likelihood(p, h).unwrap();
        let want = f64::ln(likelihood);
        assert!(
            (ll - want).abs() <= 1e-12 * want.abs(),
            "{n} {tx} {x}: {ll} against {want}"
        );
        assert!(bgbb::predict(p, h, 3).is_ok(), "{n} {tx} {x}");
    }
    // The same shape with a purchase missing kept beta in the sum and answered before too.
    let h = bgbb::History {
        opportunities: 5,
        last_repeat_opportunity: 4,
        repeat_purchases: 3,
        weight: 1.,
    };
    assert!(bgbb::log_likelihood(p, h).unwrap().is_finite());
    assert!(bgbb::predict(p, h, 3).is_ok());
}
