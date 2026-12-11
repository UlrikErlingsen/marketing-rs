use marketing::bgbb::{self, History, Parameters};
fn p() -> Parameters {
    Parameters {
        alpha: 1.375,
        beta: 2.125,
        gamma: 1.,
        delta: 1.75,
    }
}
#[test]
fn future_and_history_recurrences_share_one_exact_work_budget() {
    let last = History {
        opportunities: 1,
        last_repeat_opportunity: 1,
        repeat_purchases: 1,
        weight: 1.,
    };
    assert!(bgbb::predict(p(), last, 1_000_000).is_ok());
    for future in [1_000_001, u32::MAX] {
        assert_eq!(
            bgbb::predict(p(), last, future).unwrap_err().to_string(),
            "BG/BB forecast exceeds the 1000000-step work budget."
        );
    }
    let lag = History {
        opportunities: 20,
        last_repeat_opportunity: 3,
        repeat_purchases: 2,
        weight: 1.,
    };
    assert!(bgbb::predict(p(), lag, 1_000_000 - 34).is_ok());
    assert!(bgbb::predict(p(), lag, 1_000_000 - 33).is_err());
    // Huge histories must not enter either historical dropout loop, even at zero horizon.
    let huge = History {
        opportunities: u32::MAX,
        last_repeat_opportunity: 1,
        repeat_purchases: 1,
        weight: 1.,
    };
    assert_eq!(
        bgbb::predict(p(), huge, 0).unwrap_err().to_string(),
        "BG/BB forecast exceeds the 1000000-step work budget."
    );
    let half = History {
        opportunities: 500_000,
        last_repeat_opportunity: 0,
        repeat_purchases: 0,
        weight: 1.,
    };
    assert!(bgbb::predict(p(), half, 0).is_ok());
    let over = History {
        opportunities: 500_001,
        ..half
    };
    assert!(bgbb::predict(p(), over, 0).is_err());
}
#[test]
fn existing_admission_refusals_stay_in_force() {
    let h = History {
        opportunities: 1,
        last_repeat_opportunity: 1,
        repeat_purchases: 1,
        weight: 1.,
    };
    let tiny = Parameters {
        beta: f64::from_bits(1),
        ..p()
    };
    // Summed from left to right, beta + n - x rounded to zero here and the calls
    // refused. Each shape is now beta plus an exact integer, so they answer. As
    // beta -> 0 with n = tx = x = 1 the likelihood tends to delta / (gamma + delta)
    // = 7/11, and P(alive) and the one-period expected purchases to
    // (delta + 1) / (gamma + delta + 1) = 11/15; the corrections are of relative
    // order beta. ln B(alpha, beta) is near 744 here, where the spacing of
    // binary64 numbers is 1.1e-13, hence a tolerance of 1e-12.
    let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} against {b}");
    close(bgbb::log_likelihood(tiny, h).unwrap(), (7f64 / 11.).ln());
    let forecast = bgbb::predict(tiny, h, 1).unwrap();
    close(forecast.probability_active_next_opportunity, 11. / 15.);
    close(forecast.expected_purchases, 11. / 15.);
    assert!(
        bgbb::predict(
            p(),
            History {
                opportunities: 4,
                last_repeat_opportunity: 2,
                repeat_purchases: 0,
                weight: 1.
            },
            1
        )
        .is_err()
    );
    assert!(
        bgbb::predict(Parameters { alpha: 0., ..p() }, h, u32::MAX)
            .unwrap_err()
            .to_string()
            .contains("parameters")
    );
    assert!(
        bgbb::predict(
            p(),
            History {
                opportunities: 0,
                ..h
            },
            u32::MAX
        )
        .unwrap_err()
        .to_string()
        .contains("Require n")
    );
}
#[test]
fn exact_gamma_one_harmonic_identity_is_preserved() {
    use num_rational::BigRational as Q;
    use num_traits::ToPrimitive;
    let h = History {
        opportunities: 1,
        last_repeat_opportunity: 1,
        repeat_purchases: 1,
        weight: 1.,
    };
    for periods in [0, 1, 2, 7, 29, 129, 513] {
        let exact = (1..=periods).fold(Q::from_integer(0.into()), |s, j| {
            s + Q::new(11.into(), (11 + 4 * j).into())
        }) * Q::new(19.into(), 36.into());
        let want = exact.to_f64().unwrap();
        let got = bgbb::predict(p(), h, periods).unwrap();
        assert!((got.probability_active_next_opportunity - 11. / 15.).abs() <= 2e-12);
        assert!((got.expected_purchases - want).abs() <= 2e-11 * want.abs().max(1.));
    }
}

// Boundary cases of the work budget and the order of the checks.
#[test]
fn exact_work_bound_and_validation_order() {
    let h = History {
        opportunities: 1,
        last_repeat_opportunity: 1,
        repeat_purchases: 1,
        weight: 1.,
    };
    assert!(bgbb::predict(p(), h, 1_000_000).is_ok());
    for f in [1_000_001, u32::MAX] {
        assert!(
            bgbb::predict(p(), h, f)
                .unwrap_err()
                .to_string()
                .contains("work budget")
        );
    }
    let stale = History {
        opportunities: 20,
        last_repeat_opportunity: 3,
        repeat_purchases: 2,
        weight: 1.,
    };
    assert!(bgbb::predict(p(), stale, 999966).is_ok());
    assert!(
        bgbb::predict(p(), stale, 999967)
            .unwrap_err()
            .to_string()
            .contains("work budget")
    );
    let huge = History {
        opportunities: u32::MAX,
        last_repeat_opportunity: 1,
        repeat_purchases: 1,
        weight: 1.,
    };
    assert!(
        bgbb::predict(p(), huge, 0)
            .unwrap_err()
            .to_string()
            .contains("work budget")
    );
    assert!(
        bgbb::predict(Parameters { alpha: 0., ..p() }, h, u32::MAX)
            .unwrap_err()
            .to_string()
            .contains("parameters")
    );
}

#[test]
fn a_work_count_that_wraps_in_u32_arithmetic_still_refuses() {
    // 2 (n - tx) = 2^32, which wraps to 0 in u32 arithmetic; the count is summed in u64.
    let h = History {
        opportunities: 2_147_483_649,
        last_repeat_opportunity: 1,
        repeat_purchases: 1,
        weight: 1.,
    };
    assert!(
        bgbb::predict(p(), h, 0)
            .unwrap_err()
            .to_string()
            .contains("work budget")
    );
}

#[test]
fn direct_historical_recurrences_refuse_a_compact_extreme_history() {
    let huge = History {
        opportunities: u32::MAX,
        last_repeat_opportunity: 0,
        repeat_purchases: 0,
        weight: 1.,
    };
    let expected = "BG/BB history exceeds the 1000000-step work budget.";
    for refused in [
        huge,
        History {
            opportunities: 1_000_001,
            last_repeat_opportunity: 0,
            repeat_purchases: 0,
            weight: 1.,
        },
    ] {
        assert_eq!(
            bgbb::log_likelihood(p(), refused).unwrap_err().to_string(),
            expected
        );
        assert_eq!(
            bgbb::history_probability_no_heterogeneity(refused, 0.5, 0.2)
                .unwrap_err()
                .to_string(),
            expected
        );
        assert_eq!(
            bgbb::probability_active_next_opportunity_no_heterogeneity(refused, 0.5, 0.2)
                .unwrap_err()
                .to_string(),
            expected
        );
    }

    // Exact inclusive boundary: 1,000,000 steps are admitted.
    let at_limit = History {
        opportunities: 1_000_000,
        last_repeat_opportunity: 0,
        repeat_purchases: 0,
        weight: 1.,
    };
    assert!(bgbb::log_likelihood(p(), at_limit).is_ok());
    assert!(bgbb::history_probability_no_heterogeneity(at_limit, 0.5, 0.2).is_ok());
    assert!(bgbb::probability_active_next_opportunity_no_heterogeneity(at_limit, 0.5, 0.2).is_ok());
}

#[test]
fn fit_refuses_single_and_aggregate_excessive_recurrence_work() {
    let huge = History {
        opportunities: u32::MAX,
        last_repeat_opportunity: 0,
        repeat_purchases: 0,
        weight: 1.,
    };
    let err = bgbb::fit(&[huge]).unwrap_err();
    assert_eq!(err.kind(), marketing::ErrorKind::WorkLimit);
    let expected = "BG/BB fit exceeds its historical recurrence work budget. Pool observation periods \
         (for example daily into weekly) or set a higher `max_work_steps` with \
         `bgbb::fit_with_options`.";
    assert_eq!(err.to_string(), expected);

    // Multiple distinct histories whose per-evaluation gap sum exceeds the default
    // 4,000,000,000-step budget refuse before executing any recurrence loop.
    let aggregate = [
        History {
            opportunities: 2_000_000_001,
            last_repeat_opportunity: 0,
            repeat_purchases: 0,
            weight: 1.,
        },
        History {
            opportunities: 2_000_000_001,
            last_repeat_opportunity: 1,
            repeat_purchases: 1,
            weight: 1.,
        },
    ];
    let agg_err = bgbb::fit(&aggregate).unwrap_err();
    assert_eq!(agg_err.kind(), marketing::ErrorKind::WorkLimit);
    assert_eq!(agg_err.to_string(), expected);

    // Realistic multi-period cohorts (e.g. sum(n - tx) = 1,401) stay admitted.
    let admitted = [
        History {
            opportunities: 700,
            last_repeat_opportunity: 0,
            repeat_purchases: 0,
            weight: 1.,
        },
        History {
            opportunities: 701,
            last_repeat_opportunity: 0,
            repeat_purchases: 0,
            weight: 1.,
        },
    ];
    let ok_fit = bgbb::fit(&admitted).unwrap();
    assert!(ok_fit.diagnostics().work_steps > 0);
    assert!(ok_fit.diagnostics().work_steps <= bgbb::FitOptions::default().max_work_steps);

    // Zero-step histories fit even with zero step budget, while one historical step requires
    // at least 1 step in max_work_steps.
    let zero_steps = [
        History::new(4, 4, 4).with_weight(10.),
        History::new(6, 6, 6).with_weight(10.),
    ];
    let zero_fit = bgbb::fit_with_options(&zero_steps, bgbb::FitOptions::new(0)).unwrap();
    assert_eq!(zero_fit.diagnostics().work_steps, 0);
    assert!(zero_fit.diagnostics().evaluations > 0);

    // Single-step base (sum(n - tx) = 1): each evaluation performs 1 recurrence step, so the
    // budget refuses at exact step `exact_steps - 1` and admits `exact_steps`.
    let one_step = [
        History::new(3, 2, 1).with_weight(5.),
        History::new(4, 4, 4).with_weight(5.),
    ];
    let exact = bgbb::fit(&one_step).unwrap();
    let total = exact.diagnostics().work_steps;
    assert!(total > 1);
    let at_exact = bgbb::fit_with_options(&one_step, bgbb::FitOptions::new(total)).unwrap();
    assert_eq!(at_exact.diagnostics().work_steps, total);
    assert_eq!(
        at_exact.parameters().alpha.to_bits(),
        exact.parameters().alpha.to_bits()
    );
    for tight in [0, 1, total / 2, total - 1] {
        let e = bgbb::fit_with_options(&one_step, bgbb::FitOptions::new(tight)).unwrap_err();
        assert_eq!(e.kind(), marketing::ErrorKind::WorkLimit);
    }

    // Identified base exercising Phase 1 + limit models + primary Newton search + derivative screen.
    let multi = [
        History::new(8, 0, 0).with_weight(35.),
        History::new(8, 2, 1).with_weight(14.),
        History::new(8, 4, 2).with_weight(18.),
        History::new(8, 6, 4).with_weight(12.),
        History::new(8, 8, 6).with_weight(20.),
    ];
    let multi_fit = bgbb::fit(&multi).unwrap();
    let multi_steps = multi_fit.diagnostics().work_steps;
    assert_eq!(multi_steps % 20, 0);
    assert!(bgbb::fit_with_options(&multi, bgbb::FitOptions::new(multi_steps)).is_ok());
    let multi_err =
        bgbb::fit_with_options(&multi, bgbb::FitOptions::new(multi_steps - 1)).unwrap_err();
    assert_eq!(multi_err.kind(), marketing::ErrorKind::WorkLimit);

    // A zero-weight history adds neither likelihood work nor a distinct history,
    // and a positive-weight history whose pooled relative weight underflows to
    // zero adds no likelihood work (even though it stays in the grouped map),
    // even when their gap alone would exceed every work budget.
    let ordinary = History {
        opportunities: 1,
        last_repeat_opportunity: 1,
        repeat_purchases: 1,
        weight: 1.,
    };
    let base = bgbb::fit(&[ordinary]).unwrap();
    let with_zero = bgbb::fit(&[ordinary, History { weight: 0., ..huge }]).unwrap();
    assert_eq!(
        [
            base.parameters().alpha,
            base.parameters().beta,
            base.parameters().gamma,
            base.parameters().delta,
            base.log_likelihood(),
        ]
        .map(f64::to_bits),
        [
            with_zero.parameters().alpha,
            with_zero.parameters().beta,
            with_zero.parameters().gamma,
            with_zero.parameters().delta,
            with_zero.log_likelihood(),
        ]
        .map(f64::to_bits)
    );
    assert_eq!(
        (base.converged(), base.status(), base.distinct_histories()),
        (
            with_zero.converged(),
            with_zero.status(),
            with_zero.distinct_histories()
        )
    );

    let heavy = History {
        weight: 1e300,
        ..ordinary
    };
    let base_heavy = bgbb::fit(&[heavy]).unwrap();
    let with_underflow = bgbb::fit(&[
        heavy,
        History {
            weight: 1e-100,
            ..huge
        },
    ])
    .unwrap();
    assert_eq!(
        [
            base_heavy.parameters().alpha,
            base_heavy.parameters().beta,
            base_heavy.parameters().gamma,
            base_heavy.parameters().delta,
            base_heavy.log_likelihood(),
        ]
        .map(f64::to_bits),
        [
            with_underflow.parameters().alpha,
            with_underflow.parameters().beta,
            with_underflow.parameters().gamma,
            with_underflow.parameters().delta,
            with_underflow.log_likelihood(),
        ]
        .map(f64::to_bits)
    );
}
