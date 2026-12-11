#[path = "support/refused.rs"]
mod refused;
use marketing::tsb::{self, OutputBudget, Parameters, State};
use refused::Refused;

fn params(a: f64, b: f64) -> Parameters {
    Parameters::new(a, b).unwrap()
}
fn budget() -> OutputBudget {
    OutputBudget::new(64 * 1024 * 1024, 1_000_000)
}
fn close(actual: f64, expected: f64) {
    let tolerance = 8e-14 * expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tolerance,
        "{actual} != {expected}"
    );
}

#[test]
fn supplied_state_exact_rational_recurrence_and_phase() {
    let initial = State::from_known(params(0.5, 0.25), 8., 0.5).unwrap();
    let fit = tsb::filter_from_state(initial, &[0., 16., 0., 4.], budget()).unwrap();
    let probabilities = [3. / 8., 17. / 32., 51. / 128., 281. / 512.];
    let sizes = [8., 12., 12., 8.];
    let rates = [3., 51. / 8., 153. / 32., 281. / 64.];
    let fitted = [4., 3., 51. / 8., 153. / 32.];
    for (i, step) in fit.steps.iter().enumerate() {
        assert_eq!(step.one_step.unwrap().rate, fitted[i]);
        assert_eq!(step.after.probability, probabilities[i]);
        assert_eq!(step.after.positive_size, Some(sizes[i]));
        assert_eq!(step.after.rate, rates[i]);
    }
    assert_eq!(fit.final_state.observed_periods(), 4);
    assert_eq!(initial.observed_periods(), 0);
}

#[test]
fn causal_start_keeps_size_absent_and_updates_first_later_positive_probability() {
    let fit = tsb::filter(params(0.5, 0.25), &[0., 0., 8., 0., 4.], budget()).unwrap();
    assert_eq!(fit.steps[0].one_step, None);
    assert_eq!(fit.steps[0].after.positive_size, None);
    assert_eq!(fit.steps[1].one_step.unwrap().rate, 0.);
    assert_eq!(fit.steps[1].after.positive_size, None);
    assert_eq!(fit.steps[2].one_step.unwrap().rate, 0.);
    assert_eq!(fit.steps[2].after.positive_size, Some(8.));
    assert_eq!(fit.steps[2].after.probability, 0.25);
    assert_eq!(fit.steps[2].after.rate, 2.);
    assert_eq!(fit.steps[3].after.rate, 1.5);
    assert_eq!(fit.steps[4].after.positive_size, Some(6.));
    assert_eq!(fit.steps[4].after.probability, 25. / 64.);
    assert_eq!(fit.steps[4].after.rate, 75. / 32.);
    let first_positive = tsb::filter(params(0.5, 0.25), &[8.], budget()).unwrap();
    assert_eq!(first_positive.steps[0].one_step, None);
    assert_eq!(first_positive.steps[0].after.rate, 8.);
}

#[test]
fn streaming_batch_and_every_prefix_are_identical_without_future_seeding() {
    let y = [0., 0., 5., 0., 0., 12., 1., 0., 30., 0.];
    for a in [0., 0.125, 0.5, 1.] {
        for b in [0., 0.25, 0.75, 1.] {
            let p = params(a, b);
            let whole = tsb::filter(p, &y, budget()).unwrap();
            let mut streaming = State::new(p);
            assert_eq!(streaming.current(), None);
            for i in 0..y.len() {
                assert_eq!(streaming.observe(y[i]).unwrap(), whole.steps[i]);
                let prefix = tsb::filter(p, &y[..=i], budget()).unwrap();
                assert_eq!(prefix.final_state, streaming);
                assert_eq!(prefix.steps, whole.steps[..=i]);
            }
            let mut chunks = State::new(p);
            chunks.observe_all(&y[..3]).unwrap();
            chunks.observe_all(&[]).unwrap();
            chunks.observe_all(&y[3..]).unwrap();
            assert_eq!(chunks, streaming);
        }
    }
}

#[test]
fn future_is_flat_and_only_actual_zeros_decay_probability() {
    let mut state = State::from_known(params(0.5, 0.25), 8., 0.5).unwrap();
    let before = state;
    assert_eq!(state.forecast(4000, budget()).unwrap(), vec![4.; 4000]);
    assert_eq!(state, before);
    assert!(state.forecast(0, budget()).unwrap().is_empty());
    for k in 1..=30 {
        state.observe(0.).unwrap();
        assert_eq!(state.current().unwrap().positive_size, Some(8.));
        close(state.current().unwrap().probability, 0.5 * 0.75_f64.powi(k));
        close(state.current().unwrap().rate, 4. * 0.75_f64.powi(k));
    }
    let rate = state.current().unwrap().rate;
    assert_eq!(state.forecast(5, budget()).unwrap(), vec![rate; 5]);
}

#[test]
fn all_zero_route_never_invents_positive_size_or_certainty() {
    for p in [params(0., 0.), params(0.2, 0.8), params(1., 1.)] {
        let fit = tsb::filter(p, &[0.; 17], budget()).unwrap();
        let explicit = State::from_zero_history(p, 17).unwrap();
        assert_eq!(fit.final_state, explicit);
        assert_eq!(explicit.current().unwrap().positive_size, None);
        assert_eq!(explicit.current().unwrap().probability, 0.);
        assert_eq!(explicit.forecast(3, budget()).unwrap(), [0.; 3]);
        assert!(State::from_zero_history(p, 0).is_err());
    }
}

#[test]
fn coefficient_endpoints_keep_or_replace_their_own_component() {
    let y = [0., 16., 0., 4.];
    let frozen = tsb::filter_from_state(
        State::from_known(params(0., 0.), 8., 0.5).unwrap(),
        &y,
        budget(),
    )
    .unwrap();
    assert!(frozen.steps.iter().all(|s| s.after.rate == 4.));
    let size_frozen = tsb::filter_from_state(
        State::from_known(params(0., 1.), 8., 0.5).unwrap(),
        &y,
        budget(),
    )
    .unwrap();
    assert_eq!(
        size_frozen
            .steps
            .iter()
            .map(|s| s.after.rate)
            .collect::<Vec<_>>(),
        [0., 8., 0., 8.]
    );
    let probability_frozen = tsb::filter_from_state(
        State::from_known(params(1., 0.), 8., 0.5).unwrap(),
        &y,
        budget(),
    )
    .unwrap();
    assert_eq!(
        probability_frozen
            .steps
            .iter()
            .map(|s| s.after.rate)
            .collect::<Vec<_>>(),
        [4., 8., 8., 2.]
    );
    let naive = tsb::filter(params(1., 1.), &y, budget()).unwrap();
    for (i, step) in naive.steps.iter().enumerate() {
        assert_eq!(step.after.rate, y[i]);
        assert_eq!(
            step.one_step.map(|v| v.rate),
            i.checked_sub(1).map(|j| y[j])
        );
    }
    let late = tsb::filter(params(0., 0.), &[0., 0., 8.], budget()).unwrap();
    assert_eq!(late.final_state.current().unwrap().positive_size, Some(8.));
    assert_eq!(late.final_state.current().unwrap().rate, 0.);
}

#[test]
fn scale_equivariance_across_representable_units() {
    let y = [0., 12., 0., 4., 64., 0., 2.];
    let reference = tsb::filter(params(0.25, 0.5), &y, budget()).unwrap();
    for scale in [1e-200, 0.125, 8., 1e200] {
        let scaled = y.map(|v| v * scale);
        let actual = tsb::filter(params(0.25, 0.5), &scaled, budget()).unwrap();
        for (a, e) in actual.steps.iter().zip(&reference.steps) {
            assert_eq!(a.after.probability, e.after.probability);
            close(a.after.rate, e.after.rate * scale);
            assert_eq!(
                a.after.positive_size.is_some(),
                e.after.positive_size.is_some()
            );
            if let Some(size) = a.after.positive_size {
                close(size, e.after.positive_size.unwrap() * scale);
            }
        }
    }
}

#[test]
fn one_step_score_uses_same_periods_as_naive_and_never_post_observation_values() {
    let y: [f64; 4] = [8., 0., 16., 0.];
    let fit = tsb::filter(params(0.5, 0.25), &y, budget()).unwrap();
    let predicted: Vec<_> = fit
        .steps
        .iter()
        .map(|s| s.one_step.map(|p| p.rate))
        .collect();
    assert_eq!(predicted, [None, Some(8.), Some(6.), Some(39. / 4.)]);
    let mut tsb_squared = 0.;
    let mut naive_squared = 0.;
    for i in 1..y.len() {
        tsb_squared += (predicted[i].unwrap() - y[i]).powi(2);
        naive_squared += (y[i - 1] - y[i]).powi(2);
    }
    assert_eq!(tsb_squared, 4145. / 16.);
    assert_eq!(naive_squared, 576.);
}

#[test]
fn invalid_domains_are_refused_and_each_update_is_atomic() {
    for bad in [-1., 1.00001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Parameters::new(bad, 0.5).is_err());
        assert!(Parameters::new(0.5, bad).is_err());
        assert!(State::from_known(params(0.5, 0.5), 2., bad).is_err());
    }
    for bad in [0., -1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(State::from_known(params(0.5, 0.5), bad, 0.5).is_err());
    }
    for bad in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for mut state in [
            State::new(params(0.5, 0.5)),
            State::from_known(params(0.5, 0.5), 2., 0.5).unwrap(),
        ] {
            let before = state;
            assert!(state.observe(bad).is_err());
            assert_eq!(state, before);
            assert!(state.observe_all(&[8., 0., bad]).is_err());
            assert_eq!(state, before);
        }
    }
    assert!(tsb::filter(params(0.5, 0.5), &[], budget()).is_err());
    assert!(State::new(params(0.5, 0.5)).forecast(2, budget()).is_err());
    let mut count_limit = State::from_zero_history(params(0.5, 0.5), usize::MAX).unwrap();
    let before = count_limit;
    assert!(count_limit.observe(1.).is_err());
    assert_eq!(count_limit, before);
    assert_eq!(params(0.25, 0.75).alpha_size(), 0.25);
    assert_eq!(params(0.25, 0.75).beta_probability(), 0.75);
}

#[test]
fn extreme_finite_convex_updates_do_not_overflow_and_subnormals_stay_positive() {
    let mut state = State::from_known(params(0.5, 0.), f64::MAX, 1.).unwrap();
    state.observe(f64::MAX).unwrap();
    assert_eq!(state.current().unwrap().rate, f64::MAX);
    state.observe(f64::MAX / 2.).unwrap();
    close(state.current().unwrap().rate, f64::MAX * 0.75);
    let tiny = f64::from_bits(1);
    assert_eq!(
        State::from_known(params(0., 0.), tiny, 1.)
            .unwrap()
            .current()
            .unwrap()
            .rate,
        tiny
    );
    let small_coefficient = params(tiny, tiny);
    let mut rare = State::from_zero_history(small_coefficient, 1).unwrap();
    assert_eq!(rare.observe(1.).unwrap().after.probability, tiny);
    assert_eq!(rare.current().unwrap().rate, tiny);
    let mut high = State::from_known(params(0.5, 0.5), f64::MAX, 1.).unwrap();
    high.observe(tiny).unwrap();
    assert!(high.current().unwrap().rate.is_finite());
}

#[test]
fn unrepresentable_positive_probability_and_rate_refuse_without_state_changes() {
    let tiny = f64::from_bits(1);
    assert!(
        matches!(State::from_known(params(0.5, 0.5), tiny, 0.25), Err(message) if message.to_string().starts_with("unsupported TSB numeric range: "))
    );
    let mut probability = State::from_known(params(0.5, 0.75), 4., tiny).unwrap();
    let before = probability;
    assert!(
        matches!(probability.observe(0.), Err(message) if message.to_string().starts_with("unsupported TSB numeric range: "))
    );
    assert_eq!(probability, before);
    let mut rate = State::from_known(params(0.5, 0.75), tiny, 1.).unwrap();
    let before = rate;
    assert!(
        matches!(rate.observe(0.), Err(message) if message.to_string().starts_with("unsupported TSB numeric range: "))
    );
    assert_eq!(rate, before);
    assert!(rate.observe_all(&[2., tiny, -1.]).is_err());
    assert_eq!(rate, before);
    let mut true_zero = State::from_known(params(0.5, 1.), tiny, 1.).unwrap();
    assert_eq!(true_zero.observe(0.).unwrap().after.rate, 0.);
    let mut zero_p = State::from_known(params(0., 0.), tiny, 0.).unwrap();
    assert_eq!(zero_p.observe(tiny).unwrap().after.rate, 0.);
}

#[test]
fn checked_output_and_work_budgets_apply_before_large_allocations() {
    let p = params(0.5, 0.5);
    let state = State::from_known(p, 4., 0.5).unwrap();
    let none = OutputBudget::new(0, usize::MAX);
    assert!(
        matches!(tsb::filter(p, &[1.], none), Err(message) if message.to_string().starts_with("TSB resource limit: "))
    );
    assert!(state.forecast(1, none).is_err());
    assert!(state.forecast(0, none).unwrap().is_empty());
    let no_work = OutputBudget::new(usize::MAX, 0);
    assert!(tsb::filter(p, &[1.], no_work).is_err());
    assert!(state.forecast(1, no_work).is_err());
    let unlimited = OutputBudget::new(usize::MAX, usize::MAX);
    assert!(
        matches!(state.forecast(usize::MAX, unlimited), Err(message) if message.to_string().starts_with("TSB resource limit: "))
    );
    let one = OutputBudget::new(std::mem::size_of::<tsb::Step>(), 1);
    assert_eq!(tsb::filter(p, &[2.], one).unwrap().steps.len(), 1);
    assert!(tsb::filter(p, &[2., 3.], one).is_err());
}

#[test]
fn observed_period_counter_overflow_refuses_and_keeps_state() {
    let mut state = State::from_zero_history(params(0.5, 0.5), usize::MAX).unwrap();
    let before = state;
    assert_eq!(
        state.observe(0.),
        Refused("TSB resource limit: observed period counter overflow")
    );
    assert_eq!(state, before);
    assert_eq!(
        state.observe_all(&[1.]),
        Refused("TSB resource limit: observed period counter overflow")
    );
    assert_eq!(state, before);
}

#[test]
fn forecast_before_any_observation_or_supplied_state_refuses() {
    let state = State::new(params(0.5, 0.5));
    for horizon in [0, 1, 3] {
        assert_eq!(
            state.forecast(horizon, budget()),
            Refused("TSB has neither observations nor a supplied initial state")
        );
    }
}

// On a 64-bit target this request passes the byte and step checks, because it
// asks for isize::MAX - 7 bytes, but no allocator can supply 8 EiB.
#[cfg(target_pointer_width = "64")]
#[test]
fn failed_allocation_refuses_with_its_own_message() {
    let state = State::from_known(params(0.5, 0.5), 4., 0.5).unwrap();
    let unlimited = OutputBudget::new(usize::MAX, usize::MAX);
    let horizon = isize::MAX as usize / std::mem::size_of::<f64>();
    assert_eq!(
        state.forecast(horizon, unlimited),
        Refused("TSB resource limit: output allocation failed")
    );
    assert_eq!(
        state.forecast(horizon + 1, unlimited),
        Refused(
            "TSB resource limit: requested output exceeds byte budget or addressable allocation"
        )
    );
    assert_eq!(
        state.forecast(usize::MAX, unlimited),
        Refused("TSB resource limit: output byte count overflow")
    );
}
