use marketing::ets::{Model, Parameters, State, Trend, filter, forecast};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-11, "{a} != {b}");
}
fn model(trend: Trend, period: Option<usize>) -> Model {
    Model {
        trend,
        seasonal_period: period,
    }
}
fn params(trend: Trend, season: bool) -> Parameters {
    Parameters {
        alpha: 0.5,
        beta: (trend != Trend::None).then_some(0.125),
        gamma: season.then_some(0.25),
        phi: (trend == Trend::DampedAdditive).then_some(0.5),
    }
}
fn state(trend: Trend, season: bool) -> State {
    State {
        level: 10.,
        trend: (trend != Trend::None).then_some(2.),
        seasons: if season { vec![1., -1.] } else { vec![] },
        phase: 0,
    }
}
#[test]
fn exact_innovation_update_and_immediate_damping() {
    let m = model(Trend::DampedAdditive, Some(2));
    let p = params(m.trend, true);
    let r = filter(&[14., 11.], m, p, &state(m.trend, true)).unwrap();
    assert_eq!(r.fitted(), &[12., 11.625]);
    assert_eq!(r.residuals(), &[2., -0.625]);
    close(r.final_state().level, 12.3125);
    close(r.final_state().trend.unwrap(), 0.546875);
    assert_eq!(r.final_state().seasons, vec![1.5, -1.15625]);
    assert_eq!(r.final_state().phase, 0);
    close(r.sse(), 4.390625);
    let f = r.forecast(5).unwrap();
    close(f[0], 14.0859375);
    close(f[1], 11.56640625);
    close(f[4], 14.34228515625);
}
#[test]
fn all_six_forms_predict_from_old_states() {
    for t in [Trend::None, Trend::Additive, Trend::DampedAdditive] {
        for s in [false, true] {
            let m = model(t, s.then_some(2));
            let p = params(t, s);
            let initial = state(t, s);
            let b = match t {
                Trend::None => 0.,
                Trend::Additive => 2.,
                Trend::DampedAdditive => 1.,
            };
            let prediction = 10. + b + f64::from(s);
            let r = filter(&[prediction + 4.], m, p, &initial).unwrap();
            close(r.fitted()[0], prediction);
            close(r.final_state().level, 12. + b);
            if t != Trend::None {
                close(r.final_state().trend.unwrap(), b + 0.5);
            }
            if s {
                close(r.final_state().seasons[0], 2.);
                assert_eq!(r.final_state().phase, 1);
            }
            close(r.sse(), 16.);
            close(r.innovation_variance(), 16.);
            close(
                r.log_likelihood().unwrap(),
                -0.5 * ((2. * std::f64::consts::PI).ln() + 1. + 16_f64.ln()),
            );
        }
    }
}
#[test]
fn chronological_phase_cycles_without_normalization_or_clamp() {
    let m = model(Trend::None, Some(3));
    let p = Parameters {
        alpha: 0.,
        beta: None,
        gamma: Some(0.),
        phi: None,
    };
    let initial = State {
        level: -5.,
        trend: None,
        seasons: vec![1., 3., 7.],
        phase: 1,
    };
    assert_eq!(
        forecast(m, p, &initial, 8).unwrap(),
        vec![-2., 2., -4., -2., 2., -4., -2., 2.]
    );
    let r = filter(&[-2., 2.], m, p, &initial).unwrap();
    assert_eq!(r.final_state().phase, 0);
    assert_eq!(r.sse(), 0.);
    assert_eq!(r.innovation_variance(), 0.);
    assert_eq!(r.log_likelihood(), None);
    assert_eq!(r.forecast(4).unwrap(), vec![-4., -2., 2., -4.]);
}
#[test]
fn undamped_forecasts_and_zero_horizon() {
    let m = model(Trend::Additive, None);
    let mut p = params(m.trend, false);
    p.alpha = 0.;
    p.beta = Some(0.);
    assert_eq!(
        forecast(m, p, &state(m.trend, false), 3).unwrap(),
        vec![12., 14., 16.]
    );
    assert!(
        forecast(m, p, &state(m.trend, false), 0)
            .unwrap()
            .is_empty()
    );
    let mut damped = p;
    damped.phi = Some(1.);
    assert_eq!(
        forecast(
            model(Trend::DampedAdditive, None),
            damped,
            &state(m.trend, false),
            3
        )
        .unwrap(),
        vec![12., 14., 16.]
    );
}
#[test]
fn rejects_irrelevant_dimensions_nonfinite_and_arithmetic_failure() {
    let m = model(Trend::None, None);
    let p = params(m.trend, false);
    let s = state(m.trend, false);
    assert!(filter(&[], m, p, &s).is_err());
    assert!(filter(&[f64::NAN], m, p, &s).is_err());
    for x in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        let mut bad = p;
        bad.alpha = x;
        assert!(filter(&[1.], m, bad, &s).is_err());
    }
    let mut bad = p;
    bad.beta = Some(0.);
    assert!(filter(&[1.], m, bad, &s).is_err());
    bad = p;
    bad.gamma = Some(0.);
    assert!(filter(&[1.], m, bad, &s).is_err());
    bad = p;
    bad.phi = Some(1.);
    assert!(filter(&[1.], m, bad, &s).is_err());
    let mut bad_state = s.clone();
    bad_state.trend = Some(0.);
    assert!(filter(&[1.], m, p, &bad_state).is_err());
    bad_state = s.clone();
    bad_state.seasons = vec![0.];
    assert!(filter(&[1.], m, p, &bad_state).is_err());
    bad_state = s.clone();
    bad_state.phase = 1;
    assert!(forecast(m, p, &bad_state, 0).is_err());
    for period in [0, 1, usize::MAX] {
        assert!(filter(&[1.], model(Trend::None, Some(period)), p, &s).is_err());
    }
    assert!(filter(&[1e308], m, p, &s).is_err());
    assert!(filter(&[1e-200], m, p, &State { level: 0., ..s }).is_err());
}
#[test]
fn translation_scaling_and_chunked_state_laws() {
    for t in [Trend::None, Trend::Additive, Trend::DampedAdditive] {
        for seasonal in [false, true] {
            let m = model(t, seasonal.then_some(2));
            let p = params(t, seasonal);
            let s = state(t, seasonal);
            let y = [11., 13., 8., 17., 9., 12., -2.];
            let r = filter(&y, m, p, &s).unwrap();
            let first = filter(&y[..3], m, p, &s).unwrap();
            let second = filter(&y[3..], m, p, first.final_state()).unwrap();
            assert_eq!(r.final_state(), second.final_state());
            assert_eq!(&r.fitted()[3..], second.fitted());
            for scale in [-3., 0.5] {
                let mut changed = s.clone();
                changed.level = scale * s.level + 20.;
                changed.trend = s.trend.map(|b| scale * b);
                changed.seasons = s.seasons.iter().map(|v| scale * v).collect();
                let data: Vec<_> = y.iter().map(|v| scale * v + 20.).collect();
                let rr = filter(&data, m, p, &changed).unwrap();
                for (a, b) in rr.fitted().iter().zip(r.fitted()) {
                    close(*a, scale * b + 20.);
                }
                for (a, b) in rr.residuals().iter().zip(r.residuals()) {
                    close(*a, scale * b);
                }
                close(rr.sse(), scale * scale * r.sse());
                close(
                    rr.log_likelihood().unwrap(),
                    r.log_likelihood().unwrap() - y.len() as f64 * scale.abs().ln(),
                );
                for (a, b) in rr.forecast(9).unwrap().iter().zip(r.forecast(9).unwrap()) {
                    close(*a, scale * b + 20.);
                }
            }
        }
    }
}
#[test]
fn every_optional_parameter_and_state_is_validated() {
    let m = model(Trend::DampedAdditive, Some(2));
    let p = params(m.trend, true);
    let s = state(m.trend, true);
    for value in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, -0.01, 1.01] {
        let mut b = p;
        b.beta = Some(value);
        assert!(filter(&[1.], m, b, &s).is_err());
        b = p;
        b.gamma = Some(value);
        assert!(filter(&[1.], m, b, &s).is_err());
        b = p;
        b.phi = Some(value);
        assert!(forecast(m, b, &s, 0).is_err());
        let mut bs = s.clone();
        bs.level = value;
        if !value.is_finite() {
            assert!(filter(&[1.], m, p, &bs).is_err());
            bs = s.clone();
            bs.trend = Some(value);
            assert!(forecast(m, p, &bs, 0).is_err());
            bs = s.clone();
            bs.seasons[1] = value;
            assert!(filter(&[1.], m, p, &bs).is_err());
        }
    }
    for which in 0..3 {
        let mut b = p;
        match which {
            0 => b.beta = None,
            1 => b.gamma = None,
            _ => b.phi = None,
        };
        assert!(filter(&[1.], m, b, &s).is_err());
    }
    let mut b = p;
    b.phi = Some(0.);
    assert!(filter(&[1.], m, b, &s).is_err());
    b = p;
    b.beta = Some(0.51);
    assert!(filter(&[1.], m, b, &s).is_err());
    b = p;
    b.gamma = Some(0.51);
    assert!(filter(&[1.], m, b, &s).is_err());
    let mut bs = s.clone();
    bs.trend = None;
    assert!(filter(&[1.], m, p, &bs).is_err());
    bs = s.clone();
    bs.seasons.pop();
    assert!(filter(&[1.], m, p, &bs).is_err());
    bs = s.clone();
    bs.phase = 2;
    assert!(filter(&[1.], m, p, &bs).is_err());
    assert!(forecast(m, p, &s, usize::MAX).is_err());
    let mut b = p;
    b.alpha = 1.;
    b.beta = Some(1.);
    b.gamma = Some(0.);
    b.phi = Some(1.);
    assert!(filter(&[1.], m, b, &s).is_ok());
    b.alpha = 0.;
    b.beta = Some(0.);
    b.gamma = Some(1.);
    b.phi = Some(f64::from_bits(1));
    assert!(filter(&[1.], m, b, &s).is_ok());
}

#[test]
fn near_unit_damping_matches_geometric_sum_and_forecast_overflow_refuses() {
    let m = model(Trend::DampedAdditive, Some(2));
    let mut p = params(m.trend, true);
    p.phi = Some(1. - 1e-8);
    let s = state(m.trend, true);
    let f = forecast(m, p, &s, 31).unwrap();
    let phi = p.phi.unwrap();
    for h in 1..=31 {
        let sum = phi * (-(h as f64 * phi.ln()).exp_m1()) / (1. - phi);
        assert!((f[h - 1] - (10. + 2. * sum + s.seasons[(h - 1) % 2])).abs() < 1e-11);
    }
    let m = model(Trend::Additive, None);
    let p = params(m.trend, false);
    let s = State {
        level: 1e308,
        trend: Some(1e308),
        seasons: vec![],
        phase: 0,
    };
    assert!(forecast(m, p, &s, 1).is_err());
    assert!(filter(&[1.], m, p, &s).is_err());
}
