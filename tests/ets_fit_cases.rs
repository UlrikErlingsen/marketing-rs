use marketing::ets::{
    FitOptions, FitReason, Model, Parameters, State, Trend, filter, fit_smoothing,
};
fn basic() -> (Model, State, Vec<f64>) {
    (
        Model {
            trend: Trend::None,
            seasonal_period: None,
        },
        State {
            level: 0.,
            trend: None,
            seasons: vec![],
            phase: 0,
        },
        vec![
            0.9, 1.2, 0.3, -0.4, -0.1, 0.7, 1.4, 0.2, -0.7, -0.5, 0.4, 1.2, 0.6, -0.8, -0.2, 0.9,
        ],
    )
}
#[test]
fn independently_recomputed_fit_and_normalized_mean_score() {
    let (m, s, y) = basic();
    let f = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
    assert!(f.diagnostics().successful(), "{:?}", f.diagnostics());
    let r = filter(&y, m, f.parameters(), &s).unwrap();
    assert_eq!(f.filter().sse(), r.sse());
    assert_eq!(f.filter().log_likelihood(), r.log_likelihood());
    let a = f.parameters().alpha;
    let z = (a - 1e-4) / 0.9998;
    let h = 1e-5;
    let objective = |z: f64| {
        let p = Parameters {
            alpha: 1e-4 + 0.9998 * z,
            beta: None,
            gamma: None,
            phi: None,
        };
        -filter(&y, m, p, &s).unwrap().log_likelihood().unwrap() / y.len() as f64
    };
    let score = (objective(z + h) - objective(z - h)) / (2. * h);
    assert!((f.diagnostics().score.as_ref().unwrap()[0] - score).abs() < 1e-8);
    assert!(score.abs() <= 1e-6);
    assert!(f.forecast(4).is_ok());
    let scaled_y: Vec<_> = y.iter().map(|v| v * 7.).collect();
    let scaled = fit_smoothing(&scaled_y, m, &s, FitOptions::default()).unwrap();
    assert!(scaled.diagnostics().successful());
    assert!((scaled.parameters().alpha - a).abs() < 1e-6);
    assert!(
        (scaled.filter().log_likelihood().unwrap() - f.filter().log_likelihood().unwrap()
            + y.len() as f64 * 7_f64.ln())
        .abs()
            < 1e-8
    );
}
#[test]
fn exhausted_and_bound_limited_fits_are_inspectable_but_refuse_forecasts() {
    let (m, s, y) = basic();
    let f = fit_smoothing(&y, m, &s, {
        let mut s = FitOptions::default();
        s.max_evaluations = 4;
        s
    })
    .unwrap();
    assert!(!f.diagnostics().successful());
    assert!(f.diagnostics().reasons.contains(&FitReason::WorkLimit));
    assert!(f.forecast(0).is_err());
    let f = fit_smoothing(&[1.; 30], m, &s, FitOptions::default()).unwrap();
    assert!(f.diagnostics().bound_limited.iter().any(|v| *v));
    assert!(!f.diagnostics().successful());
    assert!(f.forecast(1).is_err());
    assert!(f.filter().forecast(1).is_ok());
}
#[test]
fn fit_refuses_hidden_initialization_zero_variance_and_inadequate_data() {
    let (m, s, y) = basic();
    assert!(fit_smoothing(&[0.; 20], m, &s, FitOptions::default()).is_err());
    assert!(fit_smoothing(&[1.], m, &s, FitOptions::default()).is_err());
    assert!(
        fit_smoothing(&y, m, &s, {
            let mut s = FitOptions::default();
            s.max_evaluations = 0;
            s
        })
        .is_err()
    );
    assert!(
        fit_smoothing(&y, m, &s, {
            let mut s = FitOptions::default();
            s.max_evaluations = usize::MAX;
            s
        })
        .is_err()
    );
    let seasonal = Model {
        trend: Trend::DampedAdditive,
        seasonal_period: Some(4),
    };
    let initial = State {
        level: 0.,
        trend: Some(0.),
        seasons: vec![0.; 4],
        phase: 2,
    };
    assert!(fit_smoothing(&y[..7], seasonal, &initial, FitOptions::default()).is_err());
    let mut bad = s.clone();
    bad.level = f64::NAN;
    assert!(fit_smoothing(&y, m, &bad, FitOptions::default()).is_err());
}
