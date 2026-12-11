use marketing::ets::{Model, Parameters, State, Trend, filter};
#[test]
#[ignore = "realistic fixed-parameter ETS throughput; run optimized explicitly"]
fn additive_seasonal_million_observations() {
    let y: Vec<_> = (0..1_000_000)
        .map(|i| 100. + (i as f64 * 0.03).sin() + ((i % 12) as f64 - 5.5))
        .collect();
    let m = Model {
        trend: Trend::DampedAdditive,
        seasonal_period: Some(12),
    };
    let p = Parameters {
        alpha: 0.2,
        beta: Some(0.03),
        gamma: Some(0.1),
        phi: Some(0.95),
    };
    let s = State {
        level: 100.,
        trend: Some(0.01),
        seasons: (0..12).map(|i| i as f64 - 5.5).collect(),
        phase: 0,
    };
    let start = std::time::Instant::now();
    let r = filter(&y, m, p, &s).unwrap();
    eprintln!(
        "ETS million observations: {:?}, SSE {}",
        start.elapsed(),
        r.sse()
    );
    assert_eq!(r.fitted().len(), y.len());
    assert!(r.forecast(36).unwrap().iter().all(|x| x.is_finite()));
}

// One AAA and one AAdA fit at common periods and at the largest admitted
// period with the largest admitted budget. For these two forms every objective
// evaluation, every start and the qualification also run the stability test,
// whose work grows with the period and which the work admission does not count.
#[test]
#[ignore = "AAA and AAdA fit times with the stability test; run optimized explicitly"]
fn seasonal_trend_fit_times() {
    use marketing::ets::{FitOptions, fit_smoothing};
    let mut seed: u64 = 7;
    let mut noise = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) % 61) as f64 / 10. - 3.
    };
    for (period, n) in [
        (4, 400),
        (7, 728),
        (12, 240),
        (52, 520),
        (365, 730),
        (10_000, 20_000),
    ] {
        let seasons: Vec<f64> = (0..period)
            .map(|j| 10. * (j as f64 * std::f64::consts::TAU / period as f64).sin())
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|t| 100. + 0.05 * t as f64 + seasons[t % period] + noise())
            .collect();
        for trend in [Trend::Additive, Trend::DampedAdditive] {
            let model = Model {
                trend,
                seasonal_period: Some(period),
            };
            let k = if trend == Trend::Additive { 3 } else { 4 };
            // The default budget, and at the largest period the largest budget
            // the work admission accepts.
            let max_evaluations = if period == 10_000 {
                200_000_000 / n - 1 - 4 * k
            } else {
                FitOptions::default().max_evaluations
            };
            let initial = State {
                level: 100.,
                trend: Some(0.05),
                seasons: seasons.clone(),
                phase: 0,
            };
            let start = std::time::Instant::now();
            let mut options = FitOptions::default();
            options.max_evaluations = max_evaluations;
            let fit = fit_smoothing(&y, model, &initial, options).unwrap();
            let d = fit.diagnostics();
            eprintln!(
                "period {period}, n {n}, {trend:?}, budget {max_evaluations}: {:?}, {} evaluations, reasons {:?}",
                start.elapsed(),
                d.evaluations,
                d.reasons
            );
        }
    }
}
