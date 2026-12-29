// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// Histories whose prediction errors are all exactly zero except the last one.
//
// On such a history the one-step predictions before the last period do not
// depend on the smoothing coefficients, because every update adds a multiple of
// a zero error. The sum of squared errors is the same for every coefficient, so
// the data cannot determine the level coefficient alpha. The forecast does
// depend on it: the last level is the old level plus alpha times the last error.
// A fit there may not qualify its forecast. For the level-only form, histories with
// a second error above the tolerance of `fit_smoothing` (8 * n * f64::EPSILON times
// the scale of the data and initial states) keep their forecast. The forms with
// more coefficients need more errors: see `tests/ets_open_coefficients.rs`.

use marketing::ets::{
    FitOptions, FitReason, Model, Parameters, State, Trend, filter, fit_smoothing,
};

const PERIOD: usize = 4;

fn forms() -> [(&'static str, Model); 6] {
    let model = |trend, seasonal_period| Model {
        trend,
        seasonal_period,
    };
    [
        ("ANN", model(Trend::None, None)),
        ("AAN", model(Trend::Additive, None)),
        ("AAdN", model(Trend::DampedAdditive, None)),
        ("ANA", model(Trend::None, Some(PERIOD))),
        ("AAA", model(Trend::Additive, Some(PERIOD))),
        ("AAdA", model(Trend::DampedAdditive, Some(PERIOD))),
    ]
}

fn initial(m: Model, level: f64) -> State {
    State {
        level,
        trend: (m.trend != Trend::None).then_some(0.),
        seasons: vec![0.; m.seasonal_period.unwrap_or(0)],
        phase: 0,
    }
}

fn parameters(m: Model, alpha: f64) -> Parameters {
    Parameters {
        alpha,
        beta: (m.trend != Trend::None).then_some(alpha / 2.),
        gamma: m.seasonal_period.map(|_| (1. - alpha) / 2.),
        phi: (m.trend == Trend::DampedAdditive).then_some(0.9),
    }
}

// Every history here has an exactly flat likelihood in alpha: two different
// level coefficients give the same sum of squares and different forecasts.
fn assert_flat_and_refused(name: &str, m: Model, s: &State, y: &[f64]) {
    let low = filter(y, m, parameters(m, 0.1), s).unwrap();
    let high = filter(y, m, parameters(m, 0.9), s).unwrap();
    assert_eq!(low.sse(), high.sse(), "{name}: the history is not flat");
    assert_ne!(
        low.forecast(1).unwrap(),
        high.forecast(1).unwrap(),
        "{name}: alpha does not move the forecast"
    );

    let f = fit_smoothing(y, m, s, FitOptions::default()).unwrap();
    let d = f.diagnostics();
    let residuals = f.filter().residuals();
    let (last, before) = residuals.split_last().unwrap();
    assert!(before.iter().all(|e| *e == 0.) && *last != 0., "{name}");
    assert!(
        d.reasons.contains(&FitReason::Unidentified),
        "{name}: {d:?}"
    );
    assert!(!d.successful(), "{name}");
    for horizon in [0, 1, 12] {
        let error = f.forecast(horizon).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot determine the smoothing coefficients"),
            "{name}: {error}"
        );
    }
    // The fit stays inspectable, and the caller may still choose a coefficient.
    assert!(f.filter().forecast(12).is_ok(), "{name}");
}

#[test]
fn eleven_zeros_then_one_sale_refuses_every_form() {
    let mut y = vec![0.; 11];
    y.push(5.);
    for (name, m) in forms() {
        assert_flat_and_refused(name, m, &initial(m, 0.), &y);
    }
}

#[test]
fn constant_series_that_changes_only_in_its_last_period_refuses_every_form() {
    for (name, m) in forms() {
        for (level, last) in [(10., 13.), (10., 7.), (-2.5, 4.)] {
            let mut y = vec![level; 15];
            y.push(last);
            assert_flat_and_refused(name, m, &initial(m, level), &y);
        }
    }
}

#[test]
fn reason_names_the_cause() {
    let mut y = vec![0.; 11];
    y.push(5.);
    let m = forms()[0].1;
    let f = fit_smoothing(&y, m, &initial(m, 0.), FitOptions::default()).unwrap();
    let message = f.forecast(1).unwrap_err().to_string();
    assert!(
        message.contains(
            "other coefficients fit equally well, up to rounding, and give a different forecast"
        ),
        "{message}"
    );
}

// The whole refusal message, as the documentation of `fit_smoothing` quotes it,
// at every horizon.
#[test]
fn refusal_message_is_exactly_the_documented_one() {
    let mut y = vec![0.; 11];
    y.push(5.);
    for (name, m) in forms() {
        let f = fit_smoothing(&y, m, &initial(m, 0.), FitOptions::default()).unwrap();
        for horizon in [0, 1, 12] {
            assert_eq!(
                f.forecast(horizon).unwrap_err().to_string(),
                "ets: the data cannot determine the smoothing coefficients; other coefficients \
                 fit equally well, up to rounding, and give a different forecast",
                "{name} {horizon}"
            );
        }
    }
}

// Histories with at least two nonzero prediction errors. Their sum of squares
// depends on alpha, so the fit identifies it. Each pair below is approved
// without this refusal and must keep its checked forecast.
fn controls() -> [(&'static str, Vec<f64>, f64); 4] {
    [
        // A small early shock: nine zeros, 1/256, a zero, then 5.
        (
            "shock",
            vec![0., 0., 0., 0., 0., 0., 0., 0., 0., 1. / 256., 0., 5.],
            0.,
        ),
        (
            "trend",
            vec![3., 5., 4., 6., 5., 7., 6., 8., 7., 9., 8., 10.],
            0.,
        ),
        (
            "noisy",
            vec![
                1., 3., 2., 4., 1., 3., 2., 5., 2., 3., 1., 4., 2., 4., 2., 5.,
            ],
            0.,
        ),
        (
            "seasonal",
            vec![
                12.5, 8.75, 11.75, 10., 13.5, 11., 12.75, 10., 15., 12., 12.75, 12.5, 16.5, 13.,
                13.75, 12., 16.5, 14.5, 16.5, 14.5, 18., 14.75, 16.75, 14.5,
            ],
            12.5,
        ),
    ]
}

// The early shock of the controls is in period 10 of 12, and the seasons have four
// periods. Its season comes back in period 14, so every gamma fits equally well.
#[test]
fn a_shock_whose_season_has_not_come_back_leaves_gamma_open() {
    let (_, m) = forms()[3];
    let (_, y, level) = controls().into_iter().next().unwrap();
    let s = initial(m, level);
    let f = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
    let with = |gamma: f64| {
        let mut p = f.parameters();
        p.gamma = Some(gamma);
        let r = filter(&y, m, p, &s).unwrap();
        (r.sse(), r.forecast(4).unwrap())
    };
    let (low, high) = (with(0.1), with(0.4));
    assert_eq!(low.0, high.0);
    assert_ne!(low.1, high.1);
    assert_eq!(f.diagnostics().reasons, [FitReason::Unidentified]);
}

#[test]
fn histories_with_two_nonzero_errors_keep_their_forecast() {
    let approved: [&[&str]; 6] = [
        &["shock", "noisy", "seasonal"],
        &["trend", "noisy"],
        &["trend"],
        // Not "shock": see the test below.
        &["noisy"],
        &["trend", "noisy", "seasonal"],
        &["seasonal"],
    ];
    for ((name, m), names) in forms().into_iter().zip(approved) {
        for (control, y, level) in controls() {
            if !names.contains(&control) {
                continue;
            }
            let s = initial(m, level);
            let f = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
            let residuals = f.filter().residuals();
            let nonzero = residuals.iter().filter(|e| **e != 0.).count();
            assert!(nonzero >= 2, "{name} {control}");
            assert!(
                f.diagnostics().successful(),
                "{name} {control}: {:?}",
                f.diagnostics()
            );
            let expected = filter(&y, m, f.parameters(), &s)
                .unwrap()
                .forecast(12)
                .unwrap();
            assert_eq!(f.forecast(12).unwrap(), expected, "{name} {control}");
        }
    }
}

// A second error of 1e-12 at scale 5 and 13 observations is above the tolerance of
// 8 * 13 * f64::EPSILON * 5 = 1.15e-13. It comes early, so every later error says
// something about each coefficient, and no form may call them open.
#[test]
fn an_early_error_above_the_tolerance_is_never_called_unidentified() {
    let mut y = vec![0.; 12];
    y[3] = 1e-12;
    y.push(5.);
    for (name, m) in forms() {
        let f = fit_smoothing(&y, m, &initial(m, 0.), FitOptions::default()).unwrap();
        let nonzero = f.filter().residuals().iter().filter(|e| **e != 0.).count();
        assert!(nonzero >= 2, "{name}");
        assert!(
            !f.diagnostics().reasons.contains(&FitReason::Unidentified),
            "{name}: {:?}",
            f.diagnostics()
        );
    }
}

// Histories written in decimals that are flat in exact arithmetic: the decimal
// values and initial states the caller means leave every error before the last
// exactly zero. Binary64 rounding of the data, of the initial states or of the
// recursion leaves errors before the last of order f64::EPSILON times the scale,
// so a test for exact zeros misses each of them. Each is qualified when the
// flat-history check is absent, so the new reason is its only reason.
fn scale(y: &[f64], s: &State) -> f64 {
    y.iter()
        .chain([&s.level])
        .chain(s.trend.iter())
        .chain(&s.seasons)
        .map(|v| v.abs())
        .fold(0., f64::max)
}

fn assert_rounding_flat_and_refused(name: &str, m: Model, s: &State, y: &[f64]) {
    let f = fit_smoothing(y, m, s, FitOptions::default()).unwrap();
    let residuals = f.filter().residuals();
    let (last, before) = residuals.split_last().unwrap();
    assert!(
        before.iter().any(|e| *e != 0.),
        "{name}: every earlier error is exactly zero"
    );
    let tolerance = 8. * f64::EPSILON * y.len() as f64 * scale(y, s);
    assert!(
        before.iter().all(|e| e.abs() <= tolerance) && last.abs() > tolerance,
        "{name}: {residuals:?}"
    );
    let d = f.diagnostics();
    assert_eq!(d.reasons, [FitReason::Unidentified], "{name}: {d:?}");
    assert!(!d.successful(), "{name}");
    for horizon in [0, 1, 12] {
        let error = f.forecast(horizon).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot determine the smoothing coefficients"),
            "{name}: {error}"
        );
    }
    assert!(f.filter().forecast(12).is_ok(), "{name}");
}

// Eleven equal decimal values and a different last one. The initial level is
// the binary64 mean of the eleven, for example 0.09999999999999999 for 0.1.
#[test]
fn constant_decimal_histories_with_a_mean_start_refuse_every_form() {
    for (value, last) in [
        (0.1, 0.5),
        (19.99, 49.),
        (0.3, 0.7),
        (4.95, 3.),
        (0.07, 0.2),
        (1234.56, 1300.),
    ] {
        let mut y = vec![value; 11];
        let mut sum = 0.;
        for v in &y {
            sum += v;
        }
        let level = sum / 11.;
        y.push(last);
        for (name, m) in forms() {
            let name = format!("{name} {value} then {last}");
            assert_rounding_flat_and_refused(&name, m, &initial(m, level), &y);
        }
    }
}

// Cents divided by 100, with the level and seasons given as decimals. The sum
// of a binary64 level and season differs from the binary64 observation.
#[test]
fn seasonal_decimal_histories_refuse_every_seasonal_form() {
    for (level, seasons, last) in [
        (10, [20, -10, -30, 20], 70),
        (1999, [150, -35, -80, -35], 2599),
    ] {
        let mut y: Vec<f64> = (0..12)
            .map(|t| f64::from(level + seasons[t % PERIOD]) / 100.)
            .collect();
        y.push(f64::from(last) / 100.);
        for (name, m) in forms().into_iter().skip(3) {
            let s = State {
                level: f64::from(level) / 100.,
                trend: (m.trend != Trend::None).then_some(0.),
                seasons: seasons.iter().map(|v| f64::from(*v) / 100.).collect(),
                phase: 0,
            };
            assert_rounding_flat_and_refused(&format!("{name} {level}"), m, &s, &y);
        }
    }
}

// A straight line in cents with the level and trend given as decimals; the
// last period leaves the line.
#[test]
fn linear_decimal_histories_refuse_the_undamped_trend_forms() {
    for (level, slope, jump) in [(10, 3, 50), (5000, -45, -900)] {
        let mut y: Vec<f64> = (1..=12)
            .map(|t| f64::from(level + slope * t) / 100.)
            .collect();
        y[11] = f64::from(level + slope * 12 + jump) / 100.;
        for (name, m) in [forms()[1], forms()[4]] {
            let s = State {
                level: f64::from(level) / 100.,
                trend: Some(f64::from(slope) / 100.),
                seasons: vec![0.; m.seasonal_period.unwrap_or(0)],
                phase: 0,
            };
            assert_rounding_flat_and_refused(&format!("{name} {level} {slope}"), m, &s, &y);
        }
    }
}

// The boundary of the rule. Eleven zeros, then a second-to-last error d, then
// 5, with zero initial states: the scale is 5, n is 13 and the tolerance is
// 8 * 13 * f64::EPSILON * 5. An earlier error equal to the tolerance counts as
// rounding; the next binary64 number above it identifies the fit. These fits
// stop at a computational bound whatever d is, so they are refused either way;
// only the reason and its message depend on d.
#[test]
fn an_earlier_error_at_the_tolerance_is_rounding_and_one_just_above_is_not() {
    let n = 13;
    let tolerance = 8. * f64::EPSILON * n as f64 * 5.;
    let above = tolerance.next_up();
    for (name, m) in forms() {
        for (d, unidentified) in [
            (tolerance, true),
            (-tolerance, true),
            (above, false),
            (-above, false),
        ] {
            // The forms with more coefficients need more than two errors.
            if !unidentified && name != "ANN" {
                continue;
            }
            let mut y = vec![0.; n - 2];
            y.extend([d, 5.]);
            let f = fit_smoothing(&y, m, &initial(m, 0.), FitOptions::default()).unwrap();
            let residuals = f.filter().residuals();
            assert!(residuals[..n - 2].iter().all(|e| *e == 0.), "{name} {d:e}");
            assert_eq!(residuals[n - 2], d, "{name}");
            let reasons = &f.diagnostics().reasons;
            assert_eq!(
                reasons.contains(&FitReason::Unidentified),
                unidentified,
                "{name} {d:e}: {reasons:?}"
            );
            assert!(reasons.contains(&FitReason::BoundLimited), "{name} {d:e}");
            let message = f.forecast(1).unwrap_err().to_string();
            assert_eq!(
                message.contains("cannot determine the smoothing coefficients"),
                unidentified,
                "{name} {d:e}: {message}"
            );
        }
    }
}

// A deterministic sample of decimal histories that are flat in exact arithmetic
// by construction, for the factor 8 of the tolerance. Every value is an integer
// numerator over a denominator, rounded once to binary64: prices in cents, rates
// with one to four decimals, ratios of small integers, integers, amounts from one
// million to one billion in cents, and values from 0.000001 to 0.01. A history is
// constant, a straight line (undamped trend forms) or a seasonal cycle (seasonal
// forms, a straight line under it for AAA), then its last value leaves the
// pattern. The initial states are the intended decimals rounded to binary64, or
// are computed from the binary64 data: the mean of the first values, the first
// value, the first difference, or the cycle mean and its deviations. With the
// intended decimals every error before the last is exactly zero for every
// coefficient, so what remains in binary64 is rounding.
//
// The test fits each history and keeps the fits that every other check
// qualifies. Where the fitted error recursion is stable, it asserts that the
// largest earlier error stays below 8 * n * f64::EPSILON * scale, so the fit is
// refused, and prints the largest ratio. Where that recursion is unstable,
// rounding can grow each period: it counts those fits and prints each one that
// keeps its forecast. It asserts that they are AAA or AAdA fits. A recursion
// counts as stable when its spectral radius is at most exp(1e-6), which leaves
// room for the rounding of the radius computed below.
#[test]
#[ignore = "2,160 ETS fits of up to 1,000 observations; run optimized explicitly"]
fn decimal_flat_histories_stay_below_the_factor_where_the_recursion_is_stable() {
    let mut rng = SplitMix(20_261_204);
    let lengths = [8, 12, 24, 52, 104, 365, 730, 1_000];
    let mut eligible = 0;
    let mut stable = 0;
    let mut largest = (0., String::new());
    let mut unstable = 0;
    let mut missed = Vec::new();
    let mut largest_unstable = 0_f64;
    let mut fits = 0;
    let count = 6 * 6 * 60;
    for i in 0..count {
        let (form, m) = forms_with_period(i % 6, rng.pick(&[4, 7, 12, 52]));
        let (den, lo, hi) = match (i / 6) % 6 {
            0 => (100, 1, 100_000),
            1 => {
                let d = rng.pick(&[10, 100, 1_000, 10_000]);
                (d, 1, d - 1)
            }
            2 => (rng.pick(&[3, 7, 9, 11, 13, 17]), 1, 500),
            3 => (1, 1, 5_000),
            4 => (100, 100_000_000, 100_000_000_000),
            _ => (1_000_000, 1, 10_000),
        };
        let p = m.seasonal_period.unwrap_or(0);
        let fitting: Vec<usize> = lengths.into_iter().filter(|n| *n > 2 * p).collect();
        let n = rng.pick(&fitting);
        let a = rng.range(lo, hi);
        let undamped = m.trend == Trend::Additive;
        let linear = undamped && rng.below(2) == 0;
        let b = if linear {
            rng.sign() * rng.range(1, (hi / 100).max(1))
        } else {
            0
        };
        let cycle: Vec<i64> = (0..p).map(|_| rng.sign() * rng.range(0, hi / 4)).collect();
        let numerator = |t: usize| a + b * t as i64 + cycle.get((t - 1) % p.max(1)).unwrap_or(&0);
        let jump = rng.sign() * rng.range(lo, hi);
        let value = |v: i64| v as f64 / den as f64;
        let mut y: Vec<f64> = (1..n).map(|t| value(numerator(t))).collect();
        y.push(value(numerator(n) + jump));
        // The start methods that are exact for the history's shape.
        let start = match (p, linear) {
            (0, false) => rng.pick(&["given", "mean", "first"]),
            (0, true) => rng.pick(&["given", "difference"]),
            (_, false) => rng.pick(&["given", "cycle"]),
            (_, true) => "given",
        };
        let mean = |k: usize| y[..k].iter().fold(0., |s, v| s + v) / k as f64;
        let mut s = State {
            level: value(a),
            trend: (m.trend != Trend::None).then_some(value(b)),
            seasons: cycle.iter().map(|v| value(*v)).collect(),
            phase: 0,
        };
        match start {
            "mean" => s.level = mean(rng.pick(&[3, 4, 12, n - 1]).min(n - 1)),
            "first" => s.level = y[0],
            "difference" => {
                let slope = y[1] - y[0];
                s.trend = Some(slope);
                s.level = y[0] - slope;
            }
            "cycle" => {
                s.level = mean(p);
                s.seasons = y[..p].iter().map(|v| v - s.level).collect();
            }
            _ => {}
        }
        let name = format!("{form} n={n} period={p} {den} {start} history {i}");
        let f = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
        fits += 1;
        let reasons = &f.diagnostics().reasons;
        if !reasons.iter().all(|r| *r == FitReason::Unidentified) {
            continue;
        }
        eligible += 1;
        let unit = n as f64 * f64::EPSILON * scale(&y, &s);
        let residuals = f.filter().residuals();
        let ratio = residuals[..n - 1]
            .iter()
            .map(|e| e.abs() / unit)
            .fold(0., f64::max);
        let radius = spectral_radius_log(m, f.parameters());
        if radius <= 1e-6 {
            stable += 1;
            assert!(ratio < 8., "{name}: ratio {ratio}");
            assert_eq!(reasons, &[FitReason::Unidentified], "{name}");
            if ratio > largest.0 {
                largest = (ratio, name);
            }
        } else {
            assert!(
                form == "AAA" || form == "AAdA",
                "{name}: unstable recursion"
            );
            unstable += 1;
            if reasons.is_empty() {
                missed.push(format!(
                    "{name}: radius {:.4}, largest earlier error {ratio:.3e} times n * eps * scale",
                    radius.exp()
                ));
            }
            largest_unstable = largest_unstable.max(ratio);
        }
    }
    println!(
        "{count} histories, {fits} fits, {eligible} qualified apart from this check; \
         {stable} with a stable recursion, all refused, largest earlier error {:.3} \
         times n * eps * scale ({}); {unstable} with an unstable recursion, {} of \
         them keep their forecast, largest earlier error {largest_unstable:.3e} times \
         that unit",
        largest.0,
        largest.1,
        missed.len()
    );
    for miss in &missed {
        println!("kept: {miss}");
    }
    assert!(stable >= 1_000, "{stable} stable fits");
}

// The six forms of `forms`, with a chosen seasonal period.
fn forms_with_period(i: usize, period: usize) -> (&'static str, Model) {
    let (name, m) = forms()[i];
    let seasonal_period = m.seasonal_period.map(|_| period);
    (
        name,
        Model {
            trend: m.trend,
            seasonal_period,
        },
    )
}

// The natural logarithm of the spectral radius of the matrix that carries a
// state error into the next state: the transition matrix minus the gains times
// the observation row, D = F - g w', written here from the recursion of the
// module documentation with the states in the order level, trend, then the
// seasonal states from the one used next. It is the limit of log ||D^K|| / K,
// taken at K = 2^30 by repeated squaring with the norm divided out at each step;
// log ||D^K|| / K is never below the logarithm of the radius.
fn spectral_radius_log(m: Model, p: Parameters) -> f64 {
    let trend = usize::from(m.trend != Trend::None);
    let period = m.seasonal_period.unwrap_or(0);
    let k = 1 + trend + period;
    let phi = p.phi.unwrap_or(1.);
    // The observation row: the prediction is level + phi * trend + the season used next.
    let mut w = vec![0.; k];
    w[0] = 1.;
    if trend == 1 {
        w[1] = phi;
    }
    if period > 0 {
        w[1 + trend] = 1.;
    }
    let mut d = vec![vec![0.; k]; k];
    // Level: level + phi * trend + alpha * error, with error = -w'x.
    d[0][0] = 1.;
    if trend == 1 {
        d[0][1] = phi;
        // Trend: phi * trend + beta * error.
        d[1][1] = phi;
    }
    let mut gains = vec![0.; k];
    gains[0] = p.alpha;
    if trend == 1 {
        gains[1] = p.beta.unwrap();
    }
    if period > 0 {
        let first = 1 + trend;
        // The seasons move one place forward; the used one, plus gamma times the
        // error, becomes the last.
        for j in 0..period - 1 {
            d[first + j][first + j + 1] = 1.;
        }
        d[k - 1][first] = 1.;
        gains[k - 1] = p.gamma.unwrap();
    }
    for (row, gain) in d.iter_mut().zip(&gains) {
        for (v, o) in row.iter_mut().zip(&w) {
            *v -= gain * o;
        }
    }
    let norm = |a: &[Vec<f64>]| {
        a.iter()
            .map(|r| r.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0., f64::max)
    };
    let c = norm(&d);
    if c == 0. {
        return f64::NEG_INFINITY;
    }
    let mut log = c.ln();
    let mut a: Vec<Vec<f64>> = d
        .iter()
        .map(|r| r.iter().map(|v| v / c).collect())
        .collect();
    for step in 1..=30 {
        let mut b = vec![vec![0.; k]; k];
        for (bi, ai) in b.iter_mut().zip(&a) {
            for (aij, aj) in ai.iter().zip(&a) {
                if *aij != 0. {
                    for (v, x) in bi.iter_mut().zip(aj) {
                        *v += aij * x;
                    }
                }
            }
        }
        let c = norm(&b);
        if c == 0. {
            return f64::NEG_INFINITY;
        }
        log += c.ln() / f64::from(2_u32.pow(step));
        a = b
            .iter()
            .map(|r| r.iter().map(|v| v / c).collect())
            .collect();
    }
    log
}

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, k: u64) -> u64 {
        self.next() % k
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
    fn sign(&mut self) -> i64 {
        if self.below(2) == 0 { 1 } else { -1 }
    }
    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize]
    }
}
