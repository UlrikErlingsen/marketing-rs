// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// Series that follow their initial states until close to the end. There other
// smoothing coefficients can fit equally well and forecast something else, and
// `fit_smoothing` must refuse the forecast. The examples are worked out by hand.

use marketing::ErrorKind;
use marketing::ets::{
    Fit, FitOptions, FitReason, Model, Parameters, State, Trend, filter, fit_smoothing,
};

const FORMS: [(&str, Trend, bool); 6] = [
    ("ANN", Trend::None, false),
    ("AAN", Trend::Additive, false),
    ("AAdN", Trend::DampedAdditive, false),
    ("ANA", Trend::None, true),
    ("AAA", Trend::Additive, true),
    ("AAdA", Trend::DampedAdditive, true),
];
const PERIOD: usize = 4;

fn form(trend: Trend, seasonal: bool, level: f64) -> (Model, State) {
    let model = Model {
        trend,
        seasonal_period: seasonal.then_some(PERIOD),
    };
    let state = State {
        level,
        trend: (trend != Trend::None).then_some(0.),
        seasons: if seasonal { vec![0.; PERIOD] } else { vec![] },
        phase: 0,
    };
    (model, state)
}

fn fit(y: &[f64], (model, state): &(Model, State)) -> Fit {
    fit_smoothing(y, *model, state, FitOptions::default()).unwrap()
}

fn open(fit: &Fit) -> bool {
    fit.diagnostics().reasons.contains(&FitReason::Unidentified)
}

/// Eight periods at `level`, then the given steps away from it.
fn series(level: f64, end: &[f64]) -> Vec<f64> {
    let mut y = vec![level; 8];
    y.extend(end.iter().map(|step| level + step));
    y
}

/// After eight errors of zero the last two are 2 and 1 - 2 (alpha + beta). Every pair with the sum 0.5 fits best, and
/// two of them forecast 11.5 and 12.5 for the fourth period ahead.
#[test]
fn alpha_and_beta_are_open_after_two_errors() {
    let y = series(10., &[2., 1.]);
    let setup = form(Trend::Additive, false, 10.);
    let with = |alpha: f64, beta: f64| {
        let p = Parameters {
            alpha,
            beta: Some(beta),
            gamma: None,
            phi: None,
        };
        let r = filter(&y, setup.0, p, &setup.1).unwrap();
        (r.sse(), r.forecast(4).unwrap()[3])
    };
    assert_eq!(with(0.4375, 0.0625), (4., 11.5));
    assert_eq!(with(0.3125, 0.1875), (4., 12.5));
    let f = fit(&y, &setup);
    assert!((f.filter().sse() - 4.).abs() < 1e-9);
    assert!(open(&f));
    let error = f.forecast(4).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::FitNotQualified);
    assert!(
        error
            .to_string()
            .contains("cannot determine the smoothing coefficients")
    );
}

/// The errors 2 and 1 - 2 alpha settle alpha at 0.5, but the season of the first one has not come back. The third
/// forecast is 11 + 2 gamma.
#[test]
fn gamma_is_open_until_the_season_comes_back() {
    let y = series(10., &[2., 1.]);
    let setup = form(Trend::None, true, 10.);
    let third = |gamma: f64| {
        let p = Parameters {
            alpha: 0.5,
            beta: None,
            gamma: Some(gamma),
            phi: None,
        };
        let r = filter(&y, setup.0, p, &setup.1).unwrap();
        (r.sse(), r.forecast(3).unwrap()[2])
    };
    assert_eq!(third(0.0625), (4., 11.125));
    assert_eq!(third(0.1875), (4., 11.375));
    assert!(open(&fit(&y, &setup)));
}

/// Zeros and then two sales, in kroner, in thousands and in shares of a million.
#[test]
fn a_product_with_two_sales_at_the_end_has_no_fitted_forecast_beyond_the_level_form() {
    for unit in [1., 1000., 1e-3, 1e-6, 0.37] {
        for (name, trend, seasonal) in FORMS {
            let y: Vec<f64> = series(0., &[4., 3.]).iter().map(|v| v * unit).collect();
            let f = fit(&y, &form(trend, seasonal, 0.));
            assert_eq!(open(&f), name != "ANN", "{name} {unit}: {f:?}");
            assert_eq!(f.forecast(1).is_ok(), name == "ANN", "{name} {unit}");
        }
    }
}

struct SplitMix(u64);
impl SplitMix {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / 9_007_199_254_740_992.
    }
}

/// How many errors leave a coefficient open. The first error that is not zero says nothing about the coefficients, and
/// each later one gives one equation. So `d` coefficients need `d + 1` errors, and gamma needs an error one season after
/// the first. Generated series that stay at their level and then move for `length` periods, near zero and far from
/// it, in several units. Fits at a bound are left out: there fewer coefficients can move.
#[test]
fn the_number_of_errors_decides_which_forms_are_open() {
    let mut draw = SplitMix(20_261_226);
    let mut seen = [[0; 8]; 6];
    for case in 0..672 {
        let (index, length) = (case % 6, 1 + case / 6 % 7);
        let (name, trend, seasonal) = FORMS[index];
        let unit = [1., 1000., 0.01, 1.][case / 42 % 4];
        let level = [0., 100., 1e6, -20.][case / 168 % 4];
        // One large error and small ones after it, by the model itself with coefficients inside the box, so that
        // most fits end inside too.
        let (alpha, share, phi) = (0.2 + 0.5 * draw.unit(), 0.2 + 0.5 * draw.unit(), 0.9);
        let beta = if trend == Trend::None {
            0.
        } else {
            alpha * share
        };
        let gamma = if seasonal { (1. - alpha) * 0.5 } else { 0. };
        let phi = if trend == Trend::DampedAdditive {
            phi
        } else {
            1.
        };
        let (mut position, mut slope, mut seasons) = (0., 0., [0.; PERIOD]);
        let end: Vec<f64> = (0..length)
            .map(|i| {
                let error = if i == 0 {
                    5. + 5. * draw.unit()
                } else {
                    0.3 * (draw.unit() - 0.5)
                };
                let before = position + phi * slope + seasons[i % PERIOD];
                position += phi * slope + alpha * error;
                slope = phi * slope + beta * error;
                seasons[i % PERIOD] += gamma * error;
                ((before + error) * 1000.).round() / 1000.
            })
            .collect();
        let y: Vec<f64> = series(level, &end).iter().map(|v| v * unit).collect();
        let f = fit(&y, &form(trend, seasonal, level * unit));
        if f.diagnostics().bound_limited.contains(&true) {
            continue;
        }
        let coefficients = 1
            + usize::from(trend != Trend::None)
            + usize::from(seasonal)
            + usize::from(trend == Trend::DampedAdditive);
        let needed = 1 + coefficients.max(if seasonal { PERIOD } else { 0 });
        assert_eq!(
            open(&f),
            length < needed,
            "{name}, {length} errors, level {level}, unit {unit}: {y:?} {f:?}"
        );
        seen[index][length] += 1;
    }
    println!("{seen:?}");
    // Every form was seen on both sides.
    for ((name, _, _), row) in FORMS.iter().zip(seen) {
        assert!(
            row[1] >= 5 && row[5] + row[6] + row[7] >= 5,
            "{name} {row:?}"
        );
    }
}

/// Small errors are still errors. One that is a billionth of the last two, early in the series, settles every
/// coefficient: later errors depend on each of them.
#[test]
fn small_errors_before_the_last_two_settle_the_coefficients() {
    for (name, trend, seasonal) in FORMS {
        for size in [1e-3, 1e-6, 1e-9] {
            let mut y = series(10., &[2., 1.]);
            y[1] += size;
            y[2] -= size;
            let f = fit(&y, &form(trend, seasonal, 10.));
            assert!(!open(&f), "{name} {size}: {f:?}");
        }
    }
}

/// At a corner of the box the best fit can be the only one. Here the last error is 5 - 2 (alpha + beta), which is
/// smallest where both are largest.
#[test]
fn a_best_fit_at_a_corner_is_not_called_open() {
    let f = fit(&series(0., &[2., 5.]), &form(Trend::Additive, false, 0.));
    assert_eq!(f.diagnostics().bound_limited, [true, true]);
    assert!(!open(&f), "{f:?}");
}
