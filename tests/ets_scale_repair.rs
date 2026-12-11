// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// `fit_smoothing` on series far from zero relative to their spread.
//
// A common offset leaves the likelihood surface of the smoothing coefficients
// unchanged in exact arithmetic: every prediction error, and so the sum of
// squares, is the same with or without it when the initial level moves with the
// data. In binary64 the recursion in the caller's units rounds at the size of
// the offset, and the fit as given can refuse its forecast for rounding alone.
// The fit therefore also runs on the series centred at its initial level and
// scaled by a power of two, brings that fit back to the caller's units and
// keeps it when its log likelihood is larger by more than the stated margin.
//
// The answer keys here are computed in the tests: the level-only optimum is found
// in exact binary arithmetic (bisection of the exact derivative of the sum of
// squares), and the errors of a returned filter are compared with the exact
// recursion at its own coefficients.

use marketing::ets::{
    Filter, Fit, FitOptions, Model, Parameters, State, Trend, filter, fit_smoothing, forecast,
};
use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

// ---------------------------------------------------------------------------
// Exact binary arithmetic: m * 2^e with an integer m. Sums and products of
// binary64 numbers stay in this set, so no operation rounds.
#[derive(Clone, Debug)]
struct Dyadic {
    m: BigInt,
    e: i64,
}
impl Dyadic {
    fn zero() -> Self {
        Dyadic {
            m: BigInt::zero(),
            e: 0,
        }
    }
    fn from_f64(x: f64) -> Self {
        assert!(x.is_finite());
        if x == 0. {
            return Self::zero();
        }
        let bits = x.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i64;
        let fraction = bits & ((1 << 52) - 1);
        let (mantissa, e) = if exponent == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1 << 52), exponent - 1075)
        };
        let m = BigInt::from(mantissa);
        Dyadic {
            m: if x < 0. { -m } else { m },
            e,
        }
    }
    fn align(&self, other: &Self) -> (BigInt, BigInt, i64) {
        let e = self.e.min(other.e);
        (
            &self.m << (self.e - e) as usize,
            &other.m << (other.e - e) as usize,
            e,
        )
    }
    fn add(&self, other: &Self) -> Self {
        let (a, b, e) = self.align(other);
        Dyadic { m: a + b, e }
    }
    fn sub(&self, other: &Self) -> Self {
        let (a, b, e) = self.align(other);
        Dyadic { m: a - b, e }
    }
    fn mul(&self, other: &Self) -> Self {
        Dyadic {
            m: &self.m * &other.m,
            e: self.e + other.e,
        }
    }
    fn sign(&self) -> i32 {
        if self.m.is_zero() {
            0
        } else if self.m.is_positive() {
            1
        } else {
            -1
        }
    }
    // Nearest-enough binary64 value (relative error below 2^-60), for comparisons
    // with tolerances far wider than that.
    fn to_f64(&self) -> f64 {
        if self.m.is_zero() {
            return 0.;
        }
        let bits = self.m.bits() as i64;
        let shift = (bits - 64).max(0);
        let top = (&self.m >> shift as usize).to_f64().unwrap();
        top * 2f64.powi((self.e + shift) as i32)
    }
}

// ---------------------------------------------------------------------------
// The level-only (ANN) optimum, in exact arithmetic.

// Sum of squares derivative and final level at a binary alpha: the recursion
// l <- l + alpha * e and its derivative in alpha, carried exactly.
fn ann_exact(y: &[f64], level: f64, alpha: &Dyadic) -> (Dyadic, Dyadic) {
    let mut l = Dyadic::from_f64(level);
    let mut dl = Dyadic::zero();
    let mut d_sse = Dyadic::zero();
    for &v in y {
        let e = Dyadic::from_f64(v).sub(&l);
        let de = Dyadic::zero().sub(&dl);
        d_sse = d_sse.add(&e.mul(&de));
        dl = dl.add(&e).add(&alpha.mul(&de));
        l = l.add(&alpha.mul(&e));
    }
    (d_sse, l)
}

// Second-order derivatives in binary64, used only to size the tolerance.
fn ann_curvature(y: &[f64], level: f64, alpha: f64) -> (f64, f64, f64) {
    let (mut l, mut dl, mut d2l) = (level, 0., 0.);
    let (mut sse, mut d2_sse) = (0., 0.);
    for &v in y {
        let (e, de, d2e) = (v - l, -dl, -d2l);
        sse += e * e;
        d2_sse += 2. * (de * de + e * d2e);
        d2l += 2. * de + alpha * d2e;
        dl += e + alpha * de;
        l += alpha * e;
    }
    (sse, d2_sse, dl)
}

struct Optimum {
    alpha: f64,
    forecast: (f64, f64),
    forecast_tolerance: f64,
    alpha_tolerance: f64,
}

// Bisection of the exact derivative of the sum of squares on [lo, hi] to 2^-60,
// then the final level at both ends of the bracket. The tolerance is derived from
// the qualification rule: a qualified fit has a central-difference score of at
// most 1e-6 in z, and the two step sizes agree within 1e-7, so the true
// derivative of the mean objective is at most about 1.14e-6 there. With the
// curvature f'' of the mean objective at the optimum, the distance in z is at most
// that derivative over f''; the factor 2 in 2e-6 covers the change of f'' over
// that distance. alpha = 1e-4 + 0.9998 z.
fn ann_optimum(y: &[f64], level: f64, lo: f64, hi: f64) -> Optimum {
    let (mut a, mut b) = (Dyadic::from_f64(lo), Dyadic::from_f64(hi));
    assert_eq!(ann_exact(y, level, &a).0.sign(), -1);
    assert_eq!(ann_exact(y, level, &b).0.sign(), 1);
    for _ in 0..60 {
        let mid = Dyadic {
            m: a.add(&b).m,
            e: a.add(&b).e - 1,
        };
        if ann_exact(y, level, &mid).0.sign() <= 0 {
            a = mid;
        } else {
            b = mid;
        }
    }
    let fa = ann_exact(y, level, &a).1.to_f64();
    let fb = ann_exact(y, level, &b).1.to_f64();
    let alpha = a.to_f64();
    let (sse, d2_sse, d_forecast) = ann_curvature(y, level, alpha);
    let dz = 0.9998;
    let curvature = dz * dz * d2_sse / (2. * sse);
    Optimum {
        alpha,
        forecast: (fa.min(fb), fa.max(fb)),
        forecast_tolerance: 2e-6 * (dz * d_forecast).abs() / curvature,
        alpha_tolerance: 2e-6 * dz / curvature,
    }
}

// ---------------------------------------------------------------------------
// Data.

// The weekly series: 16 observations from 120 to 190, initial level 120.
const WEEKLY: [f64; 16] = [
    120., 135., 128., 142., 150., 138., 160., 155., 149., 170., 165., 172., 168., 181., 175., 190.,
];
// Its level-only optimum, which `the_key_is_the_exact_level_only_optimum`
// recomputes by bisection of the exact derivative of the sum of squares
// (`ann_optimum`, to 2^-60 in alpha): alpha = 0.6761667605866172...,
// forecast 185.3478917296173...
const WEEKLY_ALPHA: f64 = 0.676_166_760_586_617_2;
const WEEKLY_FORECAST: f64 = 185.347_891_729_617_3;

// Integer histories with a slow trend and a season of four, from a fixed linear
// congruential stream.
fn integer_history(seed: u64, n: usize) -> Vec<f64> {
    let mut x = seed;
    let mut next = || {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (x >> 33) % 21
    };
    (0..n)
        .map(|t| 100. + (t / 2) as f64 + [6., -2., -7., 3.][t % 4] + next() as f64 - 10.)
        .collect()
}

// Intermittent integer demand, 64 periods, with initial level 100 and trend 0.
const INTERMITTENT: [f64; 64] = [
    0., 16., 0., 0., 0., 0., 0., 0., 7., 3., 0., 1., 0., 0., 0., 0., 0., 0., 15., 0., 0., 0., 0.,
    0., 0., 0., 16., 0., 0., 13., 1., 0., 0., 0., 0., 8., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 8., 0., 7., 0., 0., 2., 0., 0., 17., 0., 0., 0., 0., 0.,
];

fn level_only() -> Model {
    Model {
        trend: Trend::None,
        seasonal_period: None,
    }
}
fn seasonal_level() -> Model {
    Model {
        trend: Trend::None,
        seasonal_period: Some(4),
    }
}
fn state(level: f64, trend: Option<f64>, seasons: Vec<f64>) -> State {
    State {
        level,
        trend,
        seasons,
        phase: 0,
    }
}
fn shifted(y: &[f64], shift: f64) -> Vec<f64> {
    y.iter().map(|v| v + shift).collect()
}

// ---------------------------------------------------------------------------
// Checks shared by several tests.

// Compensated sum of squares in the order of the residuals, as documented.
fn compensated_squares(e: &[f64]) -> f64 {
    let (mut sum, mut correction) = (0f64, 0f64);
    for &v in e {
        let adjusted = v * v - correction;
        let next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    sum
}

// Fields of a filter that follow from its residuals and final state by the
// documented formulas, checked bit for bit.
fn assert_consistent(name: &str, f: &Fit, m: Model) {
    let r = f.filter();
    let n = r.residuals().len();
    assert_eq!(r.sse(), compensated_squares(r.residuals()), "{name}: sse");
    assert_eq!(r.innovation_variance(), r.sse() / n as f64, "{name}");
    let ll =
        -0.5 * n as f64 * ((2. * std::f64::consts::PI).ln() + 1. + r.innovation_variance().ln());
    assert_eq!(r.log_likelihood(), Some(ll), "{name}: log likelihood");
    assert_eq!(
        f.diagnostics().mean_negative_log_likelihood,
        -ll / n as f64,
        "{name}"
    );
    assert_eq!(
        r.final_state().level,
        r.updates().last().unwrap().level,
        "{name}"
    );
    assert_eq!(
        r.final_state().trend,
        r.updates().last().unwrap().trend,
        "{name}"
    );
    for h in [0, 1, 12] {
        assert_eq!(
            f.forecast(h).unwrap(),
            forecast(m, f.parameters(), r.final_state(), h).unwrap(),
            "{name}: forecast at {h}"
        );
    }
}

// The fit as given: its filter is the public filter at its coefficients, bit for
// bit.
fn is_fit_as_given(f: &Fit, y: &[f64], m: Model, s: &State) -> bool {
    let r: Filter = filter(y, m, f.parameters(), s).unwrap();
    r.residuals() == f.filter().residuals()
        && r.fitted() == f.filter().fitted()
        && r.log_likelihood() == f.filter().log_likelihood()
        && r.final_state() == f.filter().final_state()
}

// ---------------------------------------------------------------------------
// Tests.

#[test]
fn the_key_is_the_exact_level_only_optimum() {
    let o = ann_optimum(&WEEKLY, 120., 0.5, 0.9);
    assert!((o.alpha - WEEKLY_ALPHA).abs() <= 1e-15, "{}", o.alpha);
    assert!(o.forecast.0 <= WEEKLY_FORECAST + 1e-12 && WEEKLY_FORECAST - 1e-12 <= o.forecast.1);
    assert!(o.forecast.1 - o.forecast.0 < 1e-12);
    // The tolerance the qualification rule allows on this series.
    assert!(
        o.forecast_tolerance > 1e-5 && o.forecast_tolerance < 2e-5,
        "{}",
        o.forecast_tolerance
    );
}

#[test]
fn weekly_series_far_from_zero_qualifies_and_forecasts_the_exact_optimum() {
    let o = ann_optimum(&WEEKLY, 120., 0.5, 0.9);
    let m = level_only();
    for shift in [0., 1e3, 1e6, 1e9] {
        let y = shifted(&WEEKLY, shift);
        let s = state(120. + shift, None, vec![]);
        let f = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
        assert!(
            f.diagnostics().successful(),
            "{shift}: {:?}",
            f.diagnostics()
        );
        let p = f.parameters();
        assert!(
            (p.alpha - o.alpha).abs() <= o.alpha_tolerance,
            "{shift}: {}",
            p.alpha
        );
        let next = f.forecast(1).unwrap()[0] - shift;
        assert!(
            next >= o.forecast.0 - o.forecast_tolerance
                && next <= o.forecast.1 + o.forecast_tolerance,
            "{shift}: {next}"
        );
        assert_consistent(&format!("weekly {shift}"), &f, m);
    }
}

#[test]
fn integer_level_histories_far_from_zero_forecast_the_exact_optimum() {
    let m = level_only();
    for (seed, n) in [(4, 24), (1, 48)] {
        let y0 = integer_history(seed, n);
        let o = ann_optimum(&y0, 100., 0.05, 0.6);
        for shift in [0., 1e6, 1e9] {
            let f = fit_smoothing(
                &shifted(&y0, shift),
                m,
                &state(100. + shift, None, vec![]),
                FitOptions::default(),
            )
            .unwrap();
            assert!(
                f.diagnostics().successful(),
                "{seed} {shift}: {:?}",
                f.diagnostics()
            );
            assert!((f.parameters().alpha - o.alpha).abs() <= o.alpha_tolerance);
            // Near 1e9 the forecast in the caller's units is a multiple of 2^-23.
            let representation = if shift >= 1e9 { 2f64.powi(-23) } else { 0. };
            let next = f.forecast(1).unwrap()[0] - shift;
            assert!(
                next >= o.forecast.0 - o.forecast_tolerance - representation
                    && next <= o.forecast.1 + o.forecast_tolerance + representation,
                "{seed} {shift}: {next}"
            );
        }
    }
}

// The centred series of y + c with initial level l + c is (y + c) - (l + c),
// which equals y - l exactly here, so the centred fit is the same at every such
// shift: the same coefficients, residuals, trends and seasons, and levels that
// differ by the shift.
#[test]
fn an_exact_shift_moves_the_levels_and_nothing_else() {
    for (name, m, seed, n) in [
        ("ANN", level_only(), 4, 24),
        ("ANA", seasonal_level(), 4, 24),
        ("ANN", level_only(), 1, 48),
    ] {
        let y0 = integer_history(seed, n);
        let seasons = if m.seasonal_period.is_some() {
            vec![6., -2., -7., 3.]
        } else {
            vec![]
        };
        let fits: Vec<_> = [1e6, 1e9]
            .iter()
            .map(|&shift| {
                let s = state(100. + shift, None, seasons.clone());
                let y = shifted(&y0, shift);
                let f = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
                assert!(
                    f.diagnostics().successful(),
                    "{name} {seed} {shift}: {:?}",
                    f.diagnostics()
                );
                assert!(!is_fit_as_given(&f, &y, m, &s), "{name} {seed} {shift}");
                assert_consistent(&format!("{name} {seed} {shift}"), &f, m);
                f
            })
            .collect();
        let (a, b) = (&fits[0], &fits[1]);
        assert_eq!(a.parameters(), b.parameters(), "{name} {seed}");
        assert_eq!(a.diagnostics().coordinates, b.diagnostics().coordinates);
        assert_eq!(
            a.filter().residuals(),
            b.filter().residuals(),
            "{name} {seed}"
        );
        assert_eq!(a.filter().sse(), b.filter().sse());
        assert_eq!(a.filter().log_likelihood(), b.filter().log_likelihood());
        assert_eq!(
            a.filter().final_state().seasons,
            b.filter().final_state().seasons
        );
        for (u, v) in a.filter().updates().iter().zip(b.filter().updates()) {
            assert_eq!(u.season, v.season);
            assert_eq!(u.phase, v.phase);
            // Each level is the centre plus an exact multiple, rounded once.
            assert!(((u.level - 1e6) - (v.level - 1e9)).abs() <= 2f64.powi(-23));
        }
    }
}

// In the centred units every quantity of the level-only recursion is bounded by
// the radius r of the centred data (the level is a convex combination of the
// initial level and the observations, and every error is at most 2r). Each
// period adds at most three roundings (the error, the product with alpha and the
// new level), each at most half an ulp of a number below 2r, so at most eps * r,
// and the factor 1 - alpha does not amplify the earlier ones. So every error is
// within 3 n eps r of the exact recursion at the fit's own coefficient; the test
// allows 6 n eps r, a factor 2 of margin (derived here). Multiplying by the power
// of two s is exact, and the fitted values and levels round once more when the
// centre is added. The fit as given rounds at the size of the offset instead.
#[test]
fn errors_of_a_centred_fit_are_accurate_to_the_spread_of_the_data() {
    let m = level_only();
    for shift in [1e6, 1e9] {
        let y = shifted(&WEEKLY, shift);
        let s = state(120. + shift, None, vec![]);
        let f = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
        let r = f.filter();
        let radius = 70.;
        let bound = 6. * y.len() as f64 * f64::EPSILON * radius;
        let alpha = Dyadic::from_f64(f.parameters().alpha);
        let mut level = Dyadic::from_f64(s.level);
        for (t, &v) in y.iter().enumerate() {
            let fitted = level.clone();
            let e = Dyadic::from_f64(v).sub(&fitted);
            let exact_e = e.to_f64();
            assert!(
                (r.residuals()[t] - exact_e).abs() <= bound,
                "{shift} {t}: {} {exact_e}",
                r.residuals()[t]
            );
            let half_ulp = (fitted.to_f64().abs() * f64::EPSILON).max(f64::MIN_POSITIVE);
            assert!(
                (r.fitted()[t] - fitted.to_f64()).abs() <= bound + half_ulp,
                "{shift} {t}"
            );
            level = level.add(&alpha.mul(&e));
            assert!(
                (r.updates()[t].level - level.to_f64()).abs() <= bound + half_ulp,
                "{shift} {t}"
            );
        }
        assert_consistent(&format!("weekly {shift}"), &f, m);
    }
}

// The intermittent history at +1e6 qualifies as given. The centred fit gains
// about 2.9e-12 in log likelihood over it, below the margin
// 4 * 64 * eps * 258.8 = 1.5e-11, so the fit as given and its forecast stay.
#[test]
fn a_gain_below_the_margin_keeps_the_fit_as_given() {
    let m = Model {
        trend: Trend::Additive,
        seasonal_period: None,
    };
    for shift in [0., 1e6] {
        let y = shifted(&INTERMITTENT, shift);
        let s = state(100. + shift, Some(0.), vec![]);
        let f = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
        assert!(is_fit_as_given(&f, &y, m, &s), "{shift}");
    }
    let y = shifted(&INTERMITTENT, 1e6);
    let s = state(100. + 1e6, Some(0.), vec![]);
    let f = fit_smoothing(&y, m, &s, FitOptions::default()).unwrap();
    assert!(f.diagnostics().successful(), "{:?}", f.diagnostics());
    assert!(f.forecast(1).is_ok());
}

// Ordinary series near zero keep the fit as given.
#[test]
fn the_weekly_series_as_given_keeps_the_fit_as_given() {
    let m = level_only();
    let s = state(120., None, vec![]);
    let f = fit_smoothing(&WEEKLY, m, &s, FitOptions::default()).unwrap();
    assert!(is_fit_as_given(&f, &WEEKLY, m, &s));
    let p: Parameters = f.parameters();
    assert!((p.alpha - WEEKLY_ALPHA).abs() < 1e-6);
}
