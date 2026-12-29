// SPDX-License-Identifier: MIT OR Apache-2.0
//
// AAA and AAdA fits stop only where the effect of a past observation on every
// forecast decays, and the four other forms keep every output bit for bit.

#[path = "support/ets_stability_exact.rs"]
mod exact;

use marketing::Error;
use marketing::ets::{Fit, FitOptions, FitReason, Model, State, Trend, fit_smoothing};
use sha2::{Digest, Sha256};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn int(&mut self, k: i64) -> i64 {
        (self.next() % (2 * k as u64 + 1)) as i64 - k
    }
}

/// A history simulated from the additive-error recursion with known initial
/// states. Innovations are integers in [-8, 8] divided by 4, the gains are
/// binary fractions, and every value comes from exact or correctly rounded
/// binary64 operations, so the history is the same on every platform.
fn simulate(
    seed: u64,
    n: usize,
    m: usize,
    (alpha, beta, gamma): (f64, f64, f64),
    phi: f64,
) -> (Vec<f64>, State) {
    let mut r = Lcg(seed);
    for _ in 0..3 {
        r.next();
    }
    let level = 100. + r.int(20) as f64;
    let trend = r.int(4) as f64 / 8.;
    let seasons: Vec<f64> = (0..m).map(|_| r.int(24) as f64 / 2.).collect();
    let initial = State {
        level,
        trend: Some(trend),
        seasons: seasons.clone(),
        phase: 0,
    };
    let (mut l, mut b, mut s) = (level, trend, seasons);
    let mut y = Vec::with_capacity(n);
    for t in 0..n {
        let e = r.int(8) as f64 / 4.;
        let j = t % m;
        let base = l + phi * b;
        y.push(base + s[j] + e);
        l = base + alpha * e;
        b = phi * b + beta * e;
        s[j] += gamma * e;
    }
    (y, initial)
}

struct History {
    name: &'static str,
    trend: Trend,
    period: usize,
    n: usize,
    gains: (f64, f64, f64),
    phi: f64,
    seed: u64,
}

const fn history(
    name: &'static str,
    trend: Trend,
    period: usize,
    n: usize,
    gains: (f64, f64, f64),
    phi: f64,
    seed: u64,
) -> History {
    History {
        name,
        trend,
        period,
        n,
        gains,
        phi,
        seed,
    }
}

// Histories simulated from AAA and AAdA with large trend gains. A likelihood
// search that ignores the stability condition stops, for each of them, at
// coefficients where the effect of a past observation on the forecasts grows.
const GROWING: [History; 6] = [
    history(
        "two years daily, weekly season, AAA",
        Trend::Additive,
        7,
        728,
        (0.75, 0.5, 0.125),
        1.,
        3 * 7919 + 728 * 31 + 7,
    ),
    history(
        "one year daily, weekly season, AAdA",
        Trend::DampedAdditive,
        7,
        364,
        (0.625, 0.5, 0.25),
        0.9375,
        4 * 7919 + 364 * 31 + 7,
    ),
    history(
        "ten years monthly, AAdA",
        Trend::DampedAdditive,
        12,
        120,
        (0.5, 0.375, 0.375),
        0.9375,
        4 * 7919 + 120 * 31 + 12,
    ),
    history(
        "twenty years monthly, AAA",
        Trend::Additive,
        12,
        240,
        (0.5, 0.375, 0.375),
        1.,
        2 * 7919 + 240 * 31 + 12,
    ),
    history(
        "three years weekly, yearly season, AAA",
        Trend::Additive,
        52,
        156,
        (0.5, 0.375, 0.375),
        1.,
        2 * 7919 + 156 * 31 + 52,
    ),
    history(
        "five years weekly, yearly season, AAdA",
        Trend::DampedAdditive,
        52,
        260,
        (0.25, 0.125, 0.375),
        0.9375,
        260 * 31 + 52,
    ),
];

fn fit_history(h: &History) -> Fit {
    let (y, initial) = simulate(h.seed, h.n, h.period, h.gains, h.phi);
    let model = Model {
        trend: h.trend,
        seasonal_period: Some(h.period),
    };
    fit_smoothing(&y, model, &initial, FitOptions::default()).expect("a finite candidate")
}

#[test]
fn the_exact_check_agrees_with_both_routes_of_the_key() {
    for key in exact::keys() {
        let (a, b, g, p) = key.coefficients();
        assert_eq!(
            exact::exact_inside(a, b, g, p, key.period),
            key.inside,
            "{}",
            key.name
        );
    }
}

#[test]
fn seasonal_trend_fits_stop_where_past_observations_fade() {
    let mut growing = Vec::new();
    for h in &GROWING {
        let fit = fit_history(h);
        let p = fit.parameters();
        let (beta, gamma) = (p.beta.unwrap(), p.gamma.unwrap());
        let phi = p.phi.unwrap_or(1.);
        if !exact::exact_inside(p.alpha, beta, gamma, phi, h.period) {
            growing.push(format!(
                "{}: alpha {}, beta {beta}, gamma {gamma}, phi {phi}, forecast given: {}",
                h.name,
                p.alpha,
                fit.forecast(1).is_ok()
            ));
        }
        // A forecast is given only for a qualified fit; otherwise the reasons say why.
        match fit.forecast(h.period) {
            Ok(forecast) => {
                assert!(fit.diagnostics().successful(), "{}", h.name);
                assert!(forecast.iter().all(|v| v.is_finite()), "{}", h.name);
            }
            Err(_) => assert!(!fit.diagnostics().reasons.is_empty(), "{}", h.name),
        }
    }
    assert!(
        growing.is_empty(),
        "fits that stopped where a past observation's effect does not decay:\n{}",
        growing.join("\n")
    );
}

// The same histories far from zero, where the fit centred at the initial level
// can be the one returned: whichever fit is returned stops where a past
// observation's effect decays, and a refusal names the reason when the fit
// stopped against the boundary.
#[test]
fn seasonal_trend_fits_far_from_zero_stop_where_past_observations_fade() {
    let mut growing = Vec::new();
    for h in &GROWING {
        let (y, mut initial) = simulate(h.seed, h.n, h.period, h.gains, h.phi);
        let y: Vec<f64> = y.iter().map(|v| v + 1e6).collect();
        initial.level += 1e6;
        let model = Model {
            trend: h.trend,
            seasonal_period: Some(h.period),
        };
        let fit =
            fit_smoothing(&y, model, &initial, FitOptions::default()).expect("a finite candidate");
        let p = fit.parameters();
        let (beta, gamma) = (p.beta.unwrap(), p.gamma.unwrap());
        let phi = p.phi.unwrap_or(1.);
        if !exact::exact_inside(p.alpha, beta, gamma, phi, h.period) {
            growing.push(format!(
                "{}: alpha {}, beta {beta}, gamma {gamma}, phi {phi}",
                h.name, p.alpha
            ));
        }
        let limited = fit
            .diagnostics()
            .reasons
            .contains(&FitReason::StabilityLimited);
        assert!(!limited || fit.diagnostics().score.is_none(), "{}", h.name);
        assert!(!limited || fit.forecast(1).is_err(), "{}", h.name);
    }
    assert!(
        growing.is_empty(),
        "fits far from zero that stopped where a past observation's effect does not decay:\n{}",
        growing.join("\n")
    );
}

// A fit that the stability condition stopped against the boundary of the region
// names that reason and gives no forecast, with a message that says why.
#[test]
fn a_fit_stopped_at_the_boundary_names_the_reason() {
    let mut limited = 0;
    for h in &GROWING {
        let fit = fit_history(h);
        if !fit
            .diagnostics()
            .reasons
            .contains(&FitReason::StabilityLimited)
        {
            continue;
        }
        limited += 1;
        assert!(fit.diagnostics().score.is_none(), "{}", h.name);
        let message = fit.forecast(1).unwrap_err().to_string();
        assert!(
            message.contains("the effect of a past observation on every forecast decays"),
            "{}: {message}",
            h.name
        );
    }
    assert!(limited > 0, "no history stopped against the boundary");
}

// Every output of a fit, as bits, for the digest below. Errors are formatted as `Error("...")` to match
// the tuple-struct `Debug` form that the pinned digests were recorded with.
fn record(hash: &mut Sha256, fit: &Result<Fit, Error>) {
    let fit = match fit {
        Ok(fit) => fit,
        Err(e) => {
            hash.update(format!("error Error({:?});", e.to_string()).as_bytes());
            return;
        }
    };
    let bits = |hash: &mut Sha256, v: f64| hash.update(v.to_bits().to_le_bytes());
    let p = fit.parameters();
    for v in [Some(p.alpha), p.beta, p.gamma, p.phi] {
        match v {
            Some(v) => bits(hash, v),
            None => hash.update(b"none"),
        }
    }
    let d = fit.diagnostics();
    hash.update(
        format!(
            "{:?} {} {:?} {:?} {}",
            d.termination, d.evaluations, d.bound_limited, d.reasons, d.finite_objective
        )
        .as_bytes(),
    );
    for &v in &d.coordinates {
        bits(hash, v);
    }
    bits(hash, d.mean_negative_log_likelihood);
    hash.update(if d.score.is_some() {
        "score"
    } else {
        "no score"
    });
    let filter = fit.filter();
    bits(hash, filter.sse());
    bits(hash, filter.log_likelihood().unwrap_or(f64::NAN));
    for &v in filter.residuals() {
        bits(hash, v);
    }
    match fit.forecast(12) {
        Ok(forecast) => forecast.iter().for_each(|&v| bits(hash, v)),
        Err(e) => hash.update(format!("refused Error({:?});", e.to_string()).as_bytes()),
    }
}

// Fit `g` of history `case`, of eighteen for each form.
fn simulated_fit(trend: Trend, seasonal: bool, case: usize, g: usize) -> Result<Fit, Error> {
    let (period, n) = [(4, 40), (7, 140), (12, 120), (52, 156), (4, 400), (12, 48)][case];
    let gains = [
        (0.375, 0.0625, 0.25),
        (0.75, 0.5, 0.125),
        (0.125, 0.03125, 0.5),
    ][g];
    let phi = if g == 1 { 0.9375 } else { 1. };
    let seed = 1000 * case as u64 + 10 * g as u64 + 7;
    let (y, full) = simulate(seed, n, period, gains, phi);
    let model = Model {
        trend,
        seasonal_period: seasonal.then_some(period),
    };
    let initial = State {
        level: full.level,
        trend: (trend != Trend::None).then_some(full.trend.unwrap()),
        seasons: if seasonal { full.seasons } else { vec![] },
        phase: 0,
    };
    fit_smoothing(&y, model, &initial, FitOptions::default())
}

// Two fits that were refused for a score by differences: form, history, gains and log likelihood.
const REFUSED_BEFORE: [(Trend, usize, usize, f64); 2] = [
    (Trend::Additive, 1, 2, -432.726_004_740_511_9),
    (Trend::DampedAdditive, 4, 0, -1_231.720_473_285_274),
];

fn digest(trend: Trend, seasonal: bool) -> String {
    let mut hash = Sha256::new();
    for case in 0..6 {
        for g in 0..3 {
            if seasonal
                || !REFUSED_BEFORE
                    .iter()
                    .any(|r| (r.0, r.1, r.2) == (trend, case, g))
            {
                record(&mut hash, &simulated_fit(trend, seasonal, case, g));
            }
        }
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

// Digests of every output but the score of the ANN, AAN, AAdN and ANA fits on
// eighteen simulated histories each. The stability condition never binds for
// these forms, whose fitted coefficients always let a past observation's effect
// decay. The digests come from this test, run on the code as it was when the
// score was still taken by differences. That code refused two of the 72 fits
// for the score alone. They have an answer now, so they are left out of the
// digests and the next test checks them. `the_score_of_a_fit_is_the_exact_slope`
// in `tests/support/ets_checks.rs` checks the score.
#[test]
fn the_four_other_forms_keep_every_output() {
    let digests = [
        ("ANN", digest(Trend::None, false)),
        ("AAN", digest(Trend::Additive, false)),
        ("AAdN", digest(Trend::DampedAdditive, false)),
        ("ANA", digest(Trend::None, true)),
    ];
    let expected = [
        (
            "ANN",
            "557981cd575fbc19f2009c5c035c2df58f315c5ed927ed739288a09340e00a8f",
        ),
        (
            "AAN",
            "23778a71772ff4ab322728834957e125bf10468720f83723d1298927faac6f2d",
        ),
        (
            "AAdN",
            "67d957bd55c62378b1d56c74b144a2e3290ad03f4e2e0b24a0d9a01440d5bd35",
        ),
        (
            "ANA",
            "cbf06305227ea91f82018b0756bd42bf6ed40fc53f3175dcf9f49d2001a352c6",
        ),
    ];
    for ((name, found), (_, expected)) in digests.iter().zip(expected) {
        assert_eq!(found, expected, "{name}: every digest {digests:?}");
    }
}

#[test]
fn two_fits_with_an_unstable_score_have_an_answer() {
    for (trend, case, g, log_likelihood) in REFUSED_BEFORE {
        let fit = simulated_fit(trend, false, case, g).unwrap();
        assert_eq!(fit.status(), marketing::FitStatus::InteriorMaximum);
        assert!(fit.diagnostics().reasons.is_empty());
        let found = fit.filter().log_likelihood().unwrap();
        assert!((found - log_likelihood).abs() < 1e-10 * log_likelihood.abs());
        assert_eq!(fit.forecast(12).unwrap().len(), 12);
    }
}

// One of these histories has two peaks for AAN: one at a log likelihood of
// -405.679 and a higher one at -404.601.
#[test]
fn the_higher_of_two_peaks_is_kept() {
    let (y, full) = simulate(2027, 120, 12, (0.125, 0.03125, 0.5), 1.);
    let model = Model {
        trend: Trend::Additive,
        seasonal_period: None,
    };
    let initial = State {
        seasons: vec![],
        ..full
    };
    let fit = fit_smoothing(&y, model, &initial, FitOptions::default()).unwrap();
    let log_likelihood = fit.filter().log_likelihood().unwrap();
    assert!(log_likelihood >= -404.6011, "{log_likelihood}");
    assert!(fit.is_qualified(), "{:?}", fit.diagnostics());
}

/// A realistic hourly history in hundredths with a weekly season (168 hours):
/// a level near 100, a slope, a seasonal profile with one peak, noise and a
/// drifting level, all in integers, so the history is the same on every
/// platform.
fn hourly_history(seed: u64, n: usize, m: usize) -> Vec<f64> {
    let mut r = Lcg(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0x1234_5678_9abc_def1);
    for _ in 0..5 {
        r.next();
    }
    let noise = |r: &mut Lcg, k: i64| (0..4).map(|_| r.int(k)).sum::<i64>() / 2;
    let base: i64 = 10_000 + r.int(10_000);
    let amp = base / 100 * (5 + r.int(4).abs() * 5);
    let peak = (r.next() % m as u64) as usize;
    let mut season: Vec<i64> = (0..m)
        .map(|j| {
            let d = ((j as i64 - peak as i64).rem_euclid(m as i64))
                .min((peak as i64 - j as i64).rem_euclid(m as i64));
            amp - 2 * amp * d / (m as i64 / 2).max(1) + r.int(amp / 5 + 1)
        })
        .collect();
    let mean: i64 = season.iter().sum::<i64>() / m as i64;
    for s in &mut season {
        *s -= mean;
    }
    let mut level = base;
    let mut slope: i64 = match r.next() % 3 {
        0 => 0,
        1 => base / 2000 + 1,
        _ => -(base / 4000) - 1,
    };
    let spread = base / 100 * (2 + (r.next() % 8) as i64);
    let drift = r.next() % 4;
    let mut y = Vec::with_capacity(n);
    for t in 0..n {
        let e = noise(&mut r, spread);
        match drift {
            0 => {}
            1 => level += r.int(spread / 4 + 1),
            2 => {
                level += r.int(spread / 4 + 1);
                if r.next().is_multiple_of(50) {
                    slope += r.int((base / 4000).max(1));
                }
            }
            _ => season[t % m] += r.int(amp / 40 + 1),
        }
        level += slope;
        y.push((level + season[t % m] + e) as f64 / 100.);
    }
    y
}

// Eight weeks of hourly data with a weekly season. Every AAA start of the
// fitter lies outside the region at period 168. The likelihood is largest at an
// interior point well inside it (alpha about 0.24, beta about 0.0008, gamma
// about 0.29). Starts that keep their own alpha and gamma reach the interior
// point and qualify.
#[test]
fn an_hourly_history_with_a_weekly_season_keeps_its_interior_fit() {
    let (seed, n, m) = (4u64, 1344, 168);
    let y = hourly_history(seed * 7777 + n as u64 * 13 + m as u64, n, m);
    let first = y[..m].iter().sum::<f64>() / m as f64;
    let second = y[m..2 * m].iter().sum::<f64>() / m as f64;
    let initial = State {
        level: first,
        trend: Some((second - first) / m as f64),
        seasons: y[..m].iter().map(|v| v - first).collect(),
        phase: 0,
    };
    let model = Model {
        trend: Trend::Additive,
        seasonal_period: Some(m),
    };
    let fit = fit_smoothing(&y, model, &initial, FitOptions::default()).unwrap();
    let d = fit.diagnostics();
    let likelihood = fit.filter().log_likelihood().unwrap();
    assert!(
        fit.forecast(1).is_ok(),
        "refused: {:?} at {:?}, log likelihood {likelihood}",
        d.reasons,
        d.coordinates
    );
    assert!(likelihood > -2567.3, "log likelihood {likelihood}");
    let z = &d.coordinates;
    for (found, near) in z.iter().zip([0.2377, 0.0032, 0.3820]) {
        assert!((found - near).abs() < 1e-3, "coordinates {z:?}");
    }
}
