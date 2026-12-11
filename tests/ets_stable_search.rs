// SPDX-License-Identifier: MIT OR Apache-2.0
//
// AAA and AAdA fits stop only where the effect of a past observation on every
// forecast decays, and the four other forms keep every output bit for bit.

#[path = "support/ets_stability_exact.rs"]
mod exact;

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
fn record(hash: &mut Sha256, fit: &Result<Fit, marketing::Error>) {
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
    match &d.score {
        Some(score) => score.iter().for_each(|&v| bits(hash, v)),
        None => hash.update(b"no score"),
    }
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

fn digest(trend: Trend, seasonal: bool) -> String {
    let mut hash = Sha256::new();
    let gains = [
        (0.375, 0.0625, 0.25),
        (0.75, 0.5, 0.125),
        (0.125, 0.03125, 0.5),
    ];
    for (case, &(period, n)) in [(4, 40), (7, 140), (12, 120), (52, 156), (4, 400), (12, 48)]
        .iter()
        .enumerate()
    {
        for (g, &gains) in gains.iter().enumerate() {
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
            record(
                &mut hash,
                &fit_smoothing(&y, model, &initial, FitOptions::default()),
            );
        }
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

// Digests of every output of the ANN, AAN, AAdN and ANA fits on eighteen
// simulated histories each. The stability condition never binds for these
// forms, whose fitted coefficients always let a past observation's effect
// decay.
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
            "81a20b15d9d3181119d3739007a25297be41e6c6d784a1d3e63f830e3c9b4e2f",
        ),
        (
            "AAN",
            "9a9b16e364ac1a47f12edacb7b37f1adbd6be13ad244160b6af82fc06009688d",
        ),
        (
            "AAdN",
            "20444fef71a2e9b56ce4454bef0404f09db496d2618982414cdf110a73002f9e",
        ),
        (
            "ANA",
            "a8988f03834eaa8af5504de37088a560f780bfe8637fcac9ae9a3b740e340b76",
        ),
    ];
    for ((name, found), (_, expected)) in digests.iter().zip(expected) {
        assert_eq!(found, expected, "{name}: every digest {digests:?}");
    }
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
