// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Two synthetic samples of AAA and AAdA fits, printed one line per fit so that
// two builds of the crate can be compared line by line.

// Only the exact check is used here, not the keys.
#[allow(dead_code)]
#[path = "support/ets_stability_exact.rs"]
mod exact;

use marketing::ets::{FitOptions, Model, State, Trend, fit_smoothing};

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

/// An ordinary history in tenths: a level near 100, an integer slope, a
/// seasonal pattern and integer noise, with one of five kinds of drift.
fn ordinary(seed: u64, n: usize, m: usize, kind: u32) -> Vec<f64> {
    let mut r = Lcg(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03);
    for _ in 0..4 {
        r.next();
    }
    let mut season: Vec<i64> = (0..m).map(|_| r.int(40)).collect();
    let mut level: i64 = 1000 + r.int(200);
    let mut slope: i64 = r.int(3);
    let mut y = Vec::with_capacity(n);
    for t in 0..n {
        let noise = r.int(30);
        match kind {
            0 => {}
            1 => level += r.int(5),
            2 => {
                level += r.int(5);
                slope += r.int(1) * i64::from(r.next().is_multiple_of(8));
            }
            3 => season[t % m] += r.int(3),
            _ => {
                level += r.int(8);
                season[t % m] += r.int(4);
            }
        }
        y.push((level + slope * t as i64 + season[t % m] + noise) as f64 / 10.);
    }
    y
}

/// Initial states from the first two cycles: their mean level, the slope
/// between them and the first cycle's deviations.
fn from_two_cycles(y: &[f64], m: usize) -> State {
    let first = y[..m].iter().sum::<f64>() / m as f64;
    let second = y[m..2 * m].iter().sum::<f64>() / m as f64;
    State {
        level: first,
        trend: Some((second - first) / m as f64),
        seasons: y[..m].iter().map(|v| v - first).collect(),
        phase: 0,
    }
}

/// A history simulated from the additive-error recursion with known initial
/// states, from exact or correctly rounded binary64 operations.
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

#[derive(Default)]
struct Counts {
    fits: usize,
    qualified: usize,
    stability_limited: usize,
    outside: usize,
    qualified_outside: usize,
}

// One line per fit: the sample, its case, whether the forecast is qualified,
// the reasons, the log likelihood, the bits of the filter's one-step forecast
// and of its forecast m steps ahead, and whether the fitted coefficients lie
// outside the region where a past observation's effect decays, decided in
// exact rational arithmetic.
fn fit_and_print(
    sample: &str,
    case: &str,
    y: &[f64],
    m: usize,
    trend: Trend,
    initial: &State,
    counts: &mut Counts,
) {
    let model = Model {
        trend,
        seasonal_period: Some(m),
    };
    let fit = fit_smoothing(y, model, initial, FitOptions::default()).unwrap();
    let p = fit.parameters();
    let d = fit.diagnostics();
    let outside = !exact::exact_inside(
        p.alpha,
        p.beta.unwrap(),
        p.gamma.unwrap(),
        p.phi.unwrap_or(1.),
        m,
    );
    let qualified = fit.forecast(1).is_ok();
    let reasons = format!("{:?}", d.reasons);
    let ahead = fit.filter().forecast(m).unwrap();
    counts.fits += 1;
    counts.qualified += usize::from(qualified);
    counts.stability_limited += usize::from(reasons.contains("StabilityLimited"));
    counts.outside += usize::from(outside);
    counts.qualified_outside += usize::from(qualified && outside);
    println!(
        "{sample}\t{case}\t{trend:?}\t{qualified}\t{reasons}\t{:?}\t{:016x}\t{:016x}\t{outside}",
        fit.filter().log_likelihood(),
        ahead[0].to_bits(),
        ahead[m - 1].to_bits(),
    );
}

fn summary(sample: &str, c: &Counts) {
    println!(
        "{sample}: {} fits, {} qualified, {} refused as stability-limited, {} outside the region, {} of them qualified",
        c.fits, c.qualified, c.stability_limited, c.outside, c.qualified_outside
    );
}

#[test]
#[ignore = "4,136 AAA and AAdA fits, up to a quarter of an hour optimized; prints one line per fit"]
fn two_samples_of_seasonal_trend_fits() {
    let mut counts = Counts::default();
    for (m, lengths) in [
        (4, &[40, 120, 400][..]),
        (7, &[140, 365, 730, 1000][..]),
        (12, &[48, 120, 240, 600][..]),
        (52, &[156, 520][..]),
    ] {
        for &n in lengths {
            for kind in 0..5 {
                for seed in 0..20 {
                    let y = ordinary(seed * 1000 + u64::from(kind) * 100 + m as u64, n, m, kind);
                    let initial = from_two_cycles(&y, m);
                    for trend in [Trend::Additive, Trend::DampedAdditive] {
                        let case = format!("{m}\t{n}\t{kind}\t{seed}");
                        fit_and_print("ordinary", &case, &y, m, trend, &initial, &mut counts);
                    }
                }
            }
        }
    }
    let ordinary_counts = counts;
    let mut counts = Counts::default();
    let gains = [
        (0.375, 0.0625, 0.25),
        (0.25, 0.125, 0.375),
        (0.5, 0.25, 0.25),
        (0.125, 0.03125, 0.5),
        (0.625, 0.125, 0.125),
        (0.75, 0.5, 0.125),
        (0.5, 0.375, 0.375),
        (0.625, 0.5, 0.25),
    ];
    for (m, lengths) in [
        (7, &[140, 364, 728][..]),
        (12, &[48, 120, 240][..]),
        (52, &[156, 260][..]),
    ] {
        for &n in lengths {
            for (g, &gain) in gains.iter().enumerate() {
                for phi in [1., 0.9375] {
                    for seed in 0..6 {
                        let (y, initial) =
                            simulate(seed * 7919 + n as u64 * 31 + m as u64, n, m, gain, phi);
                        for trend in [Trend::Additive, Trend::DampedAdditive] {
                            let case = format!("{m}\t{n}\t{g}\t{phi}\t{seed}");
                            fit_and_print("simulated", &case, &y, m, trend, &initial, &mut counts);
                        }
                    }
                }
            }
        }
    }
    summary("ordinary", &ordinary_counts);
    summary("simulated", &counts);
}
