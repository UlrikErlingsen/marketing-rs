// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Where `ets::fit_smoothing` refuses a fit with `BoundLimited`, and neither `StabilityLimited` nor `WorkLimit` is among the
// reasons, an inward slope of the mean log likelihood at a bound is at most 1e-6, with every coefficient on a scale from 0 to
// 1. That counts as level. At the edge of the stability region a slightly better point can lie close by. The histories are
// drawn from a fixed generator. The recursion, the test of the stability region and the search are written here and share
// nothing with the crate.

use marketing::FitStatus;
use marketing::ets::{Fit, FitOptions, FitReason, Model, State, Trend, fit_smoothing};

struct Draw(u64);
impl Draw {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut v = self.0;
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        v ^ (v >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }
    /// A number from `low` to `high`, both included.
    fn whole(&mut self, low: u64, high: u64) -> f64 {
        (low + self.next() % (high - low + 1)) as f64
    }
    /// Close to normal with mean 0 and variance 1: twelve uniform numbers less 6.
    fn noise(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.
    }
}

struct History {
    y: Vec<f64>,
    model: Model,
    start: State,
}

const FORMS: [(Trend, bool); 6] = [
    (Trend::Additive, true),
    (Trend::DampedAdditive, true),
    (Trend::Additive, false),
    (Trend::DampedAdditive, false),
    (Trend::None, true),
    (Trend::None, false),
];

/// History number `id`: the six forms, periods 12 and 4, two to 25 years, in seven kinds.
fn draw(id: u64) -> History {
    let mut g = Draw(id * 7919);
    let (trend, seasonal) = FORMS[(id % 6) as usize];
    let period = if (id / 6).is_multiple_of(2) { 12 } else { 4 };
    let years = if period == 12 {
        [2, 3, 4, 5, 6, 10]
    } else {
        [3, 4, 5, 8, 16, 25]
    };
    let n = period * years[g.whole(0, 5) as usize];
    let odd = g.whole(0, n as u64 - 1) as usize;
    let rise = g.between(-0.3, 0.6);
    let shape: Vec<f64> = (0..period).map(|_| (6. * g.noise()).round()).collect();
    let (gain, slope_gain) = (g.between(0.1, 0.9), g.between(0., 0.8));
    let (mut level, mut slope) = (60., 0.);
    let kind = id / 12 % 7;
    let y: Vec<f64> = (0..n)
        .map(|t| {
            let e = g.noise();
            match kind {
                // Sales in one month of three, counts, few sales, flat, a trend, one odd month, a moving level.
                0 if t % 3 == 0 => g.whole(20, 49),
                0 => 20.,
                1 => (30. + 5.5 * e).round().max(0.),
                2 if g.unit() < 0.35 => g.whole(1, 6),
                2 => 0.,
                3 => 20. + if g.unit() < 0.2 { e.round() } else { 0. },
                4 => (40. + rise * t as f64 + shape[t % period] + 3. * e).round(),
                5 => (50. + 2. * e).round() + if t == odd { 40. } else { 0. },
                _ => {
                    let y = level + slope + 3. * e;
                    level += slope + 3. * gain * e;
                    slope += 3. * gain * slope_gain * e;
                    (y * 10.).round() / 10.
                }
            }
        })
        .collect();
    // Plain starting states, or states read from the first two years.
    let mut start = if g.unit() < 0.5 {
        plain([20., 30., 1., 20., 40., 50., 60.][kind as usize], period)
    } else {
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (first, second) = (mean(&y[..period]), mean(&y[period..2 * period]));
        State {
            level: first,
            trend: Some((second - first) / period as f64),
            seasons: y[..period].iter().map(|v| v - first).collect(),
            phase: 0,
        }
    };
    if trend == Trend::None {
        start.trend = None;
    }
    if !seasonal {
        start.seasons.clear();
    }
    let model = Model {
        trend,
        seasonal_period: seasonal.then_some(period),
    };
    History { y, model, start }
}

fn plain(level: f64, period: usize) -> State {
    State {
        level,
        trend: Some(0.),
        seasons: vec![0.; period],
        phase: 0,
    }
}

impl History {
    fn fit(&self) -> Option<Fit> {
        fit_smoothing(&self.y, self.model, &self.start, FitOptions::default()).ok()
    }
    /// Which of the four coordinates the form has: alpha, the trend share, the season share, phi.
    fn axes(&self) -> Vec<usize> {
        let (trend, seasonal) = (self.model.trend, self.model.seasonal_period.is_some());
        let has = [
            true,
            trend != Trend::None,
            seasonal,
            trend == Trend::DampedAdditive,
        ];
        (0..4).filter(|&i| has[i]).collect()
    }
    /// The coordinates of a fit, each at its place.
    fn coordinates(&self, fit: &Fit) -> [f64; 4] {
        let mut z = [0.; 4];
        for (i, v) in self.axes().into_iter().zip(&fit.diagnostics().coordinates) {
            z[i] = *v;
        }
        z
    }
    /// alpha, beta, gamma and phi from coordinates between 0 and 1.
    fn gains(&self, z: [f64; 4]) -> [f64; 4] {
        let share = |v: f64| 1e-4 + (1. - 2e-4) * v;
        let alpha = share(z[0]);
        let phi = match self.model.trend {
            Trend::DampedAdditive => 0.8 + 0.18 * z[3],
            _ => 1.,
        };
        [alpha, alpha * share(z[1]), (1. - alpha) * share(z[2]), phi]
    }
    fn sum_of_squares(&self, z: [f64; 4]) -> f64 {
        let [alpha, beta, gamma, phi] = self.gains(z);
        let (mut level, mut trend) = (self.start.level, self.start.trend.unwrap_or(0.));
        let mut seasons = self.start.seasons.clone();
        let (has_trend, period) = (self.start.trend.is_some(), seasons.len());
        let mut sum = 0.;
        for (t, y) in self.y.iter().enumerate() {
            let before = level + phi * trend;
            let mut error = y - before;
            if period > 0 {
                error -= seasons[t % period];
                seasons[t % period] += gamma * error;
            }
            level = before + alpha * error;
            if has_trend {
                trend = phi * trend + beta * error;
            }
            sum += error * error;
        }
        sum
    }
    /// Minus the log likelihood at the best variance. Infinite outside the limits.
    fn cost(&self, z: [f64; 4]) -> f64 {
        if z.iter().any(|v| !(0. ..=1.).contains(v)) || !self.fades(z) {
            return f64::INFINITY;
        }
        let n = self.y.len() as f64;
        0.5 * n * ((std::f64::consts::TAU * self.sum_of_squares(z) / n).ln() + 1.)
    }
    /// Whether the effect of an old observation fades: every root of the polynomial in the module documentation lies inside
    /// the unit circle. The table of Schur and Cohn on all its coefficients decides. Without a trend or seasons it always fades.
    fn fades(&self, z: [f64; 4]) -> bool {
        let (Some(m), true) = (self.model.seasonal_period, self.start.trend.is_some()) else {
            return true;
        };
        let [alpha, beta, gamma, phi] = self.gains(z);
        let square = [1., alpha + phi * beta - 1. - phi, phi * (1. - alpha)];
        let mut p = vec![0.; m + 2];
        for i in 0..m {
            for (j, v) in square.iter().enumerate() {
                p[i + j] += v;
            }
        }
        p[m] += gamma;
        p[m + 1] -= gamma * phi;
        while p.len() > 1 {
            let n = p.len();
            let k = p[n - 1] / p[0];
            if k.abs() >= 1. - 1e-13 {
                return false;
            }
            p = (0..n - 1).map(|i| p[i] - k * p[n - 1 - i]).collect();
        }
        true
    }
    /// A simplex search (Nelder and Mead 1965) from `start` whose other corners lie `width` away, towards the middle. It
    /// never leaves the limits, because the cost is infinite there.
    fn search(&self, start: [f64; 4], width: f64, steps: usize) -> ([f64; 4], f64) {
        let axes = self.axes();
        let k = axes.len();
        let mut corners = vec![(start, self.cost(start))];
        for i in axes {
            let mut z = start;
            let mut side = if z[i] < 0.5 { width } else { -width };
            for _ in 0..30 {
                z[i] = start[i] + side;
                if self.cost(z).is_finite() {
                    break;
                }
                side *= -0.7;
            }
            corners.push((z, self.cost(z)));
        }
        for _ in 0..steps {
            corners.sort_by(|a, b| a.1.total_cmp(&b.1));
            if corners[k].1 - corners[0].1 < 1e-11 {
                break;
            }
            let worst = corners[k];
            let at = |t: f64| {
                let z = std::array::from_fn(|i| {
                    let middle = corners[..k].iter().map(|c| c.0[i]).sum::<f64>() / k as f64;
                    middle + t * (worst.0[i] - middle)
                });
                (z, self.cost(z))
            };
            let mirror = at(-1.);
            let next = if mirror.1 < corners[0].1 {
                let far = at(-2.);
                if far.1 < mirror.1 { far } else { mirror }
            } else if mirror.1 < corners[k - 1].1 {
                mirror
            } else {
                at(if mirror.1 < worst.1 { -0.5 } else { 0.5 })
            };
            if next.1 < worst.1 {
                corners[k] = next;
            } else {
                let best = corners[0].0;
                for c in &mut corners[1..] {
                    c.0 = std::array::from_fn(|i| 0.5 * (c.0[i] + best[i]));
                    c.1 = self.cost(c.0);
                }
            }
        }
        corners.sort_by(|a, b| a.1.total_cmp(&b.1));
        corners[0]
    }
}

/// How much higher than the fit the log likelihood gets when searches of three widths go on from its end.
fn gain_beside(h: &History, z: [f64; 4]) -> f64 {
    let own = h.cost(z);
    [1e-3, 1e-2, 1e-1]
        .map(|width| own - h.search(z, width, 150).1)
        .into_iter()
        .fold(0., f64::max)
}

/// The largest gain beside each fit that a limit refuses, over the histories `ids`, with the number of these fits and of the
/// forecasts. `far` sees every fit as well.
fn at_limits(
    ids: std::ops::Range<u64>,
    far: impl Fn(u64, &History, &Fit) + Sync,
) -> (usize, usize) {
    let threads = 4;
    std::thread::scope(|s| {
        let jobs: Vec<_> = (0..threads)
            .map(|t| {
                let (ids, far) = (ids.clone(), &far);
                s.spawn(move || {
                    let (mut limited, mut answers) = (0, 0);
                    for id in ids.skip(t).step_by(threads) {
                        let h = draw(id);
                        let Some(fit) = h.fit() else { continue };
                        far(id, &h, &fit);
                        answers += usize::from(fit.is_qualified());
                        if fit.status() != FitStatus::BoxLimited {
                            continue;
                        }
                        limited += 1;
                        let gain = gain_beside(&h, h.coordinates(&fit));
                        assert!(
                            gain < 1e-3,
                            "history {id}: refused at a limit, but the log likelihood is {gain} higher next to it: {:?}",
                            fit.diagnostics()
                        );
                    }
                    (limited, answers)
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap())
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    })
}

#[test]
fn a_limit_refuses_only_where_no_better_point_lies_next_to_it() {
    let (limited, answers) = at_limits(0..672, |_, _, _| ());
    assert!(limited > 300 && answers > 60, "{limited} {answers}");
}

/// History number `id` of 90 to 1,825 whole numbers a day or a week: pulses, counts, both, weekends, a step, few sales, a
/// trend. The starting states are those a person types: a round level, no trend and no seasons.
fn draw_long(id: u64) -> History {
    let mut g = Draw(0x10f6_0000 + id * 7919);
    let (trend, seasonal) = FORMS[(id % 6) as usize];
    let n = [90, 104, 156, 180, 260, 365, 520, 730, 1_095, 1_825][g.whole(0, 9) as usize];
    let period = [7, 12, 24, 52][g.whole(0, 3) as usize];
    let period = if n < 2 * period { 7 } else { period };
    let level = [10., 20., 50., 100., 200., 1_000.][g.whole(0, 5) as usize];
    let every = [7, 10, 14, 20, 24, 28, 30, 45, 60, 90][g.whole(0, 9) as usize];
    let high = level * [0.1, 0.2, 0.5, 1., 3.][g.whole(0, 4) as usize];
    let rise = g.between(-0.3, 0.6) * level / n as f64;
    let day = g.whole(0, n as u64 - 1) as usize;
    let kind = id / 6 % 8;
    let y = (0..n)
        .map(|t| {
            let e = g.noise();
            let pulse = if t % every == 0 { high } else { 0. };
            let value = match kind {
                0 | 1 => level + pulse,
                2 => level + level.sqrt() * e,
                3 => level + pulse + 0.3 * level.sqrt() * e,
                4 => level + if t % 7 > 4 { high } else { 0. } + (0.7 * e).round(),
                5 => level + if t > day { high } else { 0. } + (0.6 * e).round(),
                6 if g.unit() < 0.15 => g.whole(1, 5),
                6 => 0.,
                _ => level + rise * t as f64 + 0.5 * level.sqrt() * e,
            };
            value.round().max(0.)
        })
        .collect();
    let mut start = plain(
        if kind == 6 { 0. } else { level },
        if seasonal { period } else { 0 },
    );
    if trend == Trend::None {
        start.trend = None;
    }
    let model = Model {
        trend,
        seasonal_period: seasonal.then_some(period),
    };
    History { y, model, start }
}

impl History {
    /// The slope of the mean log likelihood by each coordinate, from the derivatives of every step of the recursion.
    fn slopes(&self, z: [f64; 4]) -> [f64; 4] {
        let [alpha, beta, gamma, phi] = self.gains(z);
        let (has_trend, period) = (self.start.trend.is_some(), self.start.seasons.len());
        let (beta, gamma) = (
            if has_trend { beta } else { 0. },
            if period > 0 { gamma } else { 0. },
        );
        let mut out = [0.; 4];
        for i in self.axes() {
            // The change of alpha, beta, gamma and phi with this coordinate.
            let width = 1. - 2e-4;
            let [a, b, g, p] = match i {
                0 => [
                    width,
                    width * beta / alpha,
                    -width * gamma / (1. - alpha),
                    0.,
                ],
                1 => [0., width * alpha, 0., 0.],
                2 => [0., 0., width * (1. - alpha), 0.],
                _ => [0., 0., 0., 0.18],
            };
            // Each state with its derivative.
            let (mut level, mut trend) =
                ((self.start.level, 0.), (self.start.trend.unwrap_or(0.), 0.));
            let mut seasons: Vec<_> = (self.start.seasons.iter()).map(|s| (*s, 0.)).collect();
            let (mut squares, mut product) = (0., 0.);
            for (t, y) in self.y.iter().enumerate() {
                let old = if period > 0 {
                    seasons[t % period]
                } else {
                    (0., 0.)
                };
                let slope = (phi * trend.0, p * trend.0 + phi * trend.1);
                let error = (y - level.0 - slope.0 - old.0, -level.1 - slope.1 - old.1);
                level = (
                    level.0 + slope.0 + alpha * error.0,
                    level.1 + slope.1 + a * error.0 + alpha * error.1,
                );
                trend = (
                    slope.0 + beta * error.0,
                    slope.1 + b * error.0 + beta * error.1,
                );
                if period > 0 {
                    seasons[t % period] = (
                        old.0 + gamma * error.0,
                        old.1 + g * error.0 + gamma * error.1,
                    );
                }
                squares += error.0 * error.0;
                product += error.0 * error.1;
            }
            out[i] = -product / squares;
        }
        out
    }
}

/// Where `BoundLimited` is the only reason of a refusal, the exact slope of the mean log likelihood at that bound points out,
/// or it points inwards and is at most 1e-6. The test allows a tenth more, for the rounding of its own sums. The histories are
/// long, so that the likelihood can turn after a step far shorter than any fixed one.
#[test]
fn a_bound_refuses_only_where_the_exact_slope_does_not_point_inwards() {
    let threads = 4;
    let (bounds, wrong) = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let (mut bounds, mut wrong) = (0, vec![]);
                    for id in (t..480).step_by(threads as usize) {
                        let h = draw_long(id);
                        let Some(fit) = h.fit() else { continue };
                        if fit.diagnostics().reasons != [FitReason::BoundLimited] {
                            continue;
                        }
                        bounds += 1;
                        let z = h.coordinates(&fit);
                        let slopes = h.slopes(z);
                        for i in h.axes() {
                            // Up from the lower bound, down from the upper one.
                            let rises = if z[i] <= 1e-5 {
                                slopes[i]
                            } else if z[i] >= 1. - 1e-5 {
                                -slopes[i]
                            } else {
                                continue;
                            };
                            if rises > 1.1e-6 {
                                wrong.push((id, i, z, slopes));
                            }
                        }
                    }
                    (bounds, wrong)
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap())
            .fold((0, vec![]), |(n, mut all), (m, more)| {
                all.extend(more);
                (n + m, all)
            })
    });
    assert!(bounds > 200, "{bounds}");
    assert!(wrong.is_empty(), "{}: {wrong:?}", wrong.len());
}

/// Counts of 100 a day with 110 every so many days. From the smallest alpha the likelihood rises, and it turns within a
/// thousandth or a hundredth of the range.
fn pulses(days: usize, every: usize, period: Option<usize>) -> History {
    let y = (0..days)
        .map(|day| if day % every == 0 { 110. } else { 100. })
        .collect();
    let model = Model {
        trend: Trend::Additive,
        seasonal_period: period,
    };
    let start = plain(100., period.unwrap_or(0));
    History { y, model, start }
}

/// The fit ends at the least sum of squares and at its coordinates, and at the smallest alpha the likelihood rises with
/// `slope`.
fn leaves_the_smallest_alpha(
    h: &History,
    shares: [f64; 2],
    slope: f64,
    least: f64,
    at: [f64; 3],
) -> Fit {
    near(h.slopes([0., shares[0], shares[1], 0.])[0], slope, 1e-8);
    let fit = h.fit().unwrap();
    near(fit.filter().sse(), least, 1e-12);
    for (z, expected) in h.coordinates(&fit).into_iter().zip(at) {
        assert!((z - expected).abs() < 1e-7, "{z} is not {expected}");
    }
    fit
}

#[test]
fn a_year_of_daily_counts_has_a_forecast() {
    let fit = leaves_the_smallest_alpha(
        &pulses(365, 24, None),
        [0.373_789_344_904_819_3, 0.],
        0.749_321_367_444,
        1_551.760_153_281_814_5,
        [0.004_414_884_295_195, 0.006_971_398_876_309, 0.],
    );
    assert_eq!(fit.status(), FitStatus::InteriorMaximum);
    let expected = [100.569_611_727_42, 100.570_730_760_44, 100.571_849_793_45];
    for (found, expected) in fit.forecast(3).unwrap().iter().zip(expected) {
        near(*found, expected, 1e-7);
    }
}

#[test]
fn two_years_of_daily_counts_with_seasons_have_a_forecast() {
    let fit = leaves_the_smallest_alpha(
        &pulses(730, 30, Some(12)),
        [0.072_970_280_664_574_2, 0.042_063_318_017_227_08],
        0.086_808_861_878_7,
        2_174.499_368_922_315_5,
        [
            0.000_524_200_419_291,
            0.011_534_131_327_603,
            0.041_705_541_545_077,
        ],
    );
    assert_eq!(fit.status(), FitStatus::InteriorMaximum);
    let expected = [100.088_961_225_14, 100.088_999_358_69, 102.127_476_470_96];
    for (found, expected) in fit.forecast(3).unwrap().iter().zip(expected) {
        near(*found, expected, 1e-7);
    }
}

/// Here the season share stays at its smallest value, where the likelihood falls inwards.
#[test]
fn half_a_year_of_daily_counts_leaves_the_smallest_alpha_but_not_the_smallest_gamma() {
    let h = pulses(180, 30, Some(7));
    let fit = leaves_the_smallest_alpha(
        &h,
        [0.966_145_774_293_044_2, 0.],
        0.271_132_520_523,
        591.300_801_475_816_2,
        [0.004_389_369_218_163, 0.014_945_252_808_766, 0.],
    );
    assert_eq!(fit.status(), FitStatus::BoxLimited);
    assert_eq!(fit.diagnostics().bound_limited, [false, false, true]);
    assert!(h.slopes(h.coordinates(&fit))[2] < -0.3);
}

/// The likelihood can have separate peaks, and the search can stop at the lower one. A search from many places finds the
/// other one. The table in the documentation of `ets` counts how often that happens.
#[test]
#[ignore = "12,600 fits, each against twelve searches; about a minute, optimized"]
fn few_fits_miss_a_separate_peak() {
    let missed = std::sync::Mutex::new((0, 0.));
    let (limited, answers) = at_limits(1_000..13_600, |id, h, fit| {
        let mut g = Draw(id);
        let best = (0..12)
            .map(|_| {
                let mut start = [0.; 4];
                while start == [0.; 4] || !h.fades(start) {
                    start = std::array::from_fn(|_| g.unit().powi(2));
                    start[1] = if g.unit() < 0.5 {
                        start[1]
                    } else {
                        1. - start[1]
                    };
                }
                let z = h.search(start, 0.1, 250).0;
                h.search(z, 0.02, 250).1
            })
            .fold(f64::INFINITY, f64::min);
        let more = h.cost(h.coordinates(fit)) - best;
        if more > 0.01 {
            println!(
                "history {id}: {:?}, {more:.3} higher elsewhere",
                fit.status()
            );
            let mut missed = missed.lock().unwrap();
            *missed = (missed.0 + 1, f64::max(missed.1, more));
        }
    });
    let (count, most) = missed.into_inner().unwrap();
    println!(
        "{limited} refused at a limit, {answers} answers; {count} miss a separate peak, by at most {most:.3}"
    );
    assert!(limited > 6_000 && answers > 600, "{limited} {answers}");
    assert!(count <= 25 && most < 1., "{count} {most}");
}

fn months(sales: &[u32]) -> Vec<f64> {
    (sales.iter())
        .flat_map(|v| [f64::from(*v), 20., 20.])
        .collect()
}

fn given(y: Vec<f64>, trend: Trend, period: usize) -> History {
    let model = Model {
        trend,
        seasonal_period: Some(period),
    };
    let start = plain(20., period);
    History { y, model, start }
}

fn near(actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{actual} is not {expected}"
    );
}

/// The least sum of squares lies close to the smallest trend, but inside. The expected numbers of this and the next two
/// tests come from `tools/reference/ets_limits/generate.py`.
#[test]
fn a_fit_close_to_a_limit_gives_its_forecast() {
    let y = months(&[
        44, 31, 22, 33, 38, 36, 34, 32, 24, 34, 48, 35, 42, 21, 42, 28,
    ]);
    let fit = given(y, Trend::Additive, 12).fit().unwrap();
    assert_eq!(fit.status(), FitStatus::InteriorMaximum);
    near(fit.filter().sse(), 1_992.305_039_419_689_8, 1e-12);
    near(
        fit.filter().log_likelihood().unwrap(),
        -157.529_366_739_870_09,
        1e-12,
    );
    let expected = [37.962_420_772_930, 20.177_344_532_646, 20.187_794_764_243];
    for (actual, expected) in fit.forecast(3).unwrap().into_iter().zip(expected) {
        near(actual, expected, 1e-7);
    }
}

/// Refused at the limit `coordinate`, where the sum of squares rises inwards and is the least one.
fn refused_at(h: &History, coordinate: usize, least: f64) {
    let fit = h.fit().unwrap();
    assert_eq!(fit.status(), FitStatus::BoxLimited);
    assert_eq!(fit.diagnostics().reasons, [FitReason::BoundLimited]);
    let bound: Vec<bool> = h.axes().into_iter().map(|i| i == coordinate).collect();
    assert_eq!(fit.diagnostics().bound_limited, bound);
    assert!(fit.forecast(1).is_err());
    near(fit.filter().sse(), least, 1e-9);
    let z = h.coordinates(&fit);
    let here = h.sum_of_squares(z);
    for step in [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5] {
        let mut inwards = z;
        inwards[coordinate] -= step;
        assert!(h.sum_of_squares(inwards) > here, "{step}");
    }
    assert!(gain_beside(h, z) < 1e-6);
}

#[test]
fn a_fit_with_the_largest_trend_share_is_refused_at_its_least_sum() {
    let y = months(&[
        22, 42, 29, 20, 35, 42, 34, 33, 48, 20, 34, 32, 36, 32, 42, 46, 22, 47, 20, 48,
    ]);
    refused_at(
        &given(y, Trend::DampedAdditive, 12),
        1,
        3_033.977_460_458_499,
    );
}

#[test]
fn a_fit_with_the_largest_season_share_is_refused_at_its_least_sum() {
    let y = [21, 20, 20, 21, 20, 21, 22, 29, 30, 29, 28, 30];
    refused_at(
        &given(y.map(f64::from).to_vec(), Trend::Additive, 4),
        2,
        60.574_716_053_241_02,
    );
}
