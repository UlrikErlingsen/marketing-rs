// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use marketing::ErrorKind;
use marketing::changepoint::{PeltCost, PeltInput, PeltResult, pelt_segment};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

fn whole(n: usize) -> BigRational {
    BigRational::from_integer(n.into())
}

/// The cost of a segment of whole numbers. The sum of squares is exact up to the last division.
/// `None` for a constant segment under the mean and variance cost.
fn cost_of(y: &[i64], cost: PeltCost) -> Option<f64> {
    let len = y.len() as i128;
    let sum: i128 = y.iter().map(|&v| i128::from(v)).sum();
    let squares: i128 = y.iter().map(|&v| i128::from(v) * i128::from(v)).sum();
    let spread = len * squares - sum * sum;
    let n = len as f64;
    match cost {
        PeltCost::QuadraticMean => Some(spread as f64 / n),
        _ if spread == 0 => None,
        _ => Some(n * ((std::f64::consts::TAU * spread as f64 / n / n).ln() + 1.)),
    }
}

/// The lowest penalized cost over every split into parts of at least `d` values.
/// `None` when a part that some split uses is constant under the mean and variance cost.
fn best_split(y: &[i64], cost: PeltCost, penalty: f64, d: usize) -> Option<f64> {
    let n = y.len();
    let mut best = f64::INFINITY;
    'split: for mask in 0u32..1 << (n - 1) {
        let mut ends: Vec<_> = (1..n).filter(|i| mask >> (i - 1) & 1 == 1).collect();
        ends.push(n);
        let mut start = 0;
        for &end in &ends {
            if end - start < d {
                continue 'split;
            }
            start = end;
        }
        let mut total = penalty * (ends.len() - 1) as f64;
        start = 0;
        for &end in &ends {
            total += cost_of(&y[start..end], cost)?;
            start = end;
        }
        best = best.min(total);
    }
    Some(best)
}

/// The same minimum for longer series, one end at a time, without pruning.
fn best_by_ends(y: &[i64], cost: PeltCost, penalty: f64, d: usize) -> f64 {
    let mut f = vec![f64::INFINITY; y.len() + 1];
    f[0] = -penalty;
    for end in d..=y.len() {
        for start in 0..=end - d {
            if f[start].is_finite() {
                let part = cost_of(&y[start..end], cost).unwrap();
                f[end] = f[end].min(f[start] + penalty + part);
            }
        }
    }
    f[y.len()]
}

/// The parts cover the series, keep the shortest length and carry their own exact cost.
fn check_parts(r: &PeltResult, y: &[i64], cost: PeltCost, penalty: f64, d: usize, best: f64) {
    let mut start = 0;
    let mut total = penalty * r.changepoints.len() as f64;
    for s in &r.segments {
        assert_eq!(s.start, start);
        assert!(s.end - s.start >= d);
        let part = cost_of(&y[s.start..s.end], cost).unwrap();
        assert!((s.cost - part).abs() <= 1e-9 * part.abs().max(1.));
        let sse = cost_of(&y[s.start..s.end], PeltCost::QuadraticMean).unwrap();
        let var = sse / (s.end - s.start) as f64;
        assert!((s.variance - var).abs() <= 1e-9 * var);
        assert!((s.std_dev * s.std_dev - var).abs() <= 1e-9 * var);
        total += part;
        start = s.end;
    }
    assert_eq!(start, y.len());
    let ends: Vec<_> = r.segments.iter().map(|s| s.end).collect();
    assert_eq!(r.changepoints[..], ends[..ends.len() - 1]);
    for x in [total, r.penalized_cost] {
        assert!(
            (x - best).abs() <= 1e-9 * best.abs().max(1.),
            "{x} != {best}"
        );
    }
}

/// For every series of two to six values drawn from four levels and of seven to nine drawn from two, both costs and each shortest length, no split of the series is cheaper than the reported one. Each part has the cost of its own values. The mean and variance cost is refused exactly when some usable part is constant.
// checks changepoint::pelt_segment
#[test]
fn every_split() {
    let mut count = 0;
    let (mut answered, mut refused) = (0, 0);
    let longest = if std::env::var_os("MARKETING_DEEP").is_some() {
        7
    } else {
        6
    };
    let four = (2..=longest).map(|n| (4, n));
    for (levels, n) in four.chain((longest + 1..=longest + 3).map(|n| (2, n))) {
        for mut code in 0..usize::pow(levels, n as u32) {
            let mut y = vec![0i64; n];
            for v in &mut y {
                *v = [-3, 0, 1, 40][code % levels];
                code /= levels;
            }
            let series: Vec<_> = y.iter().map(|&v| v as f64).collect();
            for d in 1..=n {
                for (cost, penalty) in [
                    (PeltCost::QuadraticMean, 0.),
                    (PeltCost::QuadraticMean, 5.),
                    (PeltCost::GaussianMeanVar, 3.),
                ] {
                    if cost == PeltCost::GaussianMeanVar && d < 2 {
                        continue;
                    }
                    let r = pelt_segment(&PeltInput {
                        series: &series,
                        cost,
                        penalty,
                        min_segment_len: d,
                    });
                    let varied = cost == PeltCost::GaussianMeanVar;
                    match best_split(&y, cost, penalty, d) {
                        Some(best) => {
                            check_parts(&r.unwrap(), &y, cost, penalty, d, best);
                            answered += usize::from(varied);
                        }
                        None => {
                            assert_eq!(r.unwrap_err().kind(), ErrorKind::NotIdentified);
                            refused += usize::from(varied);
                        }
                    }
                    count += 1;
                }
            }
        }
    }
    // Both outcomes of the mean and variance cost must be common.
    println!("answered {answered}, refused {refused}");
    assert!(10 * answered.min(refused) > answered + refused);
    report(count);
}

/// Loud and quiet stretches, with spreads up to fourteen powers of ten apart, get the lowest cost that a search without pruning finds. Reversing the series, moving it and changing its unit keep that cost.
// checks changepoint::pelt_segment
#[test]
fn loud_and_quiet() {
    generated(96, 6000, |g| {
        let d = 2 + g.n(5) as usize;
        let mut y = vec![];
        for _ in 0..2 + g.n(3) {
            let level = i64::from(g.n(1000)) - 500;
            let bits = [3, 10, 20, 34, 50][g.n(5) as usize];
            for i in 0..d as i64 + i64::from(g.n(12)) {
                // Neighbours differ, so no part is constant.
                y.push(level + 2 * (g.next() % (1 << bits)) as i64 + i % 2);
            }
        }
        let n = y.len();
        for cost in [PeltCost::QuadraticMean, PeltCost::GaussianMeanVar] {
            let penalty = match cost {
                PeltCost::QuadraticMean => f64::from(g.n(1 << 20)),
                _ => f64::from(g.n(20)),
            };
            let best = best_by_ends(&y, cost, penalty, d);
            let run = |y: &[i64], unit: f64| {
                let series: Vec<_> = y.iter().map(|&v| v as f64 * unit).collect();
                let penalty = match cost {
                    PeltCost::QuadraticMean => penalty * unit * unit,
                    _ => penalty,
                };
                pelt_segment(&PeltInput {
                    series: &series,
                    cost,
                    penalty,
                    min_segment_len: d,
                })
                .unwrap()
            };
            check_parts(&run(&y, 1.), &y, cost, penalty, d, best);
            let mut back = y.clone();
            back.reverse();
            check_parts(&run(&back, 1.), &back, cost, penalty, d, best);
            let moved: Vec<_> = y.iter().map(|v| v + (1 << 36)).collect();
            check_parts(&run(&moved, 1.), &moved, cost, penalty, d, best);
            let unit = 2f64.powi(g.n(800) as i32 - 400);
            let other = run(&y, unit).penalized_cost;
            let expected = match cost {
                PeltCost::QuadraticMean => best * unit * unit,
                _ => best + 2. * n as f64 * unit.ln(),
            };
            let size = match cost {
                PeltCost::QuadraticMean => expected,
                _ => expected.abs().max(best.abs()).max(1.),
            };
            assert!((other - expected).abs() <= 1e-9 * size);
        }
    });
}

/// Fitted means and residuals add up to the series. Residuals sum to zero in each part. The root mean square agrees with the summed mean-shift cost. The jumps lead from the first mean to the last.
// checks changepoint::PeltResult::fitted_means changepoint::PeltResult::mean_jumps
// checks changepoint::PeltResult::residuals changepoint::PeltResult::rms_residual
// checks changepoint::PeltResult::series_len
#[test]
fn fitted_parts() {
    generated(1000, 100_000, |g| {
        let n = 1 + g.n(12) as usize;
        let unit = 2f64.powi(g.n(300) as i32 - 150);
        let y: Vec<_> = (0..n)
            .map(|i| f64::from(g.n(5) * 7 + 90 * (i as u32 / 4)) * unit)
            .collect();
        let penalty = f64::from(g.n(300)) * unit * unit;
        let r = pelt_segment(&PeltInput {
            series: &y,
            cost: PeltCost::QuadraticMean,
            penalty,
            min_segment_len: 1 + g.n(n as u32) as usize,
        })
        .unwrap();
        assert_eq!(r.series_len(), n);
        let fitted = r.fitted_means().unwrap();
        let rest = r.residuals(&y).unwrap();
        assert_eq!((fitted.len(), rest.len()), (n, n));
        for i in 0..n {
            assert!((fitted[i] + rest[i] - y[i]).abs() <= 1e-12 * 400. * unit);
        }
        for s in &r.segments {
            let mean = y[s.start..s.end]
                .iter()
                .map(|&v| exact(v))
                .sum::<BigRational>()
                / whole(s.end - s.start);
            for f in &fitted[s.start..s.end] {
                near(*f, &mean, &mean);
            }
            let sum: f64 = rest[s.start..s.end].iter().sum();
            assert!(sum.abs() <= 1e-10 * unit);
        }
        let rms = r.rms_residual(&y).unwrap();
        close(
            rms * rms / unit / unit * n as f64,
            r.total_cost / unit / unit,
        );
        let jumps = r.mean_jumps();
        assert_eq!(jumps.len() + 1, r.segments.len());
        let mut level = fitted[0];
        for (j, c) in jumps.iter().zip(&r.changepoints) {
            assert_eq!((j.changepoint, j.left_mean), (*c, level));
            assert_eq!((j.left_mean, j.right_mean), (fitted[c - 1], fitted[*c]));
            assert_eq!(j.delta, j.right_mean - j.left_mean);
            assert_eq!(j.abs_delta, j.delta.abs());
            level = j.right_mean;
        }
        assert_eq!(level, fitted[n - 1]);
        assert!(r.residuals(&y[1..]).is_err() && r.rms_residual(&y[1..]).is_err());
    });
}

/// The penalty is additive in the parameters. A product of lengths adds the penalties. Series below two points are refused.
// checks changepoint::sic_penalty
#[test]
fn penalties() {
    use marketing::changepoint::{SicPenaltyInput, sic_penalty};
    let of = |series_len, params_per_changepoint| {
        sic_penalty(&SicPenaltyInput {
            series_len,
            params_per_changepoint,
        })
    };
    generated(1000, 100_000, |g| {
        let (a, b) = (2 + g.n(5000) as usize, 2 + g.n(5000) as usize);
        let (p, q) = (1 + g.n(9) as usize, 1 + g.n(9) as usize);
        let one = of(a, p).unwrap();
        assert!(one > 0. && of(a + 1, p).unwrap() > one);
        close(of(a * b, p).unwrap(), one + of(b, p).unwrap());
        close(of(a, p + q).unwrap(), one + of(a, q).unwrap());
        // Powers of two have an exact number of halvings.
        close(of(1 << p, q).unwrap(), (p * q) as f64 * 2f64.ln());
        assert!(of(1, p).is_err() && of(0, p).is_err() && of(a, 0).is_err());
    });
}

/// For every calibration size up to 40 and every level in thousandths, the rank is the whole-number ceiling. A rank beyond the sample is refused. Both intervals take the value at that rank whatever the order of the rows, and go beyond it by rounding alone.
// checks conformal::split_conformal_interval conformal::cqr_interval
#[test]
fn conformal_ranks() {
    use marketing::conformal::*;
    let mut count = 0;
    let mut g = Draw(1);
    for n in 1..=40usize {
        let mut size: Vec<_> = (1..=n).map(|v| v as f64).collect();
        let zeros = vec![0.; n];
        let levels = (1..1000)
            .map(|j| (j, 1000))
            .chain((1..=n).map(|j| (j, n + 1)));
        for (j, of) in levels {
            shuffle(&mut g, &mut size);
            let y: Vec<_> = size
                .iter()
                .map(|v| if g.n(2) == 0 { *v } else { -v })
                .collect();
            let alpha = j as f64 / of as f64;
            let rank = ((n + 1) * (of - j)).div_ceil(of);
            let a = split_conformal_interval(&SplitConformalInput {
                calibration_residuals: &size,
                prediction: 5.,
                alpha,
            });
            let b = cqr_interval(&CqrInput {
                cal_lower: &zeros,
                cal_upper: &zeros,
                cal_y: &y,
                pred_lower: 5.,
                pred_upper: 6.,
                alpha,
            });
            if rank > n {
                assert_eq!(a.unwrap_err().kind(), ErrorKind::NotIdentified);
                assert_eq!(b.unwrap_err().kind(), ErrorKind::NotIdentified);
            } else {
                let (a, b, r) = (a.unwrap(), b.unwrap(), rank as f64);
                assert_eq!((a.order_index, a.radius), (rank, r), "n {n}, {j}/{of}");
                assert_eq!((b.order_index, b.adjustment), (rank, r));
                for (ends, paper) in [
                    ([a.lower, a.upper], [5. - r, 5. + r]),
                    ([b.lower, b.upper], [5. - r, 6. + r]),
                ] {
                    assert!(ends[0] <= paper[0] && paper[1] <= ends[1], "{ends:?}");
                    let beyond = (paper[0] - ends[0]).max(ends[1] - paper[1]);
                    assert!(beyond <= f64::EPSILON * (6. + r), "{ends:?}");
                }
                assert_eq!((a.calibration_n, b.calibration_n), (n, n));
            }
            count += 1;
        }
    }
    report(count);
}

/// When each of the pooled observations takes its turn as the new one, at least the promised share is covered, with ties and in cents too. Without ties the count for the adjusted intervals is exactly the rank. A calibration point lies in its adjusted interval exactly when its score, in whole steps, is at most the adjustment.
// checks conformal::split_conformal_interval conformal::cqr_interval
#[test]
fn conformal_coverage() {
    use marketing::conformal::*;
    let mut negative = 0;
    generated(4000, 100_000, |g| {
        let n = 1 + g.n(12) as usize;
        let ties = g.n(2) == 0;
        // Halves around zero, or amounts in cents around a forecast in cents.
        let (step, base, per_unit) = if g.n(2) == 0 {
            (1, 0, 2.)
        } else {
            (1 + i64::from(g.n(400)), i64::from(g.n(3000)), 100.)
        };
        let typed = |k: i64| (k * step + base) as f64 / per_unit;
        let mut y: Vec<_> = (0..=n)
            .map(|i| if ties { i64::from(g.n(4)) } else { i as i64 })
            .map(|v| 6 * v - 10)
            .collect();
        shuffle(g, &mut y);
        let low: Vec<_> = (0..=n)
            .map(|_| if ties { 2 * i64::from(g.n(3)) } else { 0 })
            .collect();
        let high: Vec<_> = low
            .iter()
            .map(|v| v + if ties { 2 * i64::from(g.n(9)) } else { 1 })
            .collect();
        // The scores in whole steps, without any rounding.
        let whole: Vec<_> = (0..=n)
            .map(|i| (low[i] - y[i]).max(y[i] - high[i]))
            .collect();
        let [y, low, high] = [y, low, high].map(|v| v.into_iter().map(typed).collect::<Vec<_>>());
        let size: Vec<_> = y.iter().map(|v| (v - typed(0)).abs()).collect();
        let alpha = f64::from(1 + g.n(63)) / 64.;
        let (mut plain, mut adjusted, mut rank) = (0, 0, 0);
        for new in 0..=n {
            let others = |v: &[f64]| {
                let mut v = v.to_vec();
                v.remove(new);
                v
            };
            let a = split_conformal_interval(&SplitConformalInput {
                calibration_residuals: &others(&size),
                prediction: typed(0),
                alpha,
            });
            let (cal_lower, cal_upper, cal_y) = (others(&low), others(&high), others(&y));
            let with = |pred_lower, pred_upper| {
                cqr_interval(&CqrInput {
                    cal_lower: &cal_lower,
                    cal_upper: &cal_upper,
                    cal_y: &cal_y,
                    pred_lower,
                    pred_upper,
                    alpha,
                })
            };
            let b = with(low[new], high[new]);
            let Ok(a) = a else {
                assert!(b.is_err());
                return;
            };
            let b = b.unwrap();
            rank = a.order_index;
            // Fewer than the rank lie below the adjustment, at least the rank up to it. It is
            // negative when the predicted intervals were too wide.
            let below = |x: f64| {
                let score = |i: usize| (cal_lower[i] - cal_y[i]).max(cal_y[i] - cal_upper[i]);
                (0..n).filter(|&i| score(i) < x).count()
            };
            assert!(below(b.adjustment) < rank && below(b.adjustment + 1e-9) >= rank);
            negative += usize::from(b.adjustment < 0.);
            plain += usize::from(a.lower <= y[new] && y[new] <= a.upper);
            adjusted += usize::from(b.lower <= y[new] && y[new] <= b.upper);
            for i in 0..n {
                let c = with(cal_lower[i], cal_upper[i]).unwrap();
                let score = whole[if i < new { i } else { i + 1 }];
                let most = (c.adjustment * per_unit / step as f64).round() as i64;
                assert_eq!(c.lower <= cal_y[i] && cal_y[i] <= c.upper, score <= most);
            }
        }
        for covered in [plain, adjusted] {
            assert!(covered >= rank);
            assert!(covered as f64 >= (n + 1) as f64 * (1. - alpha));
        }
        if !ties {
            assert_eq!(adjusted, rank);
        }
    });
    assert!(negative > 100);
}

/// For every history of up to eight steps and dyadic levels, each level is the start plus the step size times the target total less the misses. Levels at or beyond zero and one take the boundary regimes. The long-run bound appears exactly when the misses obey them, and then it holds.
// checks conformal::AciRegime::from_alpha conformal::aci_step conformal::aci_trajectory
#[test]
fn adaptive_levels() {
    use marketing::conformal::*;
    let regime = |a: f64| {
        if a > 0. && a < 1. {
            AciRegime::Interior
        } else if a < 0.5 {
            AciRegime::CoverAll
        } else {
            AciRegime::EmptySet
        }
    };
    for a in [
        0.,
        -0.,
        -5e-324,
        5e-324,
        0.5,
        1f64.next_down(),
        1.,
        1f64.next_up(),
        f64::MAX,
        f64::MIN,
    ] {
        assert_eq!(AciRegime::from_alpha(a).unwrap(), regime(a));
    }
    assert!(AciRegime::from_alpha(f64::NAN).is_err());
    assert!(AciRegime::from_alpha(f64::INFINITY).is_err());
    let mut count = 0;
    for steps in 1..=8usize {
        for bits in 0u32..1 << steps {
            let missed: Vec<_> = (0..steps).map(|i| bits >> i & 1 == 1).collect();
            for (start, target, gamma) in [
                (0.25, 0.25, 0.5),
                (0., 0.125, 1.),
                (1., 0.5, 0.25),
                (0.5, 0.75, 2.),
                (-0.25, 0.25, 0.25),
                (1.5, 0.0625, 0.125),
            ] {
                let t = aci_trajectory(&AciTrajectoryInput {
                    initial_alpha: start,
                    target_alpha: target,
                    gamma,
                    missed_history: &missed,
                })
                .unwrap();
                let mut obeys = (0. ..=1.).contains(&start);
                let mut seen = [0; 3];
                let mut misses = 0;
                assert_eq!(t.levels.len(), steps + 1);
                assert_eq!(t.levels[0], start);
                for (i, &miss) in missed.iter().enumerate() {
                    let at = AciRegime::from_alpha(t.levels[i]).unwrap();
                    assert_eq!(at, regime(t.levels[i]));
                    seen[at as usize] += 1;
                    obeys &= match at {
                        AciRegime::Interior => true,
                        AciRegime::CoverAll => !miss,
                        AciRegime::EmptySet => miss,
                    };
                    let s = aci_step(&AciStepInput {
                        alpha_t: t.levels[i],
                        target_alpha: target,
                        gamma,
                        missed: miss,
                    })
                    .unwrap();
                    misses += usize::from(miss);
                    let level = start + gamma * (target * (i + 1) as f64 - misses as f64);
                    assert_eq!((s.previous_alpha, s.next_alpha), (t.levels[i], level));
                    assert_eq!((s.next_regime, t.levels[i + 1]), (regime(level), level));
                }
                assert_eq!(t.final_alpha, t.levels[steps]);
                assert_eq!(
                    [t.interior_steps, t.cover_all_steps, t.empty_set_steps],
                    seen
                );
                assert_eq!(t.missed_count, misses);
                let share = misses as f64 / steps as f64;
                assert_eq!(t.realized_miscoverage, share);
                assert_eq!(t.long_run_bound.is_some(), obeys);
                if let Some(bound) = t.long_run_bound {
                    assert!((share - target).abs() <= bound + 1e-15);
                    close(bound * steps as f64 * gamma, start.max(1. - start) + gamma);
                    for level in &t.levels {
                        assert!((-gamma..=1. + gamma).contains(level));
                    }
                }
                count += 1;
            }
        }
    }
    report(count);
}

fn mean(v: &[BigRational]) -> BigRational {
    v.iter().sum::<BigRational>() / whole(v.len())
}

fn largest(v: &[BigRational]) -> BigRational {
    v.iter()
        .map(|x| x.abs())
        .max()
        .unwrap_or_else(BigRational::zero)
}

fn median(mut v: Vec<BigRational>) -> BigRational {
    v.sort();
    let n = v.len();
    (&v[(n - 1) / 2] + &v[n / 2]) / whole(2)
}

/// Every measure agrees with exact fractions on ties, zeros, small and large values. The order of the points does not matter, nor does a zero after a tiny actual. Swapping both series changes only the sign of the mean error and the percentages.
// checks forecast_accuracy::forecast_accuracy
#[test]
fn accuracy_measures() {
    use marketing::forecast_accuracy::*;
    generated(1500, 100_000, |g| {
        let n = 1 + g.n(7) as usize;
        let mut rows: Vec<_> = (0..n)
            .map(|_| {
                let y = hostile(g);
                (y, if g.n(4) == 0 { y } else { hostile(g) })
            })
            .collect();
        if g.n(8) == 0 {
            // The percentage error of the first point is not finite. The zero makes it undefined.
            rows[0] = (1e-310, 1.);
            rows.push((0., 1.));
        }
        let s = 1 + g.n(3) as usize;
        let history: Vec<_> = (0..s + 1 + g.n(6) as usize).map(|_| hostile(g)).collect();
        let run = |rows: &[(f64, f64)]| {
            let (actual, forecast): (Vec<_>, Vec<_>) = rows.iter().copied().unzip();
            forecast_accuracy(&ForecastAccuracyInput {
                actual: &actual,
                forecast: &forecast,
                in_sample: Some(&history),
                seasonal_period: s,
            })
        };
        let naive: Vec<_> = (s..history.len())
            .map(|i| exact(history[i]) - exact(history[i - s]))
            .collect();
        if naive.iter().all(|d| d.is_zero()) {
            assert_eq!(run(&rows).unwrap_err().kind(), ErrorKind::NotIdentified);
            return;
        }
        let e: Vec<_> = rows.iter().map(|r| exact(r.0) - exact(r.1)).collect();
        let size: Vec<_> = e.iter().map(|v| v.abs()).collect();
        let square = |v: &[BigRational]| mean(&v.iter().map(|x| x * x).collect::<Vec<_>>());
        let scale = mean(&naive.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let share = rows
            .iter()
            .zip(&size)
            .map(|(r, e)| (r.0 != 0.).then(|| whole(100) * e / exact(r.0).abs()));
        let share: Option<Vec<_>> = share.collect();
        let same = |x: f64, y: BigRational| near(x, &y, &y);
        let mut turned = rows.clone();
        shuffle(g, &mut turned);
        for rows in [&rows, &turned] {
            let a = run(rows).unwrap();
            assert_eq!(a.n, rows.len());
            near(a.me, &mean(&e), &largest(&e));
            same(a.mae, mean(&size));
            same(a.mse, square(&e));
            same(a.rmse * a.rmse, square(&e));
            same(a.mdae, median(size.clone()));
            same(a.naive_in_sample_mae.unwrap(), scale.clone());
            let naive_rmse = a.naive_in_sample_rmse.unwrap();
            same(naive_rmse * naive_rmse, square(&naive));
            same(a.mase.unwrap(), mean(&size) / &scale);
            same(a.mdase.unwrap(), median(size.clone()) / &scale);
            let rmsse = a.rmsse.unwrap();
            same(rmsse * rmsse, square(&e) / square(&naive));
            assert_eq!(a.mape.is_some(), share.is_some());
            if let (Some(m), Some(v)) = (a.mape, &share) {
                same(m, mean(v));
            }
            assert!(a.me.abs() <= a.mae * (1. + 1e-12) && a.mae <= a.rmse * (1. + 1e-12));
        }
        let a = run(&rows).unwrap();
        let flipped: Vec<_> = rows.iter().map(|r| (r.1, r.0)).collect();
        // A tiny value can overflow the percentage after the swap.
        if let Ok(b) = run(&flipped) {
            assert_eq!((b.me, b.mae, b.rmse), (-a.me, a.mae, a.rmse));
            assert_eq!((b.mdae, b.mase, b.rmsse), (a.mdae, a.mase, a.rmsse));
        }
    });
}

/// The benchmark forecast is the latest value of the same season that was known at the origin. Handing in that benchmark gives relative errors of one and no better point. Each better point counts once.
// checks forecast_accuracy::rolling_seasonal_naive_comparison
#[test]
fn rolling_benchmark() {
    use marketing::forecast_accuracy::*;
    generated(2000, 100_000, |g| {
        let s = 1 + g.n(5) as usize;
        let h = 1 + g.n(12) as usize;
        let first = s + 1 + g.n(4) as usize;
        let points = 1 + g.n(6) as usize;
        let mut series: Vec<_> = (0..first + h + points - 1)
            .map(|_| f64::from(g.n(6)))
            .collect();
        series[s] = series[0] + 1.;
        let targets: Vec<_> = (0..points).map(|k| first - 1 + k + h).collect();
        let naive: Vec<_> = targets
            .iter()
            .map(|t| {
                let origin = t - h;
                let latest = (0..=origin).rev().find(|i| (t - i) % s == 0).unwrap();
                series[latest]
            })
            .collect();
        let model: Vec<_> = (0..points).map(|_| f64::from(g.n(6))).collect();
        let run = |forecasts: &[f64]| {
            rolling_seasonal_naive_comparison(&RollingComparisonInput {
                series: &series,
                model_forecasts: forecasts,
                initial_window: first,
                horizon: h,
                seasonal_period: s,
            })
            .unwrap()
        };
        let r = run(&model);
        assert_eq!(r.seasonal_naive_forecasts, naive);
        let origins: Vec<_> = targets.iter().map(|t| t - h).collect();
        assert_eq!(r.step_origins, origins);
        let actual: Vec<_> = targets.iter().map(|&t| series[t]).collect();
        let direct = |forecast: &[f64]| {
            forecast_accuracy(&ForecastAccuracyInput {
                actual: &actual,
                forecast,
                in_sample: Some(&series[..first]),
                seasonal_period: s,
            })
            .unwrap()
        };
        assert_eq!(r.model_accuracy, direct(&model));
        assert_eq!(r.seasonal_naive_accuracy, direct(&naive));
        let gap = |f: &[f64], i: usize| (f[i] - actual[i]).abs();
        let better = (0..points)
            .filter(|&i| gap(&model, i) < gap(&naive, i))
            .count();
        close(r.percent_better * points as f64, 100. * better as f64);
        let total = |f: &[f64]| (0..points).map(|i| gap(f, i)).sum::<f64>();
        let squares = |f: &[f64]| (0..points).map(|i| gap(f, i).powi(2)).sum::<f64>();
        assert_eq!(r.rel_mae.is_some(), total(&naive) > 0.);
        if let (Some(a), Some(q)) = (r.rel_mae, r.rel_rmse) {
            close(a * total(&naive), total(&model));
            close(q * q * squares(&naive), squares(&model));
        }
        let r = run(&naive);
        assert_eq!(r.percent_better, 0.);
        assert!(r.rel_mae.is_none_or(|v| v == 1.) && r.rel_rmse.is_none_or(|v| v == 1.));
    });
}

/// Solves `a x = b` in exact fractions. `None` for a singular matrix.
fn solve(
    mut a: Vec<Vec<BigRational>>,
    mut b: Vec<Vec<BigRational>>,
) -> Option<Vec<Vec<BigRational>>> {
    let n = a.len();
    for i in 0..n {
        let p = (i..n).find(|&r| !a[r][i].is_zero())?;
        a.swap(i, p);
        b.swap(i, p);
        for r in 0..n {
            if r != i && !a[r][i].is_zero() {
                let f = &a[r][i] / &a[i][i];
                for c in 0..n {
                    let v = &f * &a[i][c];
                    a[r][c] -= v;
                }
                for c in 0..b[0].len() {
                    let v = &f * &b[i][c];
                    b[r][c] -= v;
                }
            }
        }
    }
    for i in 0..n {
        for v in &mut b[i] {
            *v /= &a[i][i];
        }
    }
    Some(b)
}

/// All six weightings agree with a weighted least squares solution in exact fractions, for mixed trees with rows in any order. Lower totals always add up. Forecasts that already add up stay as they are.
// checks reconciliation::reconcile_forecasts
#[test]
fn coherent_totals() {
    use marketing::reconciliation::*;
    generated(150, 6000, |g| {
        let n = 1 + g.n(3) as usize;
        let mut rows: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
            .collect();
        rows.push(vec![1.; n]);
        for _ in 0..g.n(2) {
            let keep = g.n(n as u32) as usize;
            rows.push(
                (0..n)
                    .map(|j| if j == keep { 1. } else { f64::from(g.n(2)) })
                    .collect(),
            );
        }
        shuffle(g, &mut rows);
        let m = rows.len();
        let summing: Vec<_> = rows.concat();
        let unit = 2f64.powi(g.n(200) as i32 - 100);
        let base: Vec<_> = (0..m)
            .map(|_| (f64::from(g.n(400)) - 100.) * unit)
            .collect();
        let variances: Vec<_> = (0..m).map(|_| f64::from(1 + g.n(50))).collect();
        let t = m + 2;
        let errors: Vec<_> = (0..t * m)
            .map(|k| f64::from(g.n(9)) - 4. + if k % (m + 1) == 0 { 12. } else { 0. })
            .collect();
        let square = |entry: &dyn Fn(usize, usize) -> BigRational| -> Vec<Vec<_>> {
            (0..m)
                .map(|i| (0..m).map(|j| entry(i, j)).collect())
                .collect()
        };
        let diagonal = |d: &dyn Fn(usize) -> BigRational| {
            square(&|i, j| if i == j { d(i) } else { BigRational::zero() })
        };
        let e = |k: usize, i: usize| exact(errors[k * m + i]);
        let sample =
            square(&|i, j| (0..t).map(|k| e(k, i) * e(k, j)).sum::<BigRational>() / whole(t));
        // The variance of a correlation, over its square, with the scales cancelled.
        let (mut noise, mut signal) = (BigRational::zero(), BigRational::zero());
        for i in 0..m {
            for j in 0..i {
                let scale = &sample[i][i] * &sample[j][j];
                let gaps: BigRational = (0..t)
                    .map(|k| e(k, i) * e(k, j) - &sample[i][j])
                    .map(|v| &v * &v)
                    .sum();
                noise += gaps / whole(t * (t - 1)) / &scale;
                signal += &sample[i][j] * &sample[i][j] / scale;
            }
        }
        let shrink = if signal.is_zero() || noise > signal {
            BigRational::one()
        } else {
            noise / signal
        };
        let mut shrunk = sample.clone();
        for (i, row) in shrunk.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                if i != j {
                    *v *= BigRational::one() - &shrink;
                }
            }
        }
        let covariance: Vec<_> = (0..m * m)
            .map(|k| if k % (m + 1) == 0 { 9. } else { 1. })
            .collect();
        let full = square(&|i, j| exact(covariance[i * m + j]));
        let count = |i: usize| rows[i].iter().map(|&v| exact(v)).sum::<BigRational>();
        for (method, w) in [
            (ReconciliationMethod::Ols, diagonal(&|_| BigRational::one())),
            (ReconciliationMethod::WlsStructural, diagonal(&count)),
            (
                ReconciliationMethod::WlsVariance {
                    variances: &variances,
                },
                diagonal(&|i| exact(variances[i])),
            ),
            (
                ReconciliationMethod::MinTCovariance {
                    covariance: &covariance,
                },
                full,
            ),
            (
                ReconciliationMethod::MinTSample {
                    residuals: &errors,
                    n_obs: t,
                },
                sample,
            ),
            (
                ReconciliationMethod::MinTShrink {
                    residuals: &errors,
                    n_obs: t,
                },
                shrunk,
            ),
        ] {
            let run = |base: &[f64]| {
                reconcile_forecasts(&ReconciliationInput {
                    summing_matrix: &summing,
                    total_series: m,
                    bottom_series: n,
                    base_forecasts: base,
                    method,
                })
            };
            let s: Vec<Vec<_>> = rows
                .iter()
                .map(|r| r.iter().map(|&v| exact(v)).collect())
                .collect();
            let mut right = s.clone();
            for (r, &y) in right.iter_mut().zip(&base) {
                r.push(exact(y));
            }
            let Some(v) = solve(w, right) else {
                assert!(run(&base).is_err());
                continue;
            };
            let times = |c: usize| -> Vec<BigRational> {
                (0..n)
                    .map(|a| (0..m).map(|i| &s[i][a] * &v[i][c]).sum())
                    .collect()
            };
            let columns: Vec<_> = (0..=n).map(times).collect();
            let gram: Vec<Vec<_>> = (0..n)
                .map(|a| (0..n).map(|b| columns[b][a].clone()).collect())
                .collect();
            let mut right: Vec<Vec<_>> = (0..n).map(|a| vec![columns[n][a].clone()]).collect();
            for (a, row) in right.iter_mut().enumerate() {
                row.extend((0..n).map(|b| whole(usize::from(a == b))));
            }
            let x = solve(gram, right).unwrap();
            let r = run(&base).unwrap();
            // The solver admits condition numbers up to 1e10. These are far below that.
            let size = base.iter().fold(0f64, |a, v| a.max(v.abs()));
            for a in 0..n {
                let expected = x[a][0].to_f64().unwrap();
                assert!((r.reconciled_bottom[a] - expected).abs() <= 1e-9 * size);
                for b in 0..n {
                    let top = x[a][a + 1].to_f64().unwrap() * x[b][b + 1].to_f64().unwrap();
                    let cell = x[a][b + 1].to_f64().unwrap();
                    assert!((r.bottom_covariance[a * n + b] - cell).abs() <= 1e-9 * top.sqrt());
                }
            }
            match (method, r.shrinkage_intensity) {
                (ReconciliationMethod::MinTShrink { .. }, Some(l)) if m > 1 => {
                    close(l, shrink.to_f64().unwrap());
                }
                (ReconciliationMethod::MinTShrink { .. }, l) => assert!(l.is_some()),
                (_, l) => assert!(l.is_none()),
            }
            let total = |i: usize, b: &[f64]| (0..n).map(|j| rows[i][j] * b[j]).sum::<f64>();
            // Without doubt when the last rows are the lowest series, or when each has one row of its own.
            let is_one = |i: usize, j: usize| rows[i][j] == 1. && rows[i].iter().sum::<f64>() == 1.;
            let ones: Vec<Vec<usize>> = (0..n)
                .map(|j| (0..m).filter(|&i| is_one(i, j)).collect())
                .collect();
            let last = (0..n).all(|j| is_one(m - n + j, j));
            let known = last || ones.iter().all(|i| i.len() == 1);
            let bottom: Vec<_> = (0..n)
                .map(|j| base[if last { m - n + j } else { ones[j][0] }])
                .collect();
            assert_eq!(r.coherence_residuals_before.is_some(), known);
            assert_eq!(r.coherence_l2_before.is_some(), known);
            let before = r.coherence_residuals_before.as_ref();
            for i in 0..m {
                let all = r.reconciled_all[i];
                assert!((all - total(i, &r.reconciled_bottom)).abs() <= 1e-12 * size);
                assert!((base[i] + r.adjustments[i] - all).abs() <= 1e-12 * size);
                if let Some(before) = before {
                    assert!((before[i] - base[i] + total(i, &bottom)).abs() <= 1e-12 * size);
                }
                assert!(r.coherence_residuals_after[i].abs() <= 1e-12 * size);
            }
            let norm = |v: &[f64]| v.iter().map(|x| (x / unit).powi(2)).sum::<f64>().sqrt();
            close(r.base_discrepancy_norm / unit, norm(&r.adjustments));
            if let Some(before) = before {
                close(r.coherence_l2_before.unwrap() / unit, norm(before));
            }
            assert!(r.coherence_l2_after <= 1e-12 * size);
            // Totals of the lowest forecasts already add up.
            let kept: Vec<_> = (0..m).map(|i| total(i, &bottom)).collect();
            let again = run(&kept).unwrap();
            let size = kept.iter().fold(0f64, |a, v| a.max(v.abs()));
            for (a, b) in again.reconciled_all.iter().zip(&kept) {
                assert!((a - b).abs() <= 1e-9 * size);
            }
        }
    });
}

/// The mean of a part lies between its smallest and its largest value. Equal readings, in whole numbers or in decimals and of either sign, are their own mean.
// checks changepoint::pelt_segment
#[test]
fn means_within_their_parts() {
    generated(4_000, 200_000, |g| {
        let part = |g: &mut Draw| {
            let sign = [1., -1.][g.n(2) as usize];
            let steps = f64::from(1 + g.n(2000));
            sign * [steps, steps * 0.1, steps / 100.][g.n(3) as usize]
        };
        let mut series = Vec::new();
        for _ in 0..1 + g.n(3) {
            let v = part(g);
            // Some parts move by one last digit.
            let other = if g.n(3) == 0 { v.next_up() } else { v };
            series.extend((0..2 + g.n(90)).map(|i| if i % 2 == 0 { v } else { other }));
        }
        let r = pelt_segment(&PeltInput {
            series: &series,
            cost: PeltCost::QuadraticMean,
            penalty: 1e-6,
            min_segment_len: 1,
        })
        .unwrap();
        for s in &r.segments {
            let part = &series[s.start..s.end];
            let low = part.iter().copied().fold(f64::INFINITY, f64::min);
            let high = part.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!((low..=high).contains(&s.mean), "{low} {} {high}", s.mean);
        }
    });
}
