// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// The least-squares response curves where the best curve is steep. The sums of squares are compared with a
// calculation written here, over a grid of the whole search: shapes from e^-4 to e^4.

use marketing::ErrorKind;
use marketing::allocation::{
    ResponseCurve, calibrate_adbudg_least_squares, calibrate_hill_least_squares,
};

type Points = Vec<(f64, f64)>;

fn fit(points: &Points, floor: bool) -> Result<ResponseCurve, marketing::Error> {
    if floor {
        calibrate_adbudg_least_squares(points)
    } else {
        calibrate_hill_least_squares(points)
    }
}

/// The sum of squares of an answer.
fn sum(curve: &ResponseCurve, points: &Points) -> f64 {
    (points.iter())
        .map(|&(x, y)| (y - curve.evaluate(x).unwrap()).powi(2))
        .sum()
}

fn shape(curve: &ResponseCurve) -> f64 {
    match *curve {
        ResponseCurve::Hill { shape, .. } | ResponseCurve::Adbudg { shape, .. } => shape,
        _ => unreachable!(),
    }
}

/// The least sum of squares over the ceiling (and the floor) for a shape and ln of the half saturation: a line through
/// the shares. Infinite where the line does not rise.
fn best_line(points: &Points, floor: bool, shape: f64, v: f64) -> f64 {
    let share = |x: f64| 1. / (1. + (shape * (v - x.ln())).exp());
    let n = points.len() as f64;
    let mean = |f: &dyn Fn((f64, f64)) -> f64| {
        if floor {
            points.iter().map(|&p| f(p)).sum::<f64>() / n
        } else {
            0.
        }
    };
    let (mean_f, mean_y) = (mean(&|p| share(p.0)), mean(&|p| p.1));
    let of = |f: &dyn Fn(f64, f64) -> f64| -> f64 {
        (points.iter())
            .map(|&(x, y)| f(share(x) - mean_f, y - mean_y))
            .sum()
    };
    let (ff, fy) = (of(&|f, _| f * f), of(&|f, y| f * y));
    if ff < 1e-10 || fy <= 0. {
        return f64::INFINITY;
    }
    of(&|f, y| (y - fy / ff * f).powi(2))
}

/// Half saturations: 40 between every two neighbouring efforts, and some beyond them.
fn halves(points: &Points) -> Vec<f64> {
    let mut x: Vec<f64> = (points.iter().map(|p| p.0).filter(|x| *x > 0.))
        .map(f64::ln)
        .collect();
    x.sort_by(f64::total_cmp);
    let (first, last) = (x[0], x[x.len() - 1]);
    let beyond = (1..60).flat_map(|i| {
        let d = 12. * (f64::from(i) / 60.).powi(3);
        [first - d, last + d]
    });
    x.windows(2)
        .flat_map(|w| (0..=40).map(|i| w[0] + (w[1] - w[0]) * f64::from(i) / 40.))
        .chain(beyond)
        .collect()
}

struct Draw(u64);
impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / 9_007_199_254_740_992.
    }
    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }
    /// A response curve with some noise, and in every second set one response far too high.
    fn points(&mut self, n: usize, floor: bool, raised: bool) -> Points {
        let mut efforts: Vec<u32> = if floor { vec![0] } else { vec![] };
        while efforts.len() < n {
            let x = 1 + (40. * self.unit()) as u32;
            if !efforts.contains(&x) {
                efforts.push(x);
            }
        }
        efforts.sort_unstable();
        let (shape, half) = (self.between(-0.4, 1.8).exp(), self.between(5., 30.));
        let up = (n as f64 * self.unit()) as usize;
        let by = self.between(30., 60.);
        (efforts.into_iter().map(f64::from).enumerate())
            .map(|(i, x)| {
                let noise = 5. * (self.unit() + self.unit() + self.unit() - 1.5);
                let extra = if raised && i == up { by } else { 0. };
                let y = 100. * x.powf(shape) / (half.powf(shape) + x.powf(shape)) + noise + extra;
                (x, (y.max(0.) * 10.).round() / 10.)
            })
            .collect()
    }
}

#[test]
fn a_steep_curve_with_a_lower_sum_is_found() {
    // (efforts and responses, the sum of squares, shape, half saturation effort)
    let hill: Points = vec![
        (11., 3.1),
        (12., 36.4),
        (21., 37.3),
        (24., 47.3),
        (25., 50.7),
        (31., 58.1),
        (33., 55.5),
        (34., 58.9),
    ];
    let adbudg: Points = vec![
        (0., 0.),
        (2., 5.8),
        (5., 10.9),
        (7., 22.7),
        (19., 26.4),
        (23., 66.6),
        (35., 75.8),
        (40., 81.1),
    ];
    for (points, floor, least, steepness) in [
        (hill, false, 333.999_999_96, 41.80),
        (adbudg, true, 293.526_850_34, 14.164),
    ] {
        let curve = fit(&points, floor).unwrap();
        let found = sum(&curve, &points);
        assert!((found / least - 1.).abs() < 1e-9, "{found}: {curve:?}");
        assert!((shape(&curve) / steepness - 1.).abs() < 1e-3, "{curve:?}");
    }
}

#[test]
fn a_jump_is_refused_and_two_efforts_on_the_rise_settle_it() {
    let jump = [(4., 1.), (8., 0.), (20., 90.), (30., 88.), (40., 91.)];
    let on_the_rise = [(11., 30.), (15., 68.)];
    for effort in [1e-3, 1., 7., 1e6] {
        for sales in [1e-6, 1., 3., 1e9] {
            let scaled = |p: &[(f64, f64)]| -> Points {
                p.iter().map(|&(x, y)| (x * effort, y * sales)).collect()
            };
            for floor in [false, true] {
                let mut points = scaled(&jump);
                let error = fit(&points, floor).unwrap_err();
                assert_eq!(error.kind(), ErrorKind::NotIdentified);
                assert!(
                    error.to_string().contains("Add at least two efforts"),
                    "{error}"
                );
                points.extend(scaled(&on_the_rise));
                let curve = fit(&points, floor).unwrap();
                assert!((2. ..20.).contains(&shape(&curve)), "{curve:?}");
            }
        }
    }
}

#[test]
fn a_curve_that_is_beaten_at_the_largest_shape_is_refused() {
    // The first search stops at shape 1.11 with a sum of 1892.0. At shape 54.6 and a half saturation of about 8 the sum
    // is 1182.8. In the second set every shape from about 19 fits equally well.
    let beaten = vec![
        (1., 0.),
        (8., 24.3),
        (9., 77.6),
        (16., 45.1),
        (17., 42.6),
        (18., 48.5),
        (26., 61.4),
        (39., 75.),
    ];
    let flat = vec![(1., 0.), (2., 0.6), (31., 150.6), (36., 95.1), (37., 97.5)];
    for points in [beaten, flat] {
        let error = calibrate_hill_least_squares(&points).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotIdentified, "{points:?}");
        assert!(error.to_string().contains("curve jumps"), "{error}");
    }
}

#[test]
fn a_ceiling_far_above_a_steep_curve_is_refused() {
    // Only the last effort sells. The curve x^40 with any high ceiling fits equally well.
    let hill = vec![(6., 5.8), (9., 0.), (10., 1.2), (13., 1.1), (14., 21.7)];
    let adbudg = vec![(0., 42.), (2., 3.8), (14., 16.5), (26., 46.1)];
    for (points, floor) in [(hill, false), (adbudg, true)] {
        let error = fit(&points, floor).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotIdentified, "{error}");
    }
}

#[test]
fn no_curve_of_a_fine_grid_beats_an_answer() {
    let mut draw = Draw(1226);
    let mut answered = [0; 2];
    for case in 0..160 {
        let floor = case % 2 == 1;
        let n = [3 + usize::from(floor), 5, 8, 12][case / 2 % 4];
        let points = draw.points(n, floor, case / 8 % 2 == 1);
        let answer = fit(&points, floor);

        // The order of the rows and the units decide nothing.
        let mut other: Points = points.iter().map(|&(x, y)| (x * 100., y * 1e3)).collect();
        other.reverse();
        match (&answer, fit(&other, floor)) {
            (Ok(a), Ok(b)) => {
                let (a, b) = (sum(a, &points), sum(&b, &other) / 1e6);
                assert!((a - b).abs() <= 1e-9 * (1. + a), "{a} {b} {points:?}");
            }
            (Err(a), Err(b)) => assert_eq!(a.kind(), b.kind()),
            (a, b) => panic!("{a:?} against {b:?} for {points:?}"),
        }

        let Ok(curve) = answer else { continue };
        answered[usize::from(floor)] += 1;
        let kept = sum(&curve, &points);
        for i in 0..=80 {
            let shape = (-4. + f64::from(i) / 10.).exp();
            for v in halves(&points) {
                let here = best_line(&points, floor, shape, v);
                assert!(
                    here >= kept - 1e-9 * (1. + kept),
                    "{here} at shape {shape}, half {} against {kept}, {curve:?} for {points:?}",
                    v.exp()
                );
            }
        }
    }
    assert!(answered.iter().all(|&n| n > 25), "{answered:?}");
}
