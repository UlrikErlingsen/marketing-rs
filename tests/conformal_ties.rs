// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The intervals of `conformal` hold a value exactly when its score is at most the score at the rank: as the computer
//! works the score out, or on paper for typed decimals.

use marketing::ErrorKind;
use marketing::conformal::{
    CqrInput, CqrInterval, SplitConformalInput, SplitConformalInterval, cqr_interval,
    split_conformal_interval,
};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> i64 {
        (self.next() % n) as i64
    }
}

/// Whole cents as a typed amount.
fn cents(k: i64) -> f64 {
    k as f64 / 100.0
}

fn split(residuals: &[f64], prediction: f64, alpha: f64) -> SplitConformalInterval {
    split_conformal_interval(&SplitConformalInput {
        calibration_residuals: residuals,
        prediction,
        alpha,
    })
    .unwrap()
}

/// Every row and the new case have the same two quantiles.
fn cqr(y: &[f64], lower: f64, upper: f64, alpha: f64) -> CqrInterval {
    cqr_interval(&CqrInput {
        cal_lower: &vec![lower; y.len()],
        cal_upper: &vec![upper; y.len()],
        cal_y: y,
        pred_lower: lower,
        pred_upper: upper,
        alpha,
    })
    .unwrap()
}

/// Four prices of 1.99 and sixteen of 5.00 with a forecast of 5.00. A price of 1.99 ties with the largest score.
#[test]
fn each_of_twenty_prices_held_out_is_covered() {
    let prices: Vec<f64> = (0..20).map(|i| if i < 4 { 1.99 } else { 5.0 }).collect();
    for alpha in [0.05, 0.10] {
        for new in 0..20 {
            let mut others = prices.clone();
            let price = others.remove(new);
            let residuals: Vec<_> = others.iter().map(|y| (y - 5.0).abs()).collect();
            let a = split(&residuals, 5.0, alpha);
            let b = cqr(&others, 5.0, 5.0, alpha);
            assert_eq!((a.radius, b.adjustment), (3.01, 3.01));
            for (lower, upper) in [(a.lower, a.upper), (b.lower, b.upper)] {
                assert!(lower <= price && price <= upper, "{price} {lower} {upper}");
                assert!((lower - 1.99).abs() < 1e-15 && (upper - 8.01).abs() < 2e-15);
            }
        }
    }
}

/// Both ends against the score of the numbers there and next to them. The ends are not where a formula puts them but
/// where the scores say, so this asks for every kind of number: cents, calculated ones, and very small and large ones.
#[test]
fn an_end_is_the_last_number_with_the_score() {
    let g = &mut Random(4);
    let mut kinds = [0; 3];
    for i in 0..200_000 {
        let number = |g: &mut Random| match i % 5 {
            0 => cents(g.below(20_000)),
            1 => cents(g.below(900)) + cents(g.below(900)),
            2 => cents(g.below(300)) * 1e-300,
            3 => f64::from_bits(g.next() >> 2),
            _ => f64::from_bits(g.next() >> 12 | (1023 + g.next() % 60) << 52),
        };
        let (p, q, score) = (number(g), number(g), number(g));
        // The second quantile makes room for a negative correction.
        let (low, high) = (p.min(q), p.max(q));
        let score = if g.below(3) == 0 { -score } else { score };
        let row = [low - score];
        if !row[0].is_finite() || !(high + score).is_finite() {
            continue;
        }
        let r = cqr_interval(&CqrInput {
            cal_lower: &[low],
            cal_upper: &[f64::MAX],
            cal_y: &row,
            pred_lower: low,
            pred_upper: high,
            alpha: 0.5,
        });
        let r = match r {
            Ok(r) => r,
            Err(e) => {
                assert_eq!(e.kind(), ErrorKind::OutOfRange);
                continue;
            }
        };
        let most = r.adjustment;
        if r.lower > r.upper {
            // No number has a score that small.
            for y in [r.lower, r.upper, 0.5 * r.lower + 0.5 * r.upper] {
                assert!((low - y).max(y - high) > most, "{low} {high} {most} {y}");
            }
            kinds[0] += 1;
            continue;
        }
        // On paper an end can lie further out than as computed. Then it is the number on paper, to its last digit.
        let near = |end: f64, base: f64| {
            let last = |v: f64| v.abs().next_up() - v.abs();
            (end - base).abs() <= last(base) + last(end) + last(most) + last(low) + last(high)
        };
        for (end, inner, outer) in [
            (r.lower, r.lower.next_up(), r.lower.next_down()),
            (r.upper, r.upper.next_down(), r.upper.next_up()),
        ] {
            let fits = |y: f64| (low - y).max(y - high) <= most;
            assert!(!fits(outer), "{low} {high} {most} {end}");
            if fits(end) {
                kinds[1] += 1;
            } else {
                assert!(r.lower == r.upper || near(end, inner));
                let paper = if end == r.lower {
                    low - most
                } else {
                    high + most
                };
                assert!(near(end, paper), "{low} {high} {most} {end}");
                kinds[2] += 1;
            }
        }
    }
    println!("empty, as computed, on paper: {kinds:?}");
    assert!(kinds.iter().all(|&k| k > 100), "{kinds:?}");
}

/// Prices and forecasts in cents, where paper decides, and the same numbers as sums, where the computer does.
#[test]
fn a_price_is_inside_exactly_when_its_score_is_small_enough() {
    let g = &mut Random(8);
    let (mut ties, mut outside) = (0, 0);
    for _ in 0..40_000 {
        let (forecast, radius) = (g.below(3_000), g.below(1_000));
        for typed in [true, false] {
            // 0.30 is typed, and 0.10 + 0.20 is not.
            let store = |k: i64| {
                if typed {
                    cents(k)
                } else {
                    cents(k / 3) + cents(k - k / 3)
                }
            };
            let at = forecast + if g.below(2) == 0 { radius } else { -radius };
            let r = (store(at) - store(forecast)).abs();
            let a = split(&[r, 0.0], store(forecast), 0.4);
            let b = cqr(
                &[store(at), store(forecast)],
                store(forecast),
                store(forecast),
                0.4,
            );
            assert_eq!((a.radius, b.adjustment), (r, r));
            // The sums are often the typed amounts. The function goes by the numbers, not by where they came from.
            let is_typed = |k: i64| store(k) == cents(k);
            let (low, high) = (cents(forecast - radius), cents(forecast + radius));
            for side in [-1, 1] {
                for more in -1..=1 {
                    let k = forecast + side * (radius + more);
                    let y = store(k);
                    let as_computed = (y - store(forecast)).abs() <= r;
                    let on_paper = is_typed(forecast) && low <= y && y <= high;
                    let expected = as_computed || on_paper && is_typed(at);
                    assert_eq!(b.lower <= y && y <= b.upper, expected, "{y} {r}");
                    // This function sees the residual alone, which may have lost its decimals.
                    let expected = as_computed || on_paper && r == cents(radius);
                    let inside = a.lower <= y && y <= a.upper;
                    assert_eq!(inside, expected, "{y} {r}");
                    ties += usize::from(more == 0);
                    outside += usize::from(!inside);
                }
            }
        }
    }
    assert!(ties > 100_000 && outside > 100_000, "{ties} {outside}");
}

#[test]
fn a_constant_price_is_always_inside() {
    for price in (1..=2_000).step_by(7) {
        for forecast in (1..=2_000).step_by(13) {
            let (y, p) = (cents(price), cents(forecast));
            let a = split(&[(y - p).abs(); 19], p, 0.05);
            assert!(a.lower <= y && y <= a.upper, "{y} {p}");
            // The forecast interval is as wide as the price is high, so the price lies above, below or in it.
            for (lower, upper) in [(p, p), (p, p + y), (cents(forecast - price), p)] {
                let b = cqr(&[y; 19], lower, upper, 0.05);
                assert!(b.lower <= y && y <= b.upper, "{y} {lower} {upper}");
            }
        }
    }
}

/// Every price lies in the middle of its forecast interval. What is left of an interval as wide as these is its middle,
/// and of a narrower one by a cent on each side nothing.
#[test]
fn a_correction_of_the_whole_width_leaves_the_middle() {
    let g = &mut Random(6);
    for _ in 0..20_000 {
        let (half, y, middle) = (2 + g.below(300), 400 + g.below(900), 400 + g.below(900));
        let with = |half_new: i64| {
            cqr_interval(&CqrInput {
                cal_lower: &[cents(y - half); 19],
                cal_upper: &[cents(y + half); 19],
                cal_y: &[cents(y); 19],
                pred_lower: cents(middle - half_new),
                pred_upper: cents(middle + half_new),
                alpha: 0.1,
            })
            .unwrap()
        };
        let point = with(half);
        let m = cents(middle);
        assert!(point.lower <= m && m <= point.upper, "{point:?}");
        assert!(point.upper - point.lower < 1e-13, "{point:?}");
        let nothing = with(half - 1);
        assert!(nothing.lower > nothing.upper, "{nothing:?}");
    }
}

/// Which row has the score at the rank must not matter when the rows trade places.
#[test]
fn the_order_of_the_rows_does_not_matter() {
    let g = &mut Random(2);
    for _ in 0..5_000 {
        let rows: Vec<[f64; 3]> = (0..9)
            .map(|_| {
                let (low, wide) = (g.below(500), g.below(200));
                [low, low + wide, low - 20 + 5 * g.below(60)].map(cents)
            })
            .collect();
        let with = |rows: &[[f64; 3]]| {
            let column = |j: usize| rows.iter().map(|r| r[j]).collect::<Vec<_>>();
            cqr_interval(&CqrInput {
                cal_lower: &column(0),
                cal_upper: &column(1),
                cal_y: &column(2),
                pred_lower: 2.13,
                pred_upper: 2.79,
                alpha: 0.3,
            })
            .unwrap()
        };
        let mut turned = rows.clone();
        turned.reverse();
        turned.rotate_left(g.below(9) as usize);
        assert_eq!(with(&rows), with(&turned));
    }
}
