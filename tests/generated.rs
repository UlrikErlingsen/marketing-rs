// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generated rule checks. See docs/CHECKS.md for the index and replay commands.

#[path = "rules/markets.rs"]
mod markets;

// SplitMix64. A case has its own stream, independent of the test order and
// of how many draws earlier cases used.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn n(&mut self, bound: u32) -> u32 {
        (self.next() % u64::from(bound)) as u32
    }
    fn amount(&mut self) -> f64 {
        f64::from(1 + self.n(100_000)) / 100.0
    }
    fn rate(&mut self) -> f64 {
        f64::from(1 + self.n(99)) / 100.0
    }
    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * f64::from(self.n(1_000_001)) / 1e6
    }
    // A change of unit by a power of two is exact in binary64 while the result stays normal.
    fn unit(&mut self) -> f64 {
        [1e-60_f64, 1e-9, 1., 8., 1e9, 1e60][self.n(6) as usize]
            .log2()
            .round()
            .exp2()
    }
}

fn generated(ordinary: usize, deep: usize, mut check: impl FnMut(&mut Draw)) {
    let total = if std::env::var_os("MARKETING_DEEP").is_some() {
        deep
    } else {
        ordinary
    };
    let mut count = 0;
    for i in 0..total {
        let seed = 0xd76a_993e_44b3_01c5 ^ i as u64;
        if let Err(err) =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&mut Draw(seed))))
        {
            eprintln!("case {i}, Draw({seed:#x})");
            std::panic::resume_unwind(err);
        }
        count += 1;
    }
    report(count);
}

fn permute<T>(xs: &mut [T], i: usize, f: &mut impl FnMut(&[T])) {
    if i == xs.len() {
        f(xs);
        return;
    }
    for j in i..xs.len() {
        xs.swap(i, j);
        permute(xs, i + 1, f);
        xs.swap(i, j);
    }
}

fn report(count: usize) {
    assert!(count > 0);
    println!("RULE {} {count}", std::thread::current().name().unwrap());
}

fn close(x: f64, y: f64) {
    assert!(
        x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-10 * y.abs().max(1.0),
        "{x:?} != {y:?}"
    );
}

// Relative agreement, so that very small and very large values are held to the same standard.
fn within(x: f64, y: f64, tolerance: f64) {
    assert!(
        x.is_finite() && y.is_finite() && (x - y).abs() <= tolerance * y.abs(),
        "{x:?} != {y:?}"
    );
}

fn probability(x: f64) {
    assert!((0.0..=1.0).contains(&x), "{x:?}");
}

/// The exact value of a finite binary64 number.
fn exact(x: f64) -> num_rational::BigRational {
    num_rational::BigRational::from_float(x).unwrap()
}

/// `x` differs from an exact value by at most `1e-12 * scale`.
fn near(x: f64, y: &num_rational::BigRational, scale: &num_rational::BigRational) {
    let gap = num_traits::Signed::abs(&(exact(x) - y));
    assert!(gap <= exact(1e-12) * scale, "{x:?} != {y}");
}

/// Zeros of both signs, small whole numbers, prices, very small and very large values.
fn hostile(g: &mut Draw) -> f64 {
    let sign = if g.n(2) == 0 { 1. } else { -1. };
    sign * match g.n(6) {
        0 => 0.,
        1 | 2 => f64::from(g.n(4)),
        3 => g.amount(),
        4 => g.amount() * 2f64.powi(-60),
        _ => g.amount() * 2f64.powi(60),
    }
}

fn shuffle<T>(g: &mut Draw, xs: &mut [T]) {
    for i in (1..xs.len()).rev() {
        xs.swap(i, g.n(i as u32 + 1) as usize);
    }
}

#[path = "rules/analysis.rs"]
mod analysis;
#[path = "rules/choices.rs"]
mod choices;
#[path = "rules/decisions.rs"]
mod decisions;
#[path = "rules/experiments.rs"]
mod experiments;
#[path = "rules/forecasts.rs"]
mod forecasts;
#[path = "rules/geography.rs"]
mod geography;
#[path = "rules/lifetime.rs"]
mod lifetime;
#[path = "rules/one_answer.rs"]
mod one_answer;
#[path = "rules/perfect.rs"]
mod perfect;
#[path = "rules/preparation.rs"]
mod preparation;
#[path = "rules/prices.rs"]
mod prices;
#[path = "rules/ranges.rs"]
mod ranges;
#[path = "rules/repeated.rs"]
mod repeated;
#[path = "rules/rounding.rs"]
mod rounding;
#[path = "rules/saved.rs"]
mod saved;
#[path = "rules/series.rs"]
mod series;
#[path = "rules/synthetic.rs"]
mod synthetic;
#[path = "rules/unchanged.rs"]
mod unchanged;
#[path = "rules/unchanged_models.rs"]
mod unchanged_models;
#[path = "rules/unchanged_plans.rs"]
mod unchanged_plans;
#[path = "rules/value.rs"]
mod value;
