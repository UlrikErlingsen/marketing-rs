// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Shared helpers of the law suites `tests/laws_*.rs`: comparisons, a seeded generator and
//! simulators that draw synthetic customer bases from each model. Every simulator is driven by
//! a seed that proptest supplies, so a failing case is reproduced from its printed seed.
//!
//! Every law in `tests/laws_formulas.rs`, `tests/laws_lifetimes.rs`,
//! `tests/laws_series_and_networks.rs` and `tests/laws_transactions.rs` passes at the fixed seed of `property_config.rs` and at eight
//! other seeds: `0x1`, `0xDEAD_BEEF_CAFE_F00D`, `0x0F0F_0F0F_0F0F_0F0F`,
//! `0x7777_1111_2222_3333`, `0x5555_AAAA_5555_AAAA`, `0x0123_4567_89AB_CDEF`,
//! `0x1234_5678_9ABC_DEF0` and `0xFEDC_BA98_7654_3210`. Where a law file gives the "largest
//! share used" of a tolerance, that is the largest `|actual - expected|` divided by the allowed
//! difference over every case of those nine runs, on Linux x86_64.
//!
//! Models cited below by author and year:
//!
//! - Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "Counting Your Customers" the
//!   Easy Way: An Alternative to the Pareto/NBD Model, *Marketing Science* 24(2), 275-284,
//!   doi:10.1287/mksc.1040.0098.
//! - David C. Schmittlein, Donald G. Morrison and Richard Colombo (1987), "Counting Your
//!   Customers: Who-Are They and What Will They Do Next?", *Management Science* 33(1), 1-24,
//!   doi:10.1287/mnsc.33.1.1. Not opened.
//! - Peter S. Fader, Bruce G. S. Hardie and Jen Shang (2010), "Customer-Base Analysis in a
//!   Discrete-Time Noncontractual Setting", *Marketing Science* 29(6), 1086-1108,
//!   doi:10.1287/mksc.1100.0580.
//! - Donald G. Morrison and David C. Schmittlein (1980), "Jobs, Strikes, and Wars: Probability
//!   Models for Duration", *Organizational Behavior and Human Performance* 25(2), 224-251,
//!   doi:10.1016/0030-5073(80)90065-3.
//! - Richard Colombo and Weina Jiang (1999), "A stochastic RFM model", *Journal of Interactive
//!   Marketing* 13(3), 2-12, doi:10.1002/(SICI)1520-6653(199922)13:3<2::AID-DIR1>3.0.CO;2-H. Not opened.
//! - Peter S. Fader and Bruce G. S. Hardie (2013), "The Gamma-Gamma Model of Monetary Value",
//!   the authors' technical note, not peer reviewed,
//!   <https://www.brucehardie.com/notes/025/gamma_gamma.pdf>.
#![allow(dead_code)]

use marketing::{bgnbd, networks};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;
use std::collections::BTreeMap;

/// `f64::EPSILON`, twice the unit roundoff `u = 2^-53`.
pub const EPS: f64 = f64::EPSILON;

/// `actual` lies within `absolute + relative * |expected|` of `expected`, and both are finite.
pub fn close(
    actual: f64,
    expected: f64,
    relative: f64,
    absolute: f64,
) -> Result<(), TestCaseError> {
    prop_assert!(
        actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= absolute + relative * expected.abs(),
        "expected {expected:e}, got {actual:e}, difference {:e} (relative tolerance {relative:e}, \
         absolute tolerance {absolute:e})",
        actual - expected
    );
    Ok(())
}

/// The two numbers have the same bits.
pub fn same(actual: f64, expected: f64) -> Result<(), TestCaseError> {
    prop_assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "expected {:e}, got {:e}",
        expected,
        actual
    );
    Ok(())
}

/// `2^power`, exact for the powers used here.
pub fn two(power: i32) -> f64 {
    2f64.powi(power)
}

// The simulators below draw their cases with `ln`, `exp` and `cos` written here from additions,
// subtractions, multiplications, divisions, square roots and bit operations only. Each of those
// is correctly rounded in IEEE 754 binary64 and Rust does not fuse them, so every platform draws
// the same cases from a seed. The platform's own `ln`, `exp`, `cos` and `powf` may differ in the
// last place between machines and would let two machines test different cases. The three
// functions are accurate to about one unit in the last place; the drawn histories are rounded to
// quarters, hundredths, cents or whole counts, so that accuracy does not change what is drawn.

/// `ln 2` split into a part with 37 significant bits, so that `n * LN2_HIGH` is exact for
/// `|n| < 2^16`, and the rest rounded to binary64.
const LN2_HIGH: f64 = f64::from_bits(0x3FE6_2E42_FEFA_0000);
const LN2_LOW: f64 = f64::from_bits(0x3D7C_F79A_BC9E_3B3A);
/// `pi / 2` split into two parts of 37 significant bits and the rest rounded to binary64.
const HALF_PI: [f64; 3] = [
    f64::from_bits(0x3FF9_21FB_5444_0000),
    f64::from_bits(0x3D86_8C23_4C4C_0000),
    f64::from_bits(0x3B29_8A2E_0370_7345),
];

/// Natural logarithm of a positive finite number. With `x = 2^e m`, `m` in
/// `[sqrt(1/2), sqrt(2)]`, `f = m - 1` (exact) and `s = f / (2 + f)`:
/// `ln m = 2 atanh(s) = f - (f^2/2 - s (f^2/2 + R))` with `R` the sum over `k >= 1` of
/// `2 s^(2k) / (2k + 1)`. Here `s^2 < 0.03`, and twelve terms leave less than `1e-19`.
pub fn ln(x: f64) -> f64 {
    assert!(
        x.is_finite() && x > 0.,
        "ln needs a positive finite number, got {x:e}"
    );
    if !x.is_normal() {
        // A subnormal number times `2^54` is normal, exactly.
        return ln(x * two(54)) - 54. * LN2_HIGH - 54. * LN2_LOW;
    }
    let bits = x.to_bits();
    let mut exponent = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        exponent += 1;
    }
    let f = m - 1.;
    let s = f / (2. + f);
    let z = s * s;
    let r = (1..=12)
        .rev()
        .fold(0., |sum, k: i32| z * (2. / f64::from(2 * k + 1) + sum));
    let half_square = 0.5 * f * f;
    let e = f64::from(exponent);
    e * LN2_HIGH + ((f - (half_square - s * (half_square + r))) + e * LN2_LOW)
}

/// `e^x` for `x <= 709`: `x = n ln 2 + r` with `|r| <= ln 2 / 2`, the Taylor polynomial of
/// `e^r` to degree 16 (remainder below `1e-21`), and a scaling by `2^n` that rounds at most once.
/// Below `-745` the value rounds to 0.
pub fn exp(x: f64) -> f64 {
    assert!(x <= 709., "exp is used here up to 709 only, got {x:e}");
    if x < -745. {
        return 0.;
    }
    let n = (x * std::f64::consts::LOG2_E).round();
    let r = (x - n * LN2_HIGH) - n * LN2_LOW;
    // e^r = 1 + r (1 + r/2 (1 + r/3 (... (1 + r/16)))).
    let sum = (1..=16)
        .rev()
        .fold(1., |sum, k: i32| 1. + r / f64::from(k) * sum);
    // `2^n` in two exact factors, so that a subnormal result is rounded once.
    let n = n as i32;
    let (first, second) = if n < -1000 { (n + 1000, -1000) } else { (n, 0) };
    sum * two(first) * two(second)
}

/// `cos x` for `0 <= x < 7`: `x = n pi/2 + r` with `|r| <= pi/4`, and the Taylor polynomials of
/// `cos r` and `sin r` to degrees 22 and 23 (remainders below `1e-26`).
pub fn cos(x: f64) -> f64 {
    assert!(
        (0. ..7.).contains(&x),
        "cos is used here on [0, 7) only, got {x:e}"
    );
    let n = (x / HALF_PI[0]).round();
    let r = ((x - n * HALF_PI[0]) - n * HALF_PI[1]) - n * HALF_PI[2];
    let z = r * r;
    // cos r = 1 - z/(1*2) (1 - z/(3*4) (1 - ...)), sin r = r (1 - z/(2*3) (1 - z/(4*5) (1 - ...))).
    let series = |first: u32| {
        (0..=11u32).rev().fold(0., |sum, k| {
            let (a, b) = (f64::from(2 * k + first + 1), f64::from(2 * k + first + 2));
            1. - z / (a * b) * sum
        })
    };
    let (cosine, sine) = (series(0), r * series(1));
    match n as i32 % 4 {
        0 => cosine,
        1 => -sine,
        2 => -cosine,
        _ => sine,
    }
}

/// A SplitMix64 generator with uniform, exponential, gamma and beta draws. For SplitMix64 this crate
/// cites Steele, Lea and Flood 2014, "Fast splittable pseudorandom number generators", OOPSLA,
/// doi:10.1145/2660193.2660195 (not opened).
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform on the open interval (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    pub fn exponential(&mut self, rate: f64) -> f64 {
        -ln(self.uniform()) / rate
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2. * ln(u)).sqrt() * cos(std::f64::consts::TAU * v)
    }
    /// Gamma with the given shape and rate, drawn by the method named after Marsaglia and Tsang
    /// (2000), "A simple method for generating gamma variables", ACM Transactions on Mathematical
    /// Software 26(3), 363-372, doi:10.1145/358407.358414 (not opened). A shape below one draws
    /// `G(k + 1) U^(1/k)`.
    pub fn gamma(&mut self, shape: f64, rate: f64) -> f64 {
        if shape < 1. {
            let boost = exp(ln(self.uniform()) / shape);
            return self.gamma(shape + 1., rate) * boost;
        }
        let d = shape - 1. / 3.;
        let c = 1. / (9. * d).sqrt();
        loop {
            let x = self.normal();
            let t = 1. + c * x;
            let v = t * t * t;
            if v > 0. && ln(self.uniform()) < 0.5 * x * x + d - d * v + d * ln(v) {
                return d * v / rate;
            }
        }
    }
    pub fn beta(&mut self, a: f64, b: f64) -> f64 {
        let x = self.gamma(a, 1.);
        x / (x + self.gamma(b, 1.))
    }
}

/// A seed strategy for the simulators.
pub fn seed() -> impl Strategy<Value = u64> {
    any::<u64>()
}

/// `(x, tx, T)` repeat histories of a BG/NBD customer base (Fader, Hardie and Lee 2005,
/// doi:10.1287/mksc.1040.0098): Poisson purchases at a gamma-distributed rate, and after each
/// repeat purchase a dropout with a beta-distributed probability. Observation ages lie in
/// `[ages.0, ages.1]`, rounded to a quarter of a time unit.
pub fn bgnbd_histories(seed: u64, customers: usize, ages: (f64, f64)) -> Vec<(u32, f64, f64)> {
    let mut rng = Rng::new(seed);
    let (r, alpha) = (0.3 + 1.7 * rng.uniform(), 2. + 10. * rng.uniform());
    let (a, b) = (0.4 + 1.6 * rng.uniform(), 2. + 6. * rng.uniform());
    (0..customers)
        .map(|_| {
            let age = ((ages.0 + (ages.1 - ages.0) * rng.uniform()) * 4.).round() / 4.;
            let rate = rng.gamma(r, alpha);
            let dropout = rng.beta(a, b);
            let (mut time, mut x, mut tx) = (0., 0u32, 0.);
            loop {
                time += rng.exponential(rate);
                let rounded = (time * 4f64).ceil() / 4.;
                if rounded > age || x == 60 {
                    break;
                }
                x += 1;
                tx = rounded;
                if rng.uniform() < dropout {
                    break;
                }
            }
            (x, tx, age)
        })
        .collect()
}

/// `(x, tx, T)` repeat histories of a Pareto/NBD customer base. For the model this crate cites
/// Schmittlein, Morrison and Colombo 1987, doi:10.1287/mnsc.33.1.1 (not opened). The simulator draws
/// Poisson purchases at a gamma-distributed rate while alive, with an exponential lifetime at a
/// gamma-distributed dropout rate. Times are rounded to a quarter.
pub fn pareto_nbd_histories(seed: u64, customers: usize, ages: (f64, f64)) -> Vec<(u32, f64, f64)> {
    let mut rng = Rng::new(seed);
    let (r, alpha) = (0.4 + 1.6 * rng.uniform(), 2. + 10. * rng.uniform());
    let (s, beta) = (0.4 + 1.6 * rng.uniform(), 5. + 30. * rng.uniform());
    (0..customers)
        .map(|_| {
            let age = ((ages.0 + (ages.1 - ages.0) * rng.uniform()) * 4.).round() / 4.;
            let rate = rng.gamma(r, alpha);
            let dropout = rng.gamma(s, beta);
            let lifetime = rng.exponential(dropout);
            let end = age.min(lifetime);
            let (mut time, mut x, mut tx) = (0., 0u32, 0.);
            loop {
                time += rng.exponential(rate);
                let rounded = (time * 4f64).ceil() / 4.;
                if time > end || rounded > age || x == 60 {
                    break;
                }
                x += 1;
                tx = rounded;
            }
            (x, tx, age)
        })
        .collect()
}

/// `(n, tx, x)` histories of a BG/BB customer base (Fader, Hardie and Shang 2010,
/// doi:10.1287/mksc.1100.0580) over `n` opportunities, pooled into counts of identical histories.
pub fn bgbb_counts(seed: u64, customers: usize, n: u32) -> Vec<((u32, u32, u32), u32)> {
    let mut rng = Rng::new(seed);
    let (alpha, beta) = (0.5 + 2. * rng.uniform(), 0.5 + 3. * rng.uniform());
    let (gamma, delta) = (0.3 + 1.5 * rng.uniform(), 1. + 4. * rng.uniform());
    let mut counts = std::collections::BTreeMap::new();
    for _ in 0..customers {
        let p = rng.beta(alpha, beta);
        let q = rng.beta(gamma, delta);
        let (mut x, mut tx) = (0, 0);
        for opportunity in 1..=n {
            if rng.uniform() < q {
                break;
            }
            if rng.uniform() < p {
                x += 1;
                tx = opportunity;
            }
        }
        *counts.entry((n, tx, x)).or_insert(0) += 1;
    }
    counts.into_iter().collect()
}

/// `(t, cancelled)` contract durations of an exponential-gamma customer base (Morrison and
/// Schmittlein 1980, doi:10.1016/0030-5073(80)90065-3), censored at staggered observation ends.
pub fn exponential_gamma_durations(seed: u64, customers: usize) -> Vec<(f64, bool)> {
    let mut rng = Rng::new(seed);
    let (r, alpha) = (0.6 + 3. * rng.uniform(), 2. + 20. * rng.uniform());
    (0..customers)
        .map(|_| {
            let end = 4. + 40. * rng.uniform();
            let rate = rng.gamma(r, alpha);
            let duration = rng.exponential(rate);
            if duration < end {
                ((duration * 100.).ceil() / 100., true)
            } else {
                ((end * 100.).round() / 100., false)
            }
        })
        .collect()
}

/// `(x, m)` repeat counts and mean spends of a gamma-gamma customer base, rounded to whole cents.
/// For the model this crate cites Colombo and Jiang 1999 (not opened) and Fader and Hardie 2013.
pub fn gamma_gamma_spends(seed: u64, customers: usize) -> Vec<(u32, f64)> {
    let mut rng = Rng::new(seed);
    let (p, q, v) = (
        2. + 6. * rng.uniform(),
        2. + 4. * rng.uniform(),
        5. + 40. * rng.uniform(),
    );
    (0..customers)
        .map(|_| {
            let x = 1 + rng.below(8) as u32;
            let level = rng.gamma(q, v);
            let total: f64 = (0..x).map(|_| rng.gamma(p, level)).sum();
            (x, ((total / f64::from(x)) * 100.).round().max(1.) / 100.)
        })
        .collect()
}

/// The positions `0..n` in an order drawn from `seed` (Fisher-Yates).
pub fn shuffled(seed: u64, n: usize) -> Vec<usize> {
    let mut rng = Rng::new(seed ^ 0x5DEE_CE66_D1CE_4E5B);
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    order
}

/// Identical simulated histories pooled into integer weights, in a fixed order.
pub fn pooled(histories: Vec<(u32, f64, f64)>) -> Vec<(u32, f64, f64, f64)> {
    let mut counts: BTreeMap<(u32, u64, u64), f64> = BTreeMap::new();
    for (x, tx, t) in histories {
        *counts.entry((x, tx.to_bits(), t.to_bits())).or_insert(0.) += 1.;
    }
    counts
        .into_iter()
        .map(|((x, tx, t), w)| (x, f64::from_bits(tx), f64::from_bits(t), w))
        .collect()
}

/// The BG/NBD base that `bgnbd_histories(seed, customers, (20, 52))` draws, pooled into rows.
pub fn bgnbd_rows(seed: u64, customers: usize) -> Vec<bgnbd::History> {
    pooled(bgnbd_histories(seed, customers, (20., 52.)))
        .into_iter()
        .map(|(x, tx, t, weight)| bgnbd::History::new(x, tx, t).with_weight(weight))
        .collect()
}

/// Louvain settings at `resolution` that visit the nodes in ascending order.
pub fn ascending(resolution: f64) -> networks::LouvainSettings {
    let mut settings = networks::LouvainSettings::default();
    settings.resolution = resolution;
    settings.order = networks::VisitOrder::Ascending;
    settings
}
