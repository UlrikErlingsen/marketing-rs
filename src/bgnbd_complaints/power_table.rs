// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//! A table of `E(z) = E[(1 + z X)^(-m)]` for `X ~ Beta(p, q)` over `z`.
//!
//! A purchase forecast needs `E(z)` for one `(p, q, m)` at hundreds of thousands of values of `z`. The table holds
//! it as polynomials in `z` on short pieces of each interval `2^k <= z < 2^(k + 1)`. The place of a `z` in its piece
//! follows from its binary digits without rounding. This is derived here, and so are the parts below.
//!
//! # The error of the interpolation
//!
//! For `Re z > 0` and `0 <= x <= 1`, `|1 + z x| >= 1 + x Re z`, so `E` is analytic there and `|E(z)| <= E(Re z)`,
//! for all shapes and all `m`. Take a piece with centre `c` and half width `h`, and the ellipse with foci `c - h` and
//! `c + h` and the half axis `a < c` along the real line. Its parameter is `rho = (a + sqrt(a^2 - h^2)) / h`. `E`
//! falls with `z`, so `|E| <= M = E(c - a)` on the ellipse. The Chebyshev coefficients of `E` on the piece are then at
//! most `2 M rho^(-k)`, and the polynomial of degree `n - 1` through the `n` Chebyshev points differs from `E` by at
//! most twice the sum of the coefficients that it leaves out:
//!
//! `4 M rho^(-(n - 1)) / (rho - 1)`.
//!
//! [`PowerTable::new`] calculates this bound for every piece, relative to the smallest `E` on the piece, and halves
//! the pieces of an interval until the bound is below [`TOLERANCE`] on each. It also halves them while `E` falls by
//! more than a factor of two on one, so that rounding stays relative to `E`. An interval that still fails at the last
//! halving has no polynomial, and neither has one with values below [`SMALLEST`]. There, and when too few values are
//! needed to pay for the polynomials, each value is calculated like the ones at the points.
//!
//! # The values at the points
//!
//! While `z` and `m z` are small, the points come from the 32-point Gauss-Jacobi rule of the direct integral, which is
//! right to rounding there. Elsewhere [`Expectation`] integrates over the log odds of `x` outward from the mode, with
//! every logarithm taken relative to the mode and with the normaliser calculated by the same rule at `z = 0`. No gamma
//! function enters, so large shapes lose no digits to one. For `p < 1` the integrand has a long left tail. Integration
//! by parts gives
//!
//! `E(z; p, q, m) = E(z; p + 1, q, m) + m z q / ((p + q)(p + q + 1)) E(z; p + 1, q + 1, m + 1)`,
//!
//! a sum of positive terms whose first shapes are above one. A small `q` leaves a long right tail, on which
//! `(1 + z x)^(-m)` has its smallest value. The tail can still hold most of `E`: for `q = 1e-25` it is `1e25` units of
//! log odds long. Where `1 - x` no longer matters to rounding, the integrand is an exponential, and the rest of the
//! tail has a closed form.

use super::log_odds_rule::moved;
use super::{GL16_NODES, GL16_WEIGHTS, near, power_at_rule};
use crate::Error;
use crate::beta_binomial::ln1pm;
use crate::parallel;

/// The Chebyshev points of a piece.
const POINTS: usize = 20;
/// The most times an interval is halved.
const HALVINGS: u32 = 13;
/// The largest relative error of the interpolation, by the bound in the module documentation.
const TOLERANCE: f64 = 1.0 / (1u64 << 55) as f64;
/// The largest shape and exponent of a table, `2^200`, and the largest product of a `z` and one of them, `2^500`. The
/// square of that product is far from overflow.
const LARGEST: f64 = f64::from_bits((1023 + 200) << 52);
const LARGEST_Z: f64 = f64::from_bits((1023 + 500) << 52);
/// The smallest ratio of `q` to `p`, or to one for a smaller `p`: below it, `1 - x` underflows at the mode.
const SMALLEST_RATIO: f64 = 1e-290;
/// The smallest value of a polynomial, far from the subnormal numbers.
const SMALLEST: f64 = 1e-280;
/// `|E(z) - 1| <= m z`, so that `E(z)` rounds to one where `m z` is at most this.
const UNIT: f64 = 1.0 / (1u64 << 54) as f64;
/// The values that must be needed for each polynomial of a table from the smallest `z`. Most are cheap without one.
const CALLS_PER_PIECE: usize = 80;
/// The same for a table that leaves out where the Gauss-Jacobi rule holds. A polynomial takes the time of 23 values.
const FAR_CALLS_PER_PIECE: usize = 30;
/// A rough time of one value of [`Values`] in nanoseconds. It only decides how many threads are started.
const VALUE_COST: u64 = 15_000;

/// The integral of the beta density in the log odds times `(1 + z x)^(-m)`, relative to its value at the mode, for
/// `p >= 1`. The mode is `x0` with `u0 = 1 - x0`.
fn integral(p: f64, q: f64, m: f64, z: f64, x0: f64, u0: f64) -> f64 {
    let base = 1.0 + z * x0;
    let r = z * x0 / base;
    let curvature = (p + q) * x0 * u0 + m * r * u0 * ((1.0 - r) * u0 - x0);
    let sigma = 1.0 / curvature.max(1.0 / 16.0).sqrt();
    // ln of the integrand at the log odds `d` above the mode, less that at the mode.
    let height = |d: f64| {
        if sigma < 0.1 && d.abs() < 0.4 {
            // `-p ln(1 + a) - q ln(1 + b) - m ln(1 + c)`. The mode is where `p u0 = q x0 + m r u0`, so the first-order
            // terms add to two products of small numbers, and large shapes lose no digits.
            let (e, f, s) = (d.exp_m1(), (-d).exp_m1(), (0.5 * d).sinh());
            let (a, b) = (u0 * f, x0 * e);
            let c = r * u0 * e / (1.0 + b);
            let first = q * x0 * (4.0 * s * s) - m * r * u0 * u0 * (e * f / (1.0 + b));
            return -(first + p * ln1pm(a) + q * ln1pm(b) + m * ln1pm(c));
        }
        let (beta, x, step) = if d >= 0.0 {
            let (g, w, l, fall) = moved(x0, u0, d);
            (-p * l - q * fall, x0 / w, -x0 * (g / w))
        } else {
            let (g, w, l, fall) = moved(u0, x0, -d);
            (-p * fall - q * l, x0 * d.exp() / w, u0 * (g / w))
        };
        let change = z * step / base;
        let power = if change > -0.5 {
            change.ln_1p()
        } else {
            ((1.0 + z * x) / base).ln()
        };
        beta - m * power
    };
    // The log odds of the mode: beyond 4 only terms in `1 - x < e^-4` are left, and panels may grow.
    let mode = (x0 / u0).ln();
    let mut total = 0.0;
    // On the right the slope of the integrand's logarithm is `-q` but for at most `(p + q + m) (1 - x)`. Beyond this
    // distance only `e^(-q d)` is left, whose integral is `1 / q`. On the left it falls like `e^(p d)`, and `p` is at least
    // one.
    let bare = 40.0 + (p + q + m).ln() - mode;
    for (sign, cut) in [(-1.0, 42.0), (1.0, 42.0 - q.min(1.0).ln())] {
        let (mut from, mut at, mut step) = (0.0, 0.0, 1.5 * sigma);
        for _ in 0..400 {
            if sign > 0.0 && from >= bare {
                total += f64::exp(at) / q;
                break;
            }
            if mode + sign * from < 4.0 || sign < 0.0 {
                step = f64::min(step, 2.5);
            }
            let mut end = height(sign * (from + step));
            while at - end > 4.0 && step > 1e-12 {
                step *= 0.5;
                end = height(sign * (from + step));
            }
            let (mid, half) = (from + 0.5 * step, 0.5 * step);
            let panel: f64 = GL16_NODES
                .iter()
                .zip(&GL16_WEIGHTS)
                .map(|(x, w)| w * height(sign * (mid + half * x)).exp())
                .sum();
            total += half * panel;
            if end < -cut {
                break;
            }
            from += step;
            at = end;
            step *= 1.5;
        }
    }
    total
}

/// The mode of the integrand in the log odds of `x`, as `x` and `1 - x`: the root in `(0, 1)` of
/// `p (1 - x) - q x - m z x (1 - x) / (1 + z x)`. The mode may be slightly off, but the two must add to one.
fn mode(p: f64, q: f64, m: f64, z: f64) -> (f64, f64) {
    // The equation in `x`, `a x^2 + b x + p = 0`, and the one in `u = 1 - x`, `-a u^2 + g u + c = 0`. The difference of
    // `m` and `p` comes first, so that a large `z` does not magnify a rounding.
    let a = z * ((m - p) - q);
    let b = z * (p - m) - (p + q);
    let g = z * ((m - p) - 2.0 * q) - (p + q);
    let c = q * (1.0 + z);
    // Both have the same discriminant. One of its two forms is a sum of positive terms.
    let s = if a <= 0.0 {
        b * b - 4.0 * a * p
    } else {
        g * g + 4.0 * a * c
    }
    .sqrt();
    let root = |a: f64, b: f64, c: f64| {
        if b <= 0.0 {
            2.0 * c / (s - b)
        } else {
            (-b - s) / (2.0 * a)
        }
    };
    let (x, u) = (root(a, b, p), root(-a, g, c));
    if x < u { (x, 1.0 - x) } else { (1.0 - u, u) }
}

/// `E(z)` for one `(p, q, m)` with `p >= 1`.
struct Expectation {
    p: f64,
    q: f64,
    m: f64,
    /// The integral at `z = 0`.
    whole: f64,
}

impl Expectation {
    fn new(p: f64, q: f64, m: f64) -> Self {
        let whole = integral(p, q, m, 0.0, p / (p + q), q / (p + q));
        Self { p, q, m, whole }
    }
    fn at(&self, z: f64) -> f64 {
        let Self { p, q, m, whole } = *self;
        let (x0, u0) = mode(p, q, m, z);
        let (x, u) = (p / (p + q), q / (p + q));
        // ln of the integrand at its mode, less that at the mode `x` for `z = 0`.
        let (ln_x, ln_u) = ((x0 / x).ln(), (u0 / u).ln());
        let d = ln_x - ln_u;
        let shift = if d.abs() > 50.0 {
            // A long way: `e^d` would magnify the rounding of `d`.
            p * ln_x + q * ln_u
        } else if d >= 0.0 {
            let (_, _, l, fall) = moved(x, u, d);
            -p * l - q * fall
        } else {
            let (_, _, l, fall) = moved(u, x, -d);
            -p * fall - q * l
        };
        let ln = shift - m * (z * x0).ln_1p();
        let ratio = integral(p, q, m, z, x0, u0) / whole;
        if ln > -700.0 {
            ln.exp() * ratio
        } else {
            // The value at the mode is no normal number, but a long tail can make the ratio large.
            let root = (0.5 * ln).exp();
            root * ratio * root
        }
    }
}

/// `E(z)` for any shapes, at the accuracy that the table's points need.
struct Values<'a> {
    m: f64,
    /// The 32-point rule of the beta law, which is right to rounding while [`near`] holds.
    rule: (&'a [f64], &'a [f64]),
    /// What the other `z` need, unless there are none.
    far: Option<Far>,
}

struct Far {
    first: Expectation,
    /// The second term for `p < 1`, with its factor of `z`.
    second: Option<(Expectation, f64)>,
}

impl Far {
    fn new(p: f64, q: f64, m: f64) -> Self {
        if p >= 1.0 {
            return Self {
                first: Expectation::new(p, q, m),
                second: None,
            };
        }
        let factor = m * (q / (p + q)) / (p + q + 1.0);
        let second = Expectation::new(p + 1.0, q + 1.0, m + 1.0);
        Self {
            first: Expectation::new(p + 1.0, q, m),
            second: Some((second, factor)),
        }
    }
    fn at(&self, z: f64) -> f64 {
        let first = self.first.at(z);
        match &self.second {
            Some((e, factor)) => first + factor * z * e.at(z),
            None => first,
        }
    }
}

impl<'a> Values<'a> {
    /// The values for `z <= largest`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) when the 32-point rule does not hold
    /// for all of them and the arithmetic of the others could overflow or underflow.
    fn new(
        (p, q, m): (f64, f64, f64),
        rule: (&'a [f64], &'a [f64]),
        largest: f64,
    ) -> Result<Self, Error> {
        let shape = p.max(q).max(m).max(1.0);
        let far = if near(m, largest) {
            None
        } else if shape <= LARGEST
            && q / p.max(1.0) >= SMALLEST_RATIO
            && largest <= LARGEST_Z / shape
        {
            Some(Far::new(p, q, m))
        } else {
            return Err(Error::precision(
                "The shapes, the purchases or the horizon are too extreme for this forecast.",
            ));
        };
        Ok(Self { m, rule, far })
    }
    fn at(&self, z: f64) -> f64 {
        match &self.far {
            Some(far) if !near(self.m, z) => far.at(z),
            _ => power_at_rule(self.m, z, self.rule),
        }
    }
}

/// `E` on one piece of an interval: its value at the centre, and the Chebyshev coefficients of the difference from that
/// value, so that rounding is relative to how much `E` changes on the piece.
struct Piece {
    centre: f64,
    change: [f64; POINTS],
}

/// The polynomials of one interval from a power of two to the next: `2^halvings` pieces of equal width, or none where
/// the bound of the module documentation does not hold.
struct Panel {
    /// `E` at the start of the interval, its largest value there.
    most: f64,
    pieces: Vec<Piece>,
}

impl Panel {
    /// The pieces of the interval from `low` to `2 low`, halved at least `least` times.
    fn pieces(low: f64, least: u32, points: &[f64; POINTS], e: &impl Fn(f64) -> f64) -> Vec<Piece> {
        for halvings in least..=HALVINGS {
            let count = 1usize << halvings;
            let half = 0.5 * low / count as f64;
            let centre = |k: usize| low + half * (2 * k + 1) as f64;
            // The steepest piece is not known, so every piece is checked before any polynomial is formed.
            if (0..count).all(|k| holds(centre(k), half, e)) {
                let pieces: Vec<_> = (0..count)
                    .map(|k| Piece::new(centre(k), half, points, e))
                    .collect();
                let finite = pieces.iter().all(Piece::is_finite);
                return if finite { pieces } else { Vec::new() };
            }
        }
        Vec::new()
    }
}

/// Whether the interpolation on the piece with centre `c` and half width `h` keeps [`TOLERANCE`], and `E` falls by at
/// most a factor of two on it.
fn holds(c: f64, h: f64, e: &impl Fn(f64) -> f64) -> bool {
    let a = f64::min(c - 0.25 * (c - h), 8.0 * h);
    let rho = (a + ((a - h) * (a + h)).sqrt()) / h;
    let (first, last) = (e(c - h), e(c + h));
    let bound = 4.0 * e(c - a) * rho.powi(1 - POINTS as i32) / (rho - 1.0);
    last >= SMALLEST && first <= 2.0 * last && bound <= TOLERANCE * last
}

impl Piece {
    /// The piece with centre `c` and half width `h`.
    fn new(c: f64, h: f64, points: &[f64; POINTS], e: &impl Fn(f64) -> f64) -> Self {
        let centre = e(c);
        let values = points.map(|x| e(c + h * x) - centre);
        let change = std::array::from_fn(|k| {
            let sum: f64 = (0..POINTS)
                .map(|j| {
                    let turn = (k * (2 * j + 1)) as f64 / (2 * POINTS) as f64;
                    values[j] * (std::f64::consts::PI * turn).cos()
                })
                .sum();
            sum * if k == 0 { 1.0 } else { 2.0 } / POINTS as f64
        });
        Self { centre, change }
    }
    fn is_finite(&self) -> bool {
        self.centre.is_finite() && self.change.iter().all(|v| v.is_finite())
    }
    /// The value at `x` in `[-1, 1]`, by Clenshaw's recurrence.
    #[inline]
    fn at(&self, x: f64) -> f64 {
        let (mut b1, mut b2) = (0.0, 0.0);
        for c in self.change[1..].iter().rev() {
            (b1, b2) = (2.0 * x * b1 - b2 + c, b1);
        }
        self.centre + (x * b1 - b2 + self.change[0])
    }
}

/// The biased binary exponent of a positive normal number, and its significand in `[1, 2)`.
#[inline]
fn split(z: f64) -> (usize, f64) {
    let bits = z.to_bits();
    let one = 1.0_f64.to_bits();
    (
        (bits >> 52) as usize,
        f64::from_bits((bits % (1 << 52)) | one),
    )
}

/// `E(z)` for one `(p, q, m)` over a range of `z`.
pub(super) struct PowerTable<'a> {
    /// The biased exponent of the power of two where the first interval starts.
    low: usize,
    /// Below this `z`, `E` rounds to one.
    unit: f64,
    panels: Vec<Panel>,
    /// The values that no polynomial holds.
    values: Values<'a>,
}

impl<'a> PowerTable<'a> {
    /// The table for `smallest <= z <= largest` with the 32-point `rule` of the beta law, when about `calls` values are
    /// needed.
    ///
    /// # Errors
    ///
    /// Those of [`Values::new`].
    pub(super) fn new(
        (p, q, m): (f64, f64, f64),
        rule: (&'a [f64], &'a [f64]),
        (smallest, largest): (f64, f64),
        calls: usize,
    ) -> Result<Self, Error> {
        let unit = UNIT / m;
        let values = Values::new((p, q, m), rule, largest)?;
        let low = split(smallest.max(unit).min(LARGEST_Z)).0;
        let high = split(largest.max(unit).min(LARGEST_Z)).0.max(low);
        // The interval in which `near` ends.
        let far = split(f64::min(4.0, 8.0 / m)).0.clamp(low, high);
        for (low, calls_per_piece) in [(low, CALLS_PER_PIECE), (far, FAR_CALLS_PER_PIECE)] {
            if let Some(panels) = Self::panels(low, high, calls / calls_per_piece, &values) {
                return Ok(Self {
                    low,
                    unit,
                    panels,
                    values,
                });
            }
        }
        Ok(Self {
            low,
            unit,
            panels: Vec::new(),
            values,
        })
    }

    /// The intervals with the biased exponents from `low` to `high`, or `None` when they are more than `most` or their
    /// first estimate of the pieces is.
    fn panels(low: usize, high: usize, most: usize, values: &Values) -> Option<Vec<Panel>> {
        let count = high - low + 1;
        if count > most {
            return None;
        }
        let e = |z: f64| values.at(z);
        let start = |i: usize| f64::from_bits(((low + i) as u64) << 52);
        let edges = parallel::map(count + 1, VALUE_COST, || (), |(), i| e(start(i)));
        // An interval on which `E` falls by a factor of `2^k` needs at least `k` pieces.
        let halvings: Vec<Option<u32>> = edges
            .windows(2)
            .map(|v| (v[1] >= SMALLEST).then(|| (v[0] / v[1]).log2().max(2.0).log2().ceil() as u32))
            .collect();
        let pieces: usize = halvings.iter().flatten().map(|h| 1usize << h).sum();
        if pieces > most {
            return None;
        }
        let points: [f64; POINTS] = std::array::from_fn(|j| {
            (std::f64::consts::PI * (2 * j + 1) as f64 / (2 * POINTS) as f64).cos()
        });
        Some(parallel::map(
            count,
            VALUE_COST * POINTS as u64,
            || (),
            |(), i| Panel {
                most: edges[i],
                pieces: match halvings[i] {
                    Some(least) => Panel::pieces(start(i), least, &points, &e),
                    None => Vec::new(),
                },
            },
        ))
    }

    /// `E(z)` for a `z` up to the largest one of the table. Where no polynomial holds it and it is at most
    /// `negligible()`, it can be left out: the result is then zero.
    #[inline]
    pub(super) fn at(&self, z: f64, negligible: impl Fn() -> f64) -> f64 {
        if z <= self.unit {
            return 1.0;
        }
        let (exponent, significand) = split(z);
        if let Some(panel) = self.panels.get(exponent.wrapping_sub(self.low)) {
            // Exact: the number of pieces is a power of two.
            let place = (significand - 1.0) * panel.pieces.len() as f64;
            let k = place as usize;
            if let Some(piece) = panel.pieces.get(k) {
                return piece.at(2.0 * (place - k as f64) - 1.0);
            }
            if panel.most <= negligible() {
                return 0.0;
            }
        }
        self.values.at(z)
    }
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/bgnbd_complaints_table_checks.rs"]
mod checks;
