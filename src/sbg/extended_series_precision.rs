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

// Numerical background: J. R. Shewchuk (1997), Adaptive Precision Floating-Point
// Arithmetic and Fast Robust Geometric Predicates, Discrete & Computational
// Geometry 18(3), 305-363, DOI 10.1007/PL00009321. No software code is copied.
// Fixed-size exact expansions provide directed double-double endpoints.
// Unsupported product exponents or nonfinite operations fall back to the
// independent binary64 enclosure; no unbounded approximation can certify.
#[derive(Clone, Copy)]
struct Double {
    hi: f64,
    lo: f64,
}
fn up(x: f64) -> f64 {
    if x == f64::INFINITY || x.is_nan() {
        return x;
    }
    if x == 0. {
        return f64::from_bits(1);
    }
    f64::from_bits(if x > 0. {
        x.to_bits() + 1
    } else {
        x.to_bits() - 1
    })
}
fn down(x: f64) -> f64 {
    if x == f64::NEG_INFINITY || x.is_nan() {
        return x;
    }
    if x == 0. {
        return -f64::from_bits(1);
    }
    f64::from_bits(if x > 0. {
        x.to_bits() - 1
    } else {
        x.to_bits() + 1
    })
}
fn two_sum(a: f64, b: f64) -> Option<Double> {
    let hi = a + b;
    if !hi.is_finite() {
        return None;
    }
    let virtual_b = hi - a;
    let lo = (a - (hi - virtual_b)) + (b - virtual_b);
    Some(Double { hi, lo })
}
fn least_exponent(x: f64) -> i32 {
    let raw = ((x.to_bits() >> 52) & 0x7ff) as i32;
    let mantissa = (x.to_bits() & ((1u64 << 52) - 1)) | if raw == 0 { 0 } else { 1u64 << 52 };
    (if raw == 0 { -1074 } else { raw - 1023 - 52 }) + mantissa.trailing_zeros() as i32
}
fn two_product(a: f64, b: f64) -> Option<Double> {
    if a == 0. || b == 0. {
        return Some(Double { hi: 0., lo: 0. });
    }
    // If the exact product's least possible bit is representable, its
    // residual has an exact binary64 representation, even at underflow.
    if least_exponent(a) + least_exponent(b) < -1074 {
        return None;
    }
    let hi = a * b;
    if !hi.is_finite() {
        return None;
    }
    Some(Double {
        hi,
        lo: a.mul_add(b, -hi),
    })
}
#[derive(Clone, Copy)]
struct Expansion {
    data: [f64; 16],
    len: usize,
}
impl Expansion {
    fn new() -> Self {
        Self {
            data: [0.; 16],
            len: 0,
        }
    }
    // The kept parts are written in place: part `len` is written only after
    // part `i >= len` has been read, so every two_sum sees the same operands
    // as with a separate output array. Parts at `len` and above are never read.
    // A `None` leaves a partial expansion, and every caller discards it.
    fn add(&mut self, mut value: f64) -> Option<()> {
        let mut len = 0;
        for i in 0..self.len {
            let part = two_sum(value, self.data[i])?;
            if part.lo != 0. {
                self.data[len] = part.lo;
                len += 1;
            }
            value = part.hi;
        }
        if value != 0. {
            if len == 16 {
                return None;
            }
            self.data[len] = value;
            len += 1;
        }
        self.len = len;
        Some(())
    }
    fn add_double(&mut self, value: Double) -> Option<()> {
        self.add(value.hi)?;
        self.add(value.lo)
    }
    fn add_product(&mut self, a: Double, b: Double, sign: f64) -> Option<()> {
        for x in [a.hi, a.lo] {
            for y in [b.hi, b.lo] {
                let part = two_product(x, y)?;
                self.add(sign * part.hi)?;
                self.add(sign * part.lo)?;
            }
        }
        Some(())
    }
    fn sign(&self) -> i8 {
        if self.len == 0 {
            0
        } else if self.data[self.len - 1] > 0. {
            1
        } else {
            -1
        }
    }
    fn compare(&self, value: Double) -> Option<i8> {
        let mut residual = *self;
        residual.add(-value.hi)?;
        residual.add(-value.lo)?;
        Some(residual.sign())
    }
    fn endpoint(&self, upper: bool) -> Option<Double> {
        if self.len == 0 {
            return Some(Double::point(0.));
        }
        let hi = self.data[self.len - 1];
        let mut lo = 0.;
        for &term in &self.data[..self.len - 1] {
            lo += term;
        }
        let mut value = two_sum(hi, lo)?;
        for _ in 0..16 {
            let sign = self.compare(value)?;
            if sign == 0 || if upper { sign < 0 } else { sign > 0 } {
                return Some(value);
            }
            value = value.step(upper)?;
        }
        None
    }
}
impl Double {
    fn point(hi: f64) -> Self {
        Self { hi, lo: 0. }
    }
    fn step(self, upper: bool) -> Option<Self> {
        two_sum(self.hi, if upper { up(self.lo) } else { down(self.lo) })
    }
    fn lower(self) -> f64 {
        if self.lo < 0. { down(self.hi) } else { self.hi }
    }
    fn upper(self) -> f64 {
        if self.lo > 0. { up(self.hi) } else { self.hi }
    }
}
fn add(a: Double, b: Double, upper: bool) -> Option<Double> {
    let mut x = Expansion::new();
    x.add_double(a)?;
    x.add_double(b)?;
    x.endpoint(upper)
}
fn product(a: Double, b: Double, upper: bool) -> Option<Double> {
    let mut x = Expansion::new();
    x.add_product(a, b, 1.)?;
    x.endpoint(upper)
}
fn residual(a: Double, b: Double, q: Double) -> Option<Expansion> {
    let mut x = Expansion::new();
    x.add_double(a)?;
    x.add_product(b, q, -1.)?;
    Some(x)
}
fn quotient(a: Double, b: Double, upper: bool) -> Option<Double> {
    if a.hi == 0. && a.lo == 0. {
        return Some(a);
    }
    if b.lower() <= 0. {
        return None;
    }
    let first = a.hi / b.hi;
    if first == 0. || !first.is_finite() {
        return None;
    }
    let remainder = residual(a, b, Double::point(first))?;
    if remainder.sign() == 0 {
        return Some(Double::point(first));
    }
    let correction = remainder.data[remainder.len - 1] / b.hi;
    if correction == 0. || !correction.is_finite() {
        return None;
    }
    let mut q = two_sum(first, correction)?;
    let second = residual(a, b, q)?;
    if second.sign() == 0 {
        return Some(q);
    }
    let correction = second.data[second.len - 1] / b.hi;
    if correction == 0. || !correction.is_finite() {
        return None;
    }
    let mut refined = Expansion::new();
    refined.add_double(q)?;
    refined.add(correction)?;
    q = refined.endpoint(upper)?;
    // Exact product comparison, rather than an assumed Newton error bound,
    // establishes which side of the true positive quotient each endpoint lies.
    for _ in 0..16 {
        let sign = residual(a, b, q)?.sign();
        if sign == 0 || if upper { sign < 0 } else { sign > 0 } {
            return Some(q);
        }
        q = q.step(upper)?;
    }
    None
}
#[derive(Clone, Copy)]
struct Interval {
    lo: Double,
    hi: Double,
}
impl Interval {
    fn point(x: f64) -> Self {
        Self {
            lo: Double::point(x),
            hi: Double::point(x),
        }
    }
    fn add(self, b: Self) -> Option<Self> {
        Some(Self {
            lo: add(self.lo, b.lo, false)?,
            hi: add(self.hi, b.hi, true)?,
        })
    }
    // The same result as Interval { lo: a, hi: a }.add(Interval { lo: b, hi: b }):
    // both endpoints read one expansion that is built from the same operands.
    fn sum_of_points(a: Double, b: Double) -> Option<Self> {
        let mut x = Expansion::new();
        x.add_double(a)?;
        x.add_double(b)?;
        Some(Self {
            lo: x.endpoint(false)?,
            hi: x.endpoint(true)?,
        })
    }
    fn mul(self, b: Self) -> Option<Self> {
        Some(Self {
            lo: product(self.lo, b.lo, false)?,
            hi: product(self.hi, b.hi, true)?,
        })
    }
    fn div(self, b: Self) -> Option<Self> {
        Some(Self {
            lo: quotient(self.lo, b.hi, false)?,
            hi: quotient(self.hi, b.lo, true)?,
        })
    }
    fn one_minus(self) -> Option<Self> {
        let negate = |x: Double| Double {
            hi: -x.hi,
            lo: -x.lo,
        };
        let value = Self {
            lo: add(Double::point(1.), negate(self.hi), false)?,
            hi: add(Double::point(1.), negate(self.lo), true)?,
        };
        if value.lo.lower() > 0. {
            Some(value)
        } else {
            None
        }
    }
}
pub(super) struct SeriesCertificate {
    alpha: f64,
    beta: f64,
    offset: u64,
    z: Interval,
    // 1 - z, computed once: the bound read it from the same z on every call.
    one_minus_z: Interval,
    term: Interval,
    sum: Interval,
}
impl SeriesCertificate {
    pub(super) fn new(alpha: f64, beta: f64, discount: f64, renewal: Option<u32>) -> Option<Self> {
        let z = Interval::point(1.).div(Interval::point(1.).add(Interval::point(discount))?)?;
        let one_minus_z = z.one_minus()?;
        let term = if let Some(n) = renewal {
            let numerator = Interval::point(beta).add(Interval::point(f64::from(n - 1)))?;
            numerator.div(Interval::point(alpha).add(numerator)?)?
        } else {
            Interval::point(1.)
        };
        Some(Self {
            alpha,
            beta,
            offset: renewal.map_or(0, u64::from),
            z,
            one_minus_z,
            term,
            sum: term,
        })
    }
    pub(super) fn advance(&mut self, terms: u32) -> Option<()> {
        let offset = (self.offset + u64::from(terms) - 1) as f64;
        // Both endpoints of beta + offset are exactly two_sum(beta, offset):
        // that sum's expansion is [error, rounded sum] (or [rounded sum]), its
        // first approximation is that same pair, and the exact residual of the
        // comparison is zero, so neither direction steps. The sum cannot
        // overflow: offset is below 2^33 and half an ulp of f64::MAX is 2^970.
        let exact = two_sum(self.beta, offset)?;
        let numerator = Interval {
            lo: exact,
            hi: exact,
        };
        // With point operands both endpoints come from one exact expansion.
        let denominator = Interval::sum_of_points(Double::point(self.alpha), exact)?;
        self.term = self.term.mul(numerator.div(denominator)?)?.mul(self.z)?;
        self.sum = self.sum.add(self.term)?;
        Some(())
    }
    pub(super) fn bound(&self, legacy: f64, tolerance: f64) -> Option<(f64, f64)> {
        let tail = self.term.mul(self.z)?.div(self.one_minus_z)?;
        let lower = self.sum.lo.lower();
        let upper = self.sum.add(tail)?.hi.upper();
        let tail = tail.hi.upper();
        if !lower.is_finite()
            || lower <= 0.
            || !upper.is_finite()
            || !tail.is_finite()
            || tail <= 0.
        {
            return None;
        }
        for center in [legacy, self.sum.lo.hi] {
            let error = up((center - lower).abs()).max(up((upper - center).abs()));
            let threshold = down(tolerance * lower).max(0.);
            if center.is_finite()
                && center > 0.
                && error <= threshold
                && supports_tail(tail, center, tolerance)
            {
                return Some((center, tail));
            }
        }
        None
    }
}

pub(super) fn supports_tail(bound: f64, value: f64, tolerance: f64) -> bool {
    bound.is_finite()
        && bound >= 0.
        && value.is_finite()
        && value > 0.
        && bound <= down(tolerance * value).max(0.)
}
