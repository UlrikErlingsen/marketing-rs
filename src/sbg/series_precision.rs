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

// Directed enclosing operations use the adjacent f64 around a rounded result.
// Zero and subnormal rounding are included. Nonfinite enclosures cannot certify.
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
#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}
impl Interval {
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }
    fn add(self, other: Self) -> Self {
        if other.hi == 0. {
            return self;
        }
        if self.hi == 0. {
            return other;
        }
        Self {
            lo: down(self.lo + other.lo).max(0.),
            hi: up(self.hi + other.hi),
        }
    }
    fn mul(self, other: Self) -> Self {
        if self.hi == 0. || other.hi == 0. {
            return Self::point(0.);
        }
        Self {
            lo: down(self.lo * other.lo).max(0.),
            hi: up(self.hi * other.hi),
        }
    }
    fn div(self, other: Self) -> Self {
        if other.lo == 1. && other.hi == 1. {
            return self;
        }
        if other.lo <= 0. {
            return Self {
                lo: 0.,
                hi: f64::INFINITY,
            };
        }
        Self {
            lo: down(self.lo / other.hi).max(0.),
            hi: up(self.hi / other.lo),
        }
    }
    fn finite(self) -> bool {
        self.lo >= 0. && self.lo.is_finite() && self.hi.is_finite() && self.hi >= self.lo
    }
}
// TwoSum recovers the exact rounding residual of each positive finite addition.
// Directed accumulation of those signed residuals encloses the exact sum of
// the supplied endpoints without a linear accumulation of main-sum ulps.
struct EndpointSum {
    sum: f64,
    residual_lo: f64,
    residual_hi: f64,
}
impl EndpointSum {
    fn new(value: f64) -> Self {
        Self {
            sum: value,
            residual_lo: 0.,
            residual_hi: 0.,
        }
    }
    fn add(&mut self, value: f64) {
        let sum = self.sum + value;
        let virtual_value = sum - self.sum;
        let residual = (self.sum - (sum - virtual_value)) + (value - virtual_value);
        if residual != 0. {
            self.residual_lo = down(self.residual_lo + residual);
            self.residual_hi = up(self.residual_hi + residual);
        }
        self.sum = sum;
    }
    fn lower(&self) -> f64 {
        if self.residual_lo == 0. {
            self.sum
        } else {
            down(self.sum + self.residual_lo).max(0.)
        }
    }
    fn upper(&self) -> f64 {
        if self.residual_hi == 0. {
            self.sum
        } else {
            up(self.sum + self.residual_hi)
        }
    }
}
fn certifies(value: f64, lower: f64, upper: f64, tolerance: f64) -> bool {
    if !value.is_finite() || value <= 0. || !lower.is_finite() || lower <= 0. || !upper.is_finite()
    {
        return false;
    }
    if value == lower && value == upper {
        return true;
    }
    let error = up((value - lower).abs()).max(up((upper - value).abs()));
    // The rounded-down threshold cannot approve a rounded-up tiny product.
    let threshold = down(tolerance * lower).max(0.);
    error <= threshold
}
pub(super) fn closed_form(
    alpha: f64,
    beta: f64,
    renewal: Option<u32>,
    value: f64,
    tolerance: f64,
) -> bool {
    let denominator = if alpha <= 2. {
        // Sterbenz subtraction is exact for 1 < alpha <= 2.
        Interval::point(alpha - 1.)
    } else {
        Interval {
            lo: down(alpha - 1.).max(0.),
            hi: up(alpha - 1.),
        }
    };
    let numerator = renewal.map_or(denominator.add(Interval::point(beta)), |n| {
        Interval::point(beta).add(Interval::point(f64::from(n - 1)))
    });
    let truth = numerator.div(denominator);
    truth.finite() && certifies(value, truth.lo, truth.hi, tolerance)
}
pub(super) struct SeriesCertificate {
    alpha: f64,
    beta: f64,
    offset: u64,
    z: Interval,
    term: Interval,
    lower: EndpointSum,
    upper: EndpointSum,
}
impl SeriesCertificate {
    pub(super) fn new(alpha: f64, beta: f64, discount: f64, renewal: Option<u32>) -> Option<Self> {
        let z = Interval::point(1.).div(Interval::point(1.).add(Interval::point(discount)));
        let offset = renewal.map_or(0, u64::from);
        let term = renewal.map_or(Interval::point(1.), |n| {
            let numerator = Interval::point(beta).add(Interval::point(f64::from(n - 1)));
            numerator.div(Interval::point(alpha).add(numerator))
        });
        if !z.finite() || z.hi >= 1. || !term.finite() {
            return None;
        }
        Some(Self {
            alpha,
            beta,
            offset,
            z,
            term,
            lower: EndpointSum::new(term.lo),
            upper: EndpointSum::new(term.hi),
        })
    }
    pub(super) fn bound(&self, value: f64, tolerance: f64) -> Option<f64> {
        let denominator = down(1. - self.z.hi);
        if denominator <= 0. {
            return None;
        }
        let tail = up(up(self.term.hi * self.z.hi) / denominator);
        let lower = self.lower.lower();
        let upper = up(self.upper.upper() + tail);
        if tail.is_finite() && certifies(value, lower, upper, tolerance) {
            Some(tail)
        } else {
            None
        }
    }
    pub(super) fn advance(&mut self, terms: u32) -> bool {
        // This integer offset is at most u32::MAX+1_000_000 and is exact in f64.
        let offset = (self.offset + u64::from(terms) - 1) as f64;
        let numerator = Interval::point(self.beta).add(Interval::point(offset));
        let denominator = Interval::point(self.alpha).add(numerator);
        self.term = self.term.mul(numerator.div(denominator)).mul(self.z);
        if !self.term.finite() {
            return false;
        }
        self.lower.add(self.term.lo);
        self.upper.add(self.term.hi);
        self.lower.lower().is_finite() && self.upper.upper().is_finite()
    }
}
