//! Proof that the effect of a past observation on AAA and AAdA forecasts decays.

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

// Derived here from the recursion in `mod.rs`; the module README writes out the
// derivation. With a = alpha, b = beta, g = gamma, p = phi (1 when undamped) and
// S_m(z) = 1 + z + ... + z^(m-1), the effect of a past observation on every
// forecast decays exactly when every root of
//
//     P(z) = S_m(z) [(z - 1 + a)(z - p) + p b z] + g (z - p)
//
// lies strictly inside the unit circle. This is used for strictly positive
// gains, which the fitter's transformation always produces. In descending
// powers P has the coefficients
//
//     [1, a + p b - p, V (m - 2 times), V + g - 1, p (1 - a - g)],
//     V = a (1 - p) + p b.
//
// One Schur-Cohn step replaces a monic polynomial Q of degree d with constant
// t, |t| < 1, by (Q(z) - t z^d Q(1/z)) / (z (1 - t^2)), again monic and of
// degree d - 1. Q has every root strictly inside the unit circle exactly when
// |t| < 1 and the reduced polynomial does. Applied to [1, u, v, ..., v, w, t]
// it gives
//
//     [1, (u - t w) / n, v / (1 + t), ..., v / (1 + t), (w - t u) / n],
//     n = 1 - t^2,
//
// so the repeated middle survives, its last copy becomes the new w, and m - 1
// steps reach a quadratic [1, u, t], whose roots are inside exactly when
// |t| < 1 and |u| < 1 + t. The work is O(m) with constant storage.
//
// Every quantity is a closed interval of binary64 numbers. Each operation
// rounds to nearest and then widens the lower end by one representable step
// down and the upper end by one step up, so the interval holds the exact value
// of the operation applied to any points of its operand intervals. A comparison
// counts only when it holds for the whole interval. An interval with an
// infinite or NaN end decides nothing. Anything left undecided counts as
// outside, so a point reported inside is proven inside. The monic form and the
// square in n keep the intervals narrow: each step divides by n instead of
// carrying a leading coefficient, which would multiply the relative width of
// every coefficient by about two per step.

#[derive(Clone, Copy, Debug)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }
    // Rounded ends, widened by one representable step each way.
    fn outward(lo: f64, hi: f64) -> Self {
        Self {
            lo: lo.next_down(),
            hi: hi.next_up(),
        }
    }
    fn add(self, o: Self) -> Self {
        Self::outward(self.lo + o.lo, self.hi + o.hi)
    }
    fn sub(self, o: Self) -> Self {
        Self::outward(self.lo - o.hi, self.hi - o.lo)
    }
    // Both operands have finite ends, so no product is NaN.
    fn mul(self, o: Self) -> Self {
        let (a, b, c, d) = (
            self.lo * o.lo,
            self.lo * o.hi,
            self.hi * o.lo,
            self.hi * o.hi,
        );
        Self::outward(a.min(b).min(c.min(d)), a.max(b).max(c.max(d)))
    }
    // The square. For an interval around zero its lower end is zero, unlike that
    // of the product of the interval with itself.
    fn square(self) -> Self {
        if self.lo >= 0. {
            Self::outward(self.lo * self.lo, self.hi * self.hi)
        } else if self.hi <= 0. {
            Self::outward(self.hi * self.hi, self.lo * self.lo)
        } else {
            Self {
                lo: 0.,
                hi: (self.lo * self.lo).max(self.hi * self.hi).next_up(),
            }
        }
    }
    // The quotient by an interval `o` whose lower end is positive.
    fn div_positive(self, o: Self) -> Self {
        Self::outward(
            self.lo / if self.lo >= 0. { o.hi } else { o.lo },
            self.hi / if self.hi >= 0. { o.lo } else { o.hi },
        )
    }
    // Every point of the interval is positive.
    fn positive(self) -> bool {
        self.lo > 0.
    }
    fn finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }
}

/// Whether every root of the AAA or AAdA polynomial P is proven to lie strictly
/// inside the unit circle, so that the effect of a past observation on every
/// forecast decays. `phi` is 1 for the undamped trend. Valid only for strictly
/// positive `alpha`, `beta` and `gamma`, `phi` in (0, 1] and `period >= 2`; any
/// other input, and any point the interval test cannot decide, returns false.
pub(super) fn decays(alpha: f64, beta: f64, gamma: f64, phi: f64, period: usize) -> bool {
    if !(alpha > 0. && beta > 0. && gamma > 0. && phi > 0. && phi <= 1.) || period < 2 {
        return false;
    }
    let one = Interval::point(1.);
    let (a, b, g, p) = (
        Interval::point(alpha),
        Interval::point(beta),
        Interval::point(gamma),
        Interval::point(phi),
    );
    let pb = p.mul(b);
    // Descending coefficients [1, u, v, ..., v, w, t] of P.
    let mut u = a.add(pb).sub(p);
    let mut v = a.mul(one.sub(p)).add(pb);
    let mut w = v.add(g).sub(one);
    let mut t = p.mul(one.sub(a).sub(g));
    // m - 1 steps from degree m + 1 to the quadratic [1, u, t].
    for step in 1..period {
        if !(u.finite() && v.finite() && w.finite() && t.finite()) {
            return false;
        }
        let above = one.add(t);
        if !one.sub(t).positive() || !above.positive() {
            return false;
        }
        let n = one.sub(t.square());
        if !n.positive() {
            return false;
        }
        (u, t) = (
            u.sub(t.mul(w)).div_positive(n),
            w.sub(t.mul(u)).div_positive(n),
        );
        if step + 1 < period {
            v = v.div_positive(above);
            w = v;
        }
    }
    if !(u.finite() && t.finite()) {
        return false;
    }
    let sum = one.add(t);
    one.sub(t).positive() && sum.positive() && sum.sub(u).positive() && sum.add(u).positive()
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/ets_interval_checks.rs"]
mod interval_checks;
