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

// Derived here for n periods from Fader and Hardie (2007) (May 2006 working paper, equations (5), (6), (8),
// and seven-period (B3)): reorder the cohort likelihood into conditional churn and retention losses.
// Each positive coefficient multiplies log1p(other_shape / own_shape).
pub(super) const MAX_PERIODS: usize = 10_000;
const RELATIVE_RESOLUTION: f64 = 2e-14;

fn loss(own: f64, other: f64) -> Option<(f64, f64)> {
    let ratio = other / own;
    let value = if ratio < f64::MIN_POSITIVE {
        if ratio == 0. {
            // Bound a positive loss lost by division underflow. The total must
            // resolve this bound before the likelihood is returned.
            return Some((0., f64::from_bits(1)));
        }
        if f64::from_bits(1) / ratio > RELATIVE_RESOLUTION {
            // A positive subnormal ratio q below 2^-1074 / RELATIVE_RESOLUTION.
            // Division rounds the exact x = other / own to q with
            // |x - q| <= 2^-1075, the half spacing of subnormal numbers, and
            // the exact loss log1p(x) lies in [x - x^2 / 2, x]. So
            // |log1p(x) - q| <= 2^-1075 + x^2 / 2, with x < 2^-1021. A count of
            // one multiplies exactly; a larger count c adds at most one more
            // rounding of 2^-1075 to c * (2^-1075 + x^2 / 2), which is below
            // c * 2^-1074. Keep q and add one subnormal unit per count to the
            // omitted bound, as for a zero ratio; the total must resolve it.
            return Some((ratio, f64::from_bits(1)));
        }
        ratio.ln_1p()
    } else if ratio.is_infinite() {
        // The omitted log1p(own / other) is below one binary64 ulp here.
        other.ln() - own.ln()
    } else {
        ratio.ln_1p()
    };
    (value.is_finite() && value > 0.).then_some((value, 0.))
}

pub(super) fn stable(alpha: f64, beta: f64, survivors: &[u64]) -> Option<f64> {
    let (mut total, mut correction, mut omitted_bound) = (0., 0., 0.);
    for t in 1..survivors.len() {
        let other = beta + (t - 1) as f64;
        let churned = survivors[t - 1] - survivors[t];
        for (count, own, opposite) in [(churned, alpha, other), (survivors[t], other, alpha)] {
            if count == 0 {
                continue;
            }
            let (value, bound) = loss(own, opposite)?;
            omitted_bound += count as f64 * bound;
            let term = count as f64 * value;
            if !term.is_finite() || term < 0. {
                return None;
            }
            let adjusted = term - correction;
            let updated = total + adjusted;
            correction = (updated - total) - adjusted;
            total = updated;
        }
    }
    (total.is_finite() && total > 0. && omitted_bound <= RELATIVE_RESOLUTION * total)
        .then_some(-total)
}
