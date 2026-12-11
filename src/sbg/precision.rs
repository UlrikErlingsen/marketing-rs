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

pub(super) const PROBABILITY_TOLERANCE: f64 = 2e-12;

// For subnormal value k*delta, a rounding cell has worst-case relative error
// 1/(2*k-1). This is a conservative resolution certificate, not a proof of
// every preceding arithmetic operation. Normal-range behavior is unchanged.
pub(super) fn supports_positive(value: f64, tolerance: f64) -> bool {
    if !value.is_finite() || value <= 0. {
        return false;
    }
    if value >= f64::MIN_POSITIVE {
        return true;
    }
    let units = value.to_bits() as f64;
    let relative_rounding_bound = 1. / (2. * units - 1.);
    relative_rounding_bound <= tolerance * (1. - 4. * f64::EPSILON)
}
