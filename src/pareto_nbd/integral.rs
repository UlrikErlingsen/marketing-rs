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

use super::Error;

// Positive Gauss-Legendre panels, with independent 8/16 point error estimates.
// Bound panel width before adaptive refinement so both rules resolve the
// transformed integrand. No absolute tolerance may discard a small integral.
const X16: [f64; 8] = [
    0.09501250983763744,
    0.2816035507792589,
    0.4580167776572274,
    0.6178762444026438,
    0.755404408355003,
    0.8656312023878318,
    0.9445750230732326,
    0.9894009349916499,
];
const W16: [f64; 8] = [
    0.1894506104550685,
    0.1826034150449236,
    0.16915651939500254,
    0.14959598881657673,
    0.12462897125553388,
    0.09515851168249278,
    0.06225352393864789,
    0.027152459411754096,
];
const X8: [f64; 4] = [
    0.1834346424956498,
    0.525532409916329,
    0.7966664774136267,
    0.9602898564975363,
];
const W8: [f64; 4] = [
    0.362683783378362,
    0.3137066458778873,
    0.22238103445337448,
    0.10122853629037626,
];
fn rule<const N: usize>(
    lo: f64,
    hi: f64,
    x: &[f64; N],
    w: &[f64; N],
    f: &impl Fn(f64) -> f64,
) -> f64 {
    let half = (hi - lo) / 2.;
    let mid = lo + half;
    half * x
        .iter()
        .zip(w)
        .map(|(x, w)| w * (f(mid - half * x) + f(mid + half * x)))
        .sum::<f64>()
}
fn panel(
    lo: f64,
    hi: f64,
    f: &impl Fn(f64) -> f64,
    depth: u32,
    budget: &mut usize,
) -> Result<f64, Error> {
    if *budget == 0 {
        return Err(crate::Error::work_limit("quadrature work budget exhausted"));
    }
    *budget -= 1;
    let fine = rule(lo, hi, &X16, &W16, f);
    let coarse = rule(lo, hi, &X8, &W8, f);
    if !fine.is_finite() || fine < 0. || !coarse.is_finite() {
        return Err(crate::Error::precision("quadrature arithmetic unsupported"));
    }
    if (fine - coarse).abs() <= 2e-12 * fine {
        return Ok(fine);
    }
    if depth == 0 {
        return Err(crate::Error::precision(
            "quadrature accuracy budget exhausted",
        ));
    }
    let mid = lo + (hi - lo) / 2.;
    Ok(panel(lo, mid, f, depth - 1, budget)? + panel(mid, hi, f, depth - 1, budget)?)
}
pub(super) fn integrate(end: f64, f: impl Fn(f64) -> f64) -> Result<f64, Error> {
    integrate_with_budget(end, f, 4096)
}
fn integrate_with_budget(
    end: f64,
    f: impl Fn(f64) -> f64,
    mut budget: usize,
) -> Result<f64, Error> {
    if !end.is_finite() || end <= 0. || end > 700. {
        return Err(crate::Error::out_of_range(
            "quadrature interval exceeds supported range",
        ));
    }
    let panels = end.ceil() as usize;
    let mut sum = 0.;
    for i in 0..panels {
        sum += panel(
            end * i as f64 / panels as f64,
            end * (i + 1) as f64 / panels as f64,
            &f,
            12,
            &mut budget,
        )?;
    }
    if !sum.is_finite() || sum <= 0. {
        return Err(crate::Error::out_of_range(
            "quadrature result exceeds supported range",
        ));
    }
    Ok(sum)
}
#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/pareto_nbd_integral.rs"]
mod tests;
