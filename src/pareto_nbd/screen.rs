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

//! Shared Newton screen and wall test for the continuous-time Pareto/NBD fit in
//! `z = (ln r, ln alpha, ln s, ln beta)`.

use crate::fit_screen;
pub(crate) use crate::fit_screen::{Derivatives, Screen};

/// Search box for the scaled log parameters `z = (ln r, ln(alpha/scale), ln s, ln(beta/scale))`.
///
/// Widened downward from `-9.0` to `-16.0` so short-session (minutes-apart) histories with small
/// `alpha / max_T` (down to `~1.1e-7`) stay inside the box, and capped above at `8.5`
/// (`exp(8.5) ≈ 4,915`, ensuring `r + s < 9,830 < 10,000` at every interior point) while extreme
/// shapes (`r -> infinity` or `s -> infinity`) are handled analytically by the five limit models.
pub(crate) const SEARCH_BOX: (f64, f64) = (-16.0, 8.5);

/// Wall margin in log coordinates for [`fit_screen::on_a_wall`] and [`crate::Bound::of`].
pub(crate) const WALL_MARGIN: f64 = 1e-3;

/// Predicted quadratic gain tolerance `g' (-H)^-1 g / 2 <= tau` for [`fit_screen::newton`].
pub(crate) const NEWTON_TAU: f64 = 1e-10;

/// Run the shared Newton screen on `free` coordinates of `z` inside [`SEARCH_BOX`].
pub(crate) fn newton(z: [f64; 4], d: &Derivatives<4>, free: &[usize]) -> Screen {
    fit_screen::newton(z, d, free, SEARCH_BOX, NEWTON_TAU)
}

/// Run the shared wall test on `z` with [`SEARCH_BOX`], [`WALL_MARGIN`], and [`NEWTON_TAU`].
pub(crate) fn on_a_wall(z: [f64; 4], d: &Derivatives<4>) -> bool {
    fit_screen::on_a_wall(z, d, SEARCH_BOX, WALL_MARGIN, NEWTON_TAU)
}
