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

//! The exact score and Hessian of the BG/BB mean log likelihood in the log parameters, and the Newton screen and the
//! wall test of [`crate::fit_screen`] on BG/BB's search box and wall margin. "The status of a fit" in the module
//! documentation of [`crate::bgbb`] states the four status rules and their order.

use super::limits::{Family, Kernel};
use super::{SEARCH_BOX, WALL_MARGIN};
use crate::fit_screen;
pub(crate) use crate::fit_screen::Screen;

/// The score and the Hessian of the weighted mean log likelihood in `(ln alpha, ln beta, ln gamma, ln delta)`.
pub(crate) type Derivatives = fit_screen::Derivatives<4>;

/// The exact score and Hessian of the weighted mean log likelihood over the counted pooled histories at
/// `z = (ln alpha, ln beta, ln gamma, ln delta)`.
pub(crate) fn derivatives(
    kernel: &mut Kernel<'_>,
    z: [f64; 4],
) -> Result<Derivatives, crate::Error> {
    Ok(match kernel.eval(Family::FULL, z)? {
        Some((_, score, hessian)) => Derivatives { score, hessian },
        None => Derivatives {
            score: [f64::NAN; 4],
            hessian: [[f64::NAN; 4]; 4],
        },
    })
}

/// The Newton screen of [`fit_screen::newton`] on the coordinates `free` of `z`, in [`SEARCH_BOX`].
pub(crate) fn newton(z: [f64; 4], d: &Derivatives, free: &[usize], tau: f64) -> Screen {
    fit_screen::newton(z, d, free, SEARCH_BOX, tau)
}

/// The wall test of [`fit_screen::on_a_wall`] with the walls of [`SEARCH_BOX`] and the margin [`WALL_MARGIN`].
pub(crate) fn on_a_wall(z: [f64; 4], d: &Derivatives, tau: f64) -> bool {
    fit_screen::on_a_wall(z, d, SEARCH_BOX, WALL_MARGIN, tau)
}
