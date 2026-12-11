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

//! The nine limit models of the BG/NBD fit: their likelihoods, their fits and the one the fit keeps.
//!
//! A history's likelihood is `G(x, T) M(0, x) + [x > 0] G(x, tx) M(1, x - 1)`, with `G(x, t)` the mean of
//! `lambda^x e^(-lambda t)` over the purchase rates `lambda` and `M(i, j)` the mean of `p^i (1 - p)^j` over the
//! dropout probabilities `p` (derived in "The limit models" of the module documentation of [`crate::bgnbd`]). A
//! limit model replaces the gamma law of `lambda` by one common rate, or the beta law of `p` by a simpler law, or
//! both. Each kernel here forms `ln G` and `ln M` of its laws and adds the two branches in logarithms.

use super::{History, SEARCH_BOX, logadd};
use crate::ModelLimit;
use crate::optimizer;
use statrs::function::gamma::ln_gamma;

/// The law of the purchase rates of active customers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Purchase {
    /// Gamma with shape `r` and rate `alpha`, as in the full model.
    Gamma,
    /// One rate for every customer: the limit `r -> infinity` with `r / alpha` fixed.
    Common,
}

/// The law of the dropout probabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Loss {
    /// Beta with shapes `a` and `b`, as in the full model.
    Beta,
    /// One probability `m` for every customer: `a + b -> infinity` with `a / (a + b) = m`.
    Common,
    /// A share `m` of customers with `p = 1` and the rest with `p = 0`: `a + b -> 0` with `a / (a + b) = m`.
    Polarized,
    /// `p = 0` for every customer: `a -> 0` with `b` fixed.
    Never,
    /// `p = 1` for every customer: `b -> 0` with `a` fixed.
    Immediate,
}

/// A model of the family: a purchase law and a dropout law. The full model is `(Gamma, Beta)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Family {
    pub(crate) purchase: Purchase,
    pub(crate) loss: Loss,
}

/// The full model, evaluated by [`Kernel`] at the search's point for the comparison with the limit models.
pub(crate) const FULL: Family = Family {
    purchase: Purchase::Gamma,
    loss: Loss::Beta,
};

/// The nine limit models, in the order in which a tie between two of them keeps the earlier.
pub(crate) const FAMILIES: [Family; 9] = [
    Family {
        purchase: Purchase::Gamma,
        loss: Loss::Never,
    },
    Family {
        purchase: Purchase::Gamma,
        loss: Loss::Common,
    },
    Family {
        purchase: Purchase::Gamma,
        loss: Loss::Polarized,
    },
    Family {
        purchase: Purchase::Gamma,
        loss: Loss::Immediate,
    },
    Family {
        purchase: Purchase::Common,
        loss: Loss::Beta,
    },
    Family {
        purchase: Purchase::Common,
        loss: Loss::Never,
    },
    Family {
        purchase: Purchase::Common,
        loss: Loss::Common,
    },
    Family {
        purchase: Purchase::Common,
        loss: Loss::Polarized,
    },
    Family {
        purchase: Purchase::Common,
        loss: Loss::Immediate,
    },
];

impl Family {
    /// The number of free coordinates of the model.
    pub(crate) fn dimension(self) -> usize {
        let purchase = match self.purchase {
            Purchase::Gamma => 2,
            Purchase::Common => 1,
        };
        let loss = match self.loss {
            Loss::Beta => 2,
            Loss::Common | Loss::Polarized => 1,
            Loss::Never | Loss::Immediate => 0,
        };
        purchase + loss
    }

    /// The limit that a fit keeping this model names: the dropout limit when the dropout law is not beta (two limits
    /// at once name the dropout one), otherwise the common purchase rate.
    pub(crate) fn limit(self) -> ModelLimit {
        match self.loss {
            Loss::Never => ModelLimit::NoDropout,
            Loss::Common => ModelLimit::CommonDropout,
            Loss::Polarized => ModelLimit::PolarizedDropout,
            Loss::Immediate => ModelLimit::ImmediateDropout,
            Loss::Beta => ModelLimit::CommonPurchaseRate,
        }
    }

    /// Whether the counted histories have a positive likelihood under some point of the model. Only immediate
    /// dropout rules data out: a customer who leaves at the first chance makes at most one repeat purchase, so a
    /// counted history with `x >= 2` has probability zero (derived in the module documentation of
    /// [`crate::bgnbd`]). Every other model gives every history a positive likelihood at every point.
    pub(crate) fn possible(self, histories: &[History], relative: &[f64]) -> bool {
        self.loss != Loss::Immediate
            || !histories
                .iter()
                .zip(relative)
                .any(|(h, w)| *w > 0. && h.repeat_purchases >= 2)
    }
}

/// `-ln(1 + e^l)`, the logarithm of `1 - m` for the log odds `l` of `m`, without overflow.
fn log_complement(l: f64) -> f64 {
    -(l.max(0.) + (-l.abs()).exp().ln_1p())
}

/// The coordinate of the search for a log rate or a log odds, which may run over `[-28, 28]`: `(v + 4) / 2` maps that
/// range onto the search box `[-12, 16]`.
fn to_box(v: f64) -> f64 {
    ((v + 4.) / 2.).clamp(SEARCH_BOX.0, SEARCH_BOX.1)
}

/// The inverse of [`to_box`].
fn from_box(y: f64) -> f64 {
    2. * y - 4.
}

/// A point of a model of the family, on the times of the search that the fit kept.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Point {
    pub(crate) family: Family,
    /// `ln r` and `ln alpha` for gamma rates; the log rate and nothing for a common rate.
    pub(crate) rates: [f64; 2],
    /// `ln a` and `ln b` for beta dropout; the log odds of `m` and nothing for a common or polarized probability.
    pub(crate) loss: [f64; 2],
}

impl Point {
    /// The point of the model at the coordinates `y` of its search: `ln r`, `ln alpha`, `ln a` and `ln b` as they are;
    /// a log rate or a log odds through [`from_box`].
    pub(crate) fn at(family: Family, y: &[f64]) -> Self {
        let mut rest = y.iter().copied();
        let mut take = || rest.next().unwrap_or(f64::NAN);
        let rates = match family.purchase {
            Purchase::Gamma => [take(), take()],
            Purchase::Common => [from_box(take()), f64::NAN],
        };
        let loss = match family.loss {
            Loss::Beta => [take(), take()],
            Loss::Common | Loss::Polarized => [from_box(take()), f64::NAN],
            Loss::Never | Loss::Immediate => [f64::NAN; 2],
        };
        Self {
            family,
            rates,
            loss,
        }
    }

    /// The coordinates of the search for this model that correspond to a point `z = (ln r, ln alpha, ln a, ln b)` of
    /// the full model: `ln r` and `ln alpha`, or the log rate `ln r - ln alpha`; `ln a` and `ln b`, or the log odds
    /// `ln a - ln b` of `a / (a + b)`. Each is clamped into the search box.
    pub(crate) fn project(family: Family, z: [f64; 4]) -> Vec<f64> {
        let clamp = |v: f64| v.clamp(SEARCH_BOX.0, SEARCH_BOX.1);
        let mut y = match family.purchase {
            Purchase::Gamma => vec![clamp(z[0]), clamp(z[1])],
            Purchase::Common => vec![to_box(z[0] - z[1])],
        };
        match family.loss {
            Loss::Beta => y.extend([clamp(z[2]), clamp(z[3])]),
            Loss::Common | Loss::Polarized => y.push(to_box(z[2] - z[3])),
            Loss::Never | Loss::Immediate => {}
        }
        y
    }
}

impl Family {
    /// Whether `self` is a limit of `outer` other than `outer` itself: each law is the same or one of its limits
    /// ("The limit models" in the module documentation of [`crate::bgnbd`]). One common rate is the limit of gamma
    /// rates; no dropout and immediate dropout are limits of every other dropout law (a polarized or common
    /// probability toward 0 or 1, beta shapes with `a` or `b` toward 0); a common and a polarized probability are
    /// limits of beta dropout.
    pub(crate) fn nested_in(self, outer: Family) -> bool {
        let purchase = self.purchase == outer.purchase
            || (self.purchase == Purchase::Common && outer.purchase == Purchase::Gamma);
        let loss = self.loss == outer.loss
            || match outer.loss {
                Loss::Beta => self.loss != Loss::Beta,
                Loss::Common | Loss::Polarized => {
                    matches!(self.loss, Loss::Never | Loss::Immediate)
                }
                Loss::Never | Loss::Immediate => false,
            };
        purchase && loss && self != outer
    }
}

/// The caches of [`Kernel`] run up to this repeat count, as those of the fit's objective; beyond it the sums are
/// differences of `ln Gamma`.
const CACHED: usize = 512;

/// The mean log likelihood of the counted histories under a model of the family, over the relative weights.
pub(crate) struct Kernel<'a> {
    histories: &'a [History],
    relative: &'a [f64],
    total: f64,
    max_x: usize,
    rising: Vec<f64>,
    beta: Vec<f64>,
}

impl<'a> Kernel<'a> {
    /// The kernel of the histories, as they are passed (with their times divided by a scale or not), with their
    /// relative weights and the total of those weights.
    pub(crate) fn new(histories: &'a [History], relative: &'a [f64], total: f64) -> Self {
        let max_x = histories
            .iter()
            .zip(relative)
            .filter(|(_, w)| **w > 0.)
            .map(|(h, _)| h.repeat_purchases as usize)
            .max()
            .unwrap_or(0)
            .min(CACHED);
        Self {
            histories,
            relative,
            total,
            max_x,
            rising: vec![0.; max_x + 1],
            beta: vec![0.; max_x + 1],
        }
    }

    /// The weighted mean log likelihood at `p`. Minus infinity when a counted history has probability zero, and not
    /// finite when the likelihood cannot be calculated.
    pub(crate) fn mean(&mut self, p: Point) -> f64 {
        let (r, alpha) = (p.rates[0].exp(), p.rates[1].exp());
        let (a, b) = (p.loss[0].exp(), p.loss[1].exp());
        if p.family.purchase == Purchase::Gamma {
            for k in 1..=self.max_x {
                self.rising[k] = self.rising[k - 1] + (r + (k - 1) as f64).ln();
            }
        }
        if p.family.loss == Loss::Beta {
            for k in 1..=self.max_x {
                let j = (k - 1) as f64;
                self.beta[k] = self.beta[k - 1] + (b + j).ln() - (a + b + j).ln();
            }
        }
        let mut sum = 0.;
        for (&h, &w) in self.histories.iter().zip(self.relative) {
            if w > 0. {
                sum += w * self.row(p, h, (r, alpha), (a, b));
            }
        }
        sum / self.total
    }

    /// `ln G(x, t)` for the purchase law of `p`.
    fn purchase(&self, p: Point, x: u32, t: f64, (r, alpha): (f64, f64)) -> f64 {
        let xf = f64::from(x);
        match p.family.purchase {
            Purchase::Gamma => {
                let rising = if (x as usize) <= self.max_x {
                    self.rising[x as usize]
                } else {
                    ln_gamma(r + xf) - ln_gamma(r)
                };
                // r ln alpha - (r + x) ln(alpha + t) = -r ln(1 + t / alpha) - x ln(alpha + t).
                let ratio = t / alpha;
                let log_ratio = if ratio.is_finite() {
                    ratio.ln_1p()
                } else {
                    (alpha + t).ln() - p.rates[1]
                };
                let tail = if x == 0 { 0. } else { xf * (alpha + t).ln() };
                rising - r * log_ratio - tail
            }
            Purchase::Common => {
                let rate = p.rates[0];
                let front = if x == 0 { 0. } else { xf * rate };
                front - rate.exp() * t
            }
        }
    }

    /// `ln M(0, x)` and `ln M(1, x - 1)` for the dropout law of `p`; the second is minus infinity for `x = 0`.
    fn loss(&self, p: Point, x: u32, (a, b): (f64, f64)) -> (f64, f64) {
        let xf = f64::from(x);
        let none = f64::NEG_INFINITY;
        match p.family.loss {
            Loss::Beta => {
                let sum = if (x as usize) <= self.max_x {
                    self.beta[x as usize]
                } else {
                    ln_gamma(b + xf) - ln_gamma(b) - ln_gamma(a + b + xf) + ln_gamma(a + b)
                };
                // `b + (x - 1)`: `x - 1` is exact, and adding it to `b` rounds once, also when `b` is small.
                let second = if x == 0 {
                    none
                } else {
                    p.loss[0] - (b + (xf - 1.)).ln() + sum
                };
                (sum, second)
            }
            Loss::Common => {
                let l = p.loss[0];
                let (stay, leave) = (log_complement(l), log_complement(-l));
                if x == 0 {
                    (0., none)
                } else {
                    (xf * stay, leave + (xf - 1.) * stay)
                }
            }
            Loss::Polarized => {
                let l = p.loss[0];
                let (stay, leave) = (log_complement(l), log_complement(-l));
                match x {
                    0 => (0., none),
                    1 => (stay, leave),
                    _ => (stay, none),
                }
            }
            Loss::Never => (0., none),
            Loss::Immediate => match x {
                0 => (0., none),
                1 => (none, 0.),
                _ => (none, none),
            },
        }
    }

    /// The log likelihood of one history at `p`.
    fn row(&self, p: Point, h: History, rates: (f64, f64), shapes: (f64, f64)) -> f64 {
        let (m0, m1) = self.loss(p, h.repeat_purchases, shapes);
        let first = if m0 == f64::NEG_INFINITY {
            m0
        } else {
            self.purchase(p, h.repeat_purchases, h.observed_age, rates) + m0
        };
        let second = if m1 == f64::NEG_INFINITY {
            m1
        } else {
            self.purchase(p, h.repeat_purchases, h.last_repeat_age, rates) + m1
        };
        if first == f64::NEG_INFINITY && second == f64::NEG_INFINITY {
            f64::NEG_INFINITY
        } else {
            logadd(first, second)
        }
    }
}

/// The fit of one limit model: its point and its weighted mean negative log likelihood, the cost its search ends with.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LimitSearch {
    pub(crate) point: Point,
    pub(crate) cost: f64,
}

/// The search of one model, with `N` free coordinates, from the given starts.
fn search<const N: usize>(family: Family, kernel: &mut Kernel, starts: &[Vec<f64>]) -> LimitSearch {
    let starts: Vec<[f64; N]> = starts
        .iter()
        .map(|s| std::array::from_fn(|i| s[i]))
        .collect();
    let (solution, _) = optimizer::minimize_counted(&starts, SEARCH_BOX, |y: [f64; N]| {
        -kernel.mean(Point::at(family, &y))
    });
    LimitSearch {
        point: Point::at(family, &solution.x),
        cost: solution.cost,
    }
}

/// Fits one model of the family by the crate's optimiser, from the projections ([`Point::project`]) of the given
/// points of the full model, in the box of [`SEARCH_BOX`] in each coordinate of the search.
pub(crate) fn fit_family(family: Family, kernel: &mut Kernel, from: &[[f64; 4]]) -> LimitSearch {
    let starts: Vec<Vec<f64>> = from.iter().map(|&z| Point::project(family, z)).collect();
    match family.dimension() {
        1 => search::<1>(family, kernel, &starts),
        2 => search::<2>(family, kernel, &starts),
        _ => search::<3>(family, kernel, &starts),
    }
}
