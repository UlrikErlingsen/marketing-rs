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

//! The 15 limit models of the BG/BB fit on identified data, their exact log-likelihood and derivative kernel, their
//! bounded trust-region Newton search, and the primary multi-start Newton search of the full model.
//!
//! A history's likelihood is `M_P(x, n - x) M_Q(0, n) + sum_{j = tx}^{n - 1} M_P(x, j - x) M_Q(1, j)`, where
//! `M_P(i, k) = E[p^i (1 - p)^k]` over the active purchase probability `p` and `M_Q(i, k) = E[q^i (1 - q)^k]` over
//! the dropout probability `q` (Fader, Hardie and Shang 2010, equation 5). Each limit model replaces the beta law of
//! `p`, the beta law of `q`, or both by a boundary law (common probability, polarized between 0 and 1, certain
//! purchase `p = 1`, or no dropout `q = 0`). The two laws `p = 0` and `q = 1` give every history with `x >= 1`
//! probability zero and are possible only when no counted history has a purchase, which the fit reports as
//! [`crate::FitStatus::NotIdentified`].

use super::{KEEP_MARGIN, Parameters, SEARCH_BOX, STEP_COST, WorkBudget, ln_beta};
use crate::ModelLimit;
use crate::parallel;

/// Log-odds box for common and polarized probabilities: covers probabilities from `~6.9e-13` to `1 - 6.9e-13`
/// without cancellation in `ln p` or `ln(1 - p)`.
pub(crate) const LOGIT_BOX: (f64, f64) = (-28., 28.);

/// Maximum prefix-table length for beta moment sums. Histories with `n > CACHED` use the O(1) `ln_beta` and
/// Euler-Maclaurin fallback so compact extreme histories (`n = u32::MAX, tx = u32::MAX`) allocate bounded memory.
const CACHED: usize = 1024;

/// The law of the active purchase probability `p` in a [`LimitModel`].
///
/// The enum is `#[non_exhaustive]`: a `match` on it needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum Purchase {
    /// Beta-distributed active purchase probability with shapes `alpha` and `beta`, as in the full model.
    Beta {
        /// First beta shape for active purchase probability.
        alpha: f64,
        /// Second beta shape for active purchase probability.
        beta: f64,
    },
    /// One active purchase probability `p` in `(0, 1)` for every customer: the limit as `alpha + beta` grows
    /// without bound with `alpha / (alpha + beta) = p`.
    Common {
        /// The common active purchase probability.
        p: f64,
    },
    /// A share of active customers buys at every opportunity (`p = 1`) and the rest at none (`p = 0`): the limit as
    /// `alpha + beta` goes to zero with `alpha / (alpha + beta)` equal to the share.
    Polarized {
        /// The share of customers with `p = 1`.
        share: f64,
    },
    /// Every active customer buys at every opportunity (`p = 1`): the limit as `beta` goes to zero with `alpha`
    /// fixed.
    Certain,
}

/// The law of the dropout probability `q` in a [`LimitModel`].
///
/// The enum is `#[non_exhaustive]`: a `match` on it needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum Dropout {
    /// Beta-distributed dropout probability with shapes `gamma` and `delta`, as in the full model.
    Beta {
        /// First shape of the beta dropout-probability distribution.
        gamma: f64,
        /// Second shape of the beta dropout-probability distribution.
        delta: f64,
    },
    /// One dropout probability `q` in `(0, 1)` before each opportunity for every customer: the limit as
    /// `gamma + delta` grows without bound with `gamma / (gamma + delta) = q`.
    Common {
        /// The common dropout probability.
        q: f64,
    },
    /// A share of customers drops out before the first opportunity (`q = 1`) and the rest never (`q = 0`): the
    /// limit as `gamma + delta` goes to zero with `gamma / (gamma + delta)` equal to the share.
    Polarized {
        /// The share of customers with `q = 1`.
        share: f64,
    },
    /// No customer drops out (`q = 0`): the limit as `gamma` goes to zero with `delta` fixed.
    Never,
}

/// A limit model of BG/BB that a fit keeps because its likelihood is higher than that of the search's point, with
/// its own fitted parameters. "The limit models" in the module documentation defines the 15 models on identified
/// data.
///
/// The struct is `#[non_exhaustive]`: it cannot be built outside this crate.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LimitModel {
    /// The law of the active purchase probability.
    pub purchase: Purchase,
    /// The law of the dropout probability.
    pub dropout: Dropout,
}

impl LimitModel {
    /// The limit that [`Fit::status`](super::Fit::status) names for this model: its dropout limit when the dropout
    /// law is not beta (also when the purchase law is a limit as well), and otherwise its purchase limit.
    pub fn limit(&self) -> ModelLimit {
        match self.dropout {
            Dropout::Never => ModelLimit::NoDropout,
            Dropout::Common { .. } => ModelLimit::CommonDropout,
            Dropout::Polarized { .. } => ModelLimit::PolarizedDropout,
            Dropout::Beta { .. } => match self.purchase {
                Purchase::Common { .. } => ModelLimit::CommonPurchaseRate,
                Purchase::Polarized { .. } => ModelLimit::PolarizedPurchase,
                Purchase::Certain => ModelLimit::CertainPurchase,
                Purchase::Beta { .. } => ModelLimit::CommonPurchaseRate,
            },
        }
    }
}

/// One side's mixing law on `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SideLaw {
    Beta,
    Common,
    Polarized,
    Zero,
    One,
}

impl SideLaw {
    pub(crate) fn dimension(self) -> usize {
        match self {
            Self::Beta => 2,
            Self::Common | Self::Polarized => 1,
            Self::Zero | Self::One => 0,
        }
    }
    /// Whether `self` is a limit of `outer` (or equal to `outer`).
    fn nested_or_eq(self, outer: Self) -> bool {
        self == outer
            || match outer {
                Self::Beta => true,
                Self::Common | Self::Polarized => matches!(self, Self::Zero | Self::One),
                Self::Zero | Self::One => false,
            }
    }
}

/// A model of the BG/BB family: a purchase law and a dropout law.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Family {
    pub(crate) purchase: SideLaw,
    pub(crate) dropout: SideLaw,
}

impl Family {
    /// The full four-parameter BG/BB model `(Beta, Beta)`.
    pub(crate) const FULL: Self = Self {
        purchase: SideLaw::Beta,
        dropout: SideLaw::Beta,
    };

    /// The number of free coordinates of this model (0 to 4).
    pub(crate) fn dimension(self) -> usize {
        self.purchase.dimension() + self.dropout.dimension()
    }

    /// Whether `self` is strictly nested in `outer` (every side of `self` is equal to or a limit of the
    /// corresponding side of `outer`, and `self != outer`).
    pub(crate) fn nested_in(self, outer: Self) -> bool {
        self != outer
            && self.purchase.nested_or_eq(outer.purchase)
            && self.dropout.nested_or_eq(outer.dropout)
    }

    /// The [`ModelLimit`] reported by [`Fit::status`](super::Fit::status) when this limit model is kept.
    pub(crate) fn limit(self) -> ModelLimit {
        match self.dropout {
            SideLaw::Zero => ModelLimit::NoDropout,
            SideLaw::Common => ModelLimit::CommonDropout,
            SideLaw::Polarized => ModelLimit::PolarizedDropout,
            SideLaw::One => ModelLimit::ImmediateDropout,
            SideLaw::Beta => match self.purchase {
                SideLaw::Common => ModelLimit::CommonPurchaseRate,
                SideLaw::Polarized => ModelLimit::PolarizedPurchase,
                SideLaw::One => ModelLimit::CertainPurchase,
                SideLaw::Beta | SideLaw::Zero => ModelLimit::CommonPurchaseRate,
            },
        }
    }

    /// Whether every counted history has positive probability under some parameter vector of this family.
    ///
    /// Assumes identified data (at least one counted history with `x >= 1`), so `SideLaw::Zero` purchase and
    /// `SideLaw::One` dropout never appear in [`FAMILIES`].
    pub(crate) fn possible(self, counted: &[(u32, u32, u32, f64)]) -> bool {
        match (self.purchase, self.dropout) {
            (SideLaw::One, SideLaw::Zero) => counted.iter().all(|&(n, _, x, _)| x == n),
            (SideLaw::One, SideLaw::Polarized) => {
                counted.iter().all(|&(n, _, x, _)| x == 0 || x == n)
            }
            (SideLaw::One, SideLaw::Beta | SideLaw::Common) => {
                counted.iter().all(|&(_, tx, x, _)| x == tx)
            }
            (SideLaw::Polarized, SideLaw::Zero | SideLaw::Polarized) => {
                counted.iter().all(|&(n, _, x, _)| x == 0 || x == n)
            }
            (SideLaw::Polarized, SideLaw::Beta | SideLaw::Common) => {
                counted.iter().all(|&(_, tx, x, _)| x == 0 || x == tx)
            }
            (SideLaw::Beta | SideLaw::Common, _) => true,
            _ => false,
        }
    }

    /// Coordinate lower and upper bounds in the 4-slot representation `[p0, p1, q0, q1]`.
    /// Fixed/unused slots have `lo[i] == hi[i] == 0.`.
    pub(crate) fn bounds(self) -> ([f64; 4], [f64; 4]) {
        let side = |law: SideLaw| match law {
            SideLaw::Beta => ([SEARCH_BOX.0, SEARCH_BOX.0], [SEARCH_BOX.1, SEARCH_BOX.1]),
            SideLaw::Common | SideLaw::Polarized => ([LOGIT_BOX.0, 0.], [LOGIT_BOX.1, 0.]),
            SideLaw::Zero | SideLaw::One => ([0., 0.], [0., 0.]),
        };
        let (plo, phi) = side(self.purchase);
        let (dlo, dhi) = side(self.dropout);
        (
            [plo[0], plo[1], dlo[0], dlo[1]],
            [phi[0], phi[1], dhi[0], dhi[1]],
        )
    }

    /// Convert a 4-slot coordinate vector to the public [`LimitModel`].
    pub(crate) fn to_public(self, coords: [f64; 4]) -> LimitModel {
        let purchase = match self.purchase {
            SideLaw::Beta => Purchase::Beta {
                alpha: coords[0].exp(),
                beta: coords[1].exp(),
            },
            SideLaw::Common => Purchase::Common {
                p: logistic(coords[0]),
            },
            SideLaw::Polarized => Purchase::Polarized {
                share: logistic(coords[0]),
            },
            SideLaw::One => Purchase::Certain,
            SideLaw::Zero => unreachable!("Purchase::Never is never fitted on identified data"),
        };
        let dropout = match self.dropout {
            SideLaw::Beta => Dropout::Beta {
                gamma: coords[2].exp(),
                delta: coords[3].exp(),
            },
            SideLaw::Common => Dropout::Common {
                q: logistic(coords[2]),
            },
            SideLaw::Polarized => Dropout::Polarized {
                share: logistic(coords[2]),
            },
            SideLaw::Zero => Dropout::Never,
            SideLaw::One => unreachable!("Dropout::Immediate is never fitted on identified data"),
        };
        LimitModel { purchase, dropout }
    }
}

/// The 15 limit models possible on identified BG/BB data, in the documented tie-break order.
pub(crate) const FAMILIES: [Family; 15] = [
    Family {
        purchase: SideLaw::Beta,
        dropout: SideLaw::Zero,
    },
    Family {
        purchase: SideLaw::Beta,
        dropout: SideLaw::Common,
    },
    Family {
        purchase: SideLaw::Beta,
        dropout: SideLaw::Polarized,
    },
    Family {
        purchase: SideLaw::Common,
        dropout: SideLaw::Beta,
    },
    Family {
        purchase: SideLaw::Polarized,
        dropout: SideLaw::Beta,
    },
    Family {
        purchase: SideLaw::One,
        dropout: SideLaw::Beta,
    },
    Family {
        purchase: SideLaw::Common,
        dropout: SideLaw::Zero,
    },
    Family {
        purchase: SideLaw::Common,
        dropout: SideLaw::Common,
    },
    Family {
        purchase: SideLaw::Common,
        dropout: SideLaw::Polarized,
    },
    Family {
        purchase: SideLaw::Polarized,
        dropout: SideLaw::Zero,
    },
    Family {
        purchase: SideLaw::Polarized,
        dropout: SideLaw::Common,
    },
    Family {
        purchase: SideLaw::Polarized,
        dropout: SideLaw::Polarized,
    },
    Family {
        purchase: SideLaw::One,
        dropout: SideLaw::Zero,
    },
    Family {
        purchase: SideLaw::One,
        dropout: SideLaw::Common,
    },
    Family {
        purchase: SideLaw::One,
        dropout: SideLaw::Polarized,
    },
];

/// `1 / (1 + e^-l)` without overflow.
pub(crate) fn logistic(l: f64) -> f64 {
    if l >= 0. {
        1. / (1. + (-l).exp())
    } else {
        let e = l.exp();
        e / (1. + e)
    }
}

/// `-ln(1 + e^l) = ln(1 - logistic(l))` without overflow.
pub(crate) fn log_complement(l: f64) -> f64 {
    -(l.max(0.) + (-l.abs()).exp().ln_1p())
}

/// `psi(x) - ln(x)` for `x >= 16` via a truncated Euler-Maclaurin Bernoulli expansion.
fn digamma_tail(x: f64) -> f64 {
    let inv = 1. / x;
    let inv2 = inv * inv;
    let series = inv2
        * (-1. / 12.
            + inv2
                * (1. / 120.
                    + inv2
                        * (-1. / 252.
                            + inv2
                                * (1. / 240.
                                    + inv2 * (-1. / 132. + inv2 * (691. / 32760. - inv2 / 12.))))));
    -0.5 * inv + series
}

/// `psi_1(x)` for `x >= 16` via a truncated Euler-Maclaurin Bernoulli expansion.
fn trigamma_tail(x: f64) -> f64 {
    let inv = 1. / x;
    let inv2 = inv * inv;
    let poly = 1. / 6.
        + inv2
            * (-1. / 30.
                + inv2
                    * (1. / 42.
                        + inv2
                            * (-1. / 30.
                                + inv2 * (5. / 66. + inv2 * (-691. / 2730. + inv2 * (7. / 6.))))));
    inv * (1. + 0.5 * inv + inv2 * poly)
}

/// `S_1(u, k) = sum_{r=0}^{k-1} 1 / (u + r)` in O(1) for any `u > 0` and `k: u32`.
pub(crate) fn harmonic1(u: f64, k: u32) -> f64 {
    if k == 0 {
        return 0.;
    }
    if k <= 32 {
        let mut s = 0.;
        for r in 0..k {
            s += 1. / (u + f64::from(r));
        }
        return s;
    }
    let mut sum = 0.;
    let mut cur = u;
    let mut rem = k;
    while cur < 16. && rem > 0 {
        sum += 1. / cur;
        cur += 1.;
        rem -= 1;
    }
    if rem == 0 {
        return sum;
    }
    let kf = f64::from(rem);
    let end = cur + kf;
    let log_part = (kf / cur).ln_1p();
    // Avoid cancellation in `-1/(2 end) + 1/(2 cur) = kf / (2 cur end)` and higher terms when kf << cur.
    let tail_diff = if kf < 0.25 * cur {
        let r = kf / end;
        let ln_1mr = (-r).ln_1p();
        let diff_pow = |base_inv: f64, p: f64| -base_inv * (p * ln_1mr).exp_m1();
        let inv = 1. / cur;
        let inv2 = inv * inv;
        let inv4 = inv2 * inv2;
        let inv6 = inv4 * inv2;
        let inv8 = inv4 * inv4;
        let inv10 = inv8 * inv2;
        let inv12 = inv8 * inv4;
        let inv14 = inv12 * inv2;
        0.5 * kf / (cur * end) + (1. / 12.) * diff_pow(inv2, 2.) - (1. / 120.) * diff_pow(inv4, 4.)
            + (1. / 252.) * diff_pow(inv6, 6.)
            - (1. / 240.) * diff_pow(inv8, 8.)
            + (1. / 132.) * diff_pow(inv10, 10.)
            - (691. / 32760.) * diff_pow(inv12, 12.)
            + (1. / 12.) * diff_pow(inv14, 14.)
    } else {
        digamma_tail(end) - digamma_tail(cur)
    };
    sum + log_part + tail_diff
}

/// `S_2(u, k) = sum_{r=0}^{k-1} 1 / (u + r)^2` in O(1) for any `u > 0` and `k: u32`.
pub(crate) fn harmonic2(u: f64, k: u32) -> f64 {
    if k == 0 {
        return 0.;
    }
    if k <= 32 {
        let mut s = 0.;
        for r in 0..k {
            let v = u + f64::from(r);
            s += 1. / (v * v);
        }
        return s;
    }
    let mut sum = 0.;
    let mut cur = u;
    let mut rem = k;
    while cur < 16. && rem > 0 {
        sum += 1. / (cur * cur);
        cur += 1.;
        rem -= 1;
    }
    if rem == 0 {
        return sum;
    }
    let kf = f64::from(rem);
    let end = cur + kf;
    let diff = if kf < 0.25 * cur {
        let r = kf / end;
        let ln_1mr = (-r).ln_1p();
        let diff_pow = |base_inv: f64, p: f64| -base_inv * (p * ln_1mr).exp_m1();
        let inv = 1. / cur;
        let inv2 = inv * inv;
        let inv3 = inv2 * inv;
        let inv5 = inv3 * inv2;
        let inv7 = inv5 * inv2;
        let inv9 = inv7 * inv2;
        let inv11 = inv9 * inv2;
        let inv13 = inv11 * inv2;
        let inv15 = inv13 * inv2;
        kf / (cur * end) + 0.5 * diff_pow(inv2, 2.) + (1. / 6.) * diff_pow(inv3, 3.)
            - (1. / 30.) * diff_pow(inv5, 5.)
            + (1. / 42.) * diff_pow(inv7, 7.)
            - (1. / 30.) * diff_pow(inv9, 9.)
            + (5. / 66.) * diff_pow(inv11, 11.)
            - (691. / 2730.) * diff_pow(inv13, 13.)
            + (7. / 6.) * diff_pow(inv15, 15.)
    } else {
        trigamma_tail(cur) - trigamma_tail(end)
    };
    sum + diff
}

/// Prefix tables for one `Beta(a, b)` side, capped at `top <= CACHED`.
/// Stored in one contiguous slice of rows to avoid repeated heap allocations across evaluations.
#[derive(Default)]
struct BetaTables {
    a: f64,
    b: f64,
    s: f64,
    top: usize,
    /// Per index `k = 0..=top`:
    /// `[ln_a, ln_b, ln_s, a_h1, a_h2, b_h1, b_h2, s_h1, s_h2, sa_h2, sb_h2]`.
    rows: Vec<[f64; 11]>,
}

impl BetaTables {
    fn fill(&mut self, a: f64, b: f64, max_idx: usize) {
        let s = a + b;
        let top = max_idx.min(CACHED);
        self.a = a;
        self.b = b;
        self.s = s;
        self.top = top;
        self.rows.resize(top + 1, [0.; 11]);
        self.rows[0] = [0.; 11];
        let ln_a_over_s = (a / s).ln();
        let ln_b_over_s = (b / s).ln();
        let a2 = a * a;
        let b2 = b * b;
        for r in 0..top {
            let rf = r as f64;
            let ar = a + rf;
            let br = b + rf;
            let sr = s + rf;
            let sr2 = sr * sr;
            let la = if rf < a {
                ln_a_over_s + (rf / a).ln_1p()
            } else {
                (ar / s).ln()
            };
            let lb = if rf < b {
                ln_b_over_s + (rf / b).ln_1p()
            } else {
                (br / s).ln()
            };
            let prev = self.rows[r];
            self.rows[r + 1] = [
                prev[0] + la,
                prev[1] + lb,
                prev[2] + (rf / s).ln_1p(),
                prev[3] + 1. / (ar * sr),
                prev[4] + (rf * br - a2) / (ar * ar * sr2),
                prev[5] + 1. / (br * sr),
                prev[6] + (rf * ar - b2) / (br * br * sr2),
                prev[7] + 1. / sr,
                prev[8] + 1. / sr2,
                prev[9] + br / sr2,
                prev[10] + ar / sr2,
            ];
        }
    }

    fn fill_val_only(&mut self, a: f64, b: f64, max_idx: usize) {
        let s = a + b;
        let top = max_idx.min(CACHED);
        self.a = a;
        self.b = b;
        self.s = s;
        self.top = top;
        self.rows.resize(top + 1, [0.; 11]);
        self.rows[0] = [0.; 11];
        let ln_a_over_s = (a / s).ln();
        let ln_b_over_s = (b / s).ln();
        for r in 0..top {
            let rf = r as f64;
            let ar = a + rf;
            let br = b + rf;
            let la = if rf < a {
                ln_a_over_s + (rf / a).ln_1p()
            } else {
                (ar / s).ln()
            };
            let lb = if rf < b {
                ln_b_over_s + (rf / b).ln_1p()
            } else {
                (br / s).ln()
            };
            let prev = self.rows[r];
            self.rows[r + 1][0] = prev[0] + la;
            self.rows[r + 1][1] = prev[1] + lb;
            self.rows[r + 1][2] = prev[2] + (rf / s).ln_1p();
        }
    }

    /// Log moment `ln E[u^i (1 - u)^k]` and its score `[ga, gb]` and Hessian `[haa, hab, hbb]` in `(ln a, ln b)`.
    fn moment(&self, i: u32, k: u32) -> (f64, [f64; 2], [f64; 3]) {
        if i == 0 && k == 0 {
            return (0., [0., 0.], [0., 0., 0.]);
        }
        let n = u64::from(i) + u64::from(k);
        let (a, b, s) = (self.a, self.b, self.s);
        let ab = a * b;
        if n <= self.top as u64 {
            let ri = self.rows[i as usize];
            let rk = self.rows[k as usize];
            let rn = self.rows[n as usize];
            let val = ri[0] + rk[1] - rn[2];
            let ga = ab * ri[3] - a * (rn[7] - ri[7]);
            let gb = ab * rk[5] - b * (rn[7] - rk[7]);
            let haa = ab * ri[4] - a * (rn[9] - ri[9]);
            let hab = ab * rn[8];
            let hbb = ab * rk[6] - b * (rn[10] - rk[10]);
            (val, [ga, gb], [haa, hab, hbb])
        } else {
            // O(1) fallback for large histories (`n > CACHED`).
            let val = ln_beta(a + f64::from(i), b + f64::from(k)) - ln_beta(a, b);
            let s1_a = harmonic1(a, i);
            let s1_b = harmonic1(b, k);
            let s1_n = harmonic1(s, i) + harmonic1(s + f64::from(i), k);
            let s2_a = harmonic2(a, i);
            let s2_b = harmonic2(b, k);
            let s2_n = harmonic2(s, i) + harmonic2(s + f64::from(i), k);
            let ga = a * (s1_a - s1_n);
            let gb = b * (s1_b - s1_n);
            let haa = ga + a * a * (s2_n - s2_a);
            let hab = ab * s2_n;
            let hbb = gb + b * b * (s2_n - s2_b);
            (val, [ga, gb], [haa, hab, hbb])
        }
    }

    /// Advance a `(val, [ga, gb], [haa, hab, hbb])` state for `M(i, k)` to `M(i, k + 1)` in O(1),
    /// using cancellation-free rational updates for the score and Hessian in `(ln a, ln b)`.
    fn step_k(&self, i: u32, k: u32, state: &mut (f64, [f64; 2], [f64; 3])) {
        let (a, b, s) = (self.a, self.b, self.s);
        let kf = f64::from(k);
        let ik = (u64::from(i) + u64::from(k)) as f64;
        let u = a + f64::from(i);
        let br = b + kf;
        let sr = s + ik;
        let ratio = br / sr;
        let dv = if ratio >= f64::MIN_POSITIVE {
            ratio.ln()
        } else {
            br.ln() - sr.ln()
        };
        let sr2 = sr * sr;
        let br2 = br * br;
        state.0 += dv;
        state.1[0] -= a / sr;
        state.1[1] += b * u / (br * sr);
        state.2[0] -= a * (b + ik) / sr2;
        state.2[1] += a * b / sr2;
        state.2[2] += b * u * (kf * (u + kf) - b * b) / (br2 * sr2);
    }
}

/// Precomputed per-evaluation scalars for one side's law, hoisting `logistic` and `log_complement`
/// out of every history and dropout loop.
#[derive(Clone, Copy)]
enum SidePrep {
    Beta,
    Common {
        m: f64,
        q: f64,
        lc_neg: f64,
        lc_pos: f64,
    },
    Polarized {
        m: f64,
        q: f64,
        lc_neg: f64,
        lc_pos: f64,
        neg_mq: f64,
    },
    Zero,
    One,
}

impl SidePrep {
    fn new(law: SideLaw, coords: [f64; 2]) -> Self {
        match law {
            SideLaw::Beta => Self::Beta,
            SideLaw::Common => {
                let l = coords[0];
                Self::Common {
                    m: logistic(l),
                    q: logistic(-l),
                    lc_neg: log_complement(-l),
                    lc_pos: log_complement(l),
                }
            }
            SideLaw::Polarized => {
                let l = coords[0];
                let m = logistic(l);
                let q = logistic(-l);
                Self::Polarized {
                    m,
                    q,
                    lc_neg: log_complement(-l),
                    lc_pos: log_complement(l),
                    neg_mq: -m * q,
                }
            }
            SideLaw::Zero => Self::Zero,
            SideLaw::One => Self::One,
        }
    }

    #[inline(always)]
    fn moment(self, beta: Option<&BetaTables>, i: u32, k: u32) -> (f64, [f64; 2], [f64; 3]) {
        match self {
            Self::Beta => beta.unwrap().moment(i, k),
            Self::Common {
                m,
                q,
                lc_neg,
                lc_pos,
            } => {
                let (fi, fk) = (f64::from(i), f64::from(k));
                let val = (if i == 0 { 0. } else { fi * lc_neg })
                    + (if k == 0 { 0. } else { fk * lc_pos });
                let g = fi * q - fk * m;
                let h = -(fi + fk) * m * q;
                (val, [g, 0.], [h, 0., 0.])
            }
            Self::Polarized {
                m,
                q,
                lc_neg,
                lc_pos,
                neg_mq,
            } => {
                if i > 0 && k > 0 {
                    return (f64::NEG_INFINITY, [0.; 2], [0.; 3]);
                }
                if i == 0 && k == 0 {
                    return (0., [0.; 2], [0.; 3]);
                }
                if i > 0 {
                    (lc_neg, [q, 0.], [neg_mq, 0., 0.])
                } else {
                    (lc_pos, [-m, 0.], [neg_mq, 0., 0.])
                }
            }
            Self::Zero => {
                if i == 0 {
                    (0., [0.; 2], [0.; 3])
                } else {
                    (f64::NEG_INFINITY, [0.; 2], [0.; 3])
                }
            }
            Self::One => {
                if k == 0 {
                    (0., [0.; 2], [0.; 3])
                } else {
                    (f64::NEG_INFINITY, [0.; 2], [0.; 3])
                }
            }
        }
    }
}

/// Weighted online Welford + log-sum-exp accumulator specialized on the number of active purchase
/// and dropout coordinates (`P_DIM` in `0..=2`, `D_DIM` in `0..=2`), storing only the 10 upper-triangle
/// covariance entries in scalar fields.
struct Welford<const P_DIM: usize, const D_DIM: usize> {
    max_l: f64,
    sum_w: f64,
    mg0: f64,
    mg1: f64,
    mg2: f64,
    mg3: f64,
    mh00: f64,
    mh01: f64,
    mh11: f64,
    mh22: f64,
    mh23: f64,
    mh33: f64,
    c00: f64,
    c01: f64,
    c02: f64,
    c03: f64,
    c11: f64,
    c12: f64,
    c13: f64,
    c22: f64,
    c23: f64,
    c33: f64,
}

impl<const P_DIM: usize, const D_DIM: usize> Welford<P_DIM, D_DIM> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            max_l: f64::NEG_INFINITY,
            sum_w: 0.,
            mg0: 0.,
            mg1: 0.,
            mg2: 0.,
            mg3: 0.,
            mh00: 0.,
            mh01: 0.,
            mh11: 0.,
            mh22: 0.,
            mh23: 0.,
            mh33: 0.,
            c00: 0.,
            c01: 0.,
            c02: 0.,
            c03: 0.,
            c11: 0.,
            c12: 0.,
            c13: 0.,
            c22: 0.,
            c23: 0.,
            c33: 0.,
        }
    }

    /// Advance the online log-sum-exp weight for `log_t`, returning `Some(w)` if `w > 0.` or `None` if
    /// `w == 0.` (before computing derivatives when they can be deferred).
    #[inline(always)]
    fn weight_for(&mut self, log_t: f64) -> Option<f64> {
        if log_t > self.max_l {
            if self.max_l.is_finite() {
                let scale = (self.max_l - log_t).exp();
                self.sum_w *= scale;
                if P_DIM >= 1 {
                    self.c00 *= scale;
                }
                if P_DIM >= 2 {
                    self.c01 *= scale;
                    self.c11 *= scale;
                }
                if D_DIM >= 1 {
                    if P_DIM >= 1 {
                        self.c02 *= scale;
                    }
                    if P_DIM >= 2 {
                        self.c12 *= scale;
                    }
                    self.c22 *= scale;
                }
                if D_DIM >= 2 {
                    if P_DIM >= 1 {
                        self.c03 *= scale;
                    }
                    if P_DIM >= 2 {
                        self.c13 *= scale;
                    }
                    self.c23 *= scale;
                    self.c33 *= scale;
                }
            }
            self.max_l = log_t;
            Some(1.)
        } else {
            let diff = log_t - self.max_l;
            if diff < -746. {
                return None;
            }
            let w = diff.exp();
            (w != 0.).then_some(w)
        }
    }

    #[inline(always)]
    fn update(&mut self, w: f64, gp: [f64; 2], hp: [f64; 3], gq: [f64; 2], hq: [f64; 3]) {
        let new_w = self.sum_w + w;
        let alpha = w / new_w;
        let (mut d1_0, mut d1_1, mut d1_2, mut d1_3) = (0., 0., 0., 0.);
        let (mut d2_0, mut d2_1, mut d2_2, mut d2_3) = (0., 0., 0., 0.);
        if P_DIM >= 1 {
            d1_0 = gp[0] - self.mg0;
            self.mg0 += alpha * d1_0;
            d2_0 = gp[0] - self.mg0;
            self.mh00 += alpha * (hp[0] - self.mh00);
        }
        if P_DIM >= 2 {
            d1_1 = gp[1] - self.mg1;
            self.mg1 += alpha * d1_1;
            d2_1 = gp[1] - self.mg1;
            self.mh01 += alpha * (hp[1] - self.mh01);
            self.mh11 += alpha * (hp[2] - self.mh11);
        }
        if D_DIM >= 1 {
            d1_2 = gq[0] - self.mg2;
            self.mg2 += alpha * d1_2;
            d2_2 = gq[0] - self.mg2;
            self.mh22 += alpha * (hq[0] - self.mh22);
        }
        if D_DIM >= 2 {
            d1_3 = gq[1] - self.mg3;
            self.mg3 += alpha * d1_3;
            d2_3 = gq[1] - self.mg3;
            self.mh23 += alpha * (hq[1] - self.mh23);
            self.mh33 += alpha * (hq[2] - self.mh33);
        }
        if P_DIM >= 1 {
            let w0 = w * d1_0;
            self.c00 += w0 * d2_0;
            if P_DIM >= 2 {
                self.c01 += w0 * d2_1;
            }
            if D_DIM >= 1 {
                self.c02 += w0 * d2_2;
            }
            if D_DIM >= 2 {
                self.c03 += w0 * d2_3;
            }
        }
        if P_DIM >= 2 {
            let w1 = w * d1_1;
            self.c11 += w1 * d2_1;
            if D_DIM >= 1 {
                self.c12 += w1 * d2_2;
            }
            if D_DIM >= 2 {
                self.c13 += w1 * d2_3;
            }
        }
        if D_DIM >= 1 {
            let w2 = w * d1_2;
            self.c22 += w2 * d2_2;
            if D_DIM >= 2 {
                self.c23 += w2 * d2_3;
            }
        }
        if D_DIM >= 2 {
            let w3 = w * d1_3;
            self.c33 += w3 * d2_3;
        }
        self.sum_w = new_w;
    }

    #[inline(always)]
    fn finish(
        self,
        weight: f64,
        mean_ll: &mut f64,
        grad: &mut [f64; 4],
        hess: &mut [[f64; 4]; 4],
    ) -> bool {
        if !self.sum_w.is_finite() || self.sum_w <= 0. || !self.max_l.is_finite() {
            return false;
        }
        let row_ll = self.max_l + self.sum_w.ln();
        if !row_ll.is_finite() {
            return false;
        }
        *mean_ll += weight * row_ll;
        let inv_w = 1. / self.sum_w;
        if P_DIM >= 1 {
            grad[0] += weight * self.mg0;
            hess[0][0] += weight * (self.c00 * inv_w);
            if P_DIM >= 2 {
                hess[0][1] += weight * (self.c01 * inv_w);
            }
            if D_DIM >= 1 {
                hess[0][2] += weight * (self.c02 * inv_w);
            }
            if D_DIM >= 2 {
                hess[0][3] += weight * (self.c03 * inv_w);
            }
            hess[0][0] += weight * self.mh00;
        }
        if P_DIM >= 2 {
            grad[1] += weight * self.mg1;
            hess[1][1] += weight * (self.c11 * inv_w);
            if D_DIM >= 1 {
                hess[1][2] += weight * (self.c12 * inv_w);
            }
            if D_DIM >= 2 {
                hess[1][3] += weight * (self.c13 * inv_w);
            }
            hess[0][1] += weight * self.mh01;
            hess[1][1] += weight * self.mh11;
        }
        if D_DIM >= 1 {
            grad[2] += weight * self.mg2;
            hess[2][2] += weight * (self.c22 * inv_w);
            if D_DIM >= 2 {
                hess[2][3] += weight * (self.c23 * inv_w);
            }
            hess[2][2] += weight * self.mh22;
        }
        if D_DIM >= 2 {
            grad[3] += weight * self.mg3;
            hess[3][3] += weight * (self.c33 * inv_w);
            hess[2][3] += weight * self.mh23;
            hess[3][3] += weight * self.mh33;
        }
        true
    }
}

pub(crate) type EvalOutcome = (f64, [f64; 4], [[f64; 4]; 4]);

/// Exact log-likelihood, score and Hessian evaluator for the full BG/BB model and all 15 limit models over pooled
/// counted histories `(n, tx, x, relative_weight)`.
pub(crate) struct Kernel<'a> {
    counted: &'a [(u32, u32, u32, f64)],
    total: f64,
    max_n: usize,
    all_cached: bool,
    buy_tables: BetaTables,
    drop_tables: BetaTables,
    /// The steps of one evaluation that visits every history.
    recurrence: u64,
    budget: WorkBudget,
}

impl<'a> Kernel<'a> {
    #[cfg(test)]
    pub(crate) fn new(counted: &'a [(u32, u32, u32, f64)], total: f64) -> Self {
        Self::with_budget(counted, total, WorkBudget::unlimited())
    }

    pub(crate) fn with_budget(
        counted: &'a [(u32, u32, u32, f64)],
        total: f64,
        budget: WorkBudget,
    ) -> Self {
        let raw_max_n = counted
            .iter()
            .map(|&(n, _, _, _)| n as usize)
            .max()
            .unwrap_or(0);
        Self {
            counted,
            total,
            max_n: raw_max_n.min(CACHED),
            all_cached: raw_max_n <= CACHED,
            buy_tables: BetaTables::default(),
            drop_tables: BetaTables::default(),
            recurrence: counted.iter().fold(0, |sum, &(n, tx, _, _)| {
                sum.saturating_add(u64::from(n - tx))
            }),
            budget,
        }
    }

    pub(crate) fn budget_mut(&mut self) -> &mut WorkBudget {
        &mut self.budget
    }

    pub(crate) fn into_budget(self) -> WorkBudget {
        self.budget
    }

    /// The results of `task(kernel, i)` for `i` in `0..count`, in that order, with the tasks side by side, each on a
    /// kernel that no other task uses at the same time. The tasks draw on one count of steps: they are refused exactly
    /// when the steps of all of them exceed the budget that is left, and they never take more than that.
    fn side_by_side<T: Send>(
        &mut self,
        count: usize,
        task: impl Fn(&mut Kernel<'a>, usize) -> Result<T, crate::Error> + Sync,
    ) -> Result<Vec<T>, crate::Error> {
        let cost = self.recurrence.saturating_add(self.counted.len() as u64);
        let (counted, total, budget) = (self.counted, self.total, &self.budget);
        let ends = parallel::try_map(
            count,
            STEP_COST.saturating_mul(cost).saturating_mul(20),
            || Kernel::with_budget(counted, total, budget.part()),
            |kernel, i| {
                kernel.budget = budget.part();
                let result = task(kernel, i)?;
                Ok((result, kernel.budget.evaluations()))
            },
        )?;
        let mut results = Vec::with_capacity(count);
        for (result, evaluations) in ends {
            self.budget.absorb(evaluations);
            results.push(result);
        }
        Ok(results)
    }

    /// Runs one evaluation with its steps set aside in the budget.
    fn metered<T>(
        &mut self,
        evaluate: impl FnOnce(&mut Self) -> Result<T, crate::Error>,
    ) -> Result<T, crate::Error> {
        let first = self
            .counted
            .first()
            .map_or(0, |&(n, tx, _, _)| u64::from(n - tx));
        self.budget.start_evaluation(first, self.recurrence)?;
        let result = evaluate(self);
        self.budget.finish_evaluation();
        result
    }

    /// Specialized bit-identical evaluator for `Family::FULL` when every history has `n <= CACHED`.
    fn eval_full_cached(&mut self, coords: [f64; 4]) -> Result<Option<EvalOutcome>, crate::Error> {
        let ba = coords[0].exp();
        let bb = coords[1].exp();
        let dg = coords[2].exp();
        let dd = coords[3].exp();
        self.buy_tables.fill(ba, bb, self.max_n);
        self.drop_tables.fill(dg, dd, self.max_n + 1);
        let bab = ba * bb;
        let dgd = dg * dd;
        let buy_rows = &self.buy_tables.rows;
        let drop_rows = &self.drop_tables.rows;
        let d1_row = drop_rows[1];

        let mut mean_ll = 0.;
        let mut grad = [0.; 4];
        let mut hess = [[0.; 4]; 4];

        for &(n, tx, x, weight) in self.counted {
            self.budget.charge_steps(u64::from(n - tx))?;
            let mut acc = Welford::<2, 2>::new();
            let ri = buy_rows[x as usize];
            for j in tx..n {
                let rk = buy_rows[(j - x) as usize];
                let rn = buy_rows[j as usize];
                let lp = ri[0] + rk[1] - rn[2];
                let dk = drop_rows[j as usize];
                let dn = drop_rows[(j + 1) as usize];
                let lq = d1_row[0] + dk[1] - dn[2];
                let log_t = lp + lq;
                if !log_t.is_finite() {
                    return Ok(None);
                }
                let Some(w) = acc.weight_for(log_t) else {
                    continue;
                };
                let gp = [
                    bab * ri[3] - ba * (rn[7] - ri[7]),
                    bab * rk[5] - bb * (rn[7] - rk[7]),
                ];
                let hp = [
                    bab * ri[4] - ba * (rn[9] - ri[9]),
                    bab * rn[8],
                    bab * rk[6] - bb * (rn[10] - rk[10]),
                ];
                let gq = [
                    dgd * d1_row[3] - dg * (dn[7] - d1_row[7]),
                    dgd * dk[5] - dd * (dn[7] - dk[7]),
                ];
                let hq = [
                    dgd * d1_row[4] - dg * (dn[9] - d1_row[9]),
                    dgd * dn[8],
                    dgd * dk[6] - dd * (dn[10] - dk[10]),
                ];
                acc.update(w, gp, hp, gq, hq);
            }
            // Final term j == n (`died == 0`).
            {
                let rk = buy_rows[(n - x) as usize];
                let rn = buy_rows[n as usize];
                let lp = ri[0] + rk[1] - rn[2];
                let dn = drop_rows[n as usize];
                let lq = dn[1] - dn[2];
                let log_t = lp + lq;
                if !log_t.is_finite() {
                    return Ok(None);
                }
                if let Some(w) = acc.weight_for(log_t) {
                    let gp = [
                        bab * ri[3] - ba * (rn[7] - ri[7]),
                        bab * rk[5] - bb * (rn[7] - rk[7]),
                    ];
                    let hp = [
                        bab * ri[4] - ba * (rn[9] - ri[9]),
                        bab * rn[8],
                        bab * rk[6] - bb * (rn[10] - rk[10]),
                    ];
                    let (gq, hq) = if n == 0 {
                        ([0., 0.], [0., 0., 0.])
                    } else {
                        (
                            [0. - dg * dn[7], dgd * dn[5]],
                            [0. - dg * dn[9], dgd * dn[8], dgd * dn[6]],
                        )
                    };
                    acc.update(w, gp, hp, gq, hq);
                }
            }
            if !acc.finish(weight, &mut mean_ll, &mut grad, &mut hess) {
                return Ok(None);
            }
        }
        self.finalize_eval(mean_ll, grad, hess)
    }

    fn finalize_eval(
        &self,
        mut mean_ll: f64,
        mut grad: [f64; 4],
        mut hess: [[f64; 4]; 4],
    ) -> Result<Option<EvalOutcome>, crate::Error> {
        mean_ll /= self.total;
        for i in 0..4 {
            grad[i] /= self.total;
            for l in i..4 {
                hess[i][l] /= self.total;
                hess[l][i] = hess[i][l];
            }
        }
        let finite = mean_ll.is_finite()
            && grad.iter().all(|v| v.is_finite())
            && hess.iter().flatten().all(|v| v.is_finite());
        Ok(finite.then_some((mean_ll, grad, hess)))
    }

    /// General evaluator specialized on the active purchase/dropout dimension pair `(P_DIM, D_DIM)`.
    fn eval_general<const P_DIM: usize, const D_DIM: usize>(
        &mut self,
        family: Family,
        p_prep: SidePrep,
        d_prep: SidePrep,
    ) -> Result<Option<EvalOutcome>, crate::Error> {
        let buy_beta = (family.purchase == SideLaw::Beta).then_some(&self.buy_tables);
        let drop_beta = (family.dropout == SideLaw::Beta).then_some(&self.drop_tables);
        let mut mean_ll = 0.;
        let mut grad = [0.; 4];
        let mut hess = [[0.; 4]; 4];

        for &(n, tx, x, weight) in self.counted {
            self.budget.charge_steps(u64::from(n - tx))?;
            let mut acc = Welford::<P_DIM, D_DIM>::new();
            let large_n = n > CACHED as u32;

            // Fast exact pruning of `-inf` dropout/purchase terms when no sequential `step_k`
            // accumulation on `buy_beta` is active (i.e. `!large_n` or purchase is not Beta).
            if !large_n || buy_beta.is_none() {
                if family.purchase == SideLaw::Zero && x > 0 {
                    return Ok(None);
                }
                let single_p = family.purchase == SideLaw::One
                    || (family.purchase == SideLaw::Polarized && x > 0);
                if single_p
                    || matches!(
                        family.dropout,
                        SideLaw::Zero | SideLaw::One | SideLaw::Polarized
                    )
                {
                    let mut visit_j = |j: u32| -> Result<bool, crate::Error> {
                        let y = j - x;
                        let died = u32::from(j < n);
                        let (lp, gp, hp) = p_prep.moment(buy_beta, x, y);
                        let (lq, gq, hq) = d_prep.moment(drop_beta, died, j);
                        if lp == f64::NEG_INFINITY || lq == f64::NEG_INFINITY {
                            return Ok(true);
                        }
                        let log_t = lp + lq;
                        if !log_t.is_finite() {
                            return Ok(false);
                        }
                        if let Some(w) = acc.weight_for(log_t) {
                            acc.update(w, gp, hp, gq, hq);
                        }
                        Ok(true)
                    };
                    if single_p {
                        if tx <= x && x <= n && !visit_j(x)? {
                            return Ok(None);
                        }
                    } else {
                        match family.dropout {
                            SideLaw::Zero => {
                                if !visit_j(n)? {
                                    return Ok(None);
                                }
                            }
                            SideLaw::One => {
                                if tx == 0 && !visit_j(0)? {
                                    return Ok(None);
                                }
                            }
                            SideLaw::Polarized => {
                                if tx == 0 && n > 0 && !visit_j(0)? {
                                    return Ok(None);
                                }
                                if !visit_j(n)? {
                                    return Ok(None);
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    if !acc.finish(weight, &mut mean_ll, &mut grad, &mut hess) {
                        return Ok(None);
                    }
                    continue;
                }
            }

            // General `j = tx..=n` loop (including `large_n` `step_k` recurrence).
            let mut buy_state = if large_n {
                buy_beta.map(|t| t.moment(x, tx - x))
            } else {
                None
            };
            let mut drop_state = if large_n && tx < n {
                drop_beta.map(|t| t.moment(1, tx))
            } else {
                None
            };

            for j in tx..=n {
                let y = j - x;
                let died = u32::from(j < n);
                let (lp, gp, hp) = if let (Some(t), Some(st)) = (buy_beta, buy_state.as_mut()) {
                    let cur = *st;
                    if j < n {
                        t.step_k(x, y, st);
                    }
                    cur
                } else {
                    p_prep.moment(buy_beta, x, y)
                };
                let (lq, gq, hq) = if large_n && let Some(t) = drop_beta {
                    if j < n {
                        let st = drop_state.as_mut().unwrap();
                        let cur = *st;
                        if j + 1 < n {
                            t.step_k(1, j, st);
                        }
                        cur
                    } else {
                        t.moment(0, n)
                    }
                } else {
                    d_prep.moment(drop_beta, died, j)
                };
                if lp == f64::NEG_INFINITY || lq == f64::NEG_INFINITY {
                    continue;
                }
                let log_t = lp + lq;
                if !log_t.is_finite() {
                    return Ok(None);
                }
                if let Some(w) = acc.weight_for(log_t) {
                    acc.update(w, gp, hp, gq, hq);
                }
            }
            if !acc.finish(weight, &mut mean_ll, &mut grad, &mut hess) {
                return Ok(None);
            }
        }
        self.finalize_eval(mean_ll, grad, hess)
    }

    /// Weighted mean log likelihood, gradient and Hessian at `coords = [p0, p1, q0, q1]` for `family`.
    /// Returns `Ok(None)` if any counted history has zero probability or any result is not finite,
    /// and `Err(WorkLimit)` if executing the next history's recurrence steps would exceed the work budget.
    pub(crate) fn eval(
        &mut self,
        family: Family,
        coords: [f64; 4],
    ) -> Result<Option<EvalOutcome>, crate::Error> {
        self.metered(|kernel| kernel.evaluate(family, coords))
    }

    fn evaluate(
        &mut self,
        family: Family,
        coords: [f64; 4],
    ) -> Result<Option<EvalOutcome>, crate::Error> {
        if family == Family::FULL
            && self.all_cached
            && coords
                .iter()
                .all(|&c| c.is_finite() && (SEARCH_BOX.0..=SEARCH_BOX.1).contains(&c))
        {
            return self.eval_full_cached(coords);
        }
        if family.purchase == SideLaw::Beta {
            self.buy_tables
                .fill(coords[0].exp(), coords[1].exp(), self.max_n);
        }
        if family.dropout == SideLaw::Beta {
            self.drop_tables
                .fill(coords[2].exp(), coords[3].exp(), self.max_n + 1);
        }
        let p_prep = SidePrep::new(family.purchase, [coords[0], coords[1]]);
        let d_prep = SidePrep::new(family.dropout, [coords[2], coords[3]]);
        match (family.purchase.dimension(), family.dropout.dimension()) {
            (2, 2) => self.eval_general::<2, 2>(family, p_prep, d_prep),
            (2, 1) => self.eval_general::<2, 1>(family, p_prep, d_prep),
            (1, 2) => self.eval_general::<1, 2>(family, p_prep, d_prep),
            (1, 1) => self.eval_general::<1, 1>(family, p_prep, d_prep),
            (2, 0) => self.eval_general::<2, 0>(family, p_prep, d_prep),
            (0, 2) => self.eval_general::<0, 2>(family, p_prep, d_prep),
            (1, 0) => self.eval_general::<1, 0>(family, p_prep, d_prep),
            (0, 1) => self.eval_general::<0, 1>(family, p_prep, d_prep),
            _ => self.eval_general::<0, 0>(family, p_prep, d_prep),
        }
    }

    /// Weighted mean log likelihood alone at `coords` for `family`.
    pub(crate) fn mean(&mut self, family: Family, coords: [f64; 4]) -> Result<f64, crate::Error> {
        if family == Family::FULL
            && self.all_cached
            && coords
                .iter()
                .all(|&c| c.is_finite() && (SEARCH_BOX.0..=SEARCH_BOX.1).contains(&c))
        {
            return self.metered(|kernel| kernel.mean_full_cached(coords));
        }
        Ok(self
            .eval(family, coords)?
            .map_or(f64::NEG_INFINITY, |r| r.0))
    }

    /// The value of [`Self::eval_full_cached`] alone.
    fn mean_full_cached(&mut self, coords: [f64; 4]) -> Result<f64, crate::Error> {
        self.buy_tables
            .fill_val_only(coords[0].exp(), coords[1].exp(), self.max_n);
        self.drop_tables
            .fill_val_only(coords[2].exp(), coords[3].exp(), self.max_n + 1);
        let buy_rows = &self.buy_tables.rows;
        let drop_rows = &self.drop_tables.rows;
        let d1_0 = drop_rows[1][0];
        let mut mean_ll = 0.;
        for &(n, tx, x, weight) in self.counted {
            self.budget.charge_steps(u64::from(n - tx))?;
            let ri0 = buy_rows[x as usize][0];
            let mut max_l = f64::NEG_INFINITY;
            let mut sum_w = 0.;
            for j in tx..n {
                let lp = ri0 + buy_rows[(j - x) as usize][1] - buy_rows[j as usize][2];
                let lq = d1_0 + drop_rows[j as usize][1] - drop_rows[(j + 1) as usize][2];
                let log_t = lp + lq;
                if !log_t.is_finite() {
                    return Ok(f64::NEG_INFINITY);
                }
                if log_t > max_l {
                    if max_l.is_finite() {
                        sum_w *= (max_l - log_t).exp();
                    }
                    max_l = log_t;
                    sum_w += 1.;
                } else {
                    let diff = log_t - max_l;
                    if diff >= -746. {
                        let w = diff.exp();
                        if w != 0. {
                            sum_w += w;
                        }
                    }
                }
            }
            {
                let lp = ri0 + buy_rows[(n - x) as usize][1] - buy_rows[n as usize][2];
                let lq = drop_rows[n as usize][1] - drop_rows[n as usize][2];
                let log_t = lp + lq;
                if !log_t.is_finite() {
                    return Ok(f64::NEG_INFINITY);
                }
                if log_t > max_l {
                    if max_l.is_finite() {
                        sum_w *= (max_l - log_t).exp();
                    }
                    max_l = log_t;
                    sum_w += 1.;
                } else {
                    let diff = log_t - max_l;
                    if diff >= -746. {
                        let w = diff.exp();
                        if w != 0. {
                            sum_w += w;
                        }
                    }
                }
            }
            if !sum_w.is_finite() || sum_w <= 0. || !max_l.is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
            let row_ll = max_l + sum_w.ln();
            if !row_ll.is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
            mean_ll += weight * row_ll;
        }
        mean_ll /= self.total;
        Ok(if mean_ll.is_finite() {
            mean_ll
        } else {
            f64::NEG_INFINITY
        })
    }
}

/// Outcome of a bounded trust-region Newton maximisation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrustFound {
    pub(crate) x: [f64; 4],
    pub(crate) value: f64,
    /// True when the search stopped before exhausting its step cap (predicted gain at rounding level or trust
    /// radius shrunk below `1e-13`).
    pub(crate) settled: bool,
}

struct TrustOptions {
    radius: f64,
    largest_radius: f64,
    steps: u32,
}

// Shared column index `k` updates sub-rows against the pivot row from `col..n`.
#[allow(clippy::needless_range_loop)]
fn solve_small(mut m: [[f64; 4]; 4], mut r: [f64; 4], n: usize) -> Option<[f64; 4]> {
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))?;
        let size = m[pivot][col].abs();
        if !size.is_finite() || size <= 0. {
            return None;
        }
        m.swap(col, pivot);
        r.swap(col, pivot);
        for row in col + 1..n {
            let f = m[row][col] / m[col][col];
            if f != 0. {
                for k in col..n {
                    m[row][k] -= f * m[col][k];
                }
                r[row] -= f * r[col];
            }
        }
    }
    let mut out = [0.; 4];
    for row in (0..n).rev() {
        let mut v = r[row];
        for (&mrk, &ok) in m[row][row + 1..n].iter().zip(&out[row + 1..n]) {
            v -= mrk * ok;
        }
        out[row] = v / m[row][row];
    }
    out.iter().take(n).all(|v| v.is_finite()).then_some(out)
}

fn quad_model(g: &[f64; 4], h: &[[f64; 4]; 4], s: &[f64; 4]) -> f64 {
    let mut v = 0.;
    for i in 0..4 {
        let mut hs = 0.;
        for (&hij, &sj) in h[i].iter().zip(s) {
            hs += hij * sj;
        }
        v += s[i] * (g[i] + 0.5 * hs);
    }
    v
}

/// Maximises the quadratic model `g's + s'Hs/2` exactly over `low <= s <= high` by checking all faces of the active
/// coordinates (`lo[i] < hi[i]`).
fn best_trust_step(
    g: &[f64; 4],
    h: &[[f64; 4]; 4],
    low: &[f64; 4],
    high: &[f64; 4],
) -> ([f64; 4], f64) {
    let mut active = [0usize; 4];
    let mut n_active = 0usize;
    for i in 0..4 {
        if low[i] < high[i] {
            active[n_active] = i;
            n_active += 1;
        }
    }
    let total_faces = 3u32.pow(n_active as u32);
    let mut best = ([0.; 4], 0.);
    // Each active coordinate: 0 at its lower limit, 1 at its upper limit, 2 free.
    'faces: for code in 0..total_faces {
        let mut kind = [0u32; 4];
        let mut c = code;
        let mut s = [0.; 4];
        let mut free = [0usize; 4];
        let mut count = 0usize;
        for &i in active.iter().take(n_active) {
            let k = c % 3;
            c /= 3;
            kind[i] = k;
            match k {
                0 => s[i] = low[i],
                1 => s[i] = high[i],
                _ => {
                    free[count] = i;
                    count += 1;
                }
            }
        }
        if count > 0 {
            let mut m = [[0.; 4]; 4];
            let mut r = [0.; 4];
            for (p, &i) in free.iter().take(count).enumerate() {
                let mut rhs = -g[i];
                for &j in active.iter().take(n_active) {
                    if kind[j] != 2 {
                        rhs -= h[i][j] * s[j];
                    }
                }
                r[p] = rhs;
                for (q, &j) in free.iter().take(count).enumerate() {
                    m[p][q] = h[i][j];
                }
            }
            let Some(sol) = solve_small(m, r, count) else {
                continue;
            };
            for (p, &i) in free.iter().take(count).enumerate() {
                if !(low[i] <= sol[p] && sol[p] <= high[i]) {
                    continue 'faces;
                }
                s[i] = sol[p];
            }
        }
        let gain = quad_model(g, h, &s);
        if gain > best.1 {
            best = (s, gain);
        }
    }
    best
}

/// Bounded trust-region Newton maximisation inside `[lo, hi]`. Coordinates with `lo[i] == hi[i]` stay fixed.
fn trust_maximize(
    mut eval: impl FnMut([f64; 4]) -> Result<Option<EvalOutcome>, crate::Error>,
    start: [f64; 4],
    lo: [f64; 4],
    hi: [f64; 4],
    options: &TrustOptions,
) -> Result<Option<TrustFound>, crate::Error> {
    let mut x: [f64; 4] = std::array::from_fn(|i| start[i].clamp(lo[i], hi[i]));
    let Some((mut value, mut g, mut h)) = eval(x)? else {
        return Ok(None);
    };
    if (0..4).all(|i| lo[i] == hi[i]) {
        return Ok(Some(TrustFound {
            x,
            value,
            settled: true,
        }));
    }
    let mut radius = options.radius;
    let mut steps = 0;
    let mut settled = false;
    while steps < options.steps {
        steps += 1;
        let low: [f64; 4] = std::array::from_fn(|i| (lo[i] - x[i]).max(-radius).min(0.));
        let high: [f64; 4] = std::array::from_fn(|i| (hi[i] - x[i]).min(radius).max(0.));
        let (s, predicted) = best_trust_step(&g, &h, &low, &high);
        if !predicted.is_finite() || predicted <= 4e-16 * (1. + value.abs()) {
            settled = true;
            break;
        }
        let trial: [f64; 4] = std::array::from_fn(|i| {
            if s[i] == lo[i] - x[i] {
                lo[i]
            } else if s[i] == hi[i] - x[i] {
                hi[i]
            } else {
                (x[i] + s[i]).clamp(lo[i], hi[i])
            }
        });
        let at_edge = (0..4).any(|i| s[i].abs() >= radius);
        match eval(trial)? {
            Some((v, gt, ht)) if v > value => {
                let ratio = (v - value) / predicted;
                x = trial;
                value = v;
                g = gt;
                h = ht;
                if ratio < 0.25 {
                    radius *= 0.25;
                } else if ratio > 0.75 && at_edge {
                    radius = (2. * radius).min(options.largest_radius);
                }
            }
            _ => radius *= 0.25,
        }
        if radius < 1e-13 {
            settled = true;
            break;
        }
    }
    Ok(Some(TrustFound { x, value, settled }))
}

/// Fitted limit model: its family, coordinates in the 4-slot representation, and weighted mean log likelihood.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LimitSearch {
    pub(crate) family: Family,
    pub(crate) coords: [f64; 4],
    pub(crate) mean_ll: f64,
}

/// Project a full-model log-shape vector `z = [ln alpha, ln beta, ln gamma, ln delta]` into `family`'s coordinates.
fn project_z(family: Family, z: [f64; 4]) -> [f64; 4] {
    let side = |law: SideLaw, a: f64, b: f64| match law {
        SideLaw::Beta => [
            a.clamp(SEARCH_BOX.0, SEARCH_BOX.1),
            b.clamp(SEARCH_BOX.0, SEARCH_BOX.1),
        ],
        SideLaw::Common | SideLaw::Polarized => [(a - b).clamp(LOGIT_BOX.0, LOGIT_BOX.1), 0.],
        SideLaw::Zero | SideLaw::One => [0., 0.],
    };
    let p = side(family.purchase, z[0], z[1]);
    let d = side(family.dropout, z[2], z[3]);
    [p[0], p[1], d[0], d[1]]
}

/// Fit one limit model from the projections of `from` (full-model log-shape starts).
fn fit_family(
    family: Family,
    kernel: &mut Kernel<'_>,
    from: &[[f64; 4]],
) -> Result<Option<LimitSearch>, crate::Error> {
    let (lo, hi) = family.bounds();
    let options = TrustOptions {
        radius: 1.,
        largest_radius: 8.,
        steps: 60,
    };
    if family.dimension() == 0 {
        let Some((value, _, _)) = kernel.eval(family, [0.; 4])? else {
            return Ok(None);
        };
        return Ok(Some(LimitSearch {
            family,
            coords: [0.; 4],
            mean_ll: value,
        }));
    }
    let ends = kernel.side_by_side(from.len(), |kernel, i| {
        let start = project_z(family, from[i]);
        trust_maximize(|c| kernel.eval(family, c), start, lo, hi, &options)
    })?;
    let mut best: Option<LimitSearch> = None;
    for found in ends.into_iter().flatten() {
        if best.is_none_or(|b| found.value > b.mean_ll) {
            best = Some(LimitSearch {
                family,
                coords: found.x,
                mean_ll: found.value,
            });
        }
    }
    Ok(best)
}

/// Two diverse fixed full-model starts in log shapes, built from mean/heterogeneity pairs `(0.55, 0.3), (0.18, 0.3)`
/// and `(0.25, 0.65), (0.45, 0.65)`.
fn limit_starts(z0: [f64; 4]) -> [[f64; 4]; 3] {
    // (m, h) -> (a, b) = (m (1 - h) / h, (1 - m) (1 - h) / h)
    let from_mh = |m: f64, h: f64| -> [f64; 2] {
        let s = (1. - h) / h;
        [(m * s).ln(), ((1. - m) * s).ln()]
    };
    let [a1, b1] = from_mh(0.55, 0.3);
    let [c1, d1] = from_mh(0.18, 0.3);
    let [a2, b2] = from_mh(0.25, 0.65);
    let [c2, d2] = from_mh(0.45, 0.65);
    [z0, [a1, b1, c1, d1], [a2, b2, c2, d2]]
}

/// Fit all possible limit models among [`FAMILIES`], in the order of [`FAMILIES`].
pub(crate) fn fit_limits(
    kernel: &mut Kernel<'_>,
    counted: &[(u32, u32, u32, f64)],
    z0: [f64; 4],
) -> Result<Vec<LimitSearch>, crate::Error> {
    let from = limit_starts(z0);
    let families: Vec<Family> = FAMILIES
        .into_iter()
        .filter(|family| family.possible(counted))
        .collect();
    let fitted = kernel.side_by_side(families.len(), |kernel, i| {
        fit_family(families[i], kernel, &from)
    })?;
    Ok(fitted.into_iter().flatten().collect())
}

/// Refine already-fitted limit models with one additional start projected from a newly discovered full-model point.
pub(crate) fn refine_limits(
    fitted: &mut [LimitSearch],
    kernel: &mut Kernel<'_>,
    z: [f64; 4],
) -> Result<(), crate::Error> {
    let options = TrustOptions {
        radius: 1.,
        largest_radius: 8.,
        steps: 60,
    };
    let ends = kernel.side_by_side(fitted.len(), |kernel, i| {
        let family = fitted[i].family;
        if family.dimension() == 0 {
            return Ok(None);
        }
        let (lo, hi) = family.bounds();
        let start = project_z(family, z);
        trust_maximize(|c| kernel.eval(family, c), start, lo, hi, &options)
    })?;
    for (entry, found) in fitted.iter_mut().zip(ends) {
        if let Some(found) = found
            && found.value > entry.mean_ll
        {
            entry.coords = found.x;
            entry.mean_ll = found.value;
        }
    }
    Ok(())
}

/// Map a fitted limit model into a full-model starting point at log-parameter depth `DEPTH = 3.` from the origin
/// along that limit's path, clamped to `SEARCH_BOX`.
fn limit_to_full_start(limit: &LimitSearch) -> [f64; 4] {
    const DEPTH: f64 = 3.;
    let clamp = |v: f64| v.clamp(SEARCH_BOX.0, SEARCH_BOX.1);
    let side = |law: SideLaw, c: [f64; 2]| -> [f64; 2] {
        match law {
            SideLaw::Beta => c,
            SideLaw::Common | SideLaw::Polarized => {
                let depth = if law == SideLaw::Common {
                    DEPTH
                } else {
                    -DEPTH
                };
                let l = c[0];
                let ln_m = log_complement(-l);
                let ln_rest = log_complement(l);
                [depth + ln_m, depth + ln_rest]
            }
            SideLaw::Zero => [-DEPTH, 0.],
            SideLaw::One => [0., -DEPTH],
        }
    };
    let p = side(limit.family.purchase, [limit.coords[0], limit.coords[1]]);
    let d = side(limit.family.dropout, [limit.coords[2], limit.coords[3]]);
    [p[0], p[1], d[0], d[1]].map(clamp)
}

fn halton(mut index: u32, radix: u32) -> f64 {
    let (mut f, mut r) = (1., 0.);
    while index > 0 {
        f /= f64::from(radix);
        r += f * f64::from(index % radix);
        index /= radix;
    }
    r
}

/// Primary multi-start bounded trust-region Newton search in `SEARCH_BOX`, from:
/// - `z0` (the Nelder-Mead end),
/// - starts mapped from the fitted limit models (highest limit first),
/// - 8 fixed interior and corner-regime starts,
/// - 12 Halton starts over `[ln(0.02), ln(50)]^4`, and
/// - 8 wide-box Halton starts over `[ln(0.001), ln(1000)]^4`.
///
/// Returns the best candidate `(z, mean_ll, settled)` after rounding through `Parameters::from_log`.
pub(crate) fn primary_search(
    kernel: &mut Kernel<'_>,
    z0: [f64; 4],
    fitted: &[LimitSearch],
) -> Result<Option<TrustFound>, crate::Error> {
    let lo = [SEARCH_BOX.0; 4];
    let hi = [SEARCH_BOX.1; 4];
    let options = TrustOptions {
        radius: 1.,
        largest_radius: 8.,
        steps: 80,
    };
    let mut starts: Vec<[f64; 4]> = Vec::with_capacity(44);
    let mut consider = |start: [f64; 4]| {
        if !starts
            .iter()
            .any(|s| (0..4).map(|i| (s[i] - start[i]).abs()).fold(0., f64::max) < 1e-3)
        {
            starts.push(start);
        }
    };
    consider(z0);
    let mut ordered: Vec<LimitSearch> = fitted.to_vec();
    ordered.sort_by(|a, b| b.mean_ll.total_cmp(&a.mean_ll));
    for limit in &ordered {
        consider(limit_to_full_start(limit));
    }
    // Eight fixed starts: the first lies near the BG/BB estimates in Fader, Hardie and Shang (2010), Table 4,
    // p. 1093 (alpha = 1.204, beta = 0.750, gamma = 0.657, delta = 2.783); the last four span corner regimes
    // (low/high purchase and dropout, polarized, and concentrated).
    const FIXED: [[f64; 4]; 8] = [
        [1.2, 0.8, 0.7, 2.8],
        [1., 1., 1., 3.],
        [2., 2., 0.5, 2.],
        [0.5, 2., 2., 5.],
        [0.1, 3., 0.1, 3.],
        [3., 0.1, 3., 0.1],
        [0.05, 0.05, 0.05, 0.05],
        [30., 30., 30., 30.],
    ];
    for p in FIXED {
        consider(p.map(f64::ln));
    }
    let (hlo, hhi) = (0.02f64.ln(), 50f64.ln());
    for i in 1..=12u32 {
        let z = [2, 3, 5, 7].map(|radix| hlo + (hhi - hlo) * halton(i, radix));
        consider(z);
    }
    let (wlo, whi) = (0.001f64.ln(), 1000f64.ln());
    for i in 13..=20u32 {
        let z = [2, 3, 5, 7].map(|radix| wlo + (whi - wlo) * halton(i, radix));
        consider(z);
    }
    let ends = kernel.side_by_side(starts.len(), |kernel, i| {
        let Some(found) = trust_maximize(
            |z| kernel.eval(Family::FULL, z),
            starts[i],
            lo,
            hi,
            &options,
        )?
        else {
            return Ok(None);
        };
        // Re-evaluate at the physical parameters that `Fit::parameters` will hold, so selection sees the exact
        // returned point.
        let p = Parameters::from_log(found.x);
        let x =
            [p.alpha, p.beta, p.gamma, p.delta].map(|v| v.ln().clamp(SEARCH_BOX.0, SEARCH_BOX.1));
        let value = kernel.mean(Family::FULL, x)?;
        Ok(Some(TrustFound {
            x,
            value,
            settled: found.settled,
        }))
    })?;
    let mut best: Option<TrustFound> = None;
    for found in ends.into_iter().flatten() {
        if found.value.is_finite() && best.is_none_or(|b| found.value > b.value) {
            best = Some(found);
        }
    }
    Ok(best)
}

/// Whether `limit` strictly beats the search point's mean log likelihood `finite`.
pub(crate) fn limit_wins(limit: f64, finite: f64) -> bool {
    finite.is_nan() || finite < limit
}

/// The limit model kept over the search's point `z`, evaluated by the same `kernel`:
/// - the fitted limit model with the highest mean log likelihood (earliest in [`FAMILIES`] on a tie), when it is
///   strictly higher than the full model at `z`;
/// - in its place, a fitted limit model strictly nested in it whose mean log likelihood lies within
///   `KEEP_MARGIN * (1 + |best.mean_ll|)` below `best.mean_ll` and strictly above the search point, choosing the
///   fewest free parameters (and earliest in [`FAMILIES`] on a tie).
pub(crate) fn kept_limit(
    fitted: &[LimitSearch],
    kernel: &mut Kernel<'_>,
    z: [f64; 4],
) -> Result<Option<LimitSearch>, crate::Error> {
    let mut best: Option<LimitSearch> = None;
    for &entry in fitted {
        if entry.mean_ll.is_finite() && best.is_none_or(|b| entry.mean_ll > b.mean_ll) {
            best = Some(entry);
        }
    }
    let Some(best) = best else {
        return Ok(None);
    };
    let finite = kernel.mean(Family::FULL, z)?;
    if !limit_wins(best.mean_ll, finite) {
        return Ok(None);
    }
    let margin = KEEP_MARGIN * (1. + best.mean_ll.abs());
    Ok(fitted
        .iter()
        .filter(|s| {
            s.family.nested_in(best.family)
                && s.mean_ll >= best.mean_ll - margin
                && limit_wins(s.mean_ll, finite)
        })
        .min_by_key(|s| s.family.dimension())
        .copied()
        .or(Some(best)))
}
