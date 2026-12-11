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

//! The four limit models of sBG, their fits in closed form, and the rules that decide from the counts alone where the
//! likelihood of a cohort has its highest value.
//!
//! Everything here is derived here; `tools/reference/sbg_limit_models/DERIVATION.md` in the crate's repository gives
//! every step. In short: with survivor counts `s_0 >= ... >= s_n` and `d_t = s_(t-1) - s_t` departures in period `t`,
//! the log likelihood of a law `G` of the churn probability `theta` on `[0, 1]` is
//! `sum_t d_t ln E[theta (1 - theta)^(t-1)] + s_n ln E[(1 - theta)^n]`, a continuous function of the first `n`
//! moments of `G`. As `(alpha, beta)` leaves every compact set of `(0, infinity)^2` the moments of the beta law come
//! close only to those of four kinds of law: one churn probability `p` for everyone (`alpha + beta -> infinity`,
//! common churn), a share `m` that leaves at the first renewal and the rest never (`alpha + beta -> 0`, polarized
//! churn), `theta = 0` (no churn) and `theta = 1` (everyone leaves at once). So the highest value of the likelihood is
//! reached either at finite shapes or at one of these limit models, and the four are all the limits there are.
//!
//! Written with the conditional churn probabilities `pi_t = E[theta (1 - theta)^(t-1)] / E[(1 - theta)^(t-1)]`, the
//! log likelihood is `sum_t d_t ln pi_t + s_t ln(1 - pi_t)`, a sum of binomial terms; under a beta law
//! `pi_t = alpha / (alpha + beta + t - 1)`, which falls strictly with `t`.

use super::Parameters;
use crate::ModelLimit;
use std::cmp::Ordering;

/// The box of the fit's search in `ln alpha` and `ln beta`, as `sbg::fit` passes it to the optimiser.
pub(crate) const SEARCH_BOX: (f64, f64) = (-12., 12.);

/// A limit model of sBG: a law of the churn probability that is a limit of beta laws and not itself a beta law, with
/// its own fitted parameter. [`Fit::limit_model`](super::Fit::limit_model) holds the one that a fit keeps; "The status
/// of a fit" in the module documentation of [`crate::sbg`] says when.
///
/// The names follow the dropout laws of [`bgnbd::Dropout`](crate::bgnbd::Dropout). The enum is
/// `#[non_exhaustive]`: a `match` on it needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum LimitModel {
    /// No customer churns: `theta = 0`, the limit as `alpha -> 0` with `beta` fixed.
    Never,
    /// Every customer has the same churn probability `p` at each renewal: the limit as `alpha + beta -> infinity`
    /// with `alpha / (alpha + beta) = p`.
    Common {
        /// The common churn probability.
        p: f64,
    },
    /// A share of customers churns at the first renewal opportunity and the rest never: the limit as
    /// `alpha + beta -> 0` with `alpha / (alpha + beta)` equal to the share.
    Polarized {
        /// The share of customers that churns at the first renewal opportunity.
        share: f64,
    },
    /// Every customer churns at the first renewal opportunity: `theta = 1`, the limit as `beta -> 0` with `alpha`
    /// fixed.
    Immediate,
}

/// The four kinds of limit model, in the order in which a tie between two of them keeps the earlier.
pub(crate) const TIE_ORDER: [ModelLimit; 4] = [
    ModelLimit::NoDropout,
    ModelLimit::CommonDropout,
    ModelLimit::PolarizedDropout,
    ModelLimit::ImmediateDropout,
];

impl LimitModel {
    /// The limit that [`Fit::status`](super::Fit::status) names for a fit that keeps this model:
    /// [`ModelLimit::NoDropout`], [`ModelLimit::CommonDropout`], [`ModelLimit::PolarizedDropout`] or
    /// [`ModelLimit::ImmediateDropout`].
    pub fn limit(self) -> ModelLimit {
        match self {
            Self::Never => ModelLimit::NoDropout,
            Self::Common { .. } => ModelLimit::CommonDropout,
            Self::Polarized { .. } => ModelLimit::PolarizedDropout,
            Self::Immediate => ModelLimit::ImmediateDropout,
        }
    }

    /// The number of free parameters of the model.
    pub(crate) fn dimension(self) -> usize {
        match self {
            Self::Never | Self::Immediate => 0,
            Self::Common { .. } | Self::Polarized { .. } => 1,
        }
    }

    /// Whether the law of `self` is a limit of the laws of `outer` other than `outer` itself: no churn and churn at
    /// once are the common or polarized law with the probability or share at 0 and at 1. Common and polarized churn
    /// share only those two laws and are not nested in each other. Every limit model is a limit of the full model.
    pub(crate) fn nested_in(self, outer: Self) -> bool {
        matches!(
            (self, outer),
            (
                Self::Never | Self::Immediate,
                Self::Common { .. } | Self::Polarized { .. }
            )
        )
    }
}

/// A limit model fitted to a cohort in closed form, with its total log likelihood.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LimitFit {
    pub(crate) model: LimitModel,
    /// The model's highest total log likelihood over its parameter, `0` or negative.
    pub(crate) log_likelihood: f64,
}

/// The highest value of the likelihood of a cohort with exactly two periods with anyone at risk, at finite shapes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Interior {
    /// The maximum, `alpha = d_1 d_2 / Delta` and `beta = s_1 d_2 / Delta` with `Delta = d_1 s_1 - d_2 s_0`. The fit
    /// keeps the search's point; the tests read these shapes.
    #[cfg_attr(not(all(test, repository_tests)), allow(dead_code))]
    pub(crate) parameters: Parameters,
    /// The total log likelihood at the maximum.
    pub(crate) log_likelihood: f64,
    /// Whether `ln alpha` and `ln beta` both lie strictly inside [`SEARCH_BOX`], as binary64 numbers.
    pub(crate) inside_box: bool,
}

/// Where the likelihood of a cohort has its highest value over the shapes `alpha, beta > 0` and their limits, as the
/// counts alone decide it ([`supremum`]).
#[derive(Debug, Clone, Copy)]
pub(crate) enum Supremum {
    /// The highest value is reached at this limit model and at no point of finite shapes.
    Limit(LimitFit),
    /// The highest value is reached at these finite shapes, and at no other point and no limit model.
    Interior(Interior),
    /// The highest value is reached at finite shapes, higher than at every limit model; the shapes have no closed
    /// form here and can lie outside the search box.
    InteriorExists,
    /// Only one period has anyone at risk, and some but not all of the cohort leave in it: the likelihood depends on
    /// the shapes only through `alpha / (alpha + beta)`, whose best value is this share. `sbg::fit` refuses every
    /// such cohort, because it needs three counts.
    NotIdentified {
        /// The share `d_1 / s_0` that leaves in the first period, the best value of `alpha / (alpha + beta)`. The
        /// fit never meets this case; the tests read the share.
        #[cfg_attr(not(all(test, repository_tests)), allow(dead_code))]
        mean_churn: f64,
    },
}

/// The sums of the counts that the rules use, exact in integers, over the periods with anyone at risk.
struct Counts {
    /// `s_0`.
    initial: u128,
    /// `d_1 = s_0 - s_1`.
    first_departed: u128,
    /// `s_1`.
    first_stayed: u128,
    /// `D = s_0 - s_n`, everyone who left.
    departed: u128,
    /// `X = s_0 + ... + s_(n-1)`, the customer periods at risk; `E = X - D` were renewed.
    exposure: u128,
    /// `s_n`.
    last: u128,
}

impl Counts {
    fn of(s: &[u64]) -> Self {
        let last = s.len() - 1;
        let exposure = s[..last].iter().map(|&v| u128::from(v)).sum::<u128>();
        Self {
            initial: u128::from(s[0]),
            first_departed: u128::from(s[0] - s[1]),
            first_stayed: u128::from(s[1]),
            departed: u128::from(s[0] - s[last]),
            exposure,
            last: u128::from(s[last]),
        }
    }

    /// `E = X - D`, the renewals.
    fn stayed(&self) -> u128 {
        self.exposure - self.departed
    }

    /// Whether anyone leaves after the first period: `d_t > 0` for some `t >= 2`, that is `s_1 > s_n`.
    fn later_departed(&self) -> bool {
        self.first_stayed > self.last
    }
}

/// `a ln(a / (a + b)) + b ln(b / (a + b))`, the highest value of `a ln q + b ln(1 - q)` over `q`, at
/// `q = a / (a + b)`; a zero count adds nothing. Formed as `-(a ln(1 + b / a) + b ln(1 + a / b))`, two terms of one
/// sign, so that nothing cancels.
fn binomial_maximum(a: u128, b: u128) -> f64 {
    if a == 0 || b == 0 {
        return 0.;
    }
    let (a, b) = (a as f64, b as f64);
    -(a * (b / a).ln_1p() + b * (a / b).ln_1p())
}

/// `a / (a + b)` from two counts whose sum is `total`.
fn share(a: u128, total: u128) -> f64 {
    a as f64 / total as f64
}

/// The number of periods with anyone at risk: the periods `t = 1, ..., n` with `s_(t-1) > 0`. A cohort whose
/// survivors reach zero at period `k` has the likelihood of its first `k + 1` counts.
pub(crate) fn periods_at_risk(s: &[u64]) -> usize {
    let n = s.len() - 1;
    s[1..].iter().position(|&v| v == 0).map_or(n, |k| k + 1)
}

/// The counts of the periods with anyone at risk: `s_0, ..., s_k` with `k` from [`periods_at_risk`].
fn at_risk(s: &[u64]) -> &[u64] {
    &s[..=periods_at_risk(s)]
}

/// No churn: total `0` when nobody leaves; `None` otherwise, when it gives the cohort probability zero.
pub(crate) fn fit_never(s: &[u64]) -> Option<LimitFit> {
    (s[0] == s[s.len() - 1]).then_some(LimitFit {
        model: LimitModel::Never,
        log_likelihood: 0.,
    })
}

/// Churn at once: total `0` when everyone leaves in the first period; `None` otherwise.
pub(crate) fn fit_immediate(s: &[u64]) -> Option<LimitFit> {
    (s[1] == 0).then_some(LimitFit {
        model: LimitModel::Immediate,
        log_likelihood: 0.,
    })
}

/// Common churn, the geometric model: `p = D / X`, with the total `D ln p + E ln(1 - p)`. It gives every cohort a
/// positive likelihood at that `p`; at `D = 0` it is no churn and at `E = 0` churn at once.
pub(crate) fn fit_common(s: &[u64]) -> LimitFit {
    let c = Counts::of(s);
    LimitFit {
        model: LimitModel::Common {
            p: share(c.departed, c.exposure),
        },
        log_likelihood: binomial_maximum(c.departed, c.stayed()),
    }
}

/// Polarized churn: possible only when nobody leaves after the first period; then the share is `d_1 / s_0` and the
/// total `d_1 ln(d_1 / s_0) + s_1 ln(s_1 / s_0)`. `None` when someone leaves after the first period.
pub(crate) fn fit_polarized(s: &[u64]) -> Option<LimitFit> {
    let c = Counts::of(s);
    (!c.later_departed()).then(|| LimitFit {
        model: LimitModel::Polarized {
            share: share(c.first_departed, c.initial),
        },
        log_likelihood: binomial_maximum(c.first_departed, c.first_stayed),
    })
}

/// The four limit models fitted to the cohort, in the order no churn, common, polarized, churn at once; `None` for a
/// model that gives the cohort probability zero at every parameter.
pub(crate) fn fit_all(s: &[u64]) -> [Option<LimitFit>; 4] {
    [
        fit_never(s),
        Some(fit_common(s)),
        fit_polarized(s),
        fit_immediate(s),
    ]
}

/// The limit model with the highest total; on equal totals the one with fewer parameters, and then the earlier in
/// [`TIE_ORDER`]. Equal totals happen at `D = 0`, where common and polarized churn fit no churn; at `s_1 = 0`, where
/// they fit churn at once; and on two counts with `0 < d_1 < s_0` (one period with anyone at risk), where common and
/// polarized churn are the same binomial with `p = share = d_1 / s_0` and equal totals, bit for bit, so that common
/// churn is kept (for example `[10, 4]`). With three or more counts common and polarized churn never tie otherwise.
pub(crate) fn best(s: &[u64]) -> LimitFit {
    let rank = |f: &LimitFit| {
        let order = TIE_ORDER.iter().position(|&l| l == f.model.limit());
        (f.model.dimension(), order)
    };
    let mut kept: Option<LimitFit> = None;
    for fit in fit_all(s).into_iter().flatten() {
        kept = Some(match kept {
            None => fit,
            Some(k) => match fit.log_likelihood.partial_cmp(&k.log_likelihood) {
                Some(Ordering::Greater) => fit,
                Some(Ordering::Equal) if rank(&fit) < rank(&k) => fit,
                _ => k,
            },
        });
    }
    // Common churn always gives a positive likelihood, so the loop keeps at least that model.
    kept.unwrap_or_else(|| fit_common(s))
}

/// `a * b` for two integers below `2^128`, exactly, as its high and low 128 bits.
fn wide_mul(a: u128, b: u128) -> (u128, u128) {
    const LOW: u128 = u64::MAX as u128;
    let (a1, a0) = (a >> 64, a & LOW);
    let (b1, b0) = (b >> 64, b & LOW);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    // The middle sum `p01 + p10 + (p00 >> 64)` can need 129 bits; carry its top bit separately.
    let (middle, carry) = p01.overflowing_add(p10);
    let (middle, carry2) = middle.overflowing_add(p00 >> 64);
    let carries = u128::from(carry) + u128::from(carry2);
    let low = (middle << 64) | (p00 & LOW);
    let high = p11 + (middle >> 64) + (carries << 64);
    (high, low)
}

/// The order of `a * b` against `c * d`, exactly.
fn compare_products(a: u128, b: u128, c: u128, d: u128) -> Ordering {
    wide_mul(a, b).cmp(&wide_mul(c, d))
}

/// The head-rate condition: for every `k = 1, ..., n - 1`, the share of the customer periods at risk in periods
/// `1..k` that ended in a departure is at most that share over all `n` periods,
/// `(s_0 - s_k) / (s_0 + ... + s_(k-1)) <= D / X`. Decided in exact integer arithmetic. When it holds and the cohort
/// has two or more periods with anyone at risk, departures after the first period and `D > 0`, common churn is the
/// highest value of the likelihood over every beta law and every limit (derived in `DERIVATION.md`). `None` when a
/// sum overflows 128 bits, which needs `2^64` counts or more.
pub(crate) fn head_rates_at_most_overall(s: &[u64]) -> Option<bool> {
    let c = Counts::of(s);
    let mut head_exposure = 0u128;
    for k in 1..s.len() - 1 {
        head_exposure = head_exposure.checked_add(u128::from(s[k - 1]))?;
        let head_departed = u128::from(s[0] - s[k]);
        if compare_products(head_departed, c.exposure, c.departed, head_exposure)
            == Ordering::Greater
        {
            return Some(false);
        }
    }
    Some(true)
}

/// The sign of the one-sided derivative of the log likelihood along the path into common churn at its fitted `p`:
/// `alpha = p / kappa`, `beta = (1 - p) / kappa`, `kappa -> 0` from above. The derivative in `kappa` at `0` is
/// `(D S_1 - E S_2) / E` with `S_1 = sum_t (t - 1) s_t` and `S_2 = sum_t (t - 1) d_t` (derived in `DERIVATION.md`);
/// `Greater` means that the likelihood rises from common churn into the beta laws. Decided in exact integer
/// arithmetic. `None` when `D = 0` or `E = 0`, where common churn is no churn or churn at once and the path has no
/// such derivative, or when a sum overflows 128 bits, which needs about `2^32` counts or more.
pub(crate) fn common_slope(s: &[u64]) -> Option<Ordering> {
    let c = Counts::of(s);
    if c.departed == 0 || c.stayed() == 0 {
        return None;
    }
    let (mut weighted_stayed, mut weighted_departed) = (0u128, 0u128);
    for t in 2..s.len() {
        let w = (t - 1) as u128;
        weighted_stayed = weighted_stayed.checked_add(w.checked_mul(u128::from(s[t]))?)?;
        weighted_departed =
            weighted_departed.checked_add(w.checked_mul(u128::from(s[t - 1] - s[t]))?)?;
    }
    Some(compare_products(
        c.departed,
        weighted_stayed,
        c.stayed(),
        weighted_departed,
    ))
}

/// The exact maximum of a cohort with exactly two periods with anyone at risk (`s_1 > 0` and `s_2` the last count or
/// the first zero), when it lies at finite shapes: `0 < q_1 < q_0 < 1` with `q_0 = d_1 / s_0` and `q_1 = d_2 / s_1`.
/// The conditional churn probabilities of the first two periods, `pi_1 = alpha / (alpha + beta)` and
/// `pi_2 = alpha / (alpha + beta + 1)`, map the shapes one to one onto `0 < pi_2 < pi_1 < 1`, and the log likelihood
/// is `d_1 ln pi_1 + s_1 ln(1 - pi_1) + d_2 ln pi_2 + s_2 ln(1 - pi_2)`, highest at `pi_1 = q_0`, `pi_2 = q_1`.
/// `None` for every other cohort.
pub(crate) fn two_period_interior(s: &[u64]) -> Option<Interior> {
    let s = at_risk(s);
    if s.len() != 3 {
        return None;
    }
    let (s0, s1, s2) = (u128::from(s[0]), u128::from(s[1]), u128::from(s[2]));
    let (d1, d2) = (s0 - s1, s1 - s2);
    // q_1 < q_0 is d_2 s_0 < d_1 s_1; d_2 > 0 makes q_1 > 0. Each product of two counts fits in 128 bits.
    if d2 == 0 || d2 * s0 >= d1 * s1 {
        return None;
    }
    let delta = (d1 * s1 - d2 * s0) as f64;
    let alpha = (d1 * d2) as f64 / delta;
    let beta = (s1 * d2) as f64 / delta;
    let inside = |v: f64| v.ln() > SEARCH_BOX.0 && v.ln() < SEARCH_BOX.1;
    Some(Interior {
        parameters: Parameters { alpha, beta },
        log_likelihood: binomial_maximum(d1, s1) + binomial_maximum(d2, s2),
        inside_box: inside(alpha) && inside(beta),
    })
}

/// Where the likelihood of the cohort has its highest value, when the counts alone decide it; `None` when they do
/// not. The counts are those `sbg::fit` accepts, or two counts: nonincreasing, with `s_0 > 0`. The rules, in order
/// (derived in `DERIVATION.md`):
///
/// 1. Nobody leaves: no churn.
/// 2. Everyone leaves in the first period (`s_1 = 0`): churn at once.
/// 3. One period with anyone at risk (two counts), some but not all leave: not identified.
/// 4. Nobody leaves after the first period: polarized churn.
/// 5. The head-rate condition ([`head_rates_at_most_overall`]) holds: common churn.
/// 6. Exactly two periods with anyone at risk: the interior maximum of [`two_period_interior`]; rules 1 to 6 decide
///    every cohort with at most two periods with anyone at risk.
/// 7. The likelihood rises from common churn into the beta laws ([`common_slope`] is `Greater`): a finite maximum
///    exists.
///
/// Otherwise `None`: where the derivative is negative common churn is a local maximum, but a beta law further away
/// can be higher, so `None` does not mean common churn (`DERIVATION.md` gives cohorts with a higher beta law, for
/// the derivative negative and zero).
pub(crate) fn supremum(s: &[u64]) -> Option<Supremum> {
    if let Some(fit) = fit_never(s) {
        return Some(Supremum::Limit(fit));
    }
    if let Some(fit) = fit_immediate(s) {
        return Some(Supremum::Limit(fit));
    }
    if s.len() == 2 {
        return Some(Supremum::NotIdentified {
            mean_churn: share(u128::from(s[0] - s[1]), u128::from(s[0])),
        });
    }
    if let Some(fit) = fit_polarized(s) {
        return Some(Supremum::Limit(fit));
    }
    if head_rates_at_most_overall(s)? {
        return Some(Supremum::Limit(fit_common(s)));
    }
    if let Some(interior) = two_period_interior(s) {
        return Some(Supremum::Interior(interior));
    }
    match common_slope(s)? {
        Ordering::Greater => Some(Supremum::InteriorExists),
        _ => None,
    }
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/sbg_limit_checks.rs"]
mod checks;
