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

//! The two limit models of the exponential-gamma fit, the screen of the data it counts, and the choice of the limit
//! model it keeps.
//!
//! Over the shares `s_i` of the weights (each weight divided by the largest, then by the total of those ratios), the
//! fit's mean log likelihood is `l(r, alpha) = D (ln r - ln alpha) - sum s_i (r + d_i) ln(1 + t_i / alpha)`, with
//! `d_i` one for a cancellation and `D = sum s_i d_i`. A history counts when its share is positive. The limit models
//! (derived in the README of the answer key `tests/fixtures/exponential_gamma_limits` in the crate's repository, which
//! checks each against the full model along its path at high precision):
//!
//! - no dropout, `S(t) = 1`: the limit `r -> 0`. Its mean is `0` without a counted cancellation and minus infinity
//!   with one;
//! - common dropout, one rate `lambda` for every customer: the limit `r, alpha -> infinity` with
//!   `r / alpha = lambda`, where `r ln(1 + t / alpha) -> lambda t` and `ln(1 + t / alpha) -> 0`. Its mean is
//!   `D ln lambda - lambda m`, with `m = sum s_i t_i`, highest at `lambda = D / m`, where it is
//!   `D (ln D - ln m - 1)`. Without a counted cancellation its supremum is `0`, at `lambda -> 0`, which is no dropout.

use super::History;
use crate::ModelLimit;

/// What the counted histories say before any search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Screen {
    /// `D`: the total share of the counted cancellations, summed in the order of the histories.
    pub(crate) cancelled: f64,
    /// Whether a counted history is a cancellation. Without one, the mean log likelihood is negative at every point
    /// and its supremum, `0`, is the no-dropout limit, which the fit keeps whatever its search finds.
    pub(crate) any_cancellation: bool,
    /// Whether a counted history is a cancellation at `t = 0`. The likelihood then has no maximum: it rises without
    /// bound as `alpha` falls toward zero, so a maximum that the search finds is a local one.
    pub(crate) cancellation_at_zero: bool,
    /// Whether every counted history's likelihood is unchanged along one direction of `(r, alpha)`, at every point:
    /// exactly when the counted histories other than active customers at `t = 0` are all of one kind, the same time
    /// and the same flag. With a positive weighted mean time that kind has `t > 0`, and the data fix only the survival
    /// to that time (no cancellation) or only the density at it (all cancelled). The supremum is then a limit model
    /// with no free parameter: no dropout, or common dropout at the rate one over that time.
    pub(crate) flat: bool,
}

/// The screen of `histories` with the fit's `shares` (one per history, in the same order).
pub(crate) fn screen(histories: &[History], shares: &[f64]) -> Screen {
    let mut cancelled = 0.;
    let mut any_cancellation = false;
    let mut cancellation_at_zero = false;
    let mut first_kind: Option<(f64, bool)> = None;
    let mut one_kind = true;
    for (h, &s) in histories.iter().zip(shares) {
        if s <= 0. {
            continue;
        }
        if h.cancelled {
            cancelled += s;
            any_cancellation = true;
            cancellation_at_zero |= h.t == 0.;
        }
        // An active customer at `t = 0` contributes nothing to the likelihood.
        if h.t > 0. || h.cancelled {
            let kind = (h.t, h.cancelled);
            match first_kind {
                None => first_kind = Some(kind),
                Some(first) => one_kind &= first == kind,
            }
        }
    }
    Screen {
        cancelled,
        any_cancellation,
        cancellation_at_zero,
        flat: one_kind,
    }
}

/// A limit model with its own parameter, in the caller's time unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Limit {
    /// No customer cancels.
    NoDropout,
    /// Every customer cancels at the same rate per unit of time.
    CommonDropout { rate: f64 },
}

impl Limit {
    /// The [`ModelLimit`] that a fit keeping this model names.
    pub(crate) fn limit(self) -> ModelLimit {
        match self {
            Limit::NoDropout => ModelLimit::NoDropout,
            Limit::CommonDropout { .. } => ModelLimit::CommonDropout,
        }
    }

    /// The public form of the model, with the same rate.
    pub(crate) fn public(self) -> super::LimitModel {
        match self {
            Limit::NoDropout => super::LimitModel::NoDropout,
            Limit::CommonDropout { rate } => super::LimitModel::CommonDropout { rate },
        }
    }

    /// Whether `self` is a limit of `outer` other than `outer` itself: no dropout is common dropout at
    /// `lambda -> 0`.
    pub(crate) fn nested_in(self, outer: Limit) -> bool {
        matches!(
            (self, outer),
            (Limit::NoDropout, Limit::CommonDropout { .. })
        )
    }

    /// The number of free parameters of the model.
    fn dimension(self) -> usize {
        match self {
            Limit::NoDropout => 0,
            Limit::CommonDropout { .. } => 1,
        }
    }
}

/// A fitted limit model and its mean log likelihood over the shares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LimitFit {
    pub(crate) model: Limit,
    pub(crate) mean: f64,
}

/// The no-dropout model: mean `0` without a counted cancellation and minus infinity with one.
pub(crate) fn no_dropout(screen: &Screen) -> LimitFit {
    LimitFit {
        model: Limit::NoDropout,
        mean: if screen.any_cancellation {
            f64::NEG_INFINITY
        } else {
            0.
        },
    }
}

/// The common-dropout model at its maximum, `lambda = D / m` with mean `D (ln D - ln m - 1)`, for the weighted mean
/// time served `scale` (`m`, the fit's own). `None` without a counted cancellation, where the model's supremum is the
/// no-dropout model. The mean is formed from `ln D` and `ln m`, not from `ln lambda`, so that it stays finite where
/// `D / m` underflows. The rate is `D / m` rounded once: subnormal below `2^-1022`, with fewer significant bits, and
/// zero below `2^-1075`. A rate of zero gives `S(t) = 1`, the no-dropout law under another name, while the mean is
/// still the common-dropout limit's (finite), not the no-dropout mean (minus infinity with a counted cancellation).
pub(crate) fn common_dropout(screen: &Screen, scale: f64) -> Option<LimitFit> {
    let d = screen.cancelled;
    screen.any_cancellation.then(|| LimitFit {
        model: Limit::CommonDropout { rate: d / scale },
        mean: d * (d.ln() - scale.ln() - 1.),
    })
}

/// The margin of the tie rule between nested limit models, relative to `1 + |l|` for the winner's mean `l`: the
/// search's stopping tolerance on its mean cost.
pub(crate) const TIE: f64 = 1e-10;

/// The limit model that the fit keeps against the search's mean `search` (the fit's own objective at its point),
/// or `None` when it keeps the search's point.
///
/// Without a counted cancellation it keeps the no-dropout model whatever `search` is: the exact mean is negative at
/// every point, so no comparison in binary64 decides it. On flat data with a cancellation (every counted history with
/// `t > 0` cancelled at one time) it keeps the common-dropout model whatever `search` is, for the same reason: the
/// mean, maximised over `r`, rises strictly with `alpha` toward that model's. Otherwise it fits both models, and
/// [`choose`] decides.
pub(crate) fn kept(screen: &Screen, scale: f64, search: f64) -> Option<LimitFit> {
    let none = no_dropout(screen);
    if !screen.any_cancellation {
        return Some(none);
    }
    let common = common_dropout(screen, scale);
    if screen.flat {
        return common;
    }
    let fitted: Vec<LimitFit> = std::iter::once(none).chain(common).collect();
    choose(&fitted, search)
}

/// Among `fitted`, the one with the highest finite mean (the earlier on a tie), kept only when that mean is strictly
/// higher than `search`; equality keeps the search's point, and a `search` that is NaN loses to any finite mean. In
/// place of that winner, a model nested in it whose mean lies at most `TIE (1 + |l|)` below the winner's mean `l` and
/// strictly above `search` is kept, the one with the fewest parameters.
pub(crate) fn choose(fitted: &[LimitFit], search: f64) -> Option<LimitFit> {
    let mut best: Option<LimitFit> = None;
    for &f in fitted {
        if f.mean.is_finite() && best.is_none_or(|b| f.mean > b.mean) {
            best = Some(f);
        }
    }
    let winner = best.filter(|b| wins(b.mean, search))?;
    let margin = TIE * (1. + winner.mean.abs());
    let nested = fitted
        .iter()
        .filter(|f| {
            f.model.nested_in(winner.model)
                && f.mean.is_finite()
                && f.mean >= winner.mean - margin
                && wins(f.mean, search)
        })
        .min_by_key(|f| f.model.dimension())
        .copied();
    Some(nested.unwrap_or(winner))
}

/// Whether a limit model's mean `limit` wins over the search's mean `search`: only when strictly higher; a NaN
/// `search` loses.
fn wins(limit: f64, search: f64) -> bool {
    search.is_nan() || search < limit
}

/// The best point at the lower wall of the search box in `alpha`, with its mean log likelihood over the shares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Wall {
    /// `alpha = m e^-12`, the smallest `alpha` the search evaluates, formed as the search forms it.
    pub(crate) alpha: f64,
    /// The `r` that maximises the mean at that `alpha` over all `r > 0`, also outside the search's range of `r`.
    pub(crate) r: f64,
    pub(crate) mean: f64,
}

/// The mean log likelihood maximised over `r` at the lower wall `alpha = m e^-12` of the search box, for the weighted
/// mean time served `scale` (`m`, the fit's own) and the fit's `shares`; `None` without a counted cancellation.
///
/// At a fixed `alpha` the mean is `D ln r - D ln alpha - r M - C`, with `M = sum s_i ln(1 + t_i / alpha)` over the
/// counted histories and `C` the same sum over the counted cancellations. It is strictly concave in `ln r`, so its
/// maximiser is `r = D / M` and its maximum `D (ln D - 1 - ln alpha - ln M) - C`. Each logarithm is taken on its own,
/// so that the mean stays finite where `alpha M` would fall below the normal range. With a counted cancellation at
/// `t = 0` the likelihood rises without bound as `alpha` falls, and a point the fit keeps whose mean is not strictly
/// above this one is not the highest point of its box ([`wall_wins`]).
pub(crate) fn wall(
    histories: &[History],
    shares: &[f64],
    screen: &Screen,
    scale: f64,
) -> Option<Wall> {
    if !screen.any_cancellation {
        return None;
    }
    let alpha = scale * super::BOUNDS.0.exp();
    let mut all = 0.;
    let mut cancelled = 0.;
    for (h, &s) in histories.iter().zip(shares) {
        if s <= 0. {
            continue;
        }
        let term = s * super::log_ratio_sum(h.t, alpha);
        all += term;
        if h.cancelled {
            cancelled += term;
        }
    }
    let d = screen.cancelled;
    Some(Wall {
        alpha,
        r: d / all,
        mean: d * (d.ln() - 1. - alpha.ln() - all.ln()) - cancelled,
    })
}

/// Whether the wall's mean `wall` beats the mean `kept` of the point the fit keeps, on data with a counted
/// cancellation at `t = 0`: when it is at least as high (a tie goes to the wall), or when either mean is NaN. The
/// kept point is then not reported as a maximum: the likelihood rises out of the search box toward a cancellation at
/// `t = 0`.
pub(crate) fn wall_wins(wall: f64, kept: f64) -> bool {
    kept.is_nan() || wall.is_nan() || kept <= wall
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/exponential_gamma_limit_checks.rs"]
mod checks;
