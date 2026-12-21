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

//! The forecast of a BG/NBD limit model, from its own parameters in the caller's time unit.
//!
//! "Forecasts at a model limit" in the module documentation of [`crate::bgnbd`] derives each formula here and states
//! the accuracy and the refusals.

use super::{Dropout, History, LimitModel, Prediction, PurchaseRates};

/// The largest `rate * horizon` for which the forecast of one purchase rate with beta dropout sums its series: up
/// to it the series needs at most about 68,000 terms.
pub(crate) const SERIES_LIMIT: f64 = 65536.;

/// `2^-60`: a term of the count series below this share of the term at the mode ends the series on that side.
const SMALL: f64 = 1. / 1_152_921_504_606_846_976.;

/// The refusal of a forecast of immediate dropout for a history with a repeat purchase.
pub(crate) const IMMEDIATE: &str = "The BG/NBD limit model of immediate dropout gives a history with two or more \
     repeat purchases probability zero, and does not determine the purchases of a customer with one repeat \
     purchase; no forecast is available.";
/// The refusal of a forecast of one purchase rate with beta dropout beyond [`SERIES_LIMIT`].
pub(crate) const SERIES: &str = "The BG/NBD limit model of one purchase rate with beta dropout needs more than \
     65,536 expected purchase events over the horizon (rate times horizon); no forecast is available.";
/// The refusal of a forecast whose value is not finite.
pub(crate) const RANGE: &str = "The BG/NBD limit forecast exceeds the finite numerical range.";
/// The refusal of a limit model that a fit cannot return.
pub(crate) const INVALID: &str =
    "The BG/NBD limit model has a parameter outside its range; no forecast is available.";

/// `2^1000` and `2^-1000`: a horizon whose ratio to `alpha + T` is below the normal range is scaled up by the first
/// and the forecast back down by the second, so that the ratio is formed as a normal number.
const UP: f64 = f64::from_bits((1023 + 1000) << 52);
const DOWN: f64 = f64::from_bits((1023 - 1000) << 52);

/// `1 - (1 + u)^-r`, for `u >= 0` and `r > 0`, as `-expm1(-r ln_1p(u))`.
fn rise(r: f64, u: f64) -> f64 {
    -(-r * u.ln_1p()).exp_m1()
}

/// `(1 - (1 + p u)^-n) / p`, for `0 < p < 1`, a normal `u > 0` and `n > 0`: the expected purchases of an active
/// customer with gamma rates and one dropout probability. Where `p u` or `n ln(1 + p u)` is below the normal range,
/// from its first-order form, `n u` or `n ln(1 + p u) / p` ("Forecasts at a model limit" in the module documentation
/// bounds the step).
fn common_mean(n: f64, p: f64, u: f64) -> f64 {
    let z = p * u;
    if z < f64::MIN_POSITIVE {
        return n * u;
    }
    let l = z.ln_1p();
    let y = n * l;
    if y < f64::MIN_POSITIVE {
        n * (l / p)
    } else {
        -(-y).exp_m1() / p
    }
}

/// `1 - e^-v` for `v >= 0`.
fn lapse(v: f64) -> f64 {
    -(-v).exp_m1()
}

/// The log odds `ln(m / (1 - m))` of a probability `m` in `(0, 1)`.
fn log_odds(m: f64) -> f64 {
    m.ln() - (-m).ln_1p()
}

/// Whether the parameters are those of a model that a fit can return: every parameter positive and finite, a
/// probability or share strictly between 0 and 1, and gamma rates only with a dropout law that is not beta.
fn valid(model: &LimitModel) -> bool {
    let positive = |v: f64| v.is_finite() && v > 0.;
    let share = |v: f64| v > 0. && v < 1.;
    let purchase = match model.purchase {
        PurchaseRates::Gamma { r, alpha } => positive(r) && positive(alpha),
        PurchaseRates::Common { rate } => positive(rate),
    };
    let dropout = match model.dropout {
        Dropout::Beta { a, b } => {
            positive(a) && positive(b) && matches!(model.purchase, PurchaseRates::Common { .. })
        }
        Dropout::Common { p } => share(p),
        Dropout::Polarized { share: m } => share(m),
        Dropout::Never | Dropout::Immediate => true,
    };
    purchase && dropout
}

/// The log odds `d` of having left against being active, `P(active) = 1 / (1 + e^d)`, for `x > 0`; `None` when the
/// probability of being active is one.
fn left_odds(model: &LimitModel, h: History) -> Option<f64> {
    // Without a repeat purchase a customer has had no chance to leave.
    if h.repeat_purchases == 0 {
        return None;
    }
    let x = f64::from(h.repeat_purchases);
    let dropout = match model.dropout {
        Dropout::Beta { a, b } => a.ln() - (b + (x - 1.)).ln(),
        Dropout::Common { p } => log_odds(p),
        Dropout::Polarized { share } if h.repeat_purchases == 1 => log_odds(share),
        _ => return None,
    };
    let purchase = match model.purchase {
        PurchaseRates::Gamma { r, alpha } => {
            let denom = alpha + h.last_repeat_age;
            let ratio = if denom.is_finite() {
                (h.observed_age - h.last_repeat_age) / denom
            } else {
                (0.5 * (h.observed_age - h.last_repeat_age))
                    / (0.5 * alpha + 0.5 * h.last_repeat_age)
            };
            (r + x) * ratio.ln_1p()
        }
        PurchaseRates::Common { rate } => rate * (h.observed_age - h.last_repeat_age),
    };
    Some(purchase + dropout)
}

/// The expected purchases over `horizon > 0` of a customer who is active at `T`.
fn if_active(model: &LimitModel, h: History, horizon: f64) -> Result<f64, crate::Error> {
    let x = f64::from(h.repeat_purchases);
    // With x >= 1 a polarized customer who is still active is one who never leaves.
    let stays = matches!(model.dropout, Dropout::Never)
        || (matches!(model.dropout, Dropout::Polarized { .. }) && h.repeat_purchases >= 1);
    Ok(match model.purchase {
        PurchaseRates::Gamma { r, alpha } => {
            let denom = alpha + h.observed_age;
            let u = if denom.is_finite() {
                horizon / denom
            } else {
                (0.5 * horizon) / (0.5 * alpha + 0.5 * h.observed_age)
            };
            let n = r + x;
            // Below the normal range `u` keeps only an absolute accuracy. Every cell is then `(r + x) u` to first
            // order (polarized and immediate dropout reach it with `x = 0` only), with `u` formed from the scaled
            // horizon.
            if u < f64::MIN_POSITIVE && !matches!(model.dropout, Dropout::Beta { .. }) {
                return if denom.is_finite() {
                    Ok(n * (horizon * UP / denom) * DOWN)
                } else {
                    let half_denom = 0.5 * alpha + 0.5 * h.observed_age;
                    Ok(n * ((0.5 * (horizon * UP)) / half_denom) * DOWN)
                };
            }
            match model.dropout {
                _ if stays => n * u,
                Dropout::Common { p } => common_mean(n, p, u),
                Dropout::Polarized { share } => (1. - share) * r * u + share * rise(r, u),
                Dropout::Immediate => rise(r, u),
                _ => return Err(crate::Error::invalid(INVALID)),
            }
        }
        PurchaseRates::Common { rate } => {
            let s = rate * horizon;
            match model.dropout {
                _ if stays => s,
                // Below the normal range, `s p` keeps only an absolute accuracy: the first-order form `s`.
                Dropout::Common { p } if s * p < f64::MIN_POSITIVE => s,
                Dropout::Common { p } => lapse(s * p) / p,
                Dropout::Polarized { share } => (1. - share) * s + share * lapse(s),
                Dropout::Immediate => lapse(s),
                Dropout::Beta { a, b } => {
                    // A positive finite rate times a finite horizon is never NaN.
                    if s > SERIES_LIMIT {
                        return Err(crate::Error::work_limit(SERIES));
                    }
                    count_mean(s, a, b + x)
                }
                _ => return Err(crate::Error::invalid(INVALID)),
            }
        }
    })
}

/// The expected purchases of an active customer with one purchase rate and beta dropout `Beta(a, c)` given
/// activity, `c = b + x`, over a horizon with `s = rate * horizon` expected purchase events: the sum over `k` of
/// `P(N = k) W_k` with `N ~ Poisson(s)`, `W_k` the sum of `w_n` over `n < k`, and `w_n = (c)_n / (a + c)_n` the
/// probability of staying through `n` chances to leave. The terms of the Poisson law are formed relative to the term
/// at the mode, `floor(s)`, and the sum is divided by their total, so no term underflows or overflows. Each side of
/// the mode ends at the first term below `2^-60` of the mode's. Every term is positive.
fn count_mean(s: f64, a: f64, c: f64) -> f64 {
    if s == 0. {
        return 0.;
    }
    let mode = s.floor();
    // The lower end of the sum, and the term there relative to the mode's.
    let (mut low, mut t) = (mode, 1.);
    while low > 0. {
        let next = t * (low / s);
        if next < SMALL {
            break;
        }
        t = next;
        low -= 1.;
    }
    let sum_shape = a + c;
    let (mut w, mut cumulative) = (1., 0.);
    let (mut numerator, mut denominator) = (0., 0.);
    let mut k = 0.;
    loop {
        if k >= low {
            numerator += t * cumulative;
            denominator += t;
            if k >= mode && t < SMALL {
                break;
            }
            t *= s / (k + 1.);
        }
        cumulative += w;
        w *= (c + k) / (sum_shape + k);
        k += 1.;
    }
    numerator / denominator
}

/// The forecast of the limit model for one history: the probability of being active at `T`, the expected purchases
/// over the horizon if active, and their product. Every error of the checked forecast's argument checks, and the
/// refusals named in the module documentation.
pub(crate) fn forecast(
    model: &LimitModel,
    h: History,
    horizon: f64,
) -> Result<Prediction, crate::Error> {
    h.validate()?;
    if !horizon.is_finite() || horizon < 0. {
        return Err(crate::Error::invalid(
            "future horizon must be finite and nonnegative",
        ));
    }
    if !valid(model) {
        return Err(crate::Error::invalid(INVALID));
    }
    if matches!(model.dropout, Dropout::Immediate) && h.repeat_purchases >= 1 {
        return Err(crate::Error::not_identified(IMMEDIATE));
    }
    // ln P(active) = -ln(1 + e^d), and P(active) itself, without overflow.
    let (alive, log_alive) = match left_odds(model, h) {
        None => (1., 0.),
        Some(d) if d.is_nan() => return Err(crate::Error::out_of_range(RANGE)),
        Some(d) => {
            let alive = if d > 0. {
                let e = (-d).exp();
                e / (1. + e)
            } else {
                1. / (1. + d.exp())
            };
            (alive, -(d.max(0.) + (-d.abs()).exp().ln_1p()))
        }
    };
    if horizon == 0. {
        return Ok(Prediction {
            probability_active: alive,
            expected_if_active: 0.,
            expected_purchases: 0.,
        });
    }
    let expected_if_active = if_active(model, h, horizon)?;
    if !expected_if_active.is_finite() {
        return Err(crate::Error::out_of_range(RANGE));
    }
    // Below the normal range the probability keeps only an absolute accuracy; the product is then formed from the
    // logarithms, so that it keeps its relative accuracy where it is itself a normal number.
    let expected_purchases =
        if alive >= f64::MIN_POSITIVE || alive == 0. || expected_if_active == 0. {
            alive * expected_if_active
        } else {
            (log_alive + expected_if_active.ln()).exp()
        };
    Ok(Prediction {
        probability_active: alive,
        expected_if_active,
        expected_purchases,
    })
}
