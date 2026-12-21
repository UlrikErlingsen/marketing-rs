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

//! The forecasts of a BG/BB limit model (`predict` and `discounted_expected_purchases`) from its own parameters.
//!
//! "Forecasts at a model limit" in the module documentation of [`crate::bgbb`] states each limit formula,
//! accuracy note and refusal rule.

use super::discounted;
use super::limits::{Dropout, LimitModel, Purchase, log_complement, logistic};
use super::{
    DiscountedTransactions, History, Prediction, check_discount, check_forecast_work, ln_beta,
    ln_sum,
};

/// The refusal of a limit model with parameters outside their valid range (or the full `(Beta, Beta)` model).
pub(crate) const INVALID: &str =
    "The BG/BB limit model has a parameter outside its range; no forecast is available.";

/// The refusal of a forecast for a history whose probability is zero under the limit model.
pub(crate) const ZERO_PROBABILITY: &str =
    "The BG/BB limit model gives this history probability zero; no forecast is available.";

/// The refusal of a forecast whose value is not finite.
pub(crate) const RANGE: &str = "The BG/BB limit forecast exceeds the finite numerical range.";

/// Rising-factorial threshold for exact cancellation-free beta log moments.
const DIRECT_SUM_CAP: u32 = 1024;

/// Whether `model` is a valid BG/BB limit model that a fit can return.
fn valid(model: &LimitModel) -> bool {
    let positive_pair =
        |a: f64, b: f64| a.is_finite() && b.is_finite() && a > 0. && b > 0. && (a + b).is_finite();
    let share = |v: f64| v > 0. && v < 1.;
    let purchase = match model.purchase {
        Purchase::Beta { alpha, beta } => positive_pair(alpha, beta),
        Purchase::Common { p } => share(p),
        Purchase::Polarized { share: m } => share(m),
        Purchase::Certain => true,
    };
    let dropout = match model.dropout {
        Dropout::Beta { gamma, delta } => {
            positive_pair(gamma, delta) && !matches!(model.purchase, Purchase::Beta { .. })
        }
        Dropout::Common { q } => share(q),
        Dropout::Polarized { share: m } => share(m),
        Dropout::Never => true,
    };
    purchase && dropout
}

/// Exact cancellation-free `ln(B(a + i, b + k) / B(a, b))` for positive finite `a, b` with finite `a + b`.
fn ln_beta_ratio(a: f64, b: f64, i: u32, k: u32) -> f64 {
    if i == 0 && k == 0 {
        return 0.;
    }
    let total = u64::from(i) + u64::from(k);
    if total <= u64::from(DIRECT_SUM_CAP) {
        let s = a + b;
        let ln_a_over_s = (a / s).ln();
        let ln_b_over_s = (b / s).ln();
        let mut out = 0.;
        for r in 0..i {
            let rf = f64::from(r);
            let term = if rf < a {
                ln_a_over_s + (rf / a).ln_1p()
            } else {
                ((a + rf) / s).ln()
            };
            out += term;
        }
        for r in 0..k {
            let rf = f64::from(r);
            let term = if rf < b {
                ln_b_over_s + (rf / b).ln_1p()
            } else {
                ((b + rf) / s).ln()
            };
            out += term;
        }
        for r in 0..(i + k) {
            out -= (f64::from(r) / s).ln_1p();
        }
        out
    } else {
        ln_beta(a + f64::from(i), b + f64::from(k)) - ln_beta(a, b)
    }
}

/// `ln M_P(x, k) = ln E[p^x (1 - p)^k]`; `-inf` when zero in exact arithmetic.
fn ln_mp(purchase: Purchase, x: u32, k: u32) -> f64 {
    match purchase {
        Purchase::Beta { alpha, beta } => ln_beta_ratio(alpha, beta, x, k),
        Purchase::Common { p } => {
            let a = if x == 0 { 0. } else { f64::from(x) * p.ln() };
            let b = if k == 0 {
                0.
            } else {
                f64::from(k) * (-p).ln_1p()
            };
            a + b
        }
        Purchase::Polarized { share } => match (x > 0, k > 0) {
            (true, true) => f64::NEG_INFINITY,
            (false, false) => 0.,
            (true, false) => share.ln(),
            (false, true) => (-share).ln_1p(),
        },
        Purchase::Certain => {
            if k == 0 {
                0.
            } else {
                f64::NEG_INFINITY
            }
        }
    }
}

/// `ln M_Q(0, k) = ln E[(1 - q)^k]` for `k >= 0`.
fn ln_mq_alive(dropout: Dropout, k: u32) -> f64 {
    if k == 0 {
        return 0.;
    }
    match dropout {
        Dropout::Beta { gamma, delta } => {
            if k <= DIRECT_SUM_CAP {
                let s = gamma + delta;
                (0..k)
                    .map(|r| {
                        let rf = f64::from(r);
                        ((delta + rf) / (s + rf)).ln()
                    })
                    .sum()
            } else {
                ln_beta(gamma, delta + f64::from(k)) - ln_beta(gamma, delta)
            }
        }
        Dropout::Common { q } => f64::from(k) * (-q).ln_1p(),
        Dropout::Polarized { share } => (-share).ln_1p(),
        Dropout::Never => 0.,
    }
}

/// `ln(M_Q(0, n + 1) / M_Q(0, n))` for `n >= 1`: the log survival step from opportunity `n` to `n + 1`.
fn ln_mq_step(dropout: Dropout, n: u32) -> f64 {
    match dropout {
        Dropout::Beta { gamma, delta } => -(gamma / (delta + f64::from(n))).ln_1p(),
        Dropout::Common { q } => (-q).ln_1p(),
        Dropout::Polarized { .. } | Dropout::Never => 0.,
    }
}

/// Computes `(probability_alive, log_probability_alive)` at opportunity `n + 1` under `model` for a validated
/// history `h`. Returns `Err(ZERO_PROBABILITY)` when the history has probability zero in exact arithmetic.
fn alive_state(model: &LimitModel, h: History) -> Result<(f64, f64), crate::Error> {
    let n = h.opportunities;
    let tx = h.last_repeat_opportunity;
    let x = h.repeat_purchases;

    // Special closed-form dropout laws first: O(1), no loop over j.
    match model.dropout {
        Dropout::Never => {
            let lp = ln_mp(model.purchase, x, n - x);
            if lp == f64::NEG_INFINITY {
                return Err(crate::Error::invalid(ZERO_PROBABILITY));
            }
            if !lp.is_finite() {
                return Err(crate::Error::out_of_range(RANGE));
            }
            return Ok((1., 0.));
        }
        Dropout::Polarized { share } => {
            let lp_stay = ln_mp(model.purchase, x, n - x);
            if x > 0 {
                // With x >= 1, j = 0 is not in tx..=n, so only the staying path (q = 0) can occur.
                if lp_stay == f64::NEG_INFINITY {
                    return Err(crate::Error::invalid(ZERO_PROBABILITY));
                }
                if !lp_stay.is_finite() {
                    return Err(crate::Error::out_of_range(RANGE));
                }
                return Ok((1., 0.));
            }
            // x = 0, tx = 0: either dropped out before opportunity 1 (prob = share) or stayed through n with 0
            // purchases (prob = (1 - share) * M_P(0, n)).
            if lp_stay == f64::NEG_INFINITY {
                // Purchase::Certain with x = 0: must have dropped out before opportunity 1.
                return Ok((0., f64::NEG_INFINITY));
            }
            if !lp_stay.is_finite() {
                return Err(crate::Error::out_of_range(RANGE));
            }
            let log_odds_left = share.ln() - (-share).ln_1p() - lp_stay;
            if !log_odds_left.is_finite() {
                return Err(crate::Error::out_of_range(RANGE));
            }
            return Ok((logistic(-log_odds_left), log_complement(log_odds_left)));
        }
        Dropout::Common { q } if matches!(model.purchase, Purchase::Common { .. }) => {
            let Purchase::Common { p } = model.purchase else {
                unreachable!()
            };
            // Closed-form geometric series in s = (1 - p)(1 - q), identical to `alive_from_logs`.
            let k = f64::from(n - tx);
            let ln_stay = (-q).ln_1p();
            let ln_s = (-p).ln_1p() + ln_stay;
            let ln_silent = if k == 0. { 0. } else { k * ln_s };
            let ln_dropped = if k == 0. {
                f64::NEG_INFINITY
            } else {
                q.ln() + (-ln_silent.exp_m1()).ln() - (-ln_s.exp_m1()).ln()
            };
            let rest = ln_sum(ln_silent, ln_dropped);
            let log_alive = (ln_silent + ln_stay - rest).min(0.);
            if !log_alive.is_finite() {
                return Err(crate::Error::out_of_range(RANGE));
            }
            return Ok((log_alive.exp(), log_alive));
        }
        _ => {}
    }

    // Special closed-form purchase laws (Certain or Polarized with x > 0): M_P(x, j - x) is nonzero ONLY at j = x.
    if matches!(model.purchase, Purchase::Certain)
        || (matches!(model.purchase, Purchase::Polarized { .. }) && x > 0)
    {
        if x < tx {
            return Err(crate::Error::invalid(ZERO_PROBABILITY));
        }
        if x < n {
            // The customer bought at 1..=x (so tx = x) and made no purchase at x + 1..=n while p = 1, so they must
            // have dropped out at j = x (before opportunity x + 1).
            return Ok((0., f64::NEG_INFINITY));
        }
        // x == tx == n: stayed alive through n; probability alive at n + 1 is M_Q(0, n + 1) / M_Q(0, n).
        let log_alive = ln_mq_step(model.dropout, n);
        if !log_alive.is_finite() {
            return Err(crate::Error::out_of_range(RANGE));
        }
        return Ok((log_alive.exp(), log_alive));
    }

    // General log-space single pass over j = tx..=n (at most n - tx steps, already admitted by check_forecast_work).
    let mut lp = ln_mp(model.purchase, x, tx - x);
    let mut lq_alive = ln_mq_alive(model.dropout, tx);
    let mut ln_total = f64::NEG_INFINITY;
    let mut ln_stay_n = f64::NEG_INFINITY;

    for j in tx..=n {
        let died = j < n;
        let lq = if died {
            match model.dropout {
                Dropout::Beta { gamma, delta } => {
                    lq_alive + (gamma / (gamma + delta + f64::from(j))).ln()
                }
                Dropout::Common { q } => lq_alive + q.ln(),
                Dropout::Polarized { .. } | Dropout::Never => unreachable!(),
            }
        } else {
            lq_alive
        };
        let term = if lp == f64::NEG_INFINITY || lq == f64::NEG_INFINITY {
            f64::NEG_INFINITY
        } else {
            lp + lq
        };
        if !died {
            ln_stay_n = term;
        }
        if term != f64::NEG_INFINITY {
            if !term.is_finite() {
                return Err(crate::Error::out_of_range(RANGE));
            }
            ln_total = if ln_total == f64::NEG_INFINITY {
                term
            } else {
                ln_sum(ln_total, term)
            };
        }
        if died {
            // Advance lp from (x, j - x) to (x, j + 1 - x) and lq_alive from j to j + 1.
            lp = match model.purchase {
                Purchase::Beta { alpha, beta } => {
                    lp + ((beta + f64::from(j - x)) / (alpha + beta + f64::from(j))).ln()
                }
                Purchase::Common { p } => lp + (-p).ln_1p(),
                Purchase::Polarized { share } => {
                    // Only x == 0 reaches here; M_P(0, k) = 1 - share for all k >= 1.
                    (-share).ln_1p()
                }
                Purchase::Certain => unreachable!(),
            };
            lq_alive = match model.dropout {
                Dropout::Beta { gamma, delta } => {
                    lq_alive - (gamma / (delta + f64::from(j))).ln_1p()
                }
                Dropout::Common { q } => lq_alive + (-q).ln_1p(),
                Dropout::Polarized { .. } | Dropout::Never => unreachable!(),
            };
        }
    }

    if ln_total == f64::NEG_INFINITY {
        return Err(crate::Error::invalid(ZERO_PROBABILITY));
    }
    if ln_stay_n == f64::NEG_INFINITY {
        return Ok((0., f64::NEG_INFINITY));
    }
    let log_alive = (ln_stay_n + ln_mq_step(model.dropout, n) - ln_total).min(0.);
    if !log_alive.is_finite() {
        return Err(crate::Error::out_of_range(RANGE));
    }
    Ok((log_alive.exp(), log_alive))
}

/// Posterior mean purchase probability `E[p | n, tx, x, alive at n] = M_P(x + 1, n - x) / M_P(x, n - x)`.
fn posterior_purchase_mean(purchase: Purchase, h: History) -> f64 {
    match purchase {
        Purchase::Beta { alpha, beta } => {
            (alpha + f64::from(h.repeat_purchases)) / (alpha + beta + f64::from(h.opportunities))
        }
        Purchase::Common { p } => p,
        Purchase::Polarized { .. } => {
            if h.repeat_purchases > 0 {
                1.
            } else {
                0.
            }
        }
        Purchase::Certain => 1.,
    }
}

/// Multiply `alive * p_post * factor` without losing relative accuracy when `alive` is subnormal or underflowed.
fn scale_by_alive(alive: f64, log_alive: f64, p_post: f64, factor: f64) -> f64 {
    if log_alive == f64::NEG_INFINITY || p_post == 0. || factor == 0. {
        0.
    } else if alive >= f64::MIN_POSITIVE {
        alive * p_post * factor
    } else {
        (log_alive + p_post.ln() + factor.ln()).exp()
    }
}

/// Forecast `probability_active_next_opportunity` and `expected_purchases` over `future_periods` from a BG/BB limit model.
pub(crate) fn predict(
    model: &LimitModel,
    h: History,
    future_periods: u32,
) -> Result<Prediction, crate::Error> {
    h.validate()?;
    check_forecast_work(h, future_periods)?;
    if !valid(model) {
        return Err(crate::Error::invalid(INVALID));
    }
    let (alive, log_alive) = alive_state(model, h)?;
    if future_periods == 0 || log_alive == f64::NEG_INFINITY {
        return Ok(Prediction {
            probability_active_next_opportunity: alive,
            expected_purchases: 0.,
        });
    }
    let p_post = posterior_purchase_mean(model.purchase, h);
    if p_post == 0. {
        return Ok(Prediction {
            probability_active_next_opportunity: alive,
            expected_purchases: 0.,
        });
    }
    let active_horizon = match model.dropout {
        Dropout::Never | Dropout::Polarized { .. } => f64::from(future_periods),
        Dropout::Common { q } => {
            let y = f64::from(future_periods) * (-q).ln_1p();
            if -y < f64::MIN_POSITIVE {
                f64::from(future_periods)
            } else {
                -y.exp_m1() / q
            }
        }
        Dropout::Beta { gamma, delta } => {
            let nf = f64::from(h.opportunities);
            let mut term = 1.;
            let mut sum = 0.;
            for k in 0..future_periods {
                sum += term;
                term *= (delta + nf + 1. + f64::from(k)) / (gamma + delta + nf + 1. + f64::from(k));
            }
            sum
        }
    };
    let expected = scale_by_alive(alive, log_alive, p_post, active_horizon);
    if !alive.is_finite() || !expected.is_finite() {
        return Err(crate::Error::out_of_range(RANGE));
    }
    Ok(Prediction {
        probability_active_next_opportunity: alive,
        expected_purchases: expected,
    })
}

/// Discounted expected residual transactions (DERT) at per-period `rate_per_period` from a BG/BB limit model.
pub(crate) fn discounted_expected_purchases(
    model: &LimitModel,
    h: History,
    rate_per_period: f64,
) -> Result<DiscountedTransactions, crate::Error> {
    h.validate()?;
    check_discount(rate_per_period)?;
    check_forecast_work(h, 0)?;
    if !valid(model) {
        return Err(crate::Error::invalid(INVALID));
    }
    let (alive, log_alive) = alive_state(model, h)?;
    let p_post = posterior_purchase_mean(model.purchase, h);
    if log_alive == f64::NEG_INFINITY || p_post == 0. {
        return Ok(DiscountedTransactions {
            value: 0.,
            series_terms: 0,
            remaining_upper_bound: 0.,
        });
    }
    match model.dropout {
        Dropout::Never | Dropout::Polarized { .. } => {
            let value = if alive >= f64::MIN_POSITIVE {
                alive * p_post / rate_per_period
            } else {
                (log_alive + p_post.ln() - rate_per_period.ln()).exp()
            };
            if !value.is_finite() {
                return Err(crate::Error::out_of_range(RANGE));
            }
            Ok(DiscountedTransactions {
                value,
                series_terms: 0,
                remaining_upper_bound: 0.,
            })
        }
        Dropout::Common { q } => {
            let denom = rate_per_period + q;
            let value = if alive >= f64::MIN_POSITIVE {
                alive * p_post / denom
            } else {
                (log_alive + p_post.ln() - denom.ln()).exp()
            };
            if !value.is_finite() {
                return Err(crate::Error::out_of_range(RANGE));
            }
            Ok(DiscountedTransactions {
                value,
                series_terms: 0,
                remaining_upper_bound: 0.,
            })
        }
        Dropout::Beta { gamma, delta } => {
            let z = 1. / (1. + rate_per_period);
            let nf = f64::from(h.opportunities);
            let (mut term, mut sum) = (1., 1.);
            for j in 1..=discounted::SERIES_SWITCH_CAP {
                let jf = f64::from(j);
                term *= (delta + nf + jf) / (gamma + delta + nf + jf) * z;
                sum += term;
                let remaining = term / rate_per_period;
                if remaining <= 2e-14 * sum {
                    let value = scale_by_alive(alive, log_alive, p_post, z * sum);
                    let bound = scale_by_alive(alive, log_alive, p_post, z * remaining);
                    if !value.is_finite() || !bound.is_finite() {
                        return Err(crate::Error::out_of_range(RANGE));
                    }
                    return Ok(DiscountedTransactions {
                        value,
                        series_terms: j + 1,
                        remaining_upper_bound: bound,
                    });
                }
            }
            let (ln_integral, ln_err) =
                discounted::beta_integral(gamma, delta + nf + 1., rate_per_period)?;
            let log_base = log_alive + p_post.ln();
            let value = (log_base + ln_integral).exp();
            let bound = if ln_err == f64::NEG_INFINITY {
                0.
            } else {
                (log_base + ln_err).exp()
            };
            if !value.is_finite() || !bound.is_finite() {
                return Err(crate::Error::out_of_range(RANGE));
            }
            Ok(DiscountedTransactions {
                value,
                series_terms: 0,
                remaining_upper_bound: bound,
            })
        }
    }
}
