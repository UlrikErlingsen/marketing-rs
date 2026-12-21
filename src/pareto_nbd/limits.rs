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

//! The five limit models of the continuous-time Pareto/NBD fit, their exact likelihoods, scores,
//! Hessians, damped Newton maximizers, nested-model competition, and warm starts near each limit.
//!
//! Each limit replaces one or both Gamma mixing distributions by a point mass:
//!
//! 1. [`LimitModel::NoDropout`]: `s / beta -> 0` (nobody drops out; negative binomial purchasing
//!    with Gamma shape `r` and rate `alpha`).
//! 2. [`LimitModel::CommonPurchaseRate`]: `r, alpha -> infinity` with `r / alpha -> lambda`
//!    (homogeneous Poisson purchasing at rate `lambda`, Gamma-exponential dropout `(s, beta)`).
//! 3. [`LimitModel::CommonDropout`]: `s, beta -> infinity` with `s / beta -> mu` (Gamma-Poisson
//!    purchasing `(r, alpha)`, homogeneous exponential dropout rate `mu`).
//! 4. [`LimitModel::CommonPurchaseAndNoDropout`]: pure homogeneous Poisson purchasing at rate
//!    `lambda = sum(w_i x_i) / sum(w_i T_i)`.
//! 5. [`LimitModel::CommonPurchaseAndCommonDropout`]: homogeneous Poisson purchasing at rate
//!    `lambda` with homogeneous exponential dropout at rate `mu` (closed-form likelihood).

use super::History;
use super::derivatives::{
    Jet, RisingJetTable, RisingValueTable, effective_upper_bound, integrate_jet, integrate_scalar,
};
use crate::ModelLimit;
use crate::cholesky;

/// Tie margin for preferring a simpler nested limit model over a larger limit model.
pub(crate) const TIE: f64 = 1e-10;

/// Search box for log parameters inside limit-model optimization (scaled time `max_T = 1`).
const LIMIT_BOX: (f64, f64) = (-18.0, 14.0);

/// A simpler limiting form of the Pareto/NBD model kept when its likelihood exceeds the search's
/// full-model point.
///
/// Rates (`alpha`, `beta`, `purchase_rate`, `dropout_rate`) are reported in the caller's time
/// unit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum LimitModel {
    /// No customer drops out (`s / beta -> 0`): NBD purchasing with Gamma shape `r` and scale
    /// `alpha`.
    NoDropout {
        /// Gamma shape parameter `r > 0` for individual purchase rates.
        r: f64,
        /// Gamma rate parameter `alpha > 0` in the caller's time unit.
        alpha: f64,
    },
    /// Every customer buys at the same Poisson rate `purchase_rate` (`r, alpha -> infinity` with
    /// `r / alpha = purchase_rate`), with Gamma-exponential dropout `(s, beta)`.
    CommonPurchaseRate {
        /// Common Poisson purchase rate per unit time.
        purchase_rate: f64,
        /// Gamma shape parameter `s > 0` for individual dropout rates.
        s: f64,
        /// Gamma rate parameter `beta > 0` in the caller's time unit.
        beta: f64,
    },
    /// Every customer drops out at the same exponential rate `dropout_rate` (`s, beta -> infinity`
    /// with `s / beta = dropout_rate`), with Gamma-Poisson purchasing `(r, alpha)`.
    CommonDropout {
        /// Gamma shape parameter `r > 0` for individual purchase rates.
        r: f64,
        /// Gamma rate parameter `alpha > 0` in the caller's time unit.
        alpha: f64,
        /// Common exponential dropout rate per unit time.
        dropout_rate: f64,
    },
    /// Every customer buys at the same Poisson rate `purchase_rate` and never drops out.
    CommonPurchaseAndNoDropout {
        /// Common Poisson purchase rate per unit time.
        purchase_rate: f64,
    },
    /// Every customer buys at the same Poisson rate `purchase_rate` and drops out at the same
    /// exponential rate `dropout_rate`.
    CommonPurchaseAndCommonDropout {
        /// Common Poisson purchase rate per unit time.
        purchase_rate: f64,
        /// Common exponential dropout rate per unit time.
        dropout_rate: f64,
    },
}

impl LimitModel {
    /// The [`ModelLimit`] reported by [`super::Fit::status`] when this limit model is kept.
    pub fn limit(&self) -> ModelLimit {
        match self {
            Self::NoDropout { .. } | Self::CommonPurchaseAndNoDropout { .. } => {
                ModelLimit::NoDropout
            }
            Self::CommonPurchaseRate { .. } => ModelLimit::CommonPurchaseRate,
            Self::CommonDropout { .. } | Self::CommonPurchaseAndCommonDropout { .. } => {
                ModelLimit::CommonDropout
            }
        }
    }

    /// Convert a scaled limit model (fitted with `t' = t / scale`) back to caller time units.
    pub(crate) fn unscale(self, scale: f64) -> Self {
        match self {
            Self::NoDropout { r, alpha } => Self::NoDropout {
                r,
                alpha: alpha * scale,
            },
            Self::CommonPurchaseRate {
                purchase_rate,
                s,
                beta,
            } => Self::CommonPurchaseRate {
                purchase_rate: purchase_rate / scale,
                s,
                beta: beta * scale,
            },
            Self::CommonDropout {
                r,
                alpha,
                dropout_rate,
            } => Self::CommonDropout {
                r,
                alpha: alpha * scale,
                dropout_rate: dropout_rate / scale,
            },
            Self::CommonPurchaseAndNoDropout { purchase_rate } => {
                Self::CommonPurchaseAndNoDropout {
                    purchase_rate: purchase_rate / scale,
                }
            }
            Self::CommonPurchaseAndCommonDropout {
                purchase_rate,
                dropout_rate,
            } => Self::CommonPurchaseAndCommonDropout {
                purchase_rate: purchase_rate / scale,
                dropout_rate: dropout_rate / scale,
            },
        }
    }

    pub(crate) fn is_finite_valid(&self) -> bool {
        match *self {
            Self::NoDropout { r, alpha } => {
                r.is_finite() && r > 0.0 && alpha.is_finite() && alpha > 0.0
            }
            Self::CommonPurchaseRate {
                purchase_rate,
                s,
                beta,
            } => {
                purchase_rate.is_finite()
                    && purchase_rate > 0.0
                    && s.is_finite()
                    && s > 0.0
                    && beta.is_finite()
                    && beta > 0.0
            }
            Self::CommonDropout {
                r,
                alpha,
                dropout_rate,
            } => {
                r.is_finite()
                    && r > 0.0
                    && alpha.is_finite()
                    && alpha > 0.0
                    && dropout_rate.is_finite()
                    && dropout_rate > 0.0
            }
            Self::CommonPurchaseAndNoDropout { purchase_rate } => {
                purchase_rate.is_finite() && purchase_rate > 0.0
            }
            Self::CommonPurchaseAndCommonDropout {
                purchase_rate,
                dropout_rate,
            } => {
                purchase_rate.is_finite()
                    && purchase_rate > 0.0
                    && dropout_rate.is_finite()
                    && dropout_rate > 0.0
            }
        }
    }

    /// Number of free parameters in this limit model.
    fn dimension(self) -> usize {
        match self {
            Self::CommonPurchaseAndNoDropout { .. } => 1,
            Self::NoDropout { .. } | Self::CommonPurchaseAndCommonDropout { .. } => 2,
            Self::CommonPurchaseRate { .. } | Self::CommonDropout { .. } => 3,
        }
    }

    /// Whether `self` is strictly nested inside `outer`.
    fn nested_in(self, outer: Self) -> bool {
        matches!(
            (self, outer),
            (
                Self::CommonPurchaseAndNoDropout { .. },
                Self::NoDropout { .. }
                    | Self::CommonPurchaseRate { .. }
                    | Self::CommonDropout { .. }
                    | Self::CommonPurchaseAndCommonDropout { .. }
            ) | (Self::NoDropout { .. }, Self::CommonDropout { .. })
                | (
                    Self::CommonPurchaseAndCommonDropout { .. },
                    Self::CommonPurchaseRate { .. } | Self::CommonDropout { .. }
                )
        )
    }
}

/// A fitted limit model in scaled time units (`max_T = 1`) paired with its weighted mean
/// log-likelihood.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LimitFit {
    pub(crate) model: LimitModel,
    pub(crate) mean_ll: f64,
}

// ===========================================================================
// Per-history log-likelihood & Jet evaluators for each of the 5 limit models
// ===========================================================================

#[inline]
fn row_ll_poisson_cached(lam: f64, ln_lam: f64, h: History) -> Option<f64> {
    let v = f64::from(h.repeat_purchases) * ln_lam - lam * h.observed_age;
    v.is_finite().then_some(v)
}

#[inline]
fn row_ll_no_dropout_inner(r: f64, a: f64, common: f64, h: History) -> Option<f64> {
    let x = f64::from(h.repeat_purchases);
    let v = common - r * (h.observed_age / a).ln_1p() - x * (a + h.observed_age).ln();
    v.is_finite().then_some(v)
}

#[inline]
fn row_jet_no_dropout_inner(r: f64, a: f64, mut j: Jet<2>, h: History) -> Option<Jet<2>> {
    let x = f64::from(h.repeat_purchases);
    let t = h.observed_age;
    let la = (t / a).ln_1p();
    let ua = t / (a + t);
    let va = a / (a + t);
    j.v += -r * la - x * (a + t).ln();
    j.g[0] += -r * la;
    j.g[1] += r * ua - x * va;
    j.h[0][0] += -r * la;
    j.h[1][1] += -(r + x) * ua * va;
    j.h[0][1] += r * ua;
    j.h[1][0] = j.h[0][1];
    j.is_finite().then_some(j)
}

#[inline]
fn row_ll_poisson_exp_cached(
    ln_lam: f64,
    ln_mu: f64,
    rate: f64,
    ln_rate: f64,
    h: History,
) -> Option<f64> {
    let x = f64::from(h.repeat_purchases);
    let (tx, t) = (h.last_repeat_age, h.observed_age);
    let common = x * ln_lam - ln_rate;
    let a = ln_lam - rate * t;
    let b = ln_mu - rate * tx;
    let hi = a.max(b);
    let lo = a.min(b);
    let v = common + hi + (lo - hi).exp().ln_1p();
    v.is_finite().then_some(v)
}

#[inline]
fn row_jet_poisson_exp_cached(
    lam: f64,
    mu: f64,
    ln_lam: f64,
    ln_mu: f64,
    rate: f64,
    ln_rate: f64,
    h: History,
) -> Option<Jet<2>> {
    // Coordinates z = (ln lam, ln mu).
    let x = f64::from(h.repeat_purchases);
    let (tx, t) = (h.last_repeat_age, h.observed_age);
    let p_l = lam / rate;
    let p_m = mu / rate;
    // common = x * ln lam - ln(lam + mu)
    let mut common = Jet::constant(x * ln_lam - ln_rate);
    common.g = [x - p_l, -p_m];
    common.h[0][0] = -p_l * p_m;
    common.h[1][1] = -p_l * p_m;
    common.h[0][1] = p_l * p_m;
    common.h[1][0] = p_l * p_m;

    // A = ln lam - (lam + mu) * T
    let mut a = Jet::constant(ln_lam - rate * t);
    a.g = [1.0 - lam * t, -mu * t];
    a.h[0][0] = -lam * t;
    a.h[1][1] = -mu * t;

    // B = ln mu - (lam + mu) * tx
    let mut b = Jet::constant(ln_mu - rate * tx);
    b.g = [-lam * tx, 1.0 - mu * tx];
    b.h[0][0] = -lam * tx;
    b.h[1][1] = -mu * tx;

    let out = common.add(a.log_sum_exp(b));
    out.is_finite().then_some(out)
}

fn row_ll_common_purchase_cached(
    lam: f64,
    s: f64,
    b: f64,
    ln_lam: f64,
    ln_s: f64,
    h: History,
) -> Option<f64> {
    let x = f64::from(h.repeat_purchases);
    let (tx, t) = (h.last_repeat_age, h.observed_age);
    let common = x * ln_lam;
    let kv = |u: f64, dead: f64| {
        let lb = (u / b).ln_1p();
        -lam * u - s * lb + dead * (ln_s - (b + u).ln())
    };
    let alive = kv(t, 0.0);
    if t == tx {
        let v = common + alive;
        return v.is_finite().then_some(v);
    }
    let anchor = kv(tx, 1.0);
    let bt = b + tx;
    let scale = (1.0 / lam).min(bt / (s + 1.0));
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let end = ((t - tx) / scale).ln_1p();
    if !end.is_finite() || end <= 0.0 || end > 700.0 {
        return None;
    }
    let arg_fn = |w: f64| {
        let du = scale * w.exp_m1();
        let lb = (du / bt).ln_1p();
        w - lam * du - (s + 1.0) * lb
    };
    let w_eff = effective_upper_bound(end, arg_fn);
    let integrand = |w: f64| {
        let arg = arg_fn(w);
        if arg < -745.0 { 0.0 } else { arg.exp() }
    };
    let parts = (w_eff.ceil() as usize).clamp(1, 32);
    let mut raw = 0.0;
    for k in 0..parts {
        let lo = w_eff * (k as f64) / (parts as f64);
        let hi = w_eff * ((k + 1) as f64) / (parts as f64);
        raw += integrate_scalar(&integrand, lo, hi, 0)?;
    }
    if !raw.is_finite() || raw <= 0.0 {
        return None;
    }
    let dead = anchor + scale.ln() + raw.ln();
    let hi = alive.max(dead);
    let lo = alive.min(dead);
    let v = common + hi + (lo - hi).exp().ln_1p();
    v.is_finite().then_some(v)
}

fn row_jet_common_purchase_cached(
    lam: f64,
    s: f64,
    b: f64,
    ln_lam: f64,
    ln_s: f64,
    h: History,
) -> Option<Jet<3>> {
    // Coordinates z = (ln lam, ln s, ln beta).
    let x = f64::from(h.repeat_purchases);
    let (tx, t) = (h.last_repeat_age, h.observed_age);
    let mut common = Jet::constant(x * ln_lam);
    common.g[0] = x;

    let alive = {
        let lb = (t / b).ln_1p();
        let ub = t / (b + t);
        let vb = b / (b + t);
        let mut v = Jet::constant(-lam * t - s * lb);
        v.g = [-lam * t, -s * lb, s * ub];
        v.h[0][0] = -lam * t;
        v.h[1][1] = -s * lb;
        v.h[2][2] = -s * ub * vb;
        v.h[1][2] = s * ub;
        v.h[2][1] = v.h[1][2];
        v
    };
    if t == tx {
        let out = common.add(alive);
        return out.is_finite().then_some(out);
    }
    let (anchor_v, anchor_g) = {
        let lb = (tx / b).ln_1p();
        let ub = tx / (b + tx);
        let vb = b / (b + tx);
        let av = -lam * tx - s * lb + (ln_s - (b + tx).ln());
        let ag = [-lam * tx, 1.0 - s * lb, s * ub - vb];
        (av, ag)
    };
    let bt = b + tx;
    let s1 = s + 1.0;
    let scale = (1.0 / lam).min(bt / s1);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let end = ((t - tx) / scale).ln_1p();
    if !end.is_finite() || end <= 0.0 || end > 700.0 {
        return None;
    }
    let w_eff = effective_upper_bound(end, |w| {
        let du = scale * w.exp_m1();
        let lb = (du / bt).ln_1p();
        w - lam * du - s1 * lb
    });
    let moments = |w: f64| {
        let du = scale * w.exp_m1();
        let lb = (du / bt).ln_1p();
        let arg = w - lam * du - s1 * lb;
        if arg < -745.0 {
            return Jet::zero();
        }
        let mass = arg.exp();
        let diff = [-lam * du, -s * lb, s1 * (b / bt) * (du / (bt + du))];
        let u = tx + du;
        let lb_u = if tx == 0.0 { lb } else { (u / b).ln_1p() };
        let ub = u / (b + u);
        let vb = b / (b + u);
        let mut h = [[0.0; 3]; 3];
        h[0][0] = -lam * u;
        h[1][1] = -s * lb_u;
        h[2][2] = -s1 * ub * vb;
        h[1][2] = s * ub;
        h[2][1] = h[1][2];
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += diff[i] * diff[j];
            }
        }
        Jet { v: 1.0, g: diff, h }.scale(mass)
    };
    let parts = (w_eff.ceil() as usize).clamp(1, 32);
    let mut raw = Jet::zero();
    for k in 0..parts {
        let lo = w_eff * (k as f64) / (parts as f64);
        let hi = w_eff * ((k + 1) as f64) / (parts as f64);
        raw = raw.add(integrate_jet(&moments, lo, hi, 0)?);
    }
    let mut dead = raw.log_of_positive()?;
    dead.v += anchor_v + scale.ln();
    for (dg, &ag) in dead.g.iter_mut().zip(&anchor_g) {
        *dg += ag;
    }
    let out = common.add(alive.log_sum_exp(dead));
    out.is_finite().then_some(out)
}

fn row_ll_common_dropout_inner(
    r: f64,
    a: f64,
    mu: f64,
    ln_mu: f64,
    common: f64,
    h: History,
) -> Option<f64> {
    let x = f64::from(h.repeat_purchases);
    let (tx, t) = (h.last_repeat_age, h.observed_age);
    let kv = |u: f64, dead: f64| {
        let la = (u / a).ln_1p();
        -r * la - x * (a + u).ln() - mu * u + dead * ln_mu
    };
    let alive = kv(t, 0.0);
    if t == tx {
        let v = common + alive;
        return v.is_finite().then_some(v);
    }
    let anchor = kv(tx, 1.0);
    let at = a + tx;
    let scale = (at / (r + x).max(1.0)).min(1.0 / mu);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let end = ((t - tx) / scale).ln_1p();
    if !end.is_finite() || end <= 0.0 || end > 700.0 {
        return None;
    }
    let arg_fn = |w: f64| {
        let du = scale * w.exp_m1();
        let la = (du / at).ln_1p();
        w - (r + x) * la - mu * du
    };
    let w_eff = effective_upper_bound(end, arg_fn);
    let integrand = |w: f64| {
        let arg = arg_fn(w);
        if arg < -745.0 { 0.0 } else { arg.exp() }
    };
    let parts = (w_eff.ceil() as usize).clamp(1, 32);
    let mut raw = 0.0;
    for k in 0..parts {
        let lo = w_eff * (k as f64) / (parts as f64);
        let hi = w_eff * ((k + 1) as f64) / (parts as f64);
        raw += integrate_scalar(&integrand, lo, hi, 0)?;
    }
    if !raw.is_finite() || raw <= 0.0 {
        return None;
    }
    let dead = anchor + scale.ln() + raw.ln();
    let hi = alive.max(dead);
    let lo = alive.min(dead);
    let v = common + hi + (lo - hi).exp().ln_1p();
    v.is_finite().then_some(v)
}

fn row_jet_common_dropout_inner(
    r: f64,
    a: f64,
    mu: f64,
    ln_mu: f64,
    common: Jet<3>,
    h: History,
) -> Option<Jet<3>> {
    // Coordinates z = (ln r, ln alpha, ln mu).
    let x = f64::from(h.repeat_purchases);
    let (tx, t) = (h.last_repeat_age, h.observed_age);

    let alive = {
        let la = (t / a).ln_1p();
        let ua = t / (a + t);
        let va = a / (a + t);
        let mut v = Jet::constant(-r * la - x * (a + t).ln() - mu * t);
        v.g = [-r * la, r * ua - x * va, -mu * t];
        v.h[0][0] = -r * la;
        v.h[1][1] = -(r + x) * ua * va;
        v.h[0][1] = r * ua;
        v.h[1][0] = v.h[0][1];
        v.h[2][2] = -mu * t;
        v
    };
    if t == tx {
        let out = common.add(alive);
        return out.is_finite().then_some(out);
    }
    let (anchor_v, anchor_g) = {
        let la = (tx / a).ln_1p();
        let ua = tx / (a + tx);
        let va = a / (a + tx);
        let av = -r * la - x * (a + tx).ln() - mu * tx + ln_mu;
        let ag = [-r * la, r * ua - x * va, 1.0 - mu * tx];
        (av, ag)
    };
    let at = a + tx;
    let scale = (at / (r + x).max(1.0)).min(1.0 / mu);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let end = ((t - tx) / scale).ln_1p();
    if !end.is_finite() || end <= 0.0 || end > 700.0 {
        return None;
    }
    let w_eff = effective_upper_bound(end, |w| {
        let du = scale * w.exp_m1();
        let la = (du / at).ln_1p();
        w - (r + x) * la - mu * du
    });
    let moments = |w: f64| {
        let du = scale * w.exp_m1();
        let la = (du / at).ln_1p();
        let arg = w - (r + x) * la - mu * du;
        if arg < -745.0 {
            return Jet::zero();
        }
        let mass = arg.exp();
        let diff = [-r * la, (r + x) * (a / at) * (du / (at + du)), -mu * du];
        let u = tx + du;
        let la_u = if tx == 0.0 { la } else { (u / a).ln_1p() };
        let ua = u / (a + u);
        let va = a / (a + u);
        let mut h = [[0.0; 3]; 3];
        h[0][0] = -r * la_u;
        h[1][1] = -(r + x) * ua * va;
        h[0][1] = r * ua;
        h[1][0] = h[0][1];
        h[2][2] = -mu * u;
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += diff[i] * diff[j];
            }
        }
        Jet { v: 1.0, g: diff, h }.scale(mass)
    };
    let parts = (w_eff.ceil() as usize).clamp(1, 32);
    let mut raw = Jet::zero();
    for k in 0..parts {
        let lo = w_eff * (k as f64) / (parts as f64);
        let hi = w_eff * ((k + 1) as f64) / (parts as f64);
        raw = raw.add(integrate_jet(&moments, lo, hi, 0)?);
    }
    let mut dead = raw.log_of_positive()?;
    dead.v += anchor_v + scale.ln();
    for (dg, &ag) in dead.g.iter_mut().zip(&anchor_g) {
        *dg += ag;
    }
    let out = common.add(alive.log_sum_exp(dead));
    out.is_finite().then_some(out)
}

/// Evaluate total weighted log-likelihood of a `LimitModel` in caller time units.
pub(crate) fn caller_total_limit_ll(model: LimitModel, rows: &[History]) -> Option<f64> {
    let max_x = rows
        .iter()
        .filter(|h| h.weight > 0.0)
        .map(|h| h.repeat_purchases)
        .max()
        .unwrap_or(0);
    let mut sum = 0.0;
    let mut comp = 0.0;
    match model {
        LimitModel::NoDropout { r, alpha } => {
            if !(r > 0.0 && alpha > 0.0 && r.is_finite() && alpha.is_finite()) {
                return None;
            }
            let tbl = RisingValueTable::new(r, max_x);
            for &h in rows {
                if h.weight <= 0.0 {
                    continue;
                }
                let rll = row_ll_no_dropout_inner(r, alpha, tbl.get(h.repeat_purchases), h)?;
                let term = h.weight * rll;
                let next = sum + term;
                comp += if sum.abs() >= term.abs() {
                    (sum - next) + term
                } else {
                    (term - next) + sum
                };
                sum = next;
            }
        }
        LimitModel::CommonPurchaseRate {
            purchase_rate,
            s,
            beta,
        } => {
            if !(purchase_rate > 0.0
                && s > 0.0
                && beta > 0.0
                && purchase_rate.is_finite()
                && s.is_finite()
                && beta.is_finite())
            {
                return None;
            }
            let (ln_lam, ln_s) = (purchase_rate.ln(), s.ln());
            for &h in rows {
                if h.weight <= 0.0 {
                    continue;
                }
                let rll = row_ll_common_purchase_cached(purchase_rate, s, beta, ln_lam, ln_s, h)?;
                let term = h.weight * rll;
                let next = sum + term;
                comp += if sum.abs() >= term.abs() {
                    (sum - next) + term
                } else {
                    (term - next) + sum
                };
                sum = next;
            }
        }
        LimitModel::CommonDropout {
            r,
            alpha,
            dropout_rate,
        } => {
            if !(r > 0.0
                && alpha > 0.0
                && dropout_rate > 0.0
                && r.is_finite()
                && alpha.is_finite()
                && dropout_rate.is_finite())
            {
                return None;
            }
            let tbl = RisingValueTable::new(r, max_x);
            let ln_mu = dropout_rate.ln();
            for &h in rows {
                if h.weight <= 0.0 {
                    continue;
                }
                let rll = row_ll_common_dropout_inner(
                    r,
                    alpha,
                    dropout_rate,
                    ln_mu,
                    tbl.get(h.repeat_purchases),
                    h,
                )?;
                let term = h.weight * rll;
                let next = sum + term;
                comp += if sum.abs() >= term.abs() {
                    (sum - next) + term
                } else {
                    (term - next) + sum
                };
                sum = next;
            }
        }
        LimitModel::CommonPurchaseAndNoDropout { purchase_rate } => {
            if !purchase_rate.is_finite() || purchase_rate <= 0.0 {
                return None;
            }
            let ln_lam = purchase_rate.ln();
            for &h in rows {
                if h.weight <= 0.0 {
                    continue;
                }
                let rll = row_ll_poisson_cached(purchase_rate, ln_lam, h)?;
                let term = h.weight * rll;
                let next = sum + term;
                comp += if sum.abs() >= term.abs() {
                    (sum - next) + term
                } else {
                    (term - next) + sum
                };
                sum = next;
            }
        }
        LimitModel::CommonPurchaseAndCommonDropout {
            purchase_rate,
            dropout_rate,
        } => {
            if !(purchase_rate > 0.0
                && dropout_rate > 0.0
                && purchase_rate.is_finite()
                && dropout_rate.is_finite())
            {
                return None;
            }
            let rate = purchase_rate + dropout_rate;
            let (ln_lam, ln_mu, ln_rate) = (purchase_rate.ln(), dropout_rate.ln(), rate.ln());
            for &h in rows {
                if h.weight <= 0.0 {
                    continue;
                }
                let rll = row_ll_poisson_exp_cached(ln_lam, ln_mu, rate, ln_rate, h)?;
                let term = h.weight * rll;
                let next = sum + term;
                comp += if sum.abs() >= term.abs() {
                    (sum - next) + term
                } else {
                    (term - next) + sum
                };
                sum = next;
            }
        }
    }
    let v = sum + comp;
    v.is_finite().then_some(v)
}

// ===========================================================================
// Damped trust-region Newton maximizer in log coordinates for N-dim models
// ===========================================================================

/// Maximize a smooth `N`-parameter objective inside `box_bounds` via Levenberg-Marquardt
/// damped Newton ascent.
///
/// Candidate trial steps are screened with the cheaper scalar evaluator `eval_val` first; the
/// full Hessian jet `eval_jet` is evaluated only when a step strictly improves the objective.
pub(crate) fn newton_maximize<const N: usize>(
    start: [f64; N],
    box_bounds: (f64, f64),
    max_iters: usize,
    eval_val: &impl Fn([f64; N]) -> Option<f64>,
    eval_jet: &impl Fn([f64; N]) -> Option<Jet<N>>,
) -> Option<([f64; N], f64)> {
    let mut z = start.map(|v| v.clamp(box_bounds.0, box_bounds.1));
    let mut cur = eval_jet(z)?;
    if !cur.is_finite() {
        return None;
    }
    let mut damping = 1e-4_f64;
    for _ in 0..max_iters {
        // Compute projected gradient norm on free coordinates.
        let mut pg_max = 0.0_f64;
        for (&gi, &zi) in cur.g.iter().zip(z.iter()) {
            let at_lo = zi <= box_bounds.0 + 1e-12 && gi <= 0.0;
            let at_hi = zi >= box_bounds.1 - 1e-12 && gi >= 0.0;
            if !at_lo && !at_hi {
                pg_max = pg_max.max(gi.abs());
            }
        }
        if pg_max < 1e-10 {
            break;
        }
        // Levenberg-Marquardt damping trials: solve (-H + damp * I) * step = g,
        // accept the first damping level that improves the scalar objective.
        let mut accepted = false;
        for _ in 0..10 {
            let mut mat = [0.0; 16];
            for i in 0..N {
                for j in 0..N {
                    let mut val = -cur.h[i][j];
                    if i == j {
                        val += damping;
                    }
                    mat[i * N + j] = val;
                }
            }
            let step_opt = cholesky::solver(N, &mat[..N * N])
                .and_then(|s| s.solve(&cur.g))
                .ok();
            let raw_step: [f64; N] = match step_opt {
                Some(v) => {
                    let mut arr = [0.0; N];
                    arr.copy_from_slice(&v);
                    arr
                }
                None => {
                    damping = (damping * 10.0).min(1e8);
                    continue;
                }
            };
            let max_comp = raw_step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let scale = if max_comp > 2.0 { 2.0 / max_comp } else { 1.0 };
            let mut cand = [0.0; N];
            let mut moved = 0.0_f64;
            for i in 0..N {
                cand[i] = (z[i] + scale * raw_step[i]).clamp(box_bounds.0, box_bounds.1);
                moved = moved.max((cand[i] - z[i]).abs());
            }
            if moved <= 1e-14 {
                break;
            }
            if let Some(cand_v) = eval_val(cand)
                && cand_v.is_finite()
                && cand_v > cur.v
                && let Some(next) = eval_jet(cand)
                && next.is_finite()
                && next.v > cur.v
            {
                let gain = next.v - cur.v;
                z = cand;
                cur = next;
                damping = (damping * 0.25).max(1e-10);
                accepted = true;
                if gain <= 1e-13 * (1.0 + cur.v.abs()) {
                    return Some((z, cur.v));
                }
                break;
            }
            damping = (damping * 10.0).min(1e8);
            if damping >= 1e8 {
                break;
            }
        }
        if !accepted {
            break;
        }
    }
    Some((z, cur.v))
}

fn eval_mean_scalar(
    rows: &[History],
    shares: &[f64],
    f: impl Fn(History) -> Option<f64>,
) -> Option<f64> {
    let mut sum = 0.0;
    for (&row, &w) in rows.iter().zip(shares) {
        if w <= 0.0 {
            continue;
        }
        sum += w * f(row)?;
    }
    sum.is_finite().then_some(sum)
}

fn eval_mean_jet<const N: usize>(
    rows: &[History],
    shares: &[f64],
    f: impl Fn(History) -> Option<Jet<N>>,
) -> Option<Jet<N>> {
    let mut acc = Jet::<N>::zero();
    for (&row, &w) in rows.iter().zip(shares) {
        if w <= 0.0 {
            continue;
        }
        acc = acc.add(f(row)?.scale(w));
    }
    acc.is_finite().then_some(acc)
}

/// Fit all five Pareto/NBD limit models on the scaled histories (`max_T = 1`).
pub(crate) fn fit_all_limits(rows: &[History], shares: &[f64]) -> Vec<LimitFit> {
    let mut out = Vec::with_capacity(5);

    // Weighted summary stats and max repeat count for warm starts & rising tables.
    let mut sum_x = 0.0;
    let mut sum_t = 0.0;
    let mut max_x = 0u32;
    for (&h, &w) in rows.iter().zip(shares) {
        if w > 0.0 {
            sum_x += w * f64::from(h.repeat_purchases);
            sum_t += w * h.observed_age;
            max_x = max_x.max(h.repeat_purchases);
        }
    }
    let lam_mle = sum_x / sum_t;
    let lam0 = lam_mle.clamp(1e-6, 1e5);

    // 1. CommonPurchaseAndNoDropout (exact closed-form Poisson MLE)
    if lam_mle.is_finite() && lam_mle > 0.0 {
        let ln_lam = lam_mle.ln();
        if let Some(ll_pois) =
            eval_mean_scalar(rows, shares, |h| row_ll_poisson_cached(lam_mle, ln_lam, h))
        {
            out.push(LimitFit {
                model: LimitModel::CommonPurchaseAndNoDropout {
                    purchase_rate: lam_mle,
                },
                mean_ll: ll_pois,
            });
        }
    }

    // 2. NoDropout (NBD: r, alpha)
    let mut best_nd: Option<([f64; 2], f64)> = None;
    for r0 in [0.5_f64, 2.0, 10.0] {
        let start = [r0.ln(), (r0 / lam0).ln()];
        if let Some(res) = newton_maximize(
            start,
            LIMIT_BOX,
            30,
            &|z| {
                let (r, a) = (z[0].exp(), z[1].exp());
                if !(r > 0.0 && a > 0.0 && r.is_finite() && a.is_finite()) {
                    return None;
                }
                let tbl = RisingValueTable::new(r, max_x);
                eval_mean_scalar(rows, shares, |h| {
                    row_ll_no_dropout_inner(r, a, tbl.get(h.repeat_purchases), h)
                })
            },
            &|z| {
                let (r, a) = (z[0].exp(), z[1].exp());
                if !(r > 0.0 && a > 0.0 && r.is_finite() && a.is_finite()) {
                    return None;
                }
                let tbl = RisingJetTable::new(r, max_x);
                eval_mean_jet(rows, shares, |h| {
                    row_jet_no_dropout_inner(r, a, tbl.jet::<2>(h.repeat_purchases), h)
                })
            },
        ) && best_nd.is_none_or(|b| res.1 > b.1)
        {
            best_nd = Some(res);
        }
    }
    if let Some((z, mean_ll)) = best_nd {
        out.push(LimitFit {
            model: LimitModel::NoDropout {
                r: z[0].exp(),
                alpha: z[1].exp(),
            },
            mean_ll,
        });
    }

    // 3. CommonPurchaseAndCommonDropout (lam, mu)
    let mut best_pe: Option<([f64; 2], f64)> = None;
    for (lm, mu0) in [(lam0, 0.2_f64), (lam0 * 2.0, 1.0), (lam0 * 5.0, 5.0)] {
        let start = [lm.ln(), mu0.ln()];
        if let Some(res) = newton_maximize(
            start,
            LIMIT_BOX,
            30,
            &|z| {
                let (lam, mu) = (z[0].exp(), z[1].exp());
                if !(lam > 0.0 && mu > 0.0 && lam.is_finite() && mu.is_finite()) {
                    return None;
                }
                let rate = lam + mu;
                let (ln_lam, ln_mu, ln_rate) = (lam.ln(), mu.ln(), rate.ln());
                eval_mean_scalar(rows, shares, |h| {
                    row_ll_poisson_exp_cached(ln_lam, ln_mu, rate, ln_rate, h)
                })
            },
            &|z| {
                let (lam, mu) = (z[0].exp(), z[1].exp());
                if !(lam > 0.0 && mu > 0.0 && lam.is_finite() && mu.is_finite()) {
                    return None;
                }
                let rate = lam + mu;
                let (ln_lam, ln_mu, ln_rate) = (lam.ln(), mu.ln(), rate.ln());
                eval_mean_jet(rows, shares, |h| {
                    row_jet_poisson_exp_cached(lam, mu, ln_lam, ln_mu, rate, ln_rate, h)
                })
            },
        ) && best_pe.is_none_or(|b| res.1 > b.1)
        {
            best_pe = Some(res);
        }
    }
    if let Some((z, mean_ll)) = best_pe {
        out.push(LimitFit {
            model: LimitModel::CommonPurchaseAndCommonDropout {
                purchase_rate: z[0].exp(),
                dropout_rate: z[1].exp(),
            },
            mean_ll,
        });
    }

    // 4. CommonPurchaseRate (lam, s, beta)
    let mut best_cp: Option<([f64; 3], f64)> = None;
    let pe_lam = best_pe.map_or(lam0, |(z, _)| z[0].exp());
    let pe_mu = best_pe.map_or(0.5, |(z, _)| z[1].exp());
    for start in [
        [pe_lam.ln(), 0.5_f64.ln(), (0.5 / pe_mu).ln()],
        [lam0.ln(), 1.5_f64.ln(), 3.0_f64.ln()],
    ] {
        if let Some(res) = newton_maximize(
            start,
            LIMIT_BOX,
            25,
            &|z| {
                let (l, s, b) = (z[0].exp(), z[1].exp(), z[2].exp());
                if !(l > 0.0
                    && s > 0.0
                    && b > 0.0
                    && l.is_finite()
                    && s.is_finite()
                    && b.is_finite())
                {
                    return None;
                }
                let (ln_lam, ln_s) = (l.ln(), s.ln());
                eval_mean_scalar(rows, shares, |h| {
                    row_ll_common_purchase_cached(l, s, b, ln_lam, ln_s, h)
                })
            },
            &|z| {
                let (l, s, b) = (z[0].exp(), z[1].exp(), z[2].exp());
                if !(l > 0.0
                    && s > 0.0
                    && b > 0.0
                    && l.is_finite()
                    && s.is_finite()
                    && b.is_finite())
                {
                    return None;
                }
                let (ln_lam, ln_s) = (l.ln(), s.ln());
                eval_mean_jet(rows, shares, |h| {
                    row_jet_common_purchase_cached(l, s, b, ln_lam, ln_s, h)
                })
            },
        ) && best_cp.is_none_or(|b| res.1 > b.1)
        {
            best_cp = Some(res);
        }
    }
    if let Some((z, mean_ll)) = best_cp {
        out.push(LimitFit {
            model: LimitModel::CommonPurchaseRate {
                purchase_rate: z[0].exp(),
                s: z[1].exp(),
                beta: z[2].exp(),
            },
            mean_ll,
        });
    }

    // 5. CommonDropout (r, alpha, mu)
    let mut best_cd: Option<([f64; 3], f64)> = None;
    let (nd_r, nd_a) = best_nd.map_or((1.0, 1.0 / lam0), |(z, _)| (z[0].exp(), z[1].exp()));
    for start in [
        [nd_r.ln(), nd_a.ln(), pe_mu.ln()],
        [0.8_f64.ln(), (0.8 / lam0).ln(), 0.5_f64.ln()],
    ] {
        if let Some(res) = newton_maximize(
            start,
            LIMIT_BOX,
            25,
            &|z| {
                let (r, a, m) = (z[0].exp(), z[1].exp(), z[2].exp());
                if !(r > 0.0
                    && a > 0.0
                    && m > 0.0
                    && r.is_finite()
                    && a.is_finite()
                    && m.is_finite())
                {
                    return None;
                }
                let tbl = RisingValueTable::new(r, max_x);
                let ln_mu = m.ln();
                eval_mean_scalar(rows, shares, |h| {
                    row_ll_common_dropout_inner(r, a, m, ln_mu, tbl.get(h.repeat_purchases), h)
                })
            },
            &|z| {
                let (r, a, m) = (z[0].exp(), z[1].exp(), z[2].exp());
                if !(r > 0.0
                    && a > 0.0
                    && m > 0.0
                    && r.is_finite()
                    && a.is_finite()
                    && m.is_finite())
                {
                    return None;
                }
                let tbl = RisingJetTable::new(r, max_x);
                let ln_mu = m.ln();
                eval_mean_jet(rows, shares, |h| {
                    row_jet_common_dropout_inner(
                        r,
                        a,
                        m,
                        ln_mu,
                        tbl.jet::<3>(h.repeat_purchases),
                        h,
                    )
                })
            },
        ) && best_cd.is_none_or(|b| res.1 > b.1)
        {
            best_cd = Some(res);
        }
    }
    if let Some((z, mean_ll)) = best_cd {
        out.push(LimitFit {
            model: LimitModel::CommonDropout {
                r: z[0].exp(),
                alpha: z[1].exp(),
                dropout_rate: z[2].exp(),
            },
            mean_ll,
        });
    }

    out
}

/// Choose the winning limit model against the full-model search mean log-likelihood `search_mean`.
///
/// Mirrors the crate's shared limit-selection rule (`exponential_gamma`, `bgbb`, `sbg`):
/// a limit model wins only when its mean log-likelihood is strictly higher than `search_mean`
/// (or `search_mean` is NaN). Among winning limits, if a simpler nested limit lies within
/// `TIE * (1 + |winner.mean_ll|)` of the highest winning limit and strictly above `search_mean`,
/// the simpler nested limit is preferred.
pub(crate) fn choose_limit(fitted: &[LimitFit], search_mean: f64) -> Option<LimitFit> {
    let wins = |m: f64| search_mean.is_nan() || search_mean < m;
    let mut best: Option<LimitFit> = None;
    for &f in fitted {
        if f.mean_ll.is_finite() && best.is_none_or(|b| f.mean_ll > b.mean_ll) {
            best = Some(f);
        }
    }
    let winner = best.filter(|b| wins(b.mean_ll))?;
    let margin = TIE * (1.0 + winner.mean_ll.abs());
    let nested = fitted
        .iter()
        .filter(|f| {
            f.model.nested_in(winner.model)
                && f.mean_ll.is_finite()
                && f.mean_ll >= winner.mean_ll - margin
                && wins(f.mean_ll)
        })
        .min_by_key(|f| f.model.dimension())
        .copied();
    Some(nested.unwrap_or(winner))
}

/// Generate warm-start full-model coordinates near each fitted limit model so the full-model
/// search escapes local stalls and accurately distinguishes interior maxima from limits.
pub(crate) fn near_limit_starts(fitted: &[LimitFit], search_box: (f64, f64)) -> Vec<[f64; 4]> {
    let clamp = |v: f64| v.clamp(search_box.0 + 0.5, search_box.1 - 0.5);
    let mut starts = Vec::new();
    for f in fitted {
        match f.model {
            LimitModel::NoDropout { r, alpha } => {
                // Small dropout rate s / beta << 1 with moderate s
                starts.push([
                    clamp(r.ln()),
                    clamp(alpha.ln()),
                    clamp(0.5_f64.ln()),
                    clamp(8.0),
                ]);
            }
            LimitModel::CommonPurchaseRate {
                purchase_rate,
                s,
                beta,
            } => {
                // Moderately large r with r / alpha = purchase_rate
                let r_try = 20.0_f64;
                starts.push([
                    clamp(r_try.ln()),
                    clamp((r_try / purchase_rate).ln()),
                    clamp(s.ln()),
                    clamp(beta.ln()),
                ]);
            }
            LimitModel::CommonDropout {
                r,
                alpha,
                dropout_rate,
            } => {
                let s_try = 20.0_f64;
                starts.push([
                    clamp(r.ln()),
                    clamp(alpha.ln()),
                    clamp(s_try.ln()),
                    clamp((s_try / dropout_rate).ln()),
                ]);
            }
            LimitModel::CommonPurchaseAndCommonDropout {
                purchase_rate,
                dropout_rate,
            } => {
                let sh = 10.0_f64;
                starts.push([
                    clamp(sh.ln()),
                    clamp((sh / purchase_rate).ln()),
                    clamp(sh.ln()),
                    clamp((sh / dropout_rate).ln()),
                ]);
            }
            LimitModel::CommonPurchaseAndNoDropout { purchase_rate } => {
                let sh = 10.0_f64;
                starts.push([
                    clamp(sh.ln()),
                    clamp((sh / purchase_rate).ln()),
                    clamp(0.5_f64.ln()),
                    clamp(8.0),
                ]);
            }
        }
    }
    starts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_limit_prefers_simpler_nested_model_within_tie_margin() {
        let pois = LimitModel::CommonPurchaseAndNoDropout { purchase_rate: 1.0 };
        let nd = LimitModel::NoDropout { r: 2.0, alpha: 2.0 };
        let pe = LimitModel::CommonPurchaseAndCommonDropout {
            purchase_rate: 1.0,
            dropout_rate: 0.2,
        };
        let cp = LimitModel::CommonPurchaseRate {
            purchase_rate: 1.0,
            s: 1.5,
            beta: 3.0,
        };
        let cd = LimitModel::CommonDropout {
            r: 2.0,
            alpha: 2.0,
            dropout_rate: 0.2,
        };

        let nested_pairs = [
            (pois, nd),
            (pois, pe),
            (pois, cp),
            (pois, cd),
            (nd, cd),
            (pe, cp),
            (pe, cd),
        ];
        for (inner, outer) in nested_pairs {
            assert!(inner.nested_in(outer), "{inner:?} must nest in {outer:?}");
            assert!(
                !outer.nested_in(inner),
                "{outer:?} must not nest in {inner:?}"
            );
            let chosen = choose_limit(
                &[
                    LimitFit {
                        model: outer,
                        mean_ll: -2.0,
                    },
                    LimitFit {
                        model: inner,
                        mean_ll: -2.0 - 1e-12,
                    },
                ],
                -2.1,
            )
            .expect("limit must beat search_mean");
            assert_eq!(
                chosen.model, inner,
                "tie between nested {inner:?} and {outer:?} must pick simpler nested limit"
            );

            // Outside the tie margin, the strictly better outer limit wins.
            let chosen_outer = choose_limit(
                &[
                    LimitFit {
                        model: outer,
                        mean_ll: -2.0,
                    },
                    LimitFit {
                        model: inner,
                        mean_ll: -2.0 - 1e-4,
                    },
                ],
                -2.1,
            )
            .expect("outer limit must win");
            assert_eq!(chosen_outer.model, outer);
        }

        // Non-nested pairs must NOT prefer the lower-dimension model on a tie.
        for (other, winner) in [(nd, cp), (nd, pe), (cd, cp), (cp, cd)] {
            assert!(
                !other.nested_in(winner),
                "{other:?} must not nest in {winner:?}"
            );
            let chosen = choose_limit(
                &[
                    LimitFit {
                        model: winner,
                        mean_ll: -2.0,
                    },
                    LimitFit {
                        model: other,
                        mean_ll: -2.0 - 1e-12,
                    },
                ],
                -2.1,
            )
            .expect("winner must beat search_mean");
            assert_eq!(chosen.model, winner);
        }
    }
}
