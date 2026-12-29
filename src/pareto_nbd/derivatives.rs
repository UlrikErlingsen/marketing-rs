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

//! Exact analytic log-likelihood, score, and Hessian for the continuous-time Pareto/NBD model
//! and its continuous-time limit models, in log-parameter coordinates.
//!
//! Each customer history `(x, t_x, T)` has ordered-history likelihood
//! `L(r, alpha, s, beta) = (Gamma(r + x) / Gamma(r)) * [ A(T) + integral_{t_x}^T D(u) du ]`,
//! where `A(T) = alpha^r beta^s / ((alpha + T)^(r + x) (beta + T)^s)` is the active-through-`T`
//! term and `D(u) = s alpha^r beta^s / ((alpha + u)^(r + x) (beta + u)^(s + 1))` is the dropout
//! density at time `u in [t_x, T]`.
//!
//! Because `D(u) > 0` on the finite interval `[t_x, T]`, differentiating under the integral sign
//! with respect to the log parameters `z = (ln r, ln alpha, ln s, ln beta)` yields an exact,
//! cancellation-free value, score, and Hessian evaluated via adaptive 8/16-point Gauss-Legendre
//! quadrature on the exponentially mapped coordinate `u - t_x = scale * (exp(w) - 1)`.

use super::{Error, History, Parameters};
use crate::fit_screen::Derivatives;
use crate::parallel;
use std::sync::OnceLock;

/// Value, gradient, and symmetric Hessian of a scalar function of `N` variables.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Jet<const N: usize> {
    pub(crate) v: f64,
    pub(crate) g: [f64; N],
    pub(crate) h: [[f64; N]; N],
}

impl<const N: usize> Jet<N> {
    pub(crate) fn zero() -> Self {
        Self {
            v: 0.0,
            g: [0.0; N],
            h: [[0.0; N]; N],
        }
    }

    pub(crate) fn constant(v: f64) -> Self {
        Self {
            v,
            g: [0.0; N],
            h: [[0.0; N]; N],
        }
    }

    pub(crate) fn add(mut self, rhs: Self) -> Self {
        self.v += rhs.v;
        for i in 0..N {
            self.g[i] += rhs.g[i];
            for j in 0..N {
                self.h[i][j] += rhs.h[i][j];
            }
        }
        self
    }

    pub(crate) fn scale(mut self, factor: f64) -> Self {
        self.v *= factor;
        for (g, row) in self.g.iter_mut().zip(self.h.iter_mut()) {
            *g *= factor;
            for h in row.iter_mut() {
                *h *= factor;
            }
        }
        self
    }

    /// Log-jet of a positive integral `I` given `(I, dI, d2I)`.
    pub(crate) fn log_of_positive(self) -> Option<Self> {
        if !self.v.is_finite() || self.v <= 0.0 {
            return None;
        }
        let inv = 1.0 / self.v;
        let mut g = [0.0; N];
        for (gi, &src) in g.iter_mut().zip(&self.g) {
            *gi = src * inv;
        }
        let mut h = [[0.0; N]; N];
        for i in 0..N {
            for j in 0..N {
                h[i][j] = self.h[i][j] * inv - g[i] * g[j];
            }
        }
        Some(Self {
            v: self.v.ln(),
            g,
            h,
        })
    }

    /// Log-sum-exp `ln(exp(self) + exp(other))` with exact first and second derivatives.
    pub(crate) fn log_sum_exp(self, other: Self) -> Self {
        let (hi, lo) = if self.v >= other.v {
            (self, other)
        } else {
            (other, self)
        };
        let diff = lo.v - hi.v;
        if diff.is_nan() {
            return Self::constant(f64::NAN);
        }
        if diff < -745.0 {
            return hi;
        }
        let e = diff.exp();
        let inv_sum = 1.0 / (1.0 + e);
        let w_hi = inv_sum;
        let w_lo = e * inv_sum;
        let w_prod = w_hi * w_lo;
        let mut g = [0.0; N];
        let mut dg = [0.0; N];
        for i in 0..N {
            g[i] = w_hi * hi.g[i] + w_lo * lo.g[i];
            dg[i] = hi.g[i] - lo.g[i];
        }
        let mut h = [[0.0; N]; N];
        for i in 0..N {
            for j in 0..N {
                h[i][j] = w_hi * hi.h[i][j] + w_lo * lo.h[i][j] + w_prod * dg[i] * dg[j];
            }
        }
        Self {
            v: hi.v + e.ln_1p(),
            g,
            h,
        }
    }

    pub(crate) fn is_finite(&self) -> bool {
        self.v.is_finite()
            && self.g.iter().all(|v| v.is_finite())
            && self.h.iter().flatten().all(|v| v.is_finite())
    }
}

/// Positive abscissas and weights of symmetric 8-point Gauss-Legendre rule on `[-1, 1]`.
pub(crate) const G8: &[(f64, f64)] = &[
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_5),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_3),
];

/// Positive abscissas and weights of symmetric 16-point Gauss-Legendre rule on `[-1, 1]`.
pub(crate) const G16: &[(f64, f64)] = &[
    (0.095_012_509_837_637_44, 0.189_450_610_455_068_5),
    (0.281_603_550_779_258_9, 0.182_603_415_044_923_6),
    (0.458_016_777_657_227_4, 0.169_156_519_395_002_5),
    (0.617_876_244_402_643_8, 0.149_595_988_816_576_7),
    (0.755_404_408_355_003, 0.124_628_971_255_533_9),
    (0.865_631_202_387_831_7, 0.095_158_511_682_492_78),
    (0.944_575_023_073_232_6, 0.062_253_523_938_647_89),
    (0.989_400_934_991_649_9, 0.027_152_459_411_754_09),
];

fn panel_jet<const N: usize>(
    f: &impl Fn(f64) -> Jet<N>,
    lo: f64,
    hi: f64,
    rule: &[(f64, f64)],
) -> Jet<N> {
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    let mut total = Jet::zero();
    for &(x, w) in rule {
        let pair = f(mid - half * x).add(f(mid + half * x));
        total = total.add(pair.scale(w));
    }
    total.scale(half)
}

fn integrate_jet_budgeted<const N: usize>(
    f: &impl Fn(f64) -> Jet<N>,
    lo: f64,
    hi: f64,
    depth: u8,
    budget: &mut usize,
) -> Option<Jet<N>> {
    if *budget == 0 {
        return None;
    }
    *budget -= 1;
    let low = panel_jet(f, lo, hi, G8);
    let high = panel_jet(f, lo, hi, G16);
    if !high.is_finite() {
        return None;
    }
    let len = hi - lo;
    let agree = |l: f64, h: f64| (l - h).abs() <= 2e-12 * (high.v.abs() + h.abs() + 1e-6 * len);
    if agree(low.v, high.v)
        && (0..N)
            .all(|i| agree(low.g[i], high.g[i]) && (0..N).all(|j| agree(low.h[i][j], high.h[i][j])))
    {
        return Some(high);
    }
    if depth >= 10 {
        return None;
    }
    let mid = 0.5 * (lo + hi);
    let left = integrate_jet_budgeted(f, lo, mid, depth + 1, budget)?;
    let right = integrate_jet_budgeted(f, mid, hi, depth + 1, budget)?;
    Some(left.add(right))
}

pub(crate) fn integrate_jet<const N: usize>(
    f: &impl Fn(f64) -> Jet<N>,
    lo: f64,
    hi: f64,
    depth: u8,
) -> Option<Jet<N>> {
    let mut budget = 128usize;
    integrate_jet_budgeted(f, lo, hi, depth, &mut budget)
}

fn panel_scalar(f: &impl Fn(f64) -> f64, lo: f64, hi: f64, rule: &[(f64, f64)]) -> f64 {
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    let mut total = 0.0;
    for &(x, w) in rule {
        total += w * (f(mid - half * x) + f(mid + half * x));
    }
    total * half
}

fn integrate_scalar_budgeted(
    f: &impl Fn(f64) -> f64,
    lo: f64,
    hi: f64,
    depth: u8,
    budget: &mut usize,
) -> Option<f64> {
    if *budget == 0 {
        return None;
    }
    *budget -= 1;
    let low = panel_scalar(f, lo, hi, G8);
    let high = panel_scalar(f, lo, hi, G16);
    if !high.is_finite() {
        return None;
    }
    let len = hi - lo;
    if (low - high).abs() <= 2e-12 * (high.abs() + 1e-8 * len) {
        return Some(high);
    }
    if depth >= 10 {
        return None;
    }
    let mid = 0.5 * (lo + hi);
    Some(
        integrate_scalar_budgeted(f, lo, mid, depth + 1, budget)?
            + integrate_scalar_budgeted(f, mid, hi, depth + 1, budget)?,
    )
}

pub(crate) fn integrate_scalar(
    f: &impl Fn(f64) -> f64,
    lo: f64,
    hi: f64,
    depth: u8,
) -> Option<f64> {
    let mut budget = 128usize;
    integrate_scalar_budgeted(f, lo, hi, depth, &mut budget)
}

/// Rising-factorial jet `sum_{i=0}^{x-1} ln(r + i)` in `ln r` (coordinate 0 of an `N`-jet).
#[cfg(all(test, repository_tests))]
pub(crate) fn rising_factorial_jet<const N: usize>(r: f64, x: u32) -> Jet<N> {
    let mut out = Jet::zero();
    for i in 0..x {
        let k = f64::from(i);
        let rk = r + k;
        let ratio = r / rk;
        out.v += rk.ln();
        out.g[0] += ratio;
        out.h[0][0] += ratio * (k / rk);
    }
    out
}

/// Precomputed left-to-right prefix table of `sum_{i=0}^{x-1} ln(r + i)`.
pub(crate) struct RisingValueTable {
    vals: Vec<f64>,
}

impl RisingValueTable {
    pub(crate) fn new(r: f64, max_x: u32) -> Self {
        let len = max_x as usize;
        let mut vals = Vec::with_capacity(len + 1);
        vals.push(0.0);
        let mut acc = 0.0;
        for i in 0..max_x {
            acc += (r + f64::from(i)).ln();
            vals.push(acc);
        }
        Self { vals }
    }

    #[inline]
    pub(crate) fn get(&self, x: u32) -> f64 {
        self.vals[x as usize]
    }
}

/// Precomputed left-to-right prefix table of [`rising_factorial_jet`] in coordinate 0.
pub(crate) struct RisingJetTable {
    vals: Vec<f64>,
    g0: Vec<f64>,
    h00: Vec<f64>,
}

impl RisingJetTable {
    pub(crate) fn new(r: f64, max_x: u32) -> Self {
        let len = max_x as usize + 1;
        let mut vals = Vec::with_capacity(len);
        let mut g0 = Vec::with_capacity(len);
        let mut h00 = Vec::with_capacity(len);
        let (mut av, mut ag, mut ah) = (0.0, 0.0, 0.0);
        vals.push(0.0);
        g0.push(0.0);
        h00.push(0.0);
        for i in 0..max_x {
            let k = f64::from(i);
            let rk = r + k;
            let ratio = r / rk;
            av += rk.ln();
            ag += ratio;
            ah += ratio * (k / rk);
            vals.push(av);
            g0.push(ag);
            h00.push(ah);
        }
        Self { vals, g0, h00 }
    }

    #[inline]
    pub(crate) fn jet<const N: usize>(&self, x: u32) -> Jet<N> {
        let mut out = Jet::zero();
        let idx = x as usize;
        out.v = self.vals[idx];
        out.g[0] = self.g0[idx];
        out.h[0][0] = self.h00[idx];
        out
    }
}

/// Find the effective upper integration bound `w_eff <= end` for a strictly concave log-integrand
/// `arg(w)` with `arg(0) = 0`, cutting cleanly where `arg` drops `60.0` below its peak
/// (`exp(-60) < 1e-26`, well below `f64::EPSILON`) so adaptive Gauss-Legendre never sees a
/// discontinuous `-745` underflow cliff.
pub(crate) fn effective_upper_bound(end: f64, arg: impl Fn(f64) -> f64) -> f64 {
    const DROP: f64 = 60.0;
    let mut peak = 0.0_f64;
    // Step along `[0, end]` at integer-like steps to find the first point `DROP` below peak.
    let steps = (end.ceil() as usize).clamp(1, 64);
    let mut prev_w = 0.0;
    let mut prev_a = 0.0;
    for k in 1..=steps {
        let w = end * (k as f64) / (steps as f64);
        let a = arg(w);
        if a > peak {
            peak = a;
        }
        if a < peak - DROP && a < prev_a {
            // Bisect in `[prev_w, w]` to locate `arg(w_cut) ≈ peak - DROP`.
            let target = peak - DROP;
            let mut lo = prev_w;
            let mut hi = w;
            for _ in 0..12 {
                let mid = 0.5 * (lo + hi);
                if arg(mid) > target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return hi;
        }
        prev_w = w;
        prev_a = a;
    }
    end
}

fn full_row_ll_inner(p: Parameters, row: History, common: f64, ln_s: f64) -> Option<f64> {
    let (r, a, s, b) = (p.r, p.alpha, p.s, p.beta);
    let x = f64::from(row.repeat_purchases);
    let (tx, t) = (row.last_repeat_age, row.observed_age);
    let kernel_v = |u: f64, dead: f64| {
        let la = (u / a).ln_1p();
        let lb = (u / b).ln_1p();
        -r * la - x * (a + u).ln() - s * lb + dead * (ln_s - (b + u).ln())
    };
    let alive = kernel_v(t, 0.0);
    if t == tx {
        let v = common + alive;
        return v.is_finite().then_some(v);
    }
    let anchor = kernel_v(tx, 1.0);
    let at = a + tx;
    let bt = b + tx;
    let scale = (at / (r + x).max(1.0)).min(bt / (s + 1.0));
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
        let lb = (du / bt).ln_1p();
        w - (r + x) * la - (s + 1.0) * lb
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

fn full_row_jet_inner(p: Parameters, row: History, common: Jet<4>, ln_s: f64) -> Option<Jet<4>> {
    let (r, a, s, b) = (p.r, p.alpha, p.s, p.beta);
    let x = f64::from(row.repeat_purchases);
    let (tx, t) = (row.last_repeat_age, row.observed_age);
    let alive = {
        let la = (t / a).ln_1p();
        let lb = (t / b).ln_1p();
        let (ua, va) = (t / (a + t), a / (a + t));
        let (ub, vb) = (t / (b + t), b / (b + t));
        let mut v = Jet::constant(-r * la - x * (a + t).ln() - s * lb);
        v.g = [-r * la, r * ua - x * va, -s * lb, s * ub];
        v.h[0][0] = -r * la;
        v.h[1][1] = -(r + x) * ua * va;
        v.h[0][1] = r * ua;
        v.h[1][0] = v.h[0][1];
        v.h[2][2] = -s * lb;
        v.h[3][3] = -s * ub * vb;
        v.h[2][3] = s * ub;
        v.h[3][2] = v.h[2][3];
        v
    };
    if t == tx {
        let out = common.add(alive);
        return out.is_finite().then_some(out);
    }
    let (anchor_v, anchor_g) = {
        let la = (tx / a).ln_1p();
        let lb = (tx / b).ln_1p();
        let (ua, va) = (tx / (a + tx), a / (a + tx));
        let (ub, vb) = (tx / (b + tx), b / (b + tx));
        let av = -r * la - x * (a + tx).ln() - s * lb + (ln_s - (b + tx).ln());
        let ag = [-r * la, r * ua - x * va, 1.0 - s * lb, s * ub - vb];
        (av, ag)
    };
    let at = a + tx;
    let bt = b + tx;
    let s1 = s + 1.0;
    let scale = (at / (r + x).max(1.0)).min(bt / s1);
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
        let lb = (du / bt).ln_1p();
        w - (r + x) * la - s1 * lb
    });
    let moments = |w: f64| {
        let du = scale * w.exp_m1();
        let la = (du / at).ln_1p();
        let lb = (du / bt).ln_1p();
        let arg = w - (r + x) * la - s1 * lb;
        if arg < -745.0 {
            return Jet::zero();
        }
        let mass = arg.exp();
        let diff = [
            -r * la,
            (r + x) * (a / at) * (du / (at + du)),
            -s * lb,
            s1 * (b / bt) * (du / (bt + du)),
        ];
        let u = tx + du;
        let la_u = if tx == 0.0 { la } else { (u / a).ln_1p() };
        let lb_u = if tx == 0.0 { lb } else { (u / b).ln_1p() };
        let (ua, va) = (u / (a + u), a / (a + u));
        let (ub, vb) = (u / (b + u), b / (b + u));
        let mut h = [[0.0; 4]; 4];
        h[0][0] = -r * la_u;
        h[1][1] = -(r + x) * ua * va;
        h[0][1] = r * ua;
        h[1][0] = h[0][1];
        h[2][2] = -s * lb_u;
        h[3][3] = -s1 * ub * vb;
        h[2][3] = s * ub;
        h[3][2] = h[2][3];
        for i in 0..4 {
            for j in 0..4 {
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

/// Exact 4-parameter log-likelihood, score, and Hessian of one Pareto/NBD history in
/// `z = (ln r, ln alpha, ln s, ln beta)`.
#[cfg(all(test, repository_tests))]
pub(crate) fn full_row_jet(p: Parameters, row: History) -> Option<Jet<4>> {
    let (r, a, s, b) = (p.r, p.alpha, p.s, p.beta);
    if !(r > 0.0 && a > 0.0 && s > 0.0 && b > 0.0)
        || !(r.is_finite() && a.is_finite() && s.is_finite() && b.is_finite())
    {
        return None;
    }
    let common = rising_factorial_jet::<4>(r, row.repeat_purchases);
    full_row_jet_inner(p, row, common, s.ln())
}

/// Rough times of one row in nanoseconds: a closed form, an integral of the likelihood, and an integral with all its
/// derivatives. They only decide how many threads a sum starts.
pub(crate) const CLOSED_FORM_COST: u64 = 50;
pub(crate) const LIKELIHOOD_COST: u64 = 2_500;
pub(crate) const JET_COST: u64 = 15_000;

/// Calls `add(share, value(row)?)` for every row with a positive share, in the order of the rows.
#[inline]
pub(crate) fn fold_shares<T: Send>(
    rows: &[History],
    shares: &[f64],
    cost: u64,
    value: impl Fn(History) -> Option<T> + Sync,
    mut add: impl FnMut(f64, T),
) -> Option<()> {
    parallel::try_fold(
        rows.len().min(shares.len()),
        cost,
        |i| {
            if shares[i] <= 0.0 {
                Ok(None)
            } else {
                value(rows[i]).map(Some).ok_or(())
            }
        },
        |i, v| {
            if let Some(v) = v {
                add(shares[i], v);
            }
        },
    )
    .ok()
}

/// Calls `add(weight, value(row)?)` for every row with a positive weight, in the order of the rows.
#[inline]
pub(crate) fn fold_weighted<T: Send, E: Send>(
    rows: &[History],
    cost: u64,
    value: impl Fn(History) -> Result<T, E> + Sync,
    mut add: impl FnMut(f64, T),
) -> Result<(), E> {
    parallel::try_fold(
        rows.len(),
        cost,
        |i| {
            if rows[i].weight <= 0.0 {
                Ok(None)
            } else {
                value(rows[i]).map(Some)
            }
        },
        |i, v| {
            if let Some(v) = v {
                add(rows[i].weight, v);
            }
        },
    )
}

/// Weighted mean log-likelihood over `rows` at `z = (ln r, ln alpha, ln s, ln beta)`.
///
/// Uses [`super::row_ll_cached`] first and falls back to the positive integral form
/// [`full_row_ll_inner`] only when `r + x + s > 10_000` or the first refuses.
pub(crate) fn eval_full_mean_ll(rows: &[History], shares: &[f64], z: [f64; 4]) -> Option<f64> {
    let p = Parameters::from_log(z);
    if !(p.r > 0.0 && p.alpha > 0.0 && p.s > 0.0 && p.beta > 0.0)
        || !(p.r.is_finite() && p.alpha.is_finite() && p.s.is_finite() && p.beta.is_finite())
    {
        return None;
    }
    let max_x = rows
        .iter()
        .zip(shares)
        .filter(|(_, w)| **w > 0.0)
        .map(|(h, _)| h.repeat_purchases)
        .max()
        .unwrap_or(0);
    let cache = super::LikelihoodCache::new(p, max_x);
    let rising_tbl: OnceLock<RisingValueTable> = OnceLock::new();
    let ln_s = p.s.ln();
    let mut sum = 0.0;
    let mut comp = 0.0;
    fold_shares(
        rows,
        shares,
        LIKELIHOOD_COST,
        |row| {
            if (p.r + f64::from(row.repeat_purchases)) + p.s > 1e4 {
                let tbl = rising_tbl.get_or_init(|| RisingValueTable::new(p.r, max_x));
                full_row_ll_inner(p, row, tbl.get(row.repeat_purchases), ln_s)
            } else {
                super::row_ll_cached(&cache, row).ok()
            }
        },
        |w, rll| {
            let term = w * rll;
            let next = sum + term;
            comp += if sum.abs() >= term.abs() {
                (sum - next) + term
            } else {
                (term - next) + sum
            };
            sum = next;
        },
    )?;
    let total = sum + comp;
    total.is_finite().then_some(total)
}

/// Weighted mean log-likelihood, score, and Hessian over `rows` at `z = (ln r, ln alpha, ln s, ln beta)`.
pub(crate) fn eval_full_mean_jet(
    rows: &[History],
    shares: &[f64],
    z: [f64; 4],
) -> Option<(f64, Derivatives<4>)> {
    let p = Parameters::from_log(z);
    if !(p.r > 0.0 && p.alpha > 0.0 && p.s > 0.0 && p.beta > 0.0)
        || !(p.r.is_finite() && p.alpha.is_finite() && p.s.is_finite() && p.beta.is_finite())
    {
        return None;
    }
    let max_x = rows
        .iter()
        .zip(shares)
        .filter(|(_, w)| **w > 0.0)
        .map(|(h, _)| h.repeat_purchases)
        .max()
        .unwrap_or(0);
    let rising_tbl = RisingJetTable::new(p.r, max_x);
    let ln_s = p.s.ln();
    let mut acc = Jet::<4>::zero();
    fold_shares(
        rows,
        shares,
        JET_COST,
        |row| full_row_jet_inner(p, row, rising_tbl.jet::<4>(row.repeat_purchases), ln_s),
        |w, j| acc = acc.add(j.scale(w)),
    )?;
    if !acc.is_finite() {
        return None;
    }
    Some((
        acc.v,
        Derivatives {
            score: acc.g,
            hessian: acc.h,
        },
    ))
}

/// Total weighted log-likelihood in caller units using the exact same summation order as
/// [`super::total_log_likelihood`], falling back to the positive-integral evaluator only for a row
/// that it refuses.
pub(crate) fn caller_total_ll(p: Parameters, rows: &[History]) -> Result<f64, Error> {
    let max_x = rows
        .iter()
        .filter(|h| h.weight > 0.0)
        .map(|h| h.repeat_purchases)
        .max()
        .unwrap_or(0);
    let cache = super::LikelihoodCache::new(p, max_x);
    let rising_tbl: OnceLock<RisingValueTable> = OnceLock::new();
    let ln_s = p.s.ln();
    let mut ll = 0.0;
    fold_weighted(
        rows,
        LIKELIHOOD_COST,
        |h| match super::row_ll_cached(&cache, h) {
            Ok(v) => Ok(v),
            Err(_) => {
                let tbl = rising_tbl.get_or_init(|| RisingValueTable::new(p.r, max_x));
                full_row_ll_inner(p, h, tbl.get(h.repeat_purchases), ln_s).ok_or_else(|| {
                    crate::Error::precision(
                        "Pareto/NBD likelihood could not be evaluated at fitted parameters",
                    )
                })
            }
        },
        |w, row_ll| ll += w * row_ll,
    )?;
    super::finite(ll)
}
