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

//! Small-discount Euler Beta-integral evaluator for BG/BB discounted expected residual transactions.
//!
//! Evaluates `z * 2F1(1, b; b + gamma; z)` for `z = 1 / (1 + d)` (`d = rate_per_period > 0`,
//! `gamma > 0`, `b = delta + n + 1 > 2`) when the direct power series in `z` has not converged
//! within [`SERIES_SWITCH_CAP`] terms.
//!
//! NIST DLMF [15.6.1](https://dlmf.nist.gov/15.6#E1) gives Euler's integral for the
//! normalized function. Set `a = 1`, `c = b + gamma` and multiply by `Gamma(c)` for the
//! ordinary function per [15.2.1 and 15.2.2](https://dlmf.nist.gov/15.2). The shapes
//! are positive and `0 < z < 1`. Substituting `u = 1 - t` gives
//!
//! `z * 2F1(1, b; b + gamma; z) = (1 / B(gamma, b)) * integral_0^1 u^(gamma - 1) (1 - u)^(b - 1) / (d + u) du`.
//!
//! Every factor of the integrand is strictly positive on `(0, 1)`, so the representation avoids
//! both alternating cancellation and integer-`gamma` poles of the `z -> 1 - z` linear
//! transformation. For tightly concentrated distributions, the solver first checks whether
//! the mean or a finite central-moment expansion suffices. It bounds the remaining terms
//! using the first omitted even moment and the positive discount. Otherwise it integrates
//! numerically. Under the log-odds substitution `u = 1 / (1 + e^-s)`, the log integrand is
//! strictly unimodal with a unique mode `u* in (0, gamma / (gamma + b))` solving a quadratic
//! equation. An 8-term analytic Taylor expansion integrates the left tail `[0, u0]` in closed form,
//! and adaptive 7/15-point Gauss–Kronrod quadrature evaluates the smooth peak and right tail in
//! log-odds coordinates with a cancellation-free peak difference. Adaptive panel-split heuristics
//! (mode/breakpoint search, fast-tail cutoff, and error-bound logarithms) use standard `f64`
//! elementary functions (`libm`), so panel splits or trailing rounding bits can vary slightly
//! across platforms.
//!
//! # References
//!
//! - S. E. Notaris (2016), “Gauss–Kronrod quadrature formulae — a survey of fifty years
//!   of research”, *Electronic Transactions on Numerical Analysis* 45, 371–404, §1,
//!   equations (1.1)–(1.4), for the Gauss–Kronrod rule.
//! - R. Piessens, E. de Doncker-Kapenga, C. W. Überhuber, and D. K. Kahaner (1983, not opened),
//!   *QUADPACK: A Subroutine Package for Automatic Integration*, Springer,
//!   <https://doi.org/10.1007/978-3-642-61786-7>.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Direct hypergeometric series terms attempted before switching to the Euler Beta integral.
///
/// The series answers when its remaining terms fall below the tolerance within this cap. When it
/// does not, the integral evaluator answers. A check after 64 and after 512 terms can make that
/// switch early.
pub(crate) const SERIES_SWITCH_CAP: u32 = 20_000;

use super::dd::{self, Dd};

/// Relative error target for adaptive Gauss–Kronrod refinement (supporting <= 1 ULP binary64 accuracy).
const INTEGRAL_REL_TOL: f64 = 2e-17;

/// Maximum relative error admitted before refusing as insufficient precision.
const MAX_ACCEPTED_REL_ERR: f64 = 1e-11;

/// Maximum number of adaptive subinterval bisections.
const MAX_SPLITS: usize = 256;

const LN1PM_COEFFS: [Dd; 20] = [
    Dd {
        hi: 0.6666666666666666,
        lo: 3.700743415417188e-17,
    },
    Dd {
        hi: 0.8,
        lo: -4.4408920985006264e-17,
    },
    Dd {
        hi: 0.8571428571428571,
        lo: 4.7580986769649563e-17,
    },
    Dd {
        hi: 0.8888888888888888,
        lo: 4.9343245538895844e-17,
    },
    Dd {
        hi: 0.9090909090909091,
        lo: 3.027880976250427e-17,
    },
    Dd {
        hi: 0.9230769230769231,
        lo: -5.124106267500723e-17,
    },
    Dd {
        hi: 0.9333333333333333,
        lo: -1.4802973661668754e-17,
    },
    Dd {
        hi: 0.9411764705882353,
        lo: 1.3061447348531253e-17,
    },
    Dd {
        hi: 0.9473684210526315,
        lo: 5.258951169277057e-17,
    },
    Dd {
        hi: 0.9523809523809523,
        lo: 5.2867763077388404e-17,
    },
    Dd {
        hi: 0.9565217391304348,
        lo: -2.896233977283017e-17,
    },
    Dd {
        hi: 0.96,
        lo: 3.552713678800501e-17,
    },
    Dd {
        hi: 0.9629629629629629,
        lo: 5.3455182667137164e-17,
    },
    Dd {
        hi: 0.9655172413793104,
        lo: -4.2111907830609384e-17,
    },
    Dd {
        hi: 0.967741935483871,
        lo: -2.865091676452017e-17,
    },
    Dd {
        hi: 0.9696969696969697,
        lo: -2.6914497566670462e-17,
    },
    Dd {
        hi: 0.9714285714285714,
        lo: 9.516197353929913e-18,
    },
    Dd {
        hi: 0.972972972972973,
        lo: -5.401084984662924e-17,
    },
    Dd {
        hi: 0.9743589743589743,
        lo: 1.9927079929169476e-17,
    },
    Dd {
        hi: 0.975609756097561,
        lo: 2.166288828536891e-17,
    },
];

const EXPM1M_INV: [Dd; 31] = [
    Dd {
        hi: 0.3333333333333333,
        lo: 1.850371707708594e-17,
    },
    Dd { hi: 0.25, lo: 0.0 },
    Dd {
        hi: 0.2,
        lo: -1.1102230246251566e-17,
    },
    Dd {
        hi: 0.16666666666666666,
        lo: 9.25185853854297e-18,
    },
    Dd {
        hi: 0.14285714285714285,
        lo: 7.93016446160826e-18,
    },
    Dd { hi: 0.125, lo: 0.0 },
    Dd {
        hi: 0.1111111111111111,
        lo: 6.1679056923619804e-18,
    },
    Dd {
        hi: 0.1,
        lo: -5.551115123125783e-18,
    },
    Dd {
        hi: 0.09090909090909091,
        lo: -2.523234146875356e-18,
    },
    Dd {
        hi: 0.08333333333333333,
        lo: 4.625929269271485e-18,
    },
    Dd {
        hi: 0.07692307692307693,
        lo: -4.270088556250602e-18,
    },
    Dd {
        hi: 0.07142857142857142,
        lo: 3.96508223080413e-18,
    },
    Dd {
        hi: 0.06666666666666667,
        lo: 9.251858538542971e-19,
    },
    Dd {
        hi: 0.0625,
        lo: 0.0,
    },
    Dd {
        hi: 0.058823529411764705,
        lo: 8.163404592832033e-19,
    },
    Dd {
        hi: 0.05555555555555555,
        lo: 3.0839528461809902e-18,
    },
    Dd {
        hi: 0.05263157894736842,
        lo: 2.921639538487254e-18,
    },
    Dd {
        hi: 0.05,
        lo: -2.7755575615628915e-18,
    },
    Dd {
        hi: 0.047619047619047616,
        lo: 2.64338815386942e-18,
    },
    Dd {
        hi: 0.045454545454545456,
        lo: -1.261617073437678e-18,
    },
    Dd {
        hi: 0.043478260869565216,
        lo: 1.206764157201257e-18,
    },
    Dd {
        hi: 0.041666666666666664,
        lo: 2.3129646346357427e-18,
    },
    Dd {
        hi: 0.04,
        lo: -8.326672684688674e-19,
    },
    Dd {
        hi: 0.038461538461538464,
        lo: -2.135044278125301e-18,
    },
    Dd {
        hi: 0.037037037037037035,
        lo: 2.05596856412066e-18,
    },
    Dd {
        hi: 0.03571428571428571,
        lo: 1.982541115402065e-18,
    },
    Dd {
        hi: 0.034482758620689655,
        lo: 4.785444071660157e-19,
    },
    Dd {
        hi: 0.03333333333333333,
        lo: 4.625929269271486e-19,
    },
    Dd {
        hi: 0.03225806451612903,
        lo: 8.953411488912552e-19,
    },
    Dd {
        hi: 0.03125,
        lo: 0.0,
    },
    Dd {
        hi: 0.030303030303030304,
        lo: -8.410780489584519e-19,
    },
];

/// Nonnegative half of the 15-point Gauss–Kronrod abscissae on `[-1, 1]` to double-double precision.
const XG_DD: [Dd; 8] = [
    Dd { hi: 0.0, lo: 0.0 },
    Dd {
        hi: 0.20778495500789848,
        lo: -1.322698778629045e-17,
    },
    Dd {
        hi: 0.4058451513773972,
        lo: -1.72492754475471e-17,
    },
    Dd {
        hi: 0.5860872354676911,
        lo: -1.7466970805984817e-17,
    },
    Dd {
        hi: 0.7415311855993945,
        lo: -2.0220134774069897e-17,
    },
    Dd {
        hi: 0.8648644233597691,
        lo: -2.3887783447584197e-17,
    },
    Dd {
        hi: 0.9491079123427585,
        lo: 3.82579658786657e-17,
    },
    Dd {
        hi: 0.9914553711208126,
        lo: 2.7322067495382985e-17,
    },
];

/// Corresponding 15-point Kronrod weights to double-double precision.
const WK_DD: [Dd; 8] = [
    Dd {
        hi: 0.20948214108472782,
        lo: 9.321252782204223e-18,
    },
    Dd {
        hi: 0.20443294007529889,
        lo: 6.740401802865974e-18,
    },
    Dd {
        hi: 0.19035057806478542,
        lo: -9.616513280901216e-18,
    },
    Dd {
        hi: 0.1690047266392679,
        lo: -7.56643290985809e-18,
    },
    Dd {
        hi: 0.14065325971552592,
        lo: -2.484164787968961e-19,
    },
    Dd {
        hi: 0.10479001032225019,
        lo: -3.90658597958814e-18,
    },
    Dd {
        hi: 0.06309209262997856,
        lo: -4.536585404360517e-18,
    },
    Dd {
        hi: 0.022935322010529224,
        lo: 5.957180517223158e-19,
    },
];

/// Corresponding 7-point Gauss weights at even indices `0, 2, 4, 6` to double-double precision.
const WG_DD: [Dd; 4] = [
    Dd {
        hi: 0.4179591836734694,
        lo: -1.5497807119257288e-17,
    },
    Dd {
        hi: 0.3818300505051189,
        lo: 2.1862747923824822e-17,
    },
    Dd {
        hi: 0.27970539148927664,
        lo: 2.3267180221717138e-17,
    },
    Dd {
        hi: 0.1294849661688697,
        lo: -9.625448970284404e-18,
    },
];

/// `ln(1 + x) - x` without cancellation near `x = 0` for `x > -1` in double-double precision.
fn ln1pm_dd(x: Dd) -> Dd {
    if x.hi.abs() <= 0.125 {
        let v = dd::div_norm(x, dd::add_f64(x, 2.0));
        let v2 = dd::mul(v, v);
        if v2.hi == 0.0 {
            return dd::ZERO;
        }
        let mut sum = dd::ZERO;
        let mut p = v2;
        for &coef in &LN1PM_COEFFS {
            let term = dd::mul(p, dd::add_f64(dd::mul(coef, v), 1.0));
            sum = dd::add(sum, term);
            if term.hi.abs() <= 1e-33 * sum.hi.abs() {
                break;
            }
            p = dd::mul(p, v2);
        }
        dd::mul_f64(sum, -2.0)
    } else {
        dd::sub(dd::ln_1p(x), x)
    }
}

/// `exp(x) - 1 - x` without cancellation near `x = 0` in double-double precision.
fn expm1m_dd(x: Dd) -> Dd {
    if x.hi.abs() <= 0.25 {
        let mut sum = dd::ZERO;
        let mut term = dd::mul_pow2_dd(dd::mul(x, x), -1);
        for &inv in &EXPM1M_INV {
            sum = dd::add(sum, term);
            if term.hi.abs() <= 1e-33 * sum.hi.abs() {
                break;
            }
            term = dd::mul(dd::mul(term, x), inv);
        }
        sum
    } else {
        dd::sub(dd::sub_f64(dd::exp(x), 1.0), x)
    }
}

fn ln1pm_f64(x: f64) -> f64 {
    if x.abs() <= 0.5 {
        let v = x / (2.0 + x);
        let v2 = v * v;
        let mut sum = 0.0;
        let mut p = v2;
        for m in 1..=32u32 {
            let mf = f64::from(m);
            let term = p * (1.0 + (2.0 * mf / (2.0 * mf + 1.0)) * v);
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
            p *= v2;
        }
        -2.0 * sum
    } else {
        x.ln_1p() - x
    }
}

fn expm1m_f64(x: f64) -> f64 {
    if x.abs() <= 0.5 {
        let mut sum = 0.0;
        let mut term = 0.5 * x * x;
        for k in 2..=32u32 {
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
            term *= x / f64::from(k + 1);
        }
        sum
    } else {
        x.exp_m1() - x
    }
}

/// Stirling's asymptotic correction for `ln Gamma(x)` at `x >= 8` (NIST DLMF 5.11.1).
fn stirling_correction(x: f64) -> f64 {
    let r = 1. / x;
    let z = r * r;
    r * (1. / 12.
        + z * (-1. / 360.
            + z * (1. / 1260.
                + z * (-1. / 1680.
                    + z * (1. / 1188.
                        + z * (-691. / 360_360.
                            + z * (1. / 156.
                                + z * (-3617. / 122_400. + z * 43_867. / 244_188.))))))))
}

/// Stable `ln(x / y)` for `0 < x <= y`.
fn log_ratio(x: f64, y: f64) -> f64 {
    if x > 0.5 * y {
        ((x - y) / y).ln_1p()
    } else {
        x.ln() - y.ln()
    }
}

/// Cancellation-free `ln B(a, b)` for positive finite `a, b` with finite `a + b`.
pub(super) fn log_beta_stirling(mut a: f64, mut b: f64) -> f64 {
    let mut result = 0.;
    while a < 8. {
        result -= log_ratio(a, a + b);
        a += 1.;
    }
    while b < 8. {
        result -= log_ratio(b, a + b);
        b += 1.;
    }
    let total = a + b;
    let log_a = if b / a < f64::MAX {
        -(b / a).ln_1p()
    } else {
        a.ln() - total.ln()
    };
    let log_b = if a / b < f64::MAX {
        -(a / b).ln_1p()
    } else {
        b.ln() - total.ln()
    };
    result
        + (a - 0.5) * log_a
        + (b - 0.5) * log_b
        + 0.5 * (std::f64::consts::TAU.ln() - total.ln())
        + (stirling_correction(a) + stirling_correction(b) - stirling_correction(total))
}

#[derive(Clone, Copy)]
struct Panel {
    err: f64,
    a: f64,
    b: f64,
    val: Dd,
}

impl PartialEq for Panel {
    fn eq(&self, other: &Self) -> bool {
        self.err.to_bits() == other.err.to_bits()
    }
}
impl Eq for Panel {}
impl PartialOrd for Panel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Panel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.err.total_cmp(&other.err)
    }
}

/// Evaluate `z * 2F1(1, b; b + gamma; z)` for `z = 1 / (1 + rate_per_period)` via the Euler Beta
/// integral in double-double precision, returning `(ln_integral, ln_err)` so callers combine with
/// leading log factors in log space before exponentiating.
pub(crate) fn beta_integral_dd(
    g: Dd,
    b: Dd,
    rate_per_period: f64,
) -> Result<(Dd, f64), crate::Error> {
    let d = rate_per_period;
    let tot = dd::add(g, b);
    if !tot.hi.is_finite() || tot.hi <= 0.0 || b.hi <= 1.0 {
        return Err(crate::Error::out_of_range(
            "Non-finite discounted BG/BB forecast.",
        ));
    }
    let d_dd = Dd::from_f64(d);
    let ln_d = dd::ln(d_dd);
    // For U ~ Beta(gamma, b), the relative gap between 1/d and E[1/(d+U)] is bounded by E[U]/d.
    let log_relative_gap = g.hi.ln() - tot.hi.ln() - d.ln();
    if log_relative_gap < -42.0 {
        return Ok((dd::neg(ln_d), log_relative_gap - ln_d.hi));
    }
    // For U ~ Beta(gamma, b) with mean p0 = gamma / tot and q0 = b / tot, convexity of
    // 1 / (d + u) on [0, 1] gives 0 <= E[1 / (d + U)] - 1 / (d + p0) <= E[(U - p0)^2 / ((d + p0)^2 (d + U))].
    // Globally d + U >= d bounds the relative gap by p0 * q0 / (tot * d * (d + p0)). When gamma >= 1000
    // and the left tail P(U <= p0 / 2) <= exp(-0.189 * gamma) contributes < exp(-80) relative,
    // splitting at u = p0 / 2 gives d + U >= 0.5 * (d + p0) on the body and bounds the relative gap
    // by 2 * p0 * q0 / (tot * (d + p0)^2) + exp(-80).
    let ln_p0 = dd::ln_norm_ratio(g, tot);
    let ln_q0 = dd::ln_norm_ratio(b, tot);
    let ln_tot = dd::ln(tot);
    let p0 = dd::div_norm(g, tot);
    let denom_p0 = dd::add(d_dd, p0);
    let ln_denom_p0 = dd::ln(denom_p0);
    let log_conc_global = ln_p0.hi + ln_q0.hi - ln_tot.hi - ln_d.hi - ln_denom_p0.hi;
    let log_conc_gap = if g.hi >= 1000.0 && -0.189 * g.hi + ln_denom_p0.hi - ln_d.hi < -80.0 {
        let log_conc_local =
            std::f64::consts::LN_2 + ln_p0.hi + ln_q0.hi - ln_tot.hi - 2.0 * ln_denom_p0.hi;
        log_conc_global.min(log_conc_local.max(-80.0) + std::f64::consts::LN_2)
    } else {
        log_conc_global
    };
    if log_conc_gap < -42.0 {
        return Ok((dd::neg(ln_denom_p0), log_conc_gap - ln_denom_p0.hi));
    }

    // For strongly concentrated Beta(g, b) (both shapes large), log-odds quadrature peak width
    // sigma = 1 / sqrt((g + b) u* (1 - u*)) can shrink below binary64 step resolution (1e-13).
    // Derived here. For U ~ Beta(g,b), mu = g / (g + b) and M_k = E[(U - mu)^k],
    // integrate the derivative of u^g (1-u)^b (u-mu)^k over [0,1]. The boundary
    // terms vanish. Dividing by B(g,b) and collecting powers gives the recurrence
    // (g + b + k) M_{k+1} = k (1 - 2 mu) M_k + k mu (1 - mu) M_{k-1}.
    // Scale by (-(d + mu))^{k+1} to compute q_k = M_k / (-(d + mu))^k below.
    if g.hi >= 1e6 && b.hi >= 1e6 {
        let mu = dd::prob_frac(g, b);
        let one_minus_mu = dd::prob_frac(b, g);
        let rm = dd::add(d_dd, mu);
        let inv_tot_hi = if g.hi >= b.hi {
            mu.hi / g.hi
        } else {
            one_minus_mu.hi / b.hi
        };
        let var_over_rm2 = (mu.hi / rm.hi) * (one_minus_mu.hi / rm.hi) * inv_tot_hi;
        if rm.hi.is_finite() && rm.hi > 0.0 && var_over_rm2 <= 1e-14 {
            let (g_s, b_s, shift) = if g.hi > 1e300 || b.hi > 1e300 {
                (dd::mul_pow2_dd(g, -1), dd::mul_pow2_dd(b, -1), -1)
            } else {
                (g, b, 0)
            };
            let tot_s = dd::add(g_s, b_s);
            let c1 = dd::div_norm(dd::sub(mu, one_minus_mu), rm);
            let c2 = dd::mul(dd::div_norm(mu, rm), dd::div_norm(one_minus_mu, rm));
            let mut q_prev = dd::ONE;
            let mut q_curr = dd::ZERO;
            let mut acc = dd::ONE;
            for k in 1u32..=16 {
                let k_s = dd::mul_pow2_dd(Dd::from_f64(f64::from(k)), shift);
                let k_over_tot_k = dd::div_norm(k_s, dd::add(tot_s, k_s));
                let q_next = dd::mul(
                    k_over_tot_k,
                    dd::add(dd::mul(c1, q_curr), dd::mul(c2, q_prev)),
                );
                // For even m = k+1, the exact finite geometric expansion has remainder
                // E[((mu-U)/(d+mu))^m / (d+U)] in [0, q_m/d]. Do not stop at an
                // odd moment, which vanishes by symmetry when g equals b.
                if k % 2 == 1 && q_next.hi > 0.0 && acc.hi.is_finite() && acc.hi > 0.0 {
                    let ln_integral = dd::sub(dd::ln(acc), dd::ln(rm));
                    let ln_err = q_next.hi.ln() - ln_d.hi;
                    if ln_integral.hi.is_finite() && ln_err - ln_integral.hi < -50.0 {
                        return Ok((ln_integral, ln_err));
                    }
                }
                acc = dd::add(acc, q_next);
                q_prev = q_curr;
                q_curr = q_next;
            }
        }
    }

    // Unique mode u* in (0, 1) of u^gamma * (1 - u)^b / (d + u), solving A u^2 + B u - C = 0.
    let qa = tot.hi - 1.0;
    let qb = 1.0 - g.hi + tot.hi * d;
    let qc = g.hi * d;
    let disc = qb.hypot(2.0 * qa.sqrt() * qc.sqrt());
    let u_star_f = if qb >= 0.0 {
        2.0 * qc / (qb + disc)
    } else {
        (-qb + disc) / (2.0 * qa)
    };
    let bd = b.hi * (1.0 + d);
    let v_star_f = bd / (bd + qc + qa * u_star_f);
    if !(u_star_f > 0.0 && u_star_f < 1.0 && v_star_f > 0.0 && v_star_f <= 1.0) {
        return Err(crate::Error::out_of_range(
            "Non-finite discounted BG/BB forecast.",
        ));
    }
    let (u_star, v_star) = if u_star_f <= 0.5 {
        let u = Dd::from_f64(u_star_f);
        (u, dd::sub(dd::ONE, u))
    } else {
        let v = Dd::from_f64(v_star_f);
        (dd::sub(dd::ONE, v), v)
    };
    let log_u_star = if u_star.hi > 0.5 {
        dd::ln_1p(dd::neg(v_star))
    } else {
        dd::ln(u_star)
    };
    let log_v_star = if v_star.hi > 0.5 {
        dd::ln_1p(dd::neg(u_star))
    } else {
        dd::ln(v_star)
    };
    let s_star = dd::sub(log_u_star, log_v_star);
    let denom_star = dd::add(d_dd, u_star);
    let log_denom_star = dd::ln(denom_star);

    // Cancellation-free ln(g(s*)) - ln B(gamma, b) in double-double precision.
    let ln_peak_minus_b = if g.hi >= 24.0 && b.hi >= 24.0 {
        let p0 = dd::div_norm(g, tot);
        let q0 = dd::div_norm(b, tot);
        let du = if u_star.hi <= 0.5 {
            dd::sub(u_star, p0)
        } else {
            dd::sub(q0, v_star)
        };
        let ln1 = ln1pm_dd(dd::div_norm(du, p0));
        let ln2 = ln1pm_dd(dd::div_norm(dd::neg(du), q0));
        let gq0 = dd::mul(g, q0);
        let pref = dd::mul_pow2_dd(dd::ln_norm_ratio(gq0, dd::TAU), -1);
        let ds = if g.hi >= b.hi {
            dd::add(dd::delta_s(g, b), dd::stirling_sum(b))
        } else {
            dd::add(dd::delta_s(b, g), dd::stirling_sum(g))
        };
        dd::sub(
            dd::sub(
                dd::add(dd::add(dd::mul(g, ln1), dd::mul(b, ln2)), pref),
                log_denom_star,
            ),
            ds,
        )
    } else {
        dd::sub(
            dd::sub(
                dd::add(dd::mul(g, log_u_star), dd::mul(b, log_v_star)),
                log_denom_star,
            ),
            dd::log_beta(g, b),
        )
    };
    if !ln_peak_minus_b.hi.is_finite() {
        return Err(crate::Error::out_of_range(
            "Non-finite discounted BG/BB forecast.",
        ));
    }

    let ln_g_diff_f64 = |s: f64| -> f64 {
        let delta = s - s_star.hi;
        if delta.abs() <= 0.5 {
            let ex = delta.exp_m1();
            let w = u_star.hi * ex;
            let lin = (u_star.hi * v_star.hi / (d + u_star.hi)) * delta;
            let du = u_star.hi * v_star.hi * ex / (1.0 + w);
            let d_denom = (du / (d + u_star.hi)).ln_1p();
            -tot.hi * (ln1pm_f64(w) + u_star.hi * expm1m_f64(delta)) + (lin - d_denom)
        } else {
            let (ln_u, ln_1mu) = if s >= 0.0 {
                let tail = (-s).exp().ln_1p();
                (-tail, -s - tail)
            } else {
                let tail = s.exp().ln_1p();
                (s - tail, -tail)
            };
            let ln_denom = super::ln_sum(ln_d.hi, ln_u);
            g.hi * (ln_u - log_u_star.hi) + b.hi * (ln_1mu - log_v_star.hi)
                - (ln_denom - log_denom_star.hi)
        }
    };

    let ln_g_diff = |s: Dd| -> Dd {
        let delta = dd::sub(s, s_star);
        if delta.hi.abs() <= 0.25 {
            let em = expm1m_dd(delta);
            let ex = dd::add(delta, em);
            let w = dd::mul(u_star, ex);
            let uv = dd::mul(u_star, v_star);
            let lin = dd::mul(dd::div_norm(uv, denom_star), delta);
            let du = dd::div_norm(dd::mul(uv, ex), dd::add_f64(w, 1.0));
            let d_denom = dd::ln_1p(dd::div_norm(du, denom_star));
            dd::add(
                dd::neg(dd::mul(tot, dd::add(ln1pm_dd(w), dd::mul(u_star, em)))),
                dd::sub(lin, d_denom),
            )
        } else {
            let (ln_u, ln_1mu, ln_denom) = if s.hi >= 0.0 {
                let es = if s.hi > 80.0 {
                    dd::ZERO
                } else {
                    dd::exp(dd::neg(s))
                };
                let tail = dd::ln_1p(es);
                let u_dd = dd::div_norm(dd::ONE, dd::add_f64(es, 1.0));
                (
                    dd::neg(tail),
                    dd::sub(dd::neg(s), tail),
                    dd::ln(dd::add(d_dd, u_dd)),
                )
            } else if s.hi < -650.0 {
                (s, dd::ZERO, ln_d)
            } else {
                let es = dd::exp(s);
                let tail = dd::ln_1p(es);
                let u_dd = dd::div_norm(es, dd::add_f64(es, 1.0));
                let lnd = if u_dd.hi < 1e-35 * d {
                    ln_d
                } else {
                    dd::ln(dd::add(d_dd, u_dd))
                };
                (dd::sub(s, tail), dd::neg(tail), lnd)
            };
            dd::sub(
                dd::add(
                    dd::mul(g, dd::sub(ln_u, log_u_star)),
                    dd::mul(b, dd::sub(ln_1mu, log_v_star)),
                ),
                dd::sub(ln_denom, log_denom_star),
            )
        }
    };

    // Define f64 split point s0 first, then compute u0 = sigmoid(s0) in Dd so [0, u0] and
    // [s0, s_hi] share the exact boundary without discretization gap or overlap.
    let u_scale = d.min(1.0 / (b.hi + 1.0)).min(1.0);
    let u0_approx = (0.5 * u_star.hi).min(1e-4 * u_scale);
    if !(u0_approx > 0.0 && u0_approx < 1.0) {
        return Err(crate::Error::out_of_range(
            "Non-finite discounted BG/BB forecast.",
        ));
    }
    let s0 = if u0_approx > 0.5 {
        -((-u0_approx).ln_1p() - u0_approx.ln())
    } else {
        u0_approx.ln() - (-u0_approx).ln_1p()
    };
    let s0_dd = Dd::from_f64(s0);

    // Compute analytic 8-term Taylor left tail on [0, u0].
    let (u0_m, u0_e) = if s0 >= -650.0 {
        let exp_s0 = dd::exp(s0_dd);
        dd::normalize_pow2(dd::div(exp_s0, dd::add_f64(exp_s0, 1.0)))
    } else {
        dd::exp_scaled(s0_dd)
    };
    let u0_dd = dd::mul_pow2_dd(u0_m, u0_e);
    let ln_u0 = if s0 >= -650.0 {
        dd::sub(s0_dd, dd::ln_1p(dd::exp(s0_dd)))
    } else {
        s0_dd
    };
    let r_dd = dd::div_norm(u0_dd, d_dd);
    let bm1 = dd::sub_f64(b, 1.0);
    let mut a_scaled = [dd::ZERO; 8];
    a_scaled[0] = dd::ONE;
    for k in 1..8 {
        let km1 = f64::from((k - 1) as u32);
        let kf = f64::from(k as u32);
        let num = dd::mul(dd::neg(dd::sub_f64(bm1, km1)), u0_dd);
        a_scaled[k] = dd::div_norm(dd::mul(a_scaled[k - 1], num), Dd::from_f64(kf));
    }
    let mut tail_series = dd::ZERO;
    for m in 0..8 {
        let mut cm_scaled = dd::ZERO;
        let mut r_pow = dd::ONE;
        for j in 0..=m {
            let coeff = if j % 2 == 0 {
                dd::mul(a_scaled[m - j], r_pow)
            } else {
                dd::neg(dd::mul(a_scaled[m - j], r_pow))
            };
            cm_scaled = dd::add(cm_scaled, coeff);
            r_pow = dd::mul(r_pow, r_dd);
        }
        tail_series = dd::add(
            tail_series,
            dd::div_norm(cm_scaled, dd::add_f64(g, f64::from(m as u32))),
        );
    }

    // Tail prefactor relative to peak: u0^gamma / (d * g(s*)).
    let ln_tail_pref = dd::sub(
        dd::sub(
            dd::mul(g, dd::sub(ln_u0, log_u_star)),
            dd::mul(b, log_v_star),
        ),
        dd::sub(ln_d, log_denom_star),
    );
    let mut tail_scaled = if ln_tail_pref.hi < -700.0 {
        dd::ZERO
    } else {
        let pref = dd::exp(ln_tail_pref);
        if !pref.hi.is_finite() {
            return Err(crate::Error::out_of_range(
                "Non-finite discounted BG/BB forecast.",
            ));
        }
        dd::mul(pref, tail_series)
    };

    let sigma = 1.0 / (tot.hi * u_star.hi * v_star.hi).max(1.0).sqrt();

    // Tighten left bound only when both the boundary density and the full left tail are negligible.
    let mut s_lo = s0;
    if ln_g_diff_f64(s0) < -62.0
        && ln_g_diff(s0_dd).hi < -60.0
        && tail_scaled.hi < 1e-24 * sigma.min(1.0)
    {
        let (mut lo, mut hi) = (s0, s_star.hi);
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if ln_g_diff_f64(mid) < -62.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if ln_g_diff(Dd::from_f64(lo)).hi < -60.0 {
            s_lo = lo;
            tail_scaled = dd::ZERO;
        }
    }

    // Locate right bound where density drops below exp(-60) of the peak.
    let mut step = sigma.max(1e-4);
    let mut s_hi = s_star.hi + step;
    while ln_g_diff_f64(s_hi) > -62.0 && step < 1e6 {
        step *= 2.0;
        s_hi = s_star.hi + step;
    }
    let (mut lo, mut hi) = (s_star.hi, s_hi);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if ln_g_diff_f64(mid) < -62.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    s_hi = hi;

    let f = |s: Dd| -> Dd {
        if tot.hi <= 1e9 {
            let va = ln_g_diff_f64(s.hi);
            if va < -80.0 {
                return dd::ZERO;
            }
            if va < -42.0 {
                return Dd::from_f64(va.exp());
            }
        }
        let v = ln_g_diff(s);
        if v.hi < -740.0 { dd::ZERO } else { dd::exp(v) }
    };

    let gk15 = |a: f64, b_end: f64| -> (Dd, f64) {
        let a_dd = Dd::from_f64(a);
        let b_dd = Dd::from_f64(b_end);
        let c = dd::mul_pow2_dd(dd::add(a_dd, b_dd), -1);
        let h = dd::mul_pow2_dd(dd::sub(b_dd, a_dd), -1);
        let f0 = f(c);
        let mut ik = dd::mul(WK_DD[0], f0);
        let mut ig = dd::mul(WG_DD[0], f0);
        for i in 1..8 {
            let dx = dd::mul(h, XG_DD[i]);
            let fs = dd::add(f(dd::sub(c, dx)), f(dd::add(c, dx)));
            ik = dd::add(ik, dd::mul(WK_DD[i], fs));
            if i % 2 == 0 {
                ig = dd::add(ig, dd::mul(WG_DD[i / 2], fs));
            }
        }
        let val = dd::mul(ik, h);
        let err = dd::mul(dd::sub(ik, ig), h).hi.abs();
        (val, err)
    };

    // Seed breakpoints at s_lo, s_star, the bend s_d = logit(d), and s_hi.
    let mut pts = Vec::with_capacity(4);
    pts.push(s_lo);
    if s_lo < s_star.hi && s_star.hi < s_hi {
        pts.push(s_star.hi);
    }
    if d < 1.0 {
        let s_d = d.ln() - (-d).ln_1p();
        if s_lo < s_d && s_d < s_hi {
            pts.push(s_d);
        }
    }
    pts.push(s_hi);
    pts.sort_by(f64::total_cmp);

    let mut heap = BinaryHeap::new();
    let mut total = tail_scaled;
    let mut total_err = 0.0;
    for w in pts.windows(2) {
        let (a, b_end) = (w[0], w[1]);
        if b_end > a {
            let (val, err) = gk15(a, b_end);
            total = dd::add(total, val);
            total_err += err;
            heap.push(Panel {
                err,
                a,
                b: b_end,
                val,
            });
        }
    }

    let mut splits = 0usize;
    while let Some(panel) = heap.pop() {
        if total_err <= INTEGRAL_REL_TOL * total.hi || splits >= MAX_SPLITS {
            break;
        }
        if panel.b - panel.a <= 1e-13 * (1.0 + panel.a.abs() + panel.b.abs()) {
            break;
        }
        let mid = 0.5 * (panel.a + panel.b);
        let (v1, e1) = gk15(panel.a, mid);
        let (v2, e2) = gk15(mid, panel.b);
        total = dd::add(total, dd::sub(dd::add(v1, v2), panel.val));
        total_err += (e1 + e2) - panel.err;
        heap.push(Panel {
            err: e1,
            a: panel.a,
            b: mid,
            val: v1,
        });
        heap.push(Panel {
            err: e2,
            a: mid,
            b: panel.b,
            val: v2,
        });
        splits += 1;
    }

    if !total.hi.is_finite() || !total_err.is_finite() || total.hi <= 0.0 {
        return Err(crate::Error::out_of_range(
            "Non-finite discounted BG/BB forecast.",
        ));
    }
    if total_err > MAX_ACCEPTED_REL_ERR * total.hi {
        return Err(crate::Error::precision(
            "BG/BB discounted integral could not reach target binary64 precision.",
        ));
    }
    let ln_integral = dd::add(ln_peak_minus_b, dd::ln(total));
    if !ln_integral.hi.is_finite() {
        return Err(crate::Error::out_of_range(
            "Non-finite discounted BG/BB forecast.",
        ));
    }
    let ln_err = if total_err > 0.0 {
        ln_peak_minus_b.hi + total_err.ln()
    } else {
        f64::NEG_INFINITY
    };
    Ok((ln_integral, ln_err))
}

/// Evaluate `z * 2F1(1, b; b + gamma; z)` for `z = 1 / (1 + rate_per_period)` via the Euler Beta
/// integral, returning `(ln_integral, ln_err)` so callers combine with leading log factors in log
/// space before exponentiating (avoiding premature subnormal or zero underflow when `gamma` is
/// tiny).
pub(crate) fn beta_integral(
    gamma: f64,
    b: f64,
    rate_per_period: f64,
) -> Result<(f64, f64), crate::Error> {
    let (ln_val, ln_err) = beta_integral_dd(Dd::from_f64(gamma), Dd::from_f64(b), rate_per_period)?;
    Ok((ln_val.hi, ln_err))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beta_integral_extreme_shapes_match_160_digit_reference_to_1e_13() {
        // 160-digit exact value of z * 2F1(1, 1e6 + 7; 1e6 + 7 + 1e-6; 1 / (1 + 1e-7)):
        let (ln_val, ln_err) =
            beta_integral_dd(Dd::from_f64(1e-6), Dd::from_f64(1e6 + 7.0), 1e-7).unwrap();
        let val = dd::exp(ln_val).hi;
        let err = ln_err.exp();
        let want = 9.999_979_853_651_514e6;
        let rel = (val - want).abs() / want;
        assert!(rel < 1e-15, "got {val:.16e}, want {want:.16e}, rel {rel:e}");
        assert!(err <= 2e-14 * val);
    }

    #[test]
    fn concentrated_huge_shapes_avoid_quadrature_breakdown() {
        // g = 1.698e26, b = 3.495e39, d = 3.943e-5: sigma ~ 7.7e-14 < binary64 panel floor.
        let (ln_val, ln_err) =
            beta_integral_dd(Dd::from_f64(1.698e26), Dd::from_f64(3.495e39), 3.943e-5).unwrap();
        let val = dd::exp(ln_val).hi;
        let want = 1.0 / (3.943e-5 + 1.698e26 / 3.495e39);
        assert!(
            ((val - want) / want).abs() < 1e-15,
            "got={val:.17e} want={want:.17e}"
        );
        // The mean shortcut returns a finite estimate of the omitted correction.
        assert!(ln_err.is_finite() && ln_err < ln_val.hi - 42.0);

        // Near f64::MAX sum overflow: g = 8.9e307, b = 8.9e307, d = 1e-5 => mu = 0.5, E[1/(d+U)] = 1/(0.5 + 1e-5).
        let (ln_max, _) =
            beta_integral_dd(Dd::from_f64(8.9e307), Dd::from_f64(8.9e307), 1e-5).unwrap();
        let val_max = dd::exp(ln_max).hi;
        let want_max = 1.0 / (0.5 + 1e-5);
        assert!(
            ((val_max - want_max) / want_max).abs() < 1e-15,
            "got={val_max:.17e} want={want_max:.17e}"
        );
    }
}
