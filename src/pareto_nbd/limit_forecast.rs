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

//! Checked forecasts (`predict` and `discounted_expected_purchases`) for the five Pareto/NBD
//! [`LimitModel`] variants.

use super::derivatives::{effective_upper_bound, integrate_scalar};
use super::limits::LimitModel;
use super::{Error, History, Prediction, error, finite};

fn logistic_from_log_diff(log_alive: f64, log_dead: f64) -> f64 {
    let diff = log_dead - log_alive;
    let odds = diff.exp();
    if odds.is_infinite() {
        // The odds can overflow while their reciprocal is representable.
        // At that scale adding one to the odds has no effect on the result.
        (-diff).exp()
    } else {
        1.0 / (1.0 + odds)
    }
}

fn p_active_common_purchase(lam: f64, s: f64, b: f64, h: History) -> Result<f64, Error> {
    let (tx, t) = (h.last_repeat_age, h.observed_age);
    if t == tx {
        return Ok(1.0);
    }
    let bt = b + tx;
    let (anchor, scale, half_bt) = if bt.is_finite() {
        let anchor = s.ln() - bt.ln();
        let scale = (1.0 / lam).min(bt / (s + 1.0));
        (anchor, scale, 0.0)
    } else {
        let half = 0.5 * b + 0.5 * tx;
        let log_bt = half.ln() + std::f64::consts::LN_2;
        let anchor = s.ln() - log_bt;
        let bt_scale = half / (0.5 * (s + 1.0));
        let bt_scale = if bt_scale.is_finite() { bt_scale } else { half };
        let scale = (1.0 / lam).min(bt_scale);
        (anchor, scale, half)
    };
    if !scale.is_finite() || scale <= 0.0 {
        return Err(crate::Error::precision(
            "Pareto/NBD limit forecast quadrature scale is not finite",
        ));
    }
    let end = ((t - tx) / scale).ln_1p();
    if !end.is_finite() || end <= 0.0 || end > 700.0 {
        return Err(crate::Error::precision(
            "Pareto/NBD limit forecast quadrature range exceeded",
        ));
    }
    // Cancel the common likelihood at tx before forming either log.
    // The density of dropout has one more inverse power than survival.
    let log_ratio = |du: f64| {
        if bt.is_finite() {
            (du / bt).ln_1p()
        } else {
            ((0.5 * du) / half_bt).ln_1p()
        }
    };
    let dt = t - tx;
    let alive = -lam * dt - s * log_ratio(dt);
    let arg_fn = |w: f64| {
        let du = scale * w.exp_m1();
        w - lam * du - (s + 1.0) * log_ratio(du)
    };
    let w_eff = effective_upper_bound(end, arg_fn);
    let integrand = |w: f64| {
        let arg = arg_fn(w);
        if arg < -745.0 { 0.0 } else { arg.exp() }
    };
    let parts = (w_eff.ceil() as usize).clamp(1, 64);
    let mut raw = 0.0;
    for k in 0..parts {
        let lo = w_eff * (k as f64) / (parts as f64);
        let hi = w_eff * ((k + 1) as f64) / (parts as f64);
        raw += integrate_scalar(&integrand, lo, hi, 0).ok_or_else(|| {
            crate::Error::precision("Pareto/NBD limit forecast integral did not converge")
        })?;
    }
    if !raw.is_finite() || raw <= 0.0 {
        return Err(crate::Error::precision(
            "Pareto/NBD limit forecast integral is not positive and finite",
        ));
    }
    let dead = anchor + scale.ln() + raw.ln();
    Ok(logistic_from_log_diff(alive, dead))
}

fn p_active_common_dropout(r: f64, a: f64, mu: f64, h: History) -> Result<f64, Error> {
    let (tx, t) = (h.last_repeat_age, h.observed_age);
    if t == tx {
        return Ok(1.0);
    }
    let x = f64::from(h.repeat_purchases);
    let at = a + tx;
    let (scale, half_at) = if at.is_finite() {
        ((at / (r + x).max(1.0)).min(1.0 / mu), 0.0)
    } else {
        let half = 0.5 * a + 0.5 * tx;
        let at_scale = half / (0.5 * (r + x).max(1.0));
        let at_scale = if at_scale.is_finite() { at_scale } else { half };
        (at_scale.min(1.0 / mu), half)
    };
    if !scale.is_finite() || scale <= 0.0 {
        return Err(crate::Error::precision(
            "Pareto/NBD limit forecast quadrature scale is not finite",
        ));
    }
    let end = ((t - tx) / scale).ln_1p();
    if !end.is_finite() || end <= 0.0 || end > 700.0 {
        return Err(crate::Error::precision(
            "Pareto/NBD limit forecast quadrature range exceeded",
        ));
    }
    // Measure both paths from the last purchase. Subtracting two log
    // densities loses the entire short interval when mu * tx is large.
    // The common factor at tx cancels in the odds. For the purchase
    // process the remaining ratio is (1 + du / (a + tx))^(-(r+x)).
    let log_survival = |du: f64| {
        let ratio = if at.is_finite() {
            du / at
        } else {
            (0.5 * du) / half_at
        };
        -(r + x) * ratio.ln_1p() - mu * du
    };
    let alive = log_survival(t - tx);
    let arg_fn = |w: f64| w + log_survival(scale * w.exp_m1());
    let w_eff = effective_upper_bound(end, arg_fn);
    let integrand = |w: f64| {
        let arg = arg_fn(w);
        if arg < -745.0 { 0.0 } else { arg.exp() }
    };
    let parts = (w_eff.ceil() as usize).clamp(1, 64);
    let mut raw = 0.0;
    for k in 0..parts {
        let lo = w_eff * (k as f64) / (parts as f64);
        let hi = w_eff * ((k + 1) as f64) / (parts as f64);
        raw += integrate_scalar(&integrand, lo, hi, 0).ok_or_else(|| {
            crate::Error::precision("Pareto/NBD limit forecast integral did not converge")
        })?;
    }
    if !raw.is_finite() || raw <= 0.0 {
        return Err(crate::Error::precision(
            "Pareto/NBD limit forecast integral is not positive and finite",
        ));
    }
    let dead = mu.ln() + scale.ln() + raw.ln();
    Ok(logistic_from_log_diff(alive, dead))
}

fn p_active_poisson_exp(lam: f64, mu: f64, h: History) -> f64 {
    let dt = h.observed_age - h.last_repeat_age;
    if dt == 0.0 {
        return 1.0;
    }
    let rate = lam + mu;
    let (mu_over_rate, arg) = if rate.is_finite() {
        (mu / rate, rate * dt)
    } else {
        let half_rate = 0.5 * lam + 0.5 * mu;
        ((0.5 * mu) / half_rate, half_rate * (2.0 * dt))
    };
    if arg <= 700.0 {
        // P(active) = 1 / (1 + (mu / (lam + mu)) * (exp((lam + mu) * dt) - 1)).
        let ratio = mu_over_rate * arg.exp_m1();
        (1.0 / (1.0 + ratio)).clamp(0.0, 1.0)
    } else {
        // For arg > 700, exp(arg) - 1 == exp(arg) to binary64 precision; work in log space so
        // tiny mu does not lose accuracy when exp(arg) would overflow.
        let log_ratio = mu_over_rate.ln() + arg;
        logistic_from_log_diff(0.0, log_ratio)
    }
}

/// Evaluate `int_0^h (1 + tau / b_t)^(-s) dtau` accurately for all `s > 0`, including `s -> 1`.
fn gamma_exp_survival_integral(s: f64, b_t: f64, horizon: f64) -> Result<f64, Error> {
    if horizon == 0.0 {
        return Ok(0.0);
    }
    let relative_horizon = horizon / b_t;
    if b_t.is_finite() && relative_horizon < f64::MIN_POSITIVE {
        // (1 + u/b_t)^(-s) lies between 1 - s*h/b_t and 1 throughout
        // the interval. Fitted s is at most exp(14), so the correction
        // is smaller than one rounding even if h/b_t rounded to zero.
        return Ok(horizon);
    }
    let l = relative_horizon.ln_1p();
    let val = if (s - 1.0).abs() < 1e-8 {
        // Taylor expansion of b_t * (1 - exp((1 - s) * l)) / (s - 1) around s = 1:
        // = b_t * l * (1 + u/2 + u^2/6 + u^3/24) where u = (1 - s) * l.
        let u = (1.0 - s) * l;
        b_t * l * (1.0 + u * (0.5 + u * (1.0 / 6.0 + u / 24.0)))
    } else {
        b_t * (-((1.0 - s) * l).exp_m1()) / (s - 1.0)
    };
    finite(val)
}

/// Evaluate `int_0^inf exp(-delta * tau) * (1 + tau / b_t)^(-s) dtau`
/// `= b_t * exp(delta * b_t) * E_s(delta * b_t)` via the crate's certified scaled exponential
/// integral ([`crate::exponential_integral::evaluate`]).
fn gamma_exp_discounted_integral(s: f64, b_t: f64, delta: f64) -> Result<f64, Error> {
    let z = finite(delta * b_t)?;
    let scaled = crate::exponential_integral::evaluate(s, z)?;
    finite(b_t * scaled.value)
}

// Return a rate and its final multiplier. When the denominator overflows,
// reduce both terms by an exact power of two. Apply that factor only after
// the horizon or discount so the intermediate rate keeps its significant bits.
fn posterior_rate(shape: f64, alpha: f64, age: f64) -> (f64, f64) {
    let sum = alpha + age;
    if sum.is_finite() {
        (shape / sum, 1.0)
    } else {
        let scale = 2_f64.powi(-64);
        (shape / (alpha * scale + age * scale), scale)
    }
}

fn discounted_rate(rate: f64, dropout: f64, discount: f64) -> f64 {
    let sum = dropout + discount;
    if sum.is_finite() {
        rate / sum
    } else {
        (rate * 0.5) / (dropout * 0.5 + discount * 0.5)
    }
}

// Fader and Hardie (2005), cited in the module, give the conditional purchase
// rate. For a common dropout rate, purchases accrue at that mean rate until dropout.
// Integrating the exponential survival probability gives (1 - exp(-mu*h)) / mu.
// Keep the original operation order unless a tiny intermediate loses precision.
fn common_dropout_mean(rate: f64, mu: f64, horizon: f64) -> Result<f64, Error> {
    let exposure = mu * horizon;
    let loss = -(-exposure).exp_m1();
    let numerator = rate * loss;
    if exposure < f64::MIN_POSITIVE {
        // The relative error of replacing the integral by h is at most mu*h.
        finite(rate * horizon)
    } else if numerator < f64::MIN_POSITIVE {
        finite(rate * (loss / mu))
    } else {
        finite(numerator / mu)
    }
}

/// Checked prediction (`probability_active`, `expected_purchases`) under a Pareto/NBD [`LimitModel`].
pub(crate) fn predict(model: LimitModel, h: History, horizon: f64) -> Result<Prediction, Error> {
    h.validate()?;
    if !horizon.is_finite() || horizon < 0.0 {
        return Err(error("horizon must be finite and nonnegative"));
    }
    if !model.is_finite_valid() {
        return Err(error("limit model parameters must be finite and positive"));
    }
    let x = f64::from(h.repeat_purchases);
    let t = h.observed_age;

    match model {
        LimitModel::NoDropout { r, alpha } => {
            let (rate, scale) = posterior_rate(r + x, alpha, t);
            let expected = finite(rate * horizon * scale)?;
            Ok(Prediction {
                probability_active: 1.0,
                expected_if_active: expected,
                expected_purchases: expected,
            })
        }
        LimitModel::CommonPurchaseAndNoDropout { purchase_rate } => {
            let expected = finite(purchase_rate * horizon)?;
            Ok(Prediction {
                probability_active: 1.0,
                expected_if_active: expected,
                expected_purchases: expected,
            })
        }
        LimitModel::CommonPurchaseAndCommonDropout {
            purchase_rate,
            dropout_rate,
        } => {
            let p_active = p_active_poisson_exp(purchase_rate, dropout_rate, h);
            let active_exp = common_dropout_mean(purchase_rate, dropout_rate, horizon)?;
            Ok(Prediction {
                probability_active: p_active,
                expected_if_active: active_exp,
                expected_purchases: finite(p_active * active_exp)?,
            })
        }
        LimitModel::CommonPurchaseRate {
            purchase_rate,
            s,
            beta,
        } => {
            let p_active = p_active_common_purchase(purchase_rate, s, beta, h)?;
            let b_t = beta + t;
            let active_exp = if b_t.is_finite() {
                let surv_int = gamma_exp_survival_integral(s, b_t, horizon)?;
                finite(purchase_rate * surv_int)?
            } else if 0.5 * horizon < f64::MIN_POSITIVE {
                finite(purchase_rate * horizon)?
            } else {
                let half_bt = 0.5 * beta + 0.5 * t;
                let surv_half = gamma_exp_survival_integral(s, half_bt, 0.5 * horizon)?;
                finite(2.0 * (purchase_rate * surv_half))?
            };
            Ok(Prediction {
                probability_active: p_active,
                expected_if_active: active_exp,
                expected_purchases: finite(p_active * active_exp)?,
            })
        }
        LimitModel::CommonDropout {
            r,
            alpha,
            dropout_rate,
        } => {
            let p_active = p_active_common_dropout(r, alpha, dropout_rate, h)?;
            let (post_rate, scale) = posterior_rate(r + x, alpha, t);
            let active_exp = common_dropout_mean(post_rate, dropout_rate, horizon)? * scale;
            Ok(Prediction {
                probability_active: p_active,
                expected_if_active: active_exp,
                expected_purchases: finite(p_active * active_exp)?,
            })
        }
    }
}

/// Checked continuous-time discounted expected purchases under a Pareto/NBD [`LimitModel`].
pub(crate) fn discounted_expected_purchases(
    model: LimitModel,
    h: History,
    continuous_rate: f64,
) -> Result<f64, Error> {
    h.validate()?;
    if !continuous_rate.is_finite() || continuous_rate <= 0.0 {
        return Err(error("discount rate must be finite and positive"));
    }
    if !model.is_finite_valid() {
        return Err(error("limit model parameters must be finite and positive"));
    }
    let x = f64::from(h.repeat_purchases);
    let t = h.observed_age;

    match model {
        LimitModel::NoDropout { r, alpha } => {
            let (rate, scale) = posterior_rate(r + x, alpha, t);
            finite(rate / continuous_rate * scale)
        }
        LimitModel::CommonPurchaseAndNoDropout { purchase_rate } => {
            finite(purchase_rate / continuous_rate)
        }
        LimitModel::CommonPurchaseAndCommonDropout {
            purchase_rate,
            dropout_rate,
        } => {
            let p_active = p_active_poisson_exp(purchase_rate, dropout_rate, h);
            finite(discounted_rate(
                p_active * purchase_rate,
                dropout_rate,
                continuous_rate,
            ))
        }
        LimitModel::CommonPurchaseRate {
            purchase_rate,
            s,
            beta,
        } => {
            let p_active = p_active_common_purchase(purchase_rate, s, beta, h)?;
            let b_t = beta + t;
            if b_t.is_finite() {
                let disc_int = gamma_exp_discounted_integral(s, b_t, continuous_rate)?;
                finite(p_active * purchase_rate * disc_int)
            } else {
                let half_bt = 0.5 * beta + 0.5 * t;
                let z = finite(2.0 * (continuous_rate * half_bt))?;
                let scaled = crate::exponential_integral::evaluate(s, z)?;
                finite(p_active * (2.0 * (purchase_rate * half_bt)) * scaled.value)
            }
        }
        LimitModel::CommonDropout {
            r,
            alpha,
            dropout_rate,
        } => {
            let p_active = p_active_common_dropout(r, alpha, dropout_rate, h)?;
            let (post_rate, scale) = posterior_rate(r + x, alpha, t);
            finite(discounted_rate(p_active * post_rate, dropout_rate, continuous_rate) * scale)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_repeat_count_keeps_activity_across_the_sum_overflow() {
        let x = u32::MAX;
        let a = 2_f64.powi(1023);
        let lo = f64::MAX - a;
        let hi = lo.next_up();
        assert!((a + lo).is_finite() && (a + hi).is_infinite());
        let mu = f64::from(x) / f64::MAX;
        let tx = lo - f64::MAX / f64::from(x);
        for t in [lo, hi] {
            let huge = History::new(x, tx, t);
            let scaled = History::new(x, tx / a, t / a);
            let expected = p_active_common_dropout(0.5, 1., mu * a, scaled).unwrap();
            let actual = p_active_common_dropout(0.5, a, mu, huge).unwrap();
            assert!((0.1..0.9).contains(&expected));
            assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
        }
    }

    #[test]
    fn overflowing_time_and_reciprocal_rate_keep_activity_on_rescaling() {
        let huge = History::new(1, 1e308, 1.5e308);
        let unit = History::new(1, 1., 1.5);
        // Both candidate quadrature scales overflow in the large unit.
        let purchase = p_active_common_purchase(1e-309, 0.01, 1.2e308, huge).unwrap();
        let dropout = p_active_common_dropout(0.01, 1.2e308, 1e-309, huge).unwrap();
        let ordinary_purchase = p_active_common_purchase(0.1, 0.01, 1.2, unit).unwrap();
        let ordinary_dropout = p_active_common_dropout(0.01, 1.2, 0.1, unit).unwrap();
        assert!((purchase - ordinary_purchase).abs() < 2e-13);
        assert!((dropout - ordinary_dropout).abs() < 2e-13);
    }

    #[test]
    fn gamma_exp_discounted_integral_matches_erfc_closed_form_for_small_delta_bt() {
        // For s = 0.5, int_0^inf exp(-delta * tau) * (1 + tau / b_t)^(-1/2) dtau
        // = sqrt(pi * b_t / delta) * exp(delta * b_t) * erfc(sqrt(delta * b_t)).
        for (b_t, delta) in [(2.0_f64, 0.05 / 365.0), (0.5, 1e-4), (0.1, 1e-6)] {
            let got = gamma_exp_discounted_integral(0.5, b_t, delta).unwrap();
            let z = delta * b_t;
            let expected = (std::f64::consts::PI * b_t / delta).sqrt()
                * z.exp()
                * statrs::function::erf::erfc(z.sqrt());
            let rel = (got - expected).abs() / expected;
            assert!(
                rel < 1e-12,
                "s=0.5 b_t={b_t} delta={delta}: got={got}, expected={expected}, rel={rel:.3e}"
            );
        }
    }

    #[test]
    fn p_active_poisson_exp_avoids_exp_overflow_for_tiny_mu() {
        // arg = (lam + mu) * dt = 720 > ln(f64::MAX) (~709.78), while mu = 1e-300 keeps
        // (mu / (lam + mu)) * exp(720) finite and non-trivial.
        let lam = 1.0_f64;
        let mu = 1e-300_f64;
        let h = History {
            repeat_purchases: 5,
            last_repeat_age: 0.0,
            observed_age: 720.0,
            weight: 1.0,
        };
        let got = p_active_poisson_exp(lam, mu, h);
        let log_ratio = (mu / (lam + mu)).ln() + (lam + mu) * 720.0;
        let expected = 1.0 / (1.0 + log_ratio.exp());
        let rel = (got - expected).abs() / expected;
        assert!(
            expected > 0.0 && rel < 1e-12,
            "got={got}, expected={expected}, rel={rel:.3e}"
        );
    }

    #[test]
    fn p_active_poisson_exp_handles_overflowing_rate_sum() {
        let model = LimitModel::CommonPurchaseAndCommonDropout {
            purchase_rate: 1.2e308,
            dropout_rate: 1.0e308,
        };
        assert!((1.2e308_f64 + 1.0e308_f64).is_infinite());
        let h = History::new(1, 0.0, 1e-308);
        let pred = predict(model, h, 1e-308).unwrap();
        let disc = discounted_expected_purchases(model, h, 1.0e308).unwrap();
        // 500-digit Decimal reference values.
        for (label, got, want) in [
            (
                "p_active",
                pred.probability_active,
                0.215_158_640_144_754_25,
            ),
            (
                "expected_if_active",
                pred.expected_if_active,
                0.758_544_670_594_269_1,
            ),
            (
                "expected_purchases",
                pred.expected_purchases,
                0.163_207_439_814_113_5,
            ),
            ("discounted", disc, 0.129_095_184_086_852_55),
        ] {
            let rel = (got - want).abs() / want;
            assert!(
                rel < 1e-14,
                "{label}: got={got}, want={want}, rel={rel:.3e}"
            );
        }
    }

    #[test]
    fn common_purchase_rate_overflowing_beta_plus_age_matches_200_digit_decimal() {
        let model = LimitModel::CommonPurchaseRate {
            purchase_rate: 1e-308,
            s: 0.5,
            beta: 1e308,
        };
        for (label, tx, want_p, want_e_act, want_e, want_disc) in [
            (
                "b+t overflows only",
                0.5e308,
                0.652_778_436_190_126,
                0.916_079_783_099_616,
                0.597_997_128_237_157_1,
                0.564_909_619_315_856_7,
            ),
            (
                "both b+tx and b+t overflow",
                1.0e308,
                0.865_593_317_916_277_6,
                0.916_079_783_099_616,
                0.792_952_538_929_220_5,
                0.749_078_040_261_756_7,
            ),
        ] {
            let h = History::new(1, tx, 1.5e308);
            let pred = predict(model, h, 1.0e308).unwrap();
            let disc = discounted_expected_purchases(model, h, 1.0e-308).unwrap();
            for (field, got, want) in [
                ("p_active", pred.probability_active, want_p),
                ("expected_if_active", pred.expected_if_active, want_e_act),
                ("expected_purchases", pred.expected_purchases, want_e),
                ("discounted", disc, want_disc),
            ] {
                let rel = (got - want).abs() / want;
                assert!(
                    rel < 1e-12,
                    "{label} {field}: got={got}, want={want}, rel={rel:.3e}"
                );
            }
        }
    }

    #[test]
    fn common_dropout_overflowing_alpha_plus_age_matches_200_digit_decimal() {
        let model = LimitModel::CommonDropout {
            r: 0.5,
            alpha: 1e308,
            dropout_rate: 1e-308,
        };
        for (label, x, tx, want_p, want_e_act, want_e, want_disc) in [
            (
                "x=0, tx=0, a+t overflows",
                0_u32,
                0.0,
                0.181_652_371_817_084_77,
                0.126_424_111_765_711_53,
                0.022_965_239_757_109_714,
                0.018_165_237_181_708_48,
            ),
            (
                "x=1, tx=1e308, both a+tx and a+t overflow",
                1_u32,
                1.0e308,
                0.562_941_123_463_453_8,
                0.379_272_335_297_134_6,
                0.213_507_994_530_776_7,
                0.168_882_337_039_036_16,
            ),
        ] {
            let h = History::new(x, tx, 1.5e308);
            let pred = predict(model, h, 1.0e308).unwrap();
            let disc = discounted_expected_purchases(model, h, 1.0e-308).unwrap();
            for (field, got, want) in [
                ("p_active", pred.probability_active, want_p),
                ("expected_if_active", pred.expected_if_active, want_e_act),
                ("expected_purchases", pred.expected_purchases, want_e),
                ("discounted", disc, want_disc),
            ] {
                let rel = (got - want).abs() / want;
                assert!(
                    rel < 1e-12,
                    "{label} {field}: got={got}, want={want}, rel={rel:.3e}"
                );
            }
        }
    }

    #[test]
    fn gamma_exp_survival_integral_refuses_infinite_b_t() {
        let err = gamma_exp_survival_integral(0.5, f64::INFINITY, f64::MAX).unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::InsufficientPrecision);
    }

    #[test]
    fn common_dropout_mean_keeps_exact_horizon_when_exposure_underflows() {
        let rate = 1.0_f64;
        let mu = 2f64.powi(-900);
        let horizon = 2f64.powi(-200);
        assert_eq!(mu * horizon, 0.0);
        let got = common_dropout_mean(rate, mu, horizon).unwrap();
        assert_eq!(got, rate * horizon);
    }

    #[test]
    fn common_purchase_rate_overflowing_bt_scale_falls_back_to_half() {
        let model = LimitModel::CommonPurchaseRate {
            purchase_rate: 1e-309,
            s: 0.01,
            beta: 1.2e308,
        };
        let h = History::new(1, 1.0e308, 1.5e308);
        let pred = predict(model, h, 1.0e308).unwrap();
        for (field, got, want) in [
            ("p_active", pred.probability_active, 0.997_900_447_752_633_2),
            (
                "expected_if_active",
                pred.expected_if_active,
                0.099_834_378_593_169_08,
            ),
            (
                "expected_purchases",
                pred.expected_purchases,
                0.099_624_771_099_229_33,
            ),
        ] {
            let rel = (got - want).abs() / want;
            assert!(
                rel < 1e-12,
                "{field}: got={got}, want={want}, rel={rel:.3e}"
            );
        }
    }

    #[test]
    fn common_dropout_overflowing_at_scale_falls_back_to_half() {
        let model = LimitModel::CommonDropout {
            r: 0.01,
            alpha: 1.2e308,
            dropout_rate: 1e-309,
        };
        let h = History::new(1, 1.0e308, 1.5e308);
        let pred = predict(model, h, 1.0e300).unwrap();
        for (field, got, want) in [
            ("p_active", pred.probability_active, 0.946_246_409_581_825_5),
            (
                "expected_if_active",
                pred.expected_if_active,
                3.740_740_738_870_37e-9,
            ),
            (
                "expected_purchases",
                pred.expected_purchases,
                3.539_662_493_332_553_4e-9,
            ),
        ] {
            let rel = (got - want).abs() / want;
            assert!(
                rel < 1e-12,
                "{field}: got={got}, want={want}, rel={rel:.3e}"
            );
        }
    }

    #[test]
    fn common_purchase_rate_overflowing_beta_plus_age_keeps_subnormal_horizon() {
        let model = LimitModel::CommonPurchaseRate {
            purchase_rate: 1e308,
            s: 0.5,
            beta: 1.0e308,
        };
        let horizon = 5e-324_f64;
        assert_eq!(0.5 * horizon, 0.0);
        let pred = predict(model, History::new(1, 1.5e308, 1.5e308), horizon).unwrap();
        assert_eq!(pred.probability_active, 1.0);
        let want = 4.940_656_458_412_465_5e-16;
        for (field, got) in [
            ("expected_if_active", pred.expected_if_active),
            ("expected_purchases", pred.expected_purchases),
        ] {
            let rel = (got - want).abs() / want;
            assert!(
                rel < 1e-14,
                "{field}: got={got}, want={want}, rel={rel:.3e}"
            );
        }
    }
}
