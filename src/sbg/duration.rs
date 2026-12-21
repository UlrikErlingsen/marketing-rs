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

//! Duration probabilities and discounted beta-mixture durations. The items are
//! re-exported from [`crate::sbg`], where their documentation renders.

use super::Parameters;
use super::baseline::parameters;
use crate::Error;
fn invalid(message: &'static str) -> Error {
    crate::Error::invalid(message)
}

/// Probability that a customer's duration is exactly `t` periods, counting the
/// initial period, so that `t = 1` means the customer leaves at the first
/// renewal: `P(T = t) = S(t - 1) * alpha / (alpha + beta + t - 1)`.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::duration_probability`](super::Fit::duration_probability), which refuses a fit that did not qualify.
///
/// Derived here from equations (1) and (2) of Fader and Hardie (2010),
/// "Customer-Base Valuation in a Contractual Setting: The Perils of Ignoring
/// Heterogeneity", *Marketing Science* 29(1), 85–93,
/// <https://doi.org/10.1287/mksc.1080.0482>: the survivor function `S(t)` and the
/// retention rate `r(t) = (beta + t - 1) / (alpha + beta + t - 1)` give
/// `P(T = t) = S(t - 1) - S(t) = S(t - 1) * (1 - r(t))`.
///
/// `t` starts at one. The result is refused when it is zero or a subnormal
/// number that cannot be resolved within a relative error of 2e-12, the rule of
/// [`survival`](super::survival). At `t = 1` the answer equals
/// [`mean_churn`](super::mean_churn) up to rounding: on 1,000,000 random
/// parameter pairs over 60 decades (2026-11-12) the two differed in 25,891
/// pairs, by at most 16 units in the last place. When the direct value at
/// `t = 1` is not finite, not positive or above one, the function answers with
/// [`mean_churn`](super::mean_churn) itself, if that is finite, positive and at
/// most one, and refuses otherwise.
///
/// Evaluates in constant time (`O(1)`) for `t > 129` via the closed-form
/// [`survival`](super::survival) evaluation at `t - 1`.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid shapes or period zero, `InsufficientPrecision`
/// for a nonfinite probability or one outside `(0, 1]`, and `BelowNormal` when a
/// positive probability is too small to meet the relative tolerance. Errors from [`super::survival`] propagate.
pub fn duration_probability(p: Parameters, t: u32) -> Result<f64, Error> {
    parameters(p)?;
    if t == 0 {
        return Err(invalid("Duration period starts at one."));
    }
    let denom = super::shifted_shape(p.alpha + p.beta, f64::from(t));
    let value = if t <= super::closed_survival::LOOP_LIMIT + 1 {
        super::survival(p, t - 1)? * p.alpha / denom
    } else {
        super::survival(p, t - 1)? * (p.alpha / denom)
    };
    if !value.is_finite() || value <= 0. || value > 1. {
        if t == 1 {
            let first = super::mean_churn(p)?;
            if first.is_finite() && first > 0. && first <= 1. {
                return Ok(first);
            }
        }
        return Err(crate::Error::precision(
            "Insufficient precision for the sBG duration probability.",
        ));
    }
    if !super::precision::supports_positive(value, super::precision::PROBABILITY_TOLERANCE) {
        return Err(crate::Error::below_normal(
            "Insufficient precision for the sBG duration probability.",
            value,
        ));
    }
    Ok(value)
}

#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
/// A discounted duration with certified numerical precision and omitted-tail bound.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiscountedLifetime {
    /// Discounted number of unit payments under the documented renewal timing.
    pub value: f64,
    /// Retained terms, including the first payment and any final geometric tail
    /// contribution, or zero for a closed form.
    pub series_terms: u32,
    /// Upper bound on the omitted positive tail, at most tolerance times value.
    /// Zero means that a closed form omitted no series terms: the zero-discount
    /// closed form, or a forecast of a limit model by a checked method of
    /// [`Fit`](super::Fit).
    pub remaining_upper_bound: f64,
}
/// Discounted expected lifetime of a customer about to be acquired:
/// `sum over t >= 0 of S(t) / (1 + d)^t`.
/// `rate_per_period` is the discount rate per period, written `d` in the formulas here: a payment
/// one period later counts `1 / (1 + d)` as much.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::discounted_lifetime`](super::Fit::discounted_lifetime), which refuses a fit that did not qualify.
///
/// Timing: case (i) of the technical appendix to Fader and Hardie (2010), the
/// authors' note of November 2008, updated January 2011, not peer reviewed,
/// <https://www.brucehardie.com/notes/020/>. The value stands just before the
/// first payment. The first payment is counted in full and undiscounted, and
/// the payment at period `t` is counted with probability `S(t)` and discounted
/// by `(1 + d)^t`. That appendix states this sum as equation (B2),
/// `2F1(1, beta; alpha + beta; 1 / (1 + d))`, and its value at `d = 0` as
/// `(alpha + beta - 1) / (alpha - 1)`. This crate sums the series instead.
///
/// The discounted expected residual lifetime of a just-acquired customer, the
/// appendix's case (ii), does not count the first payment. Compute it as
/// [`discounted_remaining_lifetime`] at `n = 1` divided by `1 + d`. That value already
/// leaves out the first payment, so do not subtract one from it. Subtracting
/// one from the value of [`discounted_lifetime`], case (i), which counts the
/// first payment in full, gives the same quantity mathematically but loses
/// accuracy when that value is close to one. At `alpha = 2, beta = 3, d = 0`
/// this function returns 4 and case (ii) is 3.
///
/// This is [`discounted_series`] with `None`, relative tolerance `2e-14` and at
/// most 1,000,000 terms. A zero discount requires `alpha > 1`.
///
/// # Errors
///
/// Propagates the errors of [`discounted_series`] with the default tolerance and term cap.
///
/// # Examples
///
/// ```
/// use marketing::sbg::{Parameters, discounted_lifetime};
/// let p = Parameters { alpha: 2., beta: 3. };
/// // At d = 0 the value is the mean lifetime (alpha + beta - 1) / (alpha - 1).
/// assert_eq!(discounted_lifetime(p, 0.)?.value, 4.);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn discounted_lifetime(
    p: Parameters,
    rate_per_period: f64,
) -> Result<DiscountedLifetime, Error> {
    discounted_series(p, rate_per_period, None, 2e-14, 1_000_000)
}
/// Discounted expected residual lifetime of a customer who has renewed `n - 1`
/// times, just before the renewal decision of period `n`:
/// `sum over t >= n of (S(t) / S(n - 1)) / (1 + d)^(t - n)`.
/// `rate_per_period` is the discount rate per period, written `d` in the formulas here: a payment
/// one period later counts `1 / (1 + d)` as much.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::discounted_remaining_lifetime`](super::Fit::discounted_remaining_lifetime), which refuses a fit that did not qualify.
///
/// Timing: case (iii) of the technical appendix to Fader and Hardie (2010),
/// the case of the article itself. The payments already received are not
/// counted. The payment of renewal `n` is counted with its renewal probability
/// and is not discounted; each later payment is discounted by one more factor
/// `1 + d`. Fader and Hardie (2010) state this sum as equation (6), and the
/// appendix as equation (B8): `(beta + n - 1) / (alpha + beta + n - 1) *
/// 2F1(1, beta + n; alpha + beta + n; 1 / (1 + d))`. At `d = 0` it is
/// `(beta + n - 1) / (alpha - 1)`, derived here from (B8) with
/// `2F1(a, b; c; 1) = Gamma(c) Gamma(c - a - b) / (Gamma(c - a) Gamma(c - b))`,
/// which the appendix quotes. This crate sums the series instead.
///
/// The appendix's case (iv), just after the payment of renewal `n`, is this
/// value at renewal `n + 1` divided by `1 + d`. The value just after the
/// first payment, case (ii), is this value at `n = 1` divided by `1 + d`.
///
/// This is [`discounted_series`] with `Some(n)`, relative tolerance `2e-14` and
/// at most 1,000,000 terms. `n` starts at one. A zero discount requires `alpha > 1`.
///
/// # Errors
///
/// Propagates the errors of [`discounted_series`] with the default tolerance and term cap.
///
/// # Examples
///
/// ```
/// use marketing::sbg::{Parameters, discounted_remaining_lifetime};
/// let p = Parameters { alpha: 2., beta: 3. };
/// // At d = 0 and n = 1 the value is beta / (alpha - 1).
/// assert_eq!(discounted_remaining_lifetime(p, 0., 1)?.value, 3.);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn discounted_remaining_lifetime(
    p: Parameters,
    rate_per_period: f64,
    n: u32,
) -> Result<DiscountedLifetime, Error> {
    discounted_series(p, rate_per_period, Some(n), 2e-14, 1_000_000)
}
/// The discounted beta-mixture series behind [`discounted_lifetime`] and
/// [`discounted_remaining_lifetime`], with a chosen tolerance and term cap.
/// `rate_per_period` is the discount rate per period, written `d` in the formulas here: a payment
/// one period later counts `1 / (1 + d)` as much.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::discounted_series`](super::Fit::discounted_series), which refuses a fit that did not qualify.
///
/// `renewal_period = None` gives timing case (i), as in [`discounted_lifetime`];
/// `Some(n)` gives case (iii) before renewal `n`, as in [`discounted_remaining_lifetime`].
/// `d` is the per-period discount rate, finite and nonnegative. An annual rate
/// `r` with `m` periods a year converts to `d = (1 + r)^(1/m) - 1`, as in the
/// appendix. The relative tolerance must be finite and in `(0, 0.001]`, and the
/// term cap in `1..=1_000_000`. A zero discount uses the closed form, checked,
/// and requires `alpha > 1`.
///
/// Each term is the previous one times
/// `(b + k - 1) / (alpha + b + k - 1) / (1 + d)`, with `b = beta` for case (i)
/// and `b = beta + n` for case (iii), summed with compensation. The call returns
/// when a bound on the omitted tail and the rounding of the sum, computed with
/// directed rounding and, when needed, double-word arithmetic, is within the
/// tolerance. For tiny shapes or at the term cap, the final retained term can
/// be the lower geometric bound on the entire tail. Subsequent retention rates
/// increase towards one. Summing at the next retention rate and at one brackets
/// the tail, so only the gap is omitted. [`DiscountedLifetime::remaining_upper_bound`]
/// reports the remaining bound. Insufficient precision, a discount too small to change `1 / (1 + d)`,
/// or a reached term cap returns an error, never a partial sum.
///
/// The work grows as the discount falls, because each term shrinks by a
/// factor of about `1 / (1 + d)` once retention approaches one. The term cap
/// bounds the work of every call: at most 1,000,000 terms, or `max_terms`.
/// Median time per call of [`discounted_lifetime`], measured on 2026-12-08 on a
/// Linux x86_64 server, in release mode (`tests/sbg_duration_work.rs` in the
/// crate's repository):
///
/// | `alpha`, `beta` | `d = 0.1` | `d = 0.01` | `d = 0.001` | near the cap |
/// |---|---|---|---|---|
/// | 0.704, 1.182 | 303 terms, 0.0026 ms | 2,850 terms, 0.056 ms | 28,230 terms, 0.57 ms | `d = 3.0121305183748832e-5`: 934,023 terms, 19 ms |
/// | 2, 7 | 268 terms, 0.0014 ms | 2,349 terms, 0.022 ms | 20,577 terms, 0.41 ms | `d = 1.7910235218841227e-5`: 943,865 terms, 19 ms |
/// | 40, 160 | 125 terms, 0.0012 ms | 226 terms, 0.0021 ms | 271 terms, 0.0024 ms | not reached |
///
/// The "near the cap" column is the smallest discount that answers on the grid
/// of the test, 0.01 multiplied by `2^(-1/8)` again and again, 67 times for the
/// first row and 73 times for the second. The term count depends on every digit
/// of the discount.
///
/// The first row uses the published estimates named in the module documentation
/// ([`crate::sbg`]): the Regular segment's estimates first reported in
/// Fader and Hardie (2007), p. 9 of the May 2006 working paper (page 11 of the PDF file).
///
/// The series skips its certification check while terms remain above a
/// necessary-condition screen, so a call that refuses at the term cap takes
/// about 19 ms for a discount slightly below the "near the cap" column. For
/// `alpha = 40, beta = 160` the double-word evaluator certifies the series in
/// fewer than 1,000 terms down to discounts just above `2^-53` whenever it
/// converges within the term cap (for example `d = 1.195e-16`, 773 terms,
/// 0.0066 ms). At `2^-53`, about `1.11e-16`, and below, `1 + d` and
/// `1 / (1 + d)` round to one and the call refuses for that reason.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid parameters, discount, renewal period, tolerance or
/// term cap. A divergent undiscounted mean gives `NotConvergent`. An unresolvable
/// discount, term or error bound gives `InsufficientPrecision`. Overflow in the
/// running sum gives `OutOfRange`. Exhausting the term cap gives `WorkLimit`.
pub fn discounted_series(
    p: Parameters,
    rate_per_period: f64,
    renewal_period: Option<u32>,
    relative_tolerance: f64,
    max_terms: u32,
) -> Result<DiscountedLifetime, Error> {
    parameters(p)?;
    if !rate_per_period.is_finite() || rate_per_period < 0. {
        return Err(invalid(
            "sBG infinite discounted value needs a nonnegative finite per-period discount.",
        ));
    }
    if !relative_tolerance.is_finite()
        || relative_tolerance <= 0.
        || relative_tolerance > 0.001
        || max_terms == 0
        || max_terms > 1_000_000
    {
        return Err(invalid(
            "Invalid sBG discounted-series tolerance or term cap.",
        ));
    }
    if renewal_period == Some(0) {
        return Err(invalid("Renewal period starts at one."));
    }
    if rate_per_period == 0. {
        if p.alpha <= 1. {
            return Err(crate::Error::not_convergent(
                "Undiscounted sBG lifetime diverges for alpha <= 1; use a positive discount.",
            ));
        }
        let value = renewal_period.map_or(super::lifetime_numerator(p) / (p.alpha - 1.), |n| {
            super::shifted_shape(p.beta, f64::from(n)) / (p.alpha - 1.)
        });
        if !super::precision::supports_positive(value, relative_tolerance)
            || !super::series_precision::closed_form(
                p.alpha,
                p.beta,
                renewal_period,
                value,
                relative_tolerance,
            )
        {
            return Err(crate::Error::precision(
                "Insufficient precision for undiscounted sBG value.",
            ));
        }
        return Ok(DiscountedLifetime {
            value,
            series_terms: 0,
            remaining_upper_bound: 0.,
        });
    }
    let z = 1. / (1. + rate_per_period);
    if z >= 1. {
        return Err(crate::Error::precision(
            "The per-period discount is below floating-point precision.",
        ));
    }
    let (b, initial) = renewal_period.map_or((p.beta, 1.), |n| {
        let b = p.beta + f64::from(n);
        let numerator = super::preserve_or_stable(b - 1., p.beta + f64::from(n - 1));
        let denominator =
            super::preserve_or_stable(p.alpha + b - 1., p.alpha + (p.beta + f64::from(n - 1)));
        (b, numerator / denominator)
    });
    if !initial.is_normal() || initial <= 0. {
        return Err(crate::Error::precision(
            "Insufficient precision for the initial sBG discounted term.",
        ));
    }
    match super::fast_series::evaluate(
        p.alpha,
        p.beta,
        rate_per_period,
        renewal_period,
        relative_tolerance,
        max_terms,
    ) {
        super::fast_series::FastOutcome::Certified(result) => return Ok(result),
        super::fast_series::FastOutcome::WorkLimit => {
            return Err(crate::Error::work_limit(
                "sBG discounted-series precision was not reached within the term cap; no estimate is shown.",
            ));
        }
        super::fast_series::FastOutcome::Fallback => {}
    }
    let mut certificate = super::series_precision::SeriesCertificate::new(
        p.alpha,
        p.beta,
        rate_per_period,
        renewal_period,
    )
    .ok_or_else(|| {
        crate::Error::precision("Insufficient precision to enclose the sBG discounted series.")
    })?;
    let mut extended = super::extended_series_precision::SeriesCertificate::new(
        p.alpha,
        p.beta,
        rate_per_period,
        renewal_period,
    );
    // The double-double ledger is advanced only when its bound is about to be
    // read. `extended_at` is the loop index its state belongs to. Its advance
    // reads nothing but its own state and the index, and its result is read
    // only by its own bound and its next advance, so applying advance(1),
    // advance(2), ... in the same order later gives the same bits.
    let mut extended_at = 1;
    // A screen that skips the two bounds (both are reads without side effects)
    // at an index where neither can succeed. Write u = 2^-53, tau_k for the
    // exact k-th term that both ledgers enclose, and S_k for the exact partial
    // sum. Both ledger tails are at least tau_k * z / (1 - z) = tau_k / d for
    // the exact z = 1 / (1 + d), and each bound succeeds only with tail <=
    // tolerance * center. The center is `sum` or the double-double lower sum,
    // which is at most S_k / (1 - u).
    // While every product and quotient of this loop is normal (`screened`),
    // the computed term differs from tau_k by these relative errors: each
    // shifted shape at most 19.1u (one or two roundings, plus at most 16u for
    // the 8-epsilon choice between its two sums), z at most 2.01u, and three
    // roundings, so below 64u per step and for the first term. Over at most
    // 1,000,000 terms, term / tau_k lies within 1 +- 7.2e-9, so S_k <= X (1 +
    // 7.3e-9), where X is the exact sum of the n <= 1,000,000 positive computed
    // terms x_i.
    // Derived here: X <= sum * (1 + 1.9e-9) for the compensated `sum`. Each
    // step forms y = fl(x - c), t = fl(s + y), c = fl(fl(t - s) - y), s = t,
    // with a relative error of at most u in each fl. Suppose |s| and |y| stayed
    // at most 2X in the steps before (true at the start, and kept by the bound
    // below). Then t - s = y + e2 (s + y) with |e2| <= u, so the computed c is
    // [e2 (s + y) + e3 (y + e2 (s + y))] (1 + e4), and |c| <= 3u (|s| + |y|)
    // <= 12uX. From y = (x - c)(1 + e1), |x - y| <= |c| + u (x + |c|), so the
    // y_i differ from the x_i by at most 12nuX (1 + u) + uX in total. The
    // sums s_i = (s_{i-1} + y_i)(1 + e2_i) differ from the plain sum of the
    // y_i by at most u (|s_{i-1}| + |y_i|) <= 4uX per step, 4nuX in all. So
    // |X - sum| <= 16nuX + uX <= 1.8e-9 X for n <= 1,000,000, which keeps
    // |s| and |y| below 2X and gives X <= sum * (1 + 1.9e-9). Hence
    // S_k <= sum * (1 + 9.3e-9), and since the center is at most
    // S_k / (1 - u), a success needs term <= tolerance * d * sum * (1 + 1.7e-8). For a
    // tolerance of at least f64::MIN_POSITIVE, the computed threshold below is
    // at least tolerance * d * sum * (1 + 2^-20) * (1 - 3u), which is larger, so
    // a term above it proves that neither bound succeeds. (A smaller tolerance
    // cannot succeed at all: an error of one ulp of the center already exceeds
    // tolerance * lower.)
    let screen = (1. + 1. / 1_048_576.) * relative_tolerance * rate_per_period;
    let mut screened = screen.is_normal() && z.is_normal();
    let (mut term, mut sum, mut compensation) = (initial, initial, 0.);
    for terms in 1..=max_terms {
        let threshold = screen * sum;
        if !(screened && threshold >= f64::MIN_POSITIVE && term > threshold) {
            if let Some(bound) = certificate.bound(sum, relative_tolerance)
                && super::extended_series_precision::supports_tail(bound, sum, relative_tolerance)
            {
                return Ok(DiscountedLifetime {
                    value: sum,
                    series_terms: terms,
                    remaining_upper_bound: bound,
                });
            }
            while extended_at < terms {
                if extended
                    .as_mut()
                    .is_some_and(|ledger| ledger.advance(extended_at).is_none())
                {
                    extended = None;
                }
                if extended.is_none() {
                    extended_at = terms;
                    break;
                }
                extended_at += 1;
            }
            if let Some((value, bound)) = extended
                .as_ref()
                .and_then(|ledger| ledger.bound(sum, relative_tolerance))
            {
                return Ok(DiscountedLifetime {
                    value,
                    series_terms: terms,
                    remaining_upper_bound: bound,
                });
            }
        }
        if terms == max_terms {
            break;
        }
        // Same operations in the same order as term * a / b * z.
        let scaled = term * super::shifted_shape(b, f64::from(terms));
        let ratio = scaled / super::shifted_shape(p.alpha + b, f64::from(terms));
        let next = ratio * z;
        if !next.is_finite() || next <= 0. {
            return Err(crate::Error::precision(
                "Insufficient precision for a positive sBG discounted term.",
            ));
        }
        if !certificate.advance(terms) {
            return Err(crate::Error::precision(
                "Insufficient precision to enclose a positive sBG discounted term.",
            ));
        }
        screened &=
            scaled >= f64::MIN_POSITIVE && ratio >= f64::MIN_POSITIVE && next >= f64::MIN_POSITIVE;
        let adjusted = next - compensation;
        let updated = sum + adjusted;
        compensation = (updated - sum) - adjusted;
        sum = updated;
        term = next;
        if !sum.is_finite() {
            return Err(crate::Error::out_of_range(
                "Non-finite sBG discounted sum; no estimate is shown.",
            ));
        }
    }
    Err(crate::Error::work_limit(
        "sBG discounted-series precision was not reached within the term cap; no estimate is shown.",
    ))
}
