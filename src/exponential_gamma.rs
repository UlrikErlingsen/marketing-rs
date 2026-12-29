//! Exponential-gamma lifetimes for contracts that a customer can cancel at any moment.
//!
//! Each customer's time to cancellation is exponential with the customer's own
//! cancellation rate `lambda`. The rates differ between customers by a gamma
//! distribution with shape `r` and rate parameter `alpha`, with density
//! `alpha^r * lambda^(r - 1) * exp(-alpha * lambda) / Gamma(r)`, so the mean
//! rate is `r / alpha`. The scale of that gamma distribution is `1 / alpha`.
//! `lambda` is measured per unit of time, so `alpha` is measured in the time
//! unit of the histories. The mixture is the Pareto distribution of the second
//! kind, and `alpha` is the scale of that lifetime distribution. Aggregate
//! retention rises with time served because customers with high rates leave
//! first, not because any one customer's rate falls. Rates that change over
//! time, reactivation and cancellation only at renewal dates are outside the
//! model. For cancellations at equal renewal periods, use [`crate::sbg`].
//!
//! Supply, for each customer, the time served `t`: from the start of the
//! contract to the cancellation, or to the end of observation for a customer
//! who is still active. Include the active customers. History weights pool
//! identical customers; a single-history likelihood does not multiply its
//! answer by that weight. A fit on few customers or a short observation time
//! can qualify before individual forecasts are reliable; check held-out
//! durations before relying on extrapolation. [`survival`] is not conditional: it is the probability that a
//! new customer is still active at age `t`, its argument. [`retention`],
//! [`expected_remaining_lifetime`], [`median_remaining_lifetime`] and
//! [`discounted_remaining_lifetime`] are conditional on the time served, their
//! argument `t`: they describe a customer known to be active at `t`, and
//! `t = 0` gives the answer for a new customer.
//!
//! # Sources
//!
//! For each answer, "stated in" names the article, page and equation that
//! print it, and "derived here" names the result the derivation starts from
//! and shows the steps. A formula is written in this module's notation with
//! the article's symbols named.
//!
//! The articles:
//!
//! - Donald G. Morrison and David C. Schmittlein (1980), "Jobs, Strikes, and
//!   Wars: Probability Models for Duration", *Organizational Behavior and Human
//!   Performance* 25(2), 224–251. <https://doi.org/10.1016/0030-5073(80)90065-3>.
//!   The article models durations that end, such as jobs, strikes and wars.
//!   Its symbols are `r` for the shape and `alpha` for the second parameter of
//!   the gamma distribution of the rate, equation (8) on page 231, with mean
//!   rate `r / alpha`; `alpha` is the rate parameter of that gamma
//!   distribution, as in the density above.
//! - Marnik G. Dekimpe and Donald G. Morrison (1991), "A Modeling Framework for
//!   Analyzing Retail Store Durations", *Journal of Retailing* 67(1), 68–92.
//!   The article models how long retail stores stay open, with some stores
//!   still open at the end of the data, the same situation as customers who
//!   have cancelled and customers who are still active. Its symbols are `r`
//!   and `a`, which this module calls `alpha`.
//! - Donald G. Morrison (1978), "On Linearly Increasing Mean Residual
//!   Lifetimes", *Journal of Applied Probability* 15(3), 617–620.
//!   <https://doi.org/10.2307/3213124>.
//! - Bruce G. S. Hardie, Peter S. Fader and Michael Wisniewski (1998), "An
//!   Empirical Comparison of New Product Trial Forecasting Models", *Journal of
//!   Forecasting* 17(3/4), 209–229.
//!   <https://doi.org/10.1002/(SICI)1099-131X(199806/07)17:3/4%3C209::AID-FOR694%3E3.0.CO;2-3>.
//!   The 1998 article used this distribution for the time until a household
//!   first buys a new product, not for cancellations.
//! - Peter S. Fader and Bruce G. S. Hardie (2009), "Probability Models for
//!   Customer-Base Analysis", *Journal of Interactive Marketing* 23(1), 61–69.
//!   <https://doi.org/10.1016/j.intmar.2008.11.003>. Their Figure 2 classifies
//!   customer bases by type of relationship and by opportunities for
//!   transactions, and their text names the exponential-gamma model for the
//!   contractual setting in continuous time. The article has no numbered
//!   equations.
//!
//! The answers:
//!
//! - `survival`, `S(t) = (alpha / (alpha + t))^r`: stated in Morrison and
//!   Schmittlein (1980) as the distribution function `1 - S(t)`, equation (11)
//!   on page 231. Their equation (10) on the same page is the density
//!   `(r / alpha) * (alpha / (alpha + t))^(r + 1)`, and equation (13) on page
//!   232 the hazard `r / (alpha + t)`. Dekimpe and Morrison (1991) state the
//!   same density and distribution function in Appendix A.2 on page 91 (not
//!   numbered) and the hazard in equation (8) on page 76. The same
//!   distribution function is equation (3) on page 213 of Hardie, Fader and
//!   Wisniewski (1998).
//! - `log_likelihood`: stated in Dekimpe and Morrison (1991), Appendix B on
//!   page 91. A completed duration contributes the density, and a unit still
//!   in operation contributes one minus the distribution function, here
//!   `S(t)`. The article then writes its likelihood for durations grouped into
//!   intervals; this module uses the two contributions for exact times, as
//!   stated. The logarithms are `ln r - ln alpha - (r + 1) * ln(1 + t / alpha)`
//!   for a customer who cancelled at `t` and `-r * ln(1 + t / alpha)` for a
//!   customer still active at `t`.
//! - `expected_remaining_lifetime`, the expected remaining lifetime given `t` served,
//!   `(alpha + t) / (r - 1)` for `r > 1`: stated in Morrison and Schmittlein
//!   (1980), equation (12) on page 232, and in Morrison (1978), Section 2, the
//!   Theorem and its proof on page 618. Both derive it from the distribution
//!   of the rate after `t` served, a gamma with shape `r` and rate parameter
//!   `alpha + t`, which Morrison and Schmittlein (1980) state in Appendix A.1
//!   on page 246. That appendix also says the mean diverges for `r < 1`.
//!   Neither article covers `r = 1`. This module states that the mean is
//!   unbounded there too, because the integral of `1 / (1 + v)` over `v > 0`
//!   diverges. For `r <= 1` the answer is `None`.
//! - `median_remaining_lifetime`, the median remaining lifetime given `t` served,
//!   `(alpha + t) * (2^(1/r) - 1)`: stated in Morrison and Schmittlein (1980),
//!   Appendix A.1 on page 247, from its equation (A1); the closed form for
//!   this distribution is given there without a number. At
//!   `t = 0` it is also the median of Dekimpe and Morrison (1991),
//!   Appendix C.1 on page 92. It exists for every `r > 0`, also where the mean
//!   is unbounded.
//! - `retention`, the chance of still being a customer after a further time
//!   `h` given `t` served: derived here from the distribution function. It is
//!   a ratio of two survivals, `P(T > t + h | T > t) = S(t + h) / S(t)`
//!   `= ((alpha + t) / (alpha + t + h))^r`, which is the survival to `h` of the
//!   same lifetime distribution with scale `alpha + t`. This agrees with the
//!   gamma distribution of shape `r` and rate parameter `alpha + t` that the articles state
//!   for the rate after `t` served.
//! - `discounted_remaining_lifetime`, the discounted expected remaining lifetime at a
//!   continuous discount rate `delta > 0`: derived here. It is the present
//!   value of one unit of payment per unit of time for as long as the customer
//!   stays. For a remaining lifetime `T'` the payments are worth
//!   `integral of exp(-delta * u) du` over `0 < u < T'`. Taking the expectation
//!   inside the integral gives
//!   `D = integral of exp(-delta * u) * S(t + u) / S(t) du` over `u > 0`. With
//!   `u = (alpha + t) * v` and `z = delta * (alpha + t)` it is
//!   `D = (alpha + t) * integral of exp(-z * v) * (1 + v)^(-r) dv`
//!   `= (alpha + t) * exp(z) * E_r(z)`, where
//!   `E_r(z) = integral of exp(-z * x) * x^(-r) dx` over `x > 1` is the
//!   generalized exponential integral. A yearly discount rate `d` per period
//!   becomes the continuous rate `delta = ln(1 + d)` in the same time unit.
//!
//! None of these articles prints retention after a further time or the
//! discounted lifetime. They are derived here, and the answer key checks each
//! of them by two independent routes, as it does every other answer.
//!
//! # Accuracy and refusals
//!
//! Every function returns a value within the tolerance below or an error,
//! except `discounted_remaining_lifetime` at a shape `r` below about `2e-292`, where its
//! bound is not derived (see the end of its item below).
//! Error bounds below are derived here for this crate's evaluation and assume
//! that the platform's `ln`, `exp`, `exp2`, `ln_1p` and
//! `exp_m1` are within one unit in the last place. `u = 2^-53` is the unit roundoff.
//!
//! - `survival` and `retention` compute `exp(-r * ln_1p(x))`, with
//!   `x = t / alpha` or `x = h / (alpha + t)`, so a time far shorter than
//!   `alpha` and a very small or large `r` lose no accuracy. When `x`
//!   overflows, the logarithm is formed from `ln t - ln alpha`. The relative error
//!   is at most `1e-15 * (1 + L)`, with `L = -ln` of the result. A result below
//!   the smallest normal number, `2^-1022`, returns an error.
//! - `log_likelihood` has an absolute error of at most
//!   `4e-15 * (1 + |ln r| + |ln alpha| + (r + 1) * ln(1 + t / alpha))`.
//! - `expected_remaining_lifetime` has a relative error of at most `1e-15`.
//! - `median_remaining_lifetime` computes `(alpha + t) * exp_m1(ln 2 / r)`. When
//!   `ln 2 / r` exceeds 700 it writes `1 / r = n + f` with an integer `n` and
//!   forms `(alpha + t) * 2^n * 2^f`, multiplying by `2^n` exactly in
//!   power-of-two steps. Its relative error is at most
//!   `1e-15 * (1 + ln 2 / r)` for every `r`. It returns an error when the
//!   median itself is above the largest or below the smallest normal number,
//!   and when `alpha + t` is not finite, even if the median would be
//!   representable.
//! - `discounted_remaining_lifetime` has a relative error of at most `1e-12`; this
//!   bound is not derived for a shape `r` below about `2e-292` (see the
//!   admitted range below). It computes `F = exp(z) * E_r(z)`, which equals
//!   `E[1 / (z + S)]` for `S` gamma(r, 1) (from DLMF 8.19.4) and therefore lies
//!   between `1 / (z + r)` and `1 / z` (by Jensen's inequality), in one of two ways, each with a bound
//!   on its rounding and truncation error (derived here). It returns an error when that
//!   bound exceeds `1e-12`.
//!   The formulas are the standard ones in the *NIST Digital Library of
//!   Mathematical Functions*, a handbook, not a journal article: F. W. J.
//!   Olver, A. B. Olde Daalhuis, D. W. Lozier, B. I. Schneider, R. F.
//!   Boisvert, C. W. Clark, B. R. Miller, B. V. Saunders, H. S. Cohl and
//!   M. A. McClain, eds., <https://dlmf.nist.gov/>, Release 1.2.8 of
//!   2026-09-15, equations 8.19.17, 8.19.10, 8.19.8, 8.19.16 and 5.7.3.
//!   - When `z >= 1` or `r >= 2000`: the continued fraction (8.19.17)
//!     `F = 1/(z + r/(1 + 1/(z + (r + 1)/(1 + 2/(z + (r + 2)/(1 + ...))))))`.
//!     All its elements are positive, so the value lies between any two
//!     consecutive truncations. Evaluated from the innermost level outward,
//!     each level adds at most three roundings, `1.5 * f64::EPSILON`, and the
//!     bound budgets that much per level. The module evaluates truncations
//!     of 16, 32, ..., 1024 levels and returns the first whose distance to
//!     the truncation one level shorter is at most one `f64::EPSILON` per
//!     level. In this region that happens within 512 levels, so the bound is
//!     below `7e-13`.
//!   - When `z < 1` and `r < 2000`: the power series of `E_r(z)` about
//!     `z = 0`, (8.19.10) and, at integer `r`, (8.19.8). With `n` the integer
//!     nearest to `r`, the two terms of the series that are infinite at
//!     `r = n` are combined into one term computed with `exp_m1`, so `r` at
//!     and near an integer loses no accuracy. `ln Gamma(1 + e)` for
//!     `|e| <= 1/2` comes from its series (5.7.3), whose coefficients are
//!     `zeta(k) - 1`.
//!
//!   Admitted range: `2^-1000 <= z <= 2^1000` and `r <= 2^1000`. Any positive
//!   `r` up to that limit is admitted, a subnormal one included. The rounding
//!   bounds of both methods are derived for intermediate values in the normal
//!   range, where each rounding error is relative. A very small `r` can make an
//!   intermediate value subnormal, and the rounding error of a subnormal value
//!   is absolute: with a subnormal `r`, the outermost (first) partial quotient
//!   `r / (1 + tail)` of the continued fraction, the one evaluated last, is
//!   subnormal; on the series route the product `r * ln z` can be subnormal when
//!   `r` is below `2^-969`, about `2e-292`, and `z` is just below one. For a
//!   shape below about `2e-292` the `1e-12` bound is therefore not derived. The
//!   answer key's smallest shape is `1e-12`.
//! - Times must be finite and nonnegative, and `delta` finite and positive.
//!   Retention and the expected, median and discounted remaining lifetimes
//!   also need `alpha + t` finite, and retention `alpha + t + h` finite; they
//!   return an error otherwise. [`survival`] and [`log_likelihood`] work with
//!   `t / alpha` and do not form `alpha + t`, so they answer when that sum
//!   overflows. Nonfinite calculated values return errors.
//!
//! # Fitting
//!
//! [`fit`] maximizes the weighted likelihood over `ln r` and
//! `ln(alpha / m)`, where `m` is the weighted mean time served, each bounded to
//! `[-12, 12]`, with the crate's bounded multistart search. It returns an
//! attempt. Weights must be finite and nonnegative, with at least one
//! positive. A zero weight leaves its history out of the objective. The search
//! normalizes ratios to the largest weight by their sum. Scaling can change
//! the fit when a ratio changes, including when a scaled weight rounds in
//! the subnormal range. The weighted mean
//! time served must lie between about 3.6e-303 and 1.1e303, so that every
//! `alpha` the search tries is a normal finite number; otherwise the fit
//! returns an error, and the data need a different time unit. A search that
//! met a nonfinite value is never reported as converged. The fit reports the total weighted log likelihood,
//! which can exceed the finite range for extreme weights, and the log
//! likelihood per unit weight, which is not. [`Fit::status`] says what the
//! returned point is ("The status of a fit" in the documentation of [`fit`]).
//! Data with no cancellation has no finite maximum: the log likelihood rises
//! toward zero as `r` falls or `alpha` grows, and the fit reports the
//! no-dropout limit. Data without heterogeneity drive `r` and `alpha` up
//! together, toward one common cancellation rate, and the fit reports the
//! common-dropout limit when that model is more likely than the search's
//! point. Data with a cancellation at `t = 0` have no maximum at all: record
//! a same-day cancellation at a positive time, for example half a period
//! ("What the status does not show" in the documentation of [`fit`]). In each
//! of these cases `converged` is `false`. At a model limit the checked
//! forecasts of [`Fit`] answer from the limit model, with a warning that names
//! the limit ("Forecasts at a model limit" below); where the fit is box limited
//! or stalled they refuse. A converged search is not evidence that the
//! assumptions hold. Parameter confidence intervals are not exposed.
//!
//! ```
//! use marketing::exponential_gamma::{self, Parameters};
//! let p = Parameters { r: 2.5, alpha: 30.0 };
//! assert!((exponential_gamma::survival(p, 6.0)? - (30.0f64 / 36.0).powf(2.5)).abs() < 1e-14);
//! assert_eq!(exponential_gamma::expected_remaining_lifetime(p, 6.0)?, Some(24.0));
//! let median = exponential_gamma::median_remaining_lifetime(p, 6.0)?;
//! assert!((median - 36.0 * (2f64.powf(0.4) - 1.0)).abs() < 1e-12);
//! let delta = 0.1f64.ln_1p(); // a yearly rate of 10 %, with t and alpha in years
//! let value = exponential_gamma::discounted_remaining_lifetime(p, 6.0, delta)?;
//! assert!(value > 0.0 && value < 24.0);
//! # Ok::<(), marketing::Error>(())
//! ```
//!
//! # Forecasts at a model limit
//!
//! The checked forecasts of [`Fit`] ([`Fit::survival`], [`Fit::retention`],
//! [`Fit::expected_remaining_lifetime`], [`Fit::median_remaining_lifetime`] and
//! [`Fit::discounted_remaining_lifetime`]) return a [`FitForecast`]: the `value`, and a
//! `warning` that names a model limit. They read [`Fit::status`]:
//!
//! | Status | What a checked forecast returns |
//! |---|---|
//! | [`FitStatus::InteriorMaximum`] | The free function of the same name at [`Fit::parameters`], with the same bits and the same errors, but for the expected remaining lifetime of a fitted `r` within one billionth of 1, which is `None`; `warning` is `None` |
//! | [`FitStatus::AtModelLimit`] | The forecast of [`Fit::limit_model`], from its own rate, below; `warning` is `Some` of the status's limit |
//! | [`FitStatus::BoxLimited`] | The error "The exponential-gamma fit is box limited: ..." |
//! | [`FitStatus::Stalled`] | The error "The exponential-gamma fit stalled: ..." |
//! | [`FitStatus::NotIdentified`] | The error "The exponential-gamma fit is not identified: ..." (a fit never reports this status; only a fit built inside the crate can) |
//!
//! Under the two qualified statuses a `mean_log_likelihood` that is not finite
//! gives the error "The model fit failed or reached a parameter bound; no
//! forecast is available.", and under `AtModelLimit` a [`Fit::limit_model`]
//! that is missing or names another limit gives "The exponential-gamma fit
//! names a model limit but does not hold a limit model of that limit; ...",
//! while a [`LimitModel::CommonDropout`] whose `rate` is negative or not finite
//! gives "The exponential-gamma limit model has a rate that is negative or not
//! finite; no forecast is available.". A fit never returns any of these; only a
//! fit built inside the crate can.
//!
//! ```
//! use marketing::exponential_gamma::{self, History, LimitModel};
//! use marketing::{FitStatus, ModelLimit};
//! // Four customers, none of whom has cancelled: the fit keeps the no-dropout model.
//! let rows = [2.0, 5.0, 9.0, 12.0].map(|t| History::new(t, false));
//! let fit = exponential_gamma::fit(&rows)?;
//! assert_eq!(fit.status(), FitStatus::AtModelLimit(ModelLimit::NoDropout));
//! assert_eq!(fit.limit_model(), Some(LimitModel::NoDropout));
//! let survival = fit.survival(30.0)?;
//! assert_eq!((survival.value, survival.warning), (1.0, Some(ModelLimit::NoDropout)));
//! assert_eq!(fit.expected_remaining_lifetime(30.0)?.value, None); // unbounded
//! assert!(fit.median_remaining_lifetime(30.0).is_err()); // unbounded
//! # Ok::<(), marketing::Error>(())
//! ```
//!
//! The warning means that the likelihood of the data is higher at the simpler
//! model that it names than at the point where the search stopped, and that
//! the forecast assumes that the simpler model holds: that no customer cancels
//! ([`ModelLimit::NoDropout`]), or that every customer cancels at one common
//! rate ([`ModelLimit::CommonDropout`]). [`Fit::parameters`] are then not
//! estimates and give no forecast.
//!
//! The limit forecasts (derived here). Write `lambda` for the rate of the
//! limit model: [`LimitModel::CommonDropout`]'s `rate`, and `0` for
//! [`LimitModel::NoDropout`]. Lifetimes are then exponential with rate
//! `lambda`, `S(t) = exp(-lambda t)`, so the remaining lifetime after any time
//! served has the same law as a new customer's lifetime. At `lambda = 0` no
//! customer cancels. The remaining lifetime is the integral of the survival
//! ratio `S(t + u) / S(t) = exp(-lambda u)` over `u > 0`, its median solves
//! `exp(-lambda u) = 1/2`, and its discounted value is the integral of
//! `exp(-(lambda + delta) u)`:
//!
//! | Forecast | One common rate `lambda > 0` | No dropout, or a common rate of `0` |
//! |---|---|---|
//! | `survival(t)` | `exp(-lambda t)` | `1` |
//! | `retention(t, h)` | `exp(-lambda h)`, whatever `t` | `1` |
//! | `expected_remaining_lifetime(t)` | `Some(1 / lambda)` | `None`: unbounded |
//! | `median_remaining_lifetime(t)` | `ln 2 / lambda` | the error "The exponential-gamma limit model gives an unbounded median remaining lifetime: ..." |
//! | `discounted_remaining_lifetime(t, continuous_rate)` | `1 / (lambda + delta)` | `1 / delta` |
//!
//! Each is also the limit of the full model's forecast along the path to the
//! limit model (derived here): with `r` and `alpha` growing and
//! `r / alpha = lambda`, `(1 + u / (alpha + t))^-r` tends to `exp(-lambda u)`
//! for every `u`, `(alpha + t) / (r - 1)` to `1 / lambda` and
//! `(alpha + t) (2^(1/r) - 1)` to `ln 2 / lambda`; as `r` falls to zero at a
//! fixed `alpha`, the survival tends to one, the mean is unbounded for every
//! `r <= 1`, the median grows without bound, and the discounted integral tends
//! to `1 / delta` (each integrand lies between zero and `exp(-delta u)`). The
//! answer key `tests/fixtures/exponential_gamma_limit_forecasts` in the crate's
//! repository computes every closed form at 50 digits and checks it against the
//! full model's forecast at two points along that path.
//!
//! The arguments are checked as the free functions check them, with the same
//! errors: `t` and `h` finite and nonnegative, `delta` finite and positive.
//! There is no `alpha`, so the conditions on `alpha + t` and on
//! `delta (alpha + t)` of the free functions do not apply. A value that is not
//! finite, or below the smallest normal number `2^-1022`, returns the error
//! "The exponential-gamma calculation exceeds the finite numerical range.", as
//! in the free functions: survival or retention when `lambda t` or `lambda h`
//! exceeds about 708.4, `1 / lambda` and `ln 2 / lambda` when the rate is a
//! subnormal number below about `5.6e-309` and `3.9e-309` (the fit returns such
//! a rate when `D / m` is that small), and `1 / delta` when `delta` is below
//! about `5.6e-309`.
//!
//! Accuracy (derived here, under the assumptions of "Accuracy and refusals",
//! with `u = 2^-53` and `L = lambda t` or `lambda h`): survival and retention
//! within `2 (L + 2) u` relative, and exactly `1` at `lambda = 0`; the expected
//! lifetime `1 / lambda` and the discounted `1 / delta` within `2u`; the median
//! and the discounted `1 / (lambda + delta)` within `4u`. No difference of
//! nearly equal numbers is formed, so no form needs `exp_m1` or `ln_1p`. The
//! answer key checks these bounds on rates from `0` and the smallest
//! subnormal number to `f64::MAX`, times and horizons from `0` to `f64::MAX`
//! and discount rates from the smallest subnormal number to `f64::MAX`.
//!
//! How far a forecast at a limit lies from the forecast of the point where
//! the search stopped, the nearby full-model fit that the search found (an
//! observation, not a bound). It was measured on synthetic bases of 20 to 1,996
//! customers. Here `m` is the mean time served and `T` the longest one.
//! Survival was taken at `m`, `T` and `4T`, retention over `m` from `m` and
//! over `T` from `T`, and the remaining lifetimes at `0` and `T`, with a
//! discount rate of `0.1 / m`. The two differed by less than 1 part in 1,000 in
//! survival, retention and the discounted lifetime, and by up to 1.2 percent in
//! the expected remaining lifetime and 0.4 percent in the median. That is at
//! the common-dropout limit. At the no-dropout limit they agree to 1 part in a
//! billion, with an unbounded mean and a median beyond the binary64 range.
//! `tools/reference/exponential_gamma_limit_forecasts` in the
//! crate's repository has the figures. So on this sample the warning changes
//! little in the forecast itself: it says that the data reach the edge of the
//! model, where a simpler model fits at least as well. A forecast at a limit is
//! that model's; how much less likely other parameters of the full model are,
//! and how different their forecasts, is not measured here. The fit compares
//! only the end of its search with the limit models, so a limit can be reported
//! where a higher interior maximum exists that the search did not reach ("What
//! the status does not show" in the documentation of [`fit`]); on these bases a
//! multi-start search at 50 digits found none.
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

use crate::{FitStatus, ModelLimit, StallReason, exponential_integral, optimizer, parallel};

mod limit_forecast;
mod limits;
mod screen;

#[derive(Debug, Clone, Copy)]
/// Positive model parameters; functions validate them before calculation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Parameters {
    /// Gamma shape of the cancellation rates.
    pub r: f64,
    /// Gamma rate parameter of the cancellation rates, in the time unit of the histories; the mean rate is `r / alpha`.
    /// It is the scale of the resulting lifetime distribution.
    pub alpha: f64,
}
impl Parameters {
    /// Check that both parameters are positive and finite.
    pub fn validate(self) -> Result<(), crate::Error> {
        if !self.r.is_finite() || !self.alpha.is_finite() || self.r <= 0. || self.alpha <= 0. {
            Err(crate::Error::invalid(
                "exponential-gamma parameters must be positive and finite",
            ))
        } else {
            Ok(())
        }
    }
}
#[derive(Debug, Clone, Copy)]
/// One customer's history, with an optional frequency weight.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct History {
    /// Time served: from the start of the contract to the cancellation, or to the end of observation.
    pub t: f64,
    /// Whether the customer cancelled at `t`; otherwise the customer is still active at `t`.
    pub cancelled: bool,
    /// Finite nonnegative frequency weight, for total log likelihoods and fits of pooled histories.
    #[cfg_attr(feature = "serde", serde(default = "crate::unit_weight"))]
    pub weight: f64,
}
impl History {
    /// A history of weight 1: time served `t`, and whether the customer cancelled at `t`.
    pub fn new(t: f64, cancelled: bool) -> Self {
        Self {
            t,
            cancelled,
            weight: 1.,
        }
    }
    /// The same history with frequency weight `weight`, for a fit of pooled histories.
    pub fn with_weight(self, weight: f64) -> Self {
        Self { weight, ..self }
    }
    /// Check that the time served is finite and nonnegative and the weight finite and nonnegative.
    pub fn validate(self) -> Result<(), crate::Error> {
        if !self.t.is_finite() || self.t < 0. || !self.weight.is_finite() || self.weight < 0. {
            Err(crate::Error::invalid(
                "exponential-gamma histories need a finite nonnegative time served and weight",
            ))
        } else {
            Ok(())
        }
    }
}
/// A limit model of the exponential-gamma fit, with its own parameter in the caller's time unit: the law that the
/// fit's likelihood rises toward when [`Fit::status`] is [`FitStatus::AtModelLimit`].
///
/// The enum is `#[non_exhaustive]`: a `match` on it needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum LimitModel {
    /// No customer cancels: `S(t) = 1` for every `t`. The limit of the model as `r` goes to zero; the fit keeps it
    /// exactly when no history that it counts is a cancellation.
    NoDropout,
    /// Every customer cancels at the same `rate` per unit of time, so lifetimes are exponential and
    /// `S(t) = exp(-rate t)`: the limit as `r` and `alpha` grow together with `r / alpha = rate`. The fit's rate is
    /// `D / m`, the weighted share of cancellations over the weighted mean time served, which maximises the
    /// likelihood of that model. It is that ratio rounded once to binary64, so it is subnormal, with fewer
    /// significant bits, when the ratio is below about `2.2e-308`, and zero when the ratio is below about
    /// `2.5e-324`; a rate of zero is the no-dropout law under another name, and the checked forecasts of a fit that
    /// holds it are those of no dropout, with the warning [`ModelLimit::CommonDropout`].
    CommonDropout {
        /// The common cancellation rate per unit of time.
        rate: f64,
    },
}

impl LimitModel {
    /// The [`ModelLimit`] that [`Fit::status`] names for this model.
    pub fn limit(&self) -> ModelLimit {
        match self {
            LimitModel::NoDropout => ModelLimit::NoDropout,
            LimitModel::CommonDropout { .. } => ModelLimit::CommonDropout,
        }
    }
}

#[derive(Debug, Clone)]
/// A bounded maximum-likelihood attempt. Its fields are private, so that a fit cannot be edited into one
/// that qualifies; read them with the methods, and use the checked forecast methods, which answer at
/// [`FitStatus::InteriorMaximum`] from [`Fit::parameters`] and at [`FitStatus::AtModelLimit`] from
/// [`Fit::limit_model`], with a warning that names the limit, and refuse under every other status.
///
/// ```compile_fail
/// let rows = [marketing::exponential_gamma::History::new(1.0, true)];
/// let mut fit = marketing::exponential_gamma::fit(&rows)?;
/// fit.mean_log_likelihood = 0.0;
/// # Ok::<(), marketing::Error>(())
/// ```
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Fit {
    parameters: Parameters,
    log_likelihood: f64,
    mean_log_likelihood: f64,
    status: FitStatus,
    limit_model: Option<LimitModel>,
    search_log_likelihood: f64,
    cancellation_at_zero: bool,
    diagnostics: Diagnostics,
}

/// The search diagnostics of an exponential-gamma fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Diagnostics {
    /// The side of the search box of `ln r` and `ln(alpha / m)`, with `m` the weighted mean time served; a
    /// coordinate within 1e-4 of a bound counts as at it.
    pub bounds: [crate::Bound; 2],
    /// The number of likelihood evaluations of the search.
    pub evaluations: usize,
}

const RANGE: crate::Error = crate::Error::out_of_range(
    "The exponential-gamma calculation exceeds the finite numerical range.",
);

fn time(t: f64) -> Result<f64, crate::Error> {
    if t.is_finite() && t >= 0. {
        Ok(t)
    } else {
        Err(crate::Error::invalid(
            "exponential-gamma times must be finite and nonnegative",
        ))
    }
}
/// `alpha + t`, refused when it is not finite.
fn age(p: Parameters, t: f64) -> Result<f64, crate::Error> {
    p.validate()?;
    let w = p.alpha + time(t)?;
    if w.is_finite() { Ok(w) } else { Err(RANGE) }
}
/// `ln(1 + a / b)` for `a >= 0` and `b > 0`, both finite. When `a / b` overflows, `ln a - ln b` exceeds 709 and
/// adds no cancellation.
fn log_ratio_sum(a: f64, b: f64) -> f64 {
    let x = a / b;
    if x.is_finite() {
        x.ln_1p()
    } else {
        a.ln() - b.ln() + (b / a).ln_1p()
    }
}
/// `(1 + a / b)^(-r)`, refused below the smallest normal number.
fn power_ratio(r: f64, a: f64, b: f64) -> Result<f64, crate::Error> {
    let value = (-r * log_ratio_sum(a, b)).exp();
    if value >= f64::MIN_POSITIVE {
        Ok(value)
    } else {
        Err(RANGE)
    }
}

/// Log likelihood for one history, ignoring its frequency weight.
pub fn log_likelihood(p: Parameters, h: History) -> Result<f64, crate::Error> {
    p.validate()?;
    h.validate()?;
    let log = log_ratio_sum(h.t, p.alpha);
    let value = if h.cancelled {
        p.r.ln() - p.alpha.ln() - (p.r + 1.) * log
    } else {
        -p.r * log
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(RANGE)
    }
}
/// Probability that a new customer is still a customer after time `t`: `(alpha / (alpha + t))^r`.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::survival`], which refuses a fit that did not qualify.
pub fn survival(p: Parameters, t: f64) -> Result<f64, crate::Error> {
    p.validate()?;
    power_ratio(p.r, time(t)?, p.alpha)
}
/// Probability of still being a customer after a further `horizon`, given time `t` served.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::retention`], which refuses a fit that did not qualify.
pub fn retention(p: Parameters, t: f64, horizon: f64) -> Result<f64, crate::Error> {
    let w = age(p, t)?;
    let horizon = time(horizon)?;
    if !(w + horizon).is_finite() {
        return Err(RANGE);
    }
    power_ratio(p.r, horizon, w)
}
/// Expected remaining lifetime given time `t` served, or None when the mean diverges (`r <= 1`).
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::expected_remaining_lifetime`], which refuses a fit that did not qualify.
pub fn expected_remaining_lifetime(p: Parameters, t: f64) -> Result<Option<f64>, crate::Error> {
    let w = age(p, t)?;
    if p.r <= 1. {
        return Ok(None);
    }
    let value = w / (p.r - 1.);
    if value.is_finite() && value >= f64::MIN_POSITIVE {
        Ok(Some(value))
    } else {
        Err(RANGE)
    }
}
/// Median remaining lifetime given time `t` served: `(alpha + t) * (2^(1/r) - 1)`.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::median_remaining_lifetime`], which refuses a fit that did not qualify.
///
/// Refused when the median itself is outside the normal binary64 range, and when `alpha + t` is not finite, even
/// if the median would be representable.
pub fn median_remaining_lifetime(p: Parameters, t: f64) -> Result<f64, crate::Error> {
    let w = age(p, t)?;
    let x = std::f64::consts::LN_2 / p.r;
    // A subnormal `x`, for `r` above about 3e307, keeps a relative precision of at least `2^-1075 / x`, at most
    // 6.4e-16, which stays within the stated tolerance together with the other roundings.
    let value = if x <= LARGE_EXPONENT {
        w * x.exp_m1()
    } else {
        // 2^(1/r) - 1 = 2^(1/r) (1 - 2^(-1/r)), and 2^(-1/r) is below 2^-1009. Write 1/r = n + f with an integer n.
        // Multiplying by 2^n in power-of-two steps is exact, also for a subnormal w, and can overflow only when the
        // answer does, because 2^f is at least one. The factor 2^f comes last, in the normal range.
        let q = 1. / p.r;
        let n = q.floor();
        if n > 2200. {
            // w is at least 2^-1074, so w 2^n would exceed the largest finite number.
            return Err(RANGE);
        }
        let mut value = w;
        let mut remaining = n as i32;
        while remaining > 0 {
            let step = remaining.min(1000);
            value *= f64::from_bits(((step + 1023) as u64) << 52);
            remaining -= step;
        }
        value * (q - n).exp2()
    };
    if value.is_finite() && value >= f64::MIN_POSITIVE {
        Ok(value)
    } else {
        Err(RANGE)
    }
}
/// Above this `ln 2 / r` the median is computed in powers of two.
const LARGE_EXPONENT: f64 = 700.;
/// Discounted expected remaining lifetime given time `t` served, at continuous discount rate `delta`.
/// `continuous_rate` is a continuous discount rate per unit of time, written `delta` in the
/// formulas here: a payment `u` time units later counts `exp(-delta * u)` as much. A rate `d` per
/// period converts to `ln(1 + d)`.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::discounted_remaining_lifetime`], which refuses a fit that did not qualify.
///
/// The present value of one unit of payment per unit of time for as long as the customer stays.
pub fn discounted_remaining_lifetime(
    p: Parameters,
    t: f64,
    continuous_rate: f64,
) -> Result<f64, crate::Error> {
    let w = age(p, t)?;
    if !continuous_rate.is_finite() || continuous_rate <= 0. {
        return Err(crate::Error::invalid(
            "the discount rate must be finite and positive",
        ));
    }
    // The computed z carries one rounding of delta * w and one of alpha + t; the relative condition number of
    // F in z is at most one. The final product adds one more rounding: within the room that `evaluate` leaves.
    let f = exponential_integral::evaluate(p.r, continuous_rate * w)?;
    debug_assert!(f.bound + 3. * f64::EPSILON <= exponential_integral::TOLERANCE);
    let value = w * f.value;
    if value.is_finite() && value >= f64::MIN_POSITIVE {
        Ok(value)
    } else {
        Err(RANGE)
    }
}

/// The checks shared by [`fit`] and [`total_log_likelihood`]: at least one history, every history valid, and a
/// positive largest weight.
fn admit_histories(histories: &[History]) -> Result<(), crate::Error> {
    if histories.is_empty() {
        return Err(crate::Error::invalid("no exponential-gamma histories"));
    }
    for &h in histories {
        h.validate()?;
    }
    if histories.iter().map(|h| h.weight).fold(0., f64::max) <= 0. {
        return Err(crate::Error::invalid("no positive finite history weight"));
    }
    Ok(())
}

/// A rough time of the cost of one history in nanoseconds. It only decides how many threads a sum starts.
const ROW_COST: u64 = 25;

/// The weights of a fit as shares of their total, with the total of the relative weights and the largest
/// weight, for histories that passed [`admit_histories`].
struct Shares {
    shares: Vec<f64>,
    total: f64,
    largest: f64,
}
#[cfg(test)]
fn shares(histories: &[History], largest: f64) -> (f64, Vec<f64>) {
    let relative: Vec<f64> = histories.iter().map(|h| h.weight / largest).collect();
    let total: f64 = relative.iter().sum();
    let shares = relative.iter().map(|w| w / total).collect();
    (total, shares)
}
impl Shares {
    fn new(histories: &[History]) -> Self {
        let largest = histories.iter().map(|h| h.weight).fold(0., f64::max);
        // Each relative weight lies in [0, 1] and the largest is exactly one, so their total lies in [1, n] and no
        // sum below can overflow or lose precision in the subnormal range.
        let relative: Vec<f64> = histories.iter().map(|h| h.weight / largest).collect();
        let total: f64 = relative.iter().sum();
        let shares: Vec<f64> = relative.iter().map(|w| w / total).collect();
        Self {
            shares,
            total,
            largest,
        }
    }
    /// The cost the search minimises: minus the weighted mean log likelihood at `p`.
    fn cost(&self, histories: &[History], p: Parameters) -> f64 {
        let (log_r, log_alpha) = (p.r.ln(), p.alpha.ln());
        // The standard library's sum of no terms, so that this sum starts where `Iterator::sum` does.
        let mut sum: f64 = std::iter::empty::<f64>().sum();
        let rows = histories.len().min(self.shares.len());
        let (histories, shares) = (&histories[..rows], &self.shares[..rows]);
        parallel::fold(
            rows,
            ROW_COST,
            |i| {
                let h = &histories[i];
                let log = log_ratio_sum(h.t, p.alpha);
                let ll = if h.cancelled {
                    log_r - log_alpha - (p.r + 1.) * log
                } else {
                    -p.r * log
                };
                shares[i] * ll
            },
            |_, term| sum += term,
        );
        -sum
    }
}

/// Run the checks that [`fit`] runs before its search: at least one history, every history valid by
/// [`History::validate`], a positive largest weight, a positive finite weighted mean time served, and a
/// weighted mean time served between about 3.6e-303 and 1.1e303, so that every `alpha` the search tries is
/// a normal finite number. Each refusal is [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput).
pub fn validate_histories(histories: &[History]) -> Result<(), crate::Error> {
    admit_histories(histories)?;
    search_scale(histories, &Shares::new(histories)).map(|_| ())
}

/// The total frequency-weighted log likelihood of `histories` at `p`, summed as [`fit`] sums it: at the
/// parameters of a fit, it matches [`Fit::search_log_likelihood`] up to rounding and [`Fit::log_likelihood`]
/// when no limit model is kept. It refuses invalid parameters, no histories, an invalid history and no
/// positive weight, with [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput), and a total that is not
/// finite, with [`ErrorKind::LikelihoodNotComputable`](crate::ErrorKind::LikelihoodNotComputable). It does
/// not run the checks of [`validate_histories`] on the time served, which concern the search.
pub fn total_log_likelihood(p: Parameters, histories: &[History]) -> Result<f64, crate::Error> {
    p.validate()?;
    admit_histories(histories)?;
    let shares = Shares::new(histories);
    let value = -shares.cost(histories, p) * shares.total * shares.largest;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(crate::Error::likelihood(
            "The model likelihood could not be calculated. Check for weights or values too large to calculate with.",
        ))
    }
}

/// The weighted mean time served, the scale of `alpha` in the search, after the checks on it.
fn search_scale(histories: &[History], shares: &Shares) -> Result<f64, crate::Error> {
    let scale: f64 = histories
        .iter()
        .zip(&shares.shares)
        .map(|(h, s)| s * h.t)
        .sum();
    if !scale.is_finite() || scale <= 0. {
        return Err(crate::Error::invalid(
            "exponential-gamma fitting needs a positive finite weighted mean time served",
        ));
    }
    let alpha = |z1: f64| scale * z1.exp();
    // The search evaluates `alpha = scale * exp(z1)` with `z1` clamped to the bounds, and the rounded product grows
    // with `z1`, so `alpha` is normal and finite at every evaluated point exactly when it is at both bounds. With a
    // normal finite `alpha` and `r` in `[e^-12, e^12]`, every term of the cost is finite.
    let (low, high) = (alpha(BOUNDS.0), alpha(BOUNDS.1));
    if !(low >= f64::MIN_POSITIVE && high.is_finite()) {
        return Err(crate::Error::invalid(
            "exponential-gamma fitting needs a weighted mean time served between about 3.6e-303 and 1.1e303, so that every alpha the search tries is a normal finite number",
        ));
    }
    Ok(scale)
}

/// Fit with bounded multistart likelihood optimization. Read [`Fit::status`] before using the result; the checked
/// forecast methods answer at an interior maximum, where [`Fit::converged`] is `true`, from [`Fit::parameters`],
/// and at a model limit from [`Fit::limit_model`], with a warning that names the limit ("Forecasts at a model
/// limit" in the module documentation).
///
/// Weights must be finite and nonnegative, and at least one must be positive. A zero weight leaves its history
/// out of the objective. The search uses ratios to the largest weight, normalized
/// by their sum. Rounding a scaled weight can move the fit. See the module notes
/// for the effect of very unequal weights.
///
/// The weighted mean time served `m` must lie between about 3.6e-303 and 1.1e303 (more precisely, `m e^-12` must
/// be a normal number and `m e^12` finite), so that every `alpha` the search tries is a normal finite number;
/// otherwise the fit returns an error. Rescale the time unit for data outside that range.
///
/// The sums of the objective run in the order of the rows, so reordering the rows can move the parameters, the
/// likelihood and [`Fit::status`] (and [`Fit::converged`]) by rounding, as for [`crate::bgnbd::fit`]. A caller who
/// needs the same answer for every order of the same rows can sort the rows before the fit.
///
/// # The status of a fit
///
/// The search runs in `(ln r, ln(alpha / m))` in the box `[-12, 12]` in each coordinate, from five starts. A history
/// counts when its weight divided by the largest weight, then by the total of those ratios (its share), is positive;
/// `D` is the counted share of cancellations. The fit also fits the two limit models of the exponential-gamma model:
/// no dropout (`S(t) = 1`, the limit as `r` falls to zero), whose mean log likelihood per unit weight is `0` without a
/// counted cancellation and minus infinity with one, and common dropout (exponential lifetimes with one rate, the
/// limit as `r` and `alpha` grow with `r / alpha` fixed), at its maximum `rate = D / m` with mean
/// `D (ln D - ln m - 1)`. These forms are derived in the crate's repository, with an answer key at 50 digits. The
/// search refines a converged point within `1e-5` of `ln r = 0` with up to three Newton steps.
/// This resolves the finite-mean threshold. Each step requires a positive definite information
/// matrix, a smaller maximum absolute score, a point strictly inside the box and no likelihood
/// loss beyond rounding. The status is then decided in this order:
///
/// 1. [`FitStatus::BoxLimited`] when a counted history is a cancellation at `t = 0` and the mean log likelihood
///    maximised over `r` at the lower wall of the box, `alpha = m e^-12`, is at least as high as that of the point the
///    next rules would keep (the search's point or a kept limit model). Such data have no maximum: the likelihood rises
///    without bound as `alpha` falls toward zero, and it rises out of the search box toward a cancellation at `t = 0`.
///    [`Fit::cancellation_at_zero`] says when the data are of this kind.
/// 2. [`FitStatus::AtModelLimit`] with [`ModelLimit::NoDropout`] when no counted history is a cancellation; with
///    [`ModelLimit::CommonDropout`] when every counted history with `t > 0` is a cancellation at one time (the
///    likelihood then rises toward that model), or when the
///    common-dropout mean is strictly higher than the mean at the search's point, compared in binary64.
///    [`Fit::limit_model`] holds the model with its rate.
/// 3. [`FitStatus::Stalled`] with [`StallReason::NonfiniteObjective`] when the search met a likelihood that could not
///    be calculated. The admission checks above make every likelihood the search evaluates finite, so admitted data
///    do not reach this rule; it keeps such a search from ever counting as converged.
/// 4. [`FitStatus::InteriorMaximum`] when the search met its stopping rule (a simplex whose points lie within `1e-6`
///    of its best point in each coordinate and whose mean costs differ by less than `1e-10 (1 + |c|)`, `c` the best
///    cost) and the exact Newton screen passes at its point: with the score and Hessian of the mean log likelihood in
///    the search's coordinates, in closed form, minus the Hessian is positive definite by the crate's Cholesky
///    solver, the Newton point lies strictly inside the box, and the predicted rise `g'(-H)^-1 g / 2` is at most
///    `1e-10 (1 + |l|)`, `l` the mean at the point.
/// 5. [`FitStatus::BoxLimited`] when the point lies within `1e-4` of a wall of the box in some coordinate, the
///    likelihood rises out of the box in each such coordinate, and the Newton screen passes on the other coordinate,
///    if it is not on a wall too.
/// 6. [`FitStatus::Stalled`] otherwise: [`StallReason::SolverExhausted`] when the search did not meet its stopping
///    rule; [`StallReason::UnstableScore`] when a score or Hessian entry is not finite or the Cholesky solver refuses
///    minus the Hessian as too ill-conditioned (for example on a ridge toward common dropout where that model is not
///    strictly more likely than the search's point); [`StallReason::Nonstationary`] when the screen finds that the
///    point is not a maximum.
///
/// The fit never reports [`FitStatus::NotIdentified`]: where the data leave a combination of the parameters free (no
/// counted cancellation and one positive time, or cancellations at one time only), the likelihood rises toward a
/// limit model with no free parameter, which rule 2 reports.
///
/// [`Fit::parameters`] are always the search's point and [`Fit::search_log_likelihood`] its total;
/// [`Fit::log_likelihood`] and [`Fit::mean_log_likelihood`] are those of the kept limit model when
/// [`Fit::limit_model`] holds one, and of the search's point otherwise. The rules compare the end of the search with
/// the limit models and, on data with a cancellation at `t = 0`, with the wall; they run no further search. A
/// reported interior maximum is a local one, and the likelihood can have a higher one that the search's starts did
/// not reach.
///
/// # What the status does not show
///
/// - **Two local maxima.** Data with no flat direction can still have two isolated local maxima. The fit reports the
///   higher of those that its five starts reach (derived here from the search, which keeps the best end of its
///   starts); it does not look for another. An observation on one input (a test in the crate's repository, with a
///   program that finds both maxima at 50 digits): the histories `(20.465442291969055, active)`,
///   `(9.003965405250508, cancelled)` and `(0.4842583164796052, cancelled)` with weights 1, 45 and 50 have local
///   maxima at `r = 1.898`, `alpha = 5.39` and at `r = 24.5`, `alpha = 111.6`, with means per unit weight of
///   `-2.528074` and `-2.528387` and survivals `S(100)` of about `3.5e-3` and `1.6e-7`; the fit reports the first.
///   With other weights the two means can agree to 17 digits, and then which one is reported is decided by the
///   search's last digits.
/// - **How close a passing point is to the maximum** (derived here). The Newton screen passes a point whose
///   predicted rise of the mean log likelihood to the maximum is at most `tau = 1e-10 (1 + |l|)`. The total log
///   likelihood is the mean times the total weight `W`, and near a maximum a point `k` standard errors away along
///   one direction lies about `k^2 / 2` below it in the total, so a passing point can lie about `sqrt(2 W tau)`
///   standard errors from the maximum: about `0.0014 sqrt(1 + |l|)` at `W = 1e4` and `0.014 sqrt(1 + |l|)` at
///   `W = 1e6`, and one standard error only when `W (1 + |l|)` exceeds about `5e9`. This is the search's own
///   resolution; the screen does not add to it.
/// - **A cancellation at `t = 0`** ([`Fit::cancellation_at_zero`]). The likelihood of a cancellation at an exact time
///   is the density there, and at `t = 0` that density is `r / alpha`, which has no upper bound. With such a
///   cancellation counted, the likelihood rises without bound as `alpha` falls toward zero with `r` falling like
///   `1 / ln(1 / alpha)` (derived in the README of the answer key `tests/fixtures/exponential_gamma_limits` in the
///   crate's repository): the data have no maximum, and a point the search finds is at best a local maximum. The fit
///   then reports `BoxLimited` (rule 1 above) when the lower wall of its box is at least as likely as the point it
///   would keep, and otherwise that point's status, a local maximum or the common-dropout limit. Times recorded in
///   whole periods and rounded down put every same-period cancellation at `t = 0`. Record such a cancellation at a
///   positive time instead, for example half a period. An observation on three synthetic bases of the answer key
///   above, in whole days rounded down, with the program and a test in the crate's repository: a base of 50
///   customers with 7 cancellations on the first day is `BoxLimited`, and its forecasts refuse; with those
///   cancellations at half a day it is an interior maximum at `r = 0.833`, `alpha = 4.16` days. A base of 30
///   customers with 4 such cancellations goes from `BoxLimited` to an interior maximum at `r = 1.09`,
///   `alpha = 7.38`, and one of 200 customers with 24 stays at the common-dropout limit (rate `0.107` and `0.106`
///   per day). A multi-start search at 50 digits confirms all six statuses.
pub fn fit(histories: &[History]) -> Result<Fit, crate::Error> {
    admit_histories(histories)?;
    let weights = Shares::new(histories);
    let (total, largest) = (weights.total, weights.largest);
    let scale = search_scale(histories, &weights)?;
    let parameters = |z: [f64; 2]| Parameters {
        r: z[0].exp(),
        alpha: scale * z[1].exp(),
    };
    // What the counted histories say before any search: the cancelled share, whether a cancellation is counted, at
    // `t = 0` or at all, and whether the data are flat. See "The status of a fit" above.
    let data = limits::screen(histories, &weights.shares);
    let starts = [[1., 1.], [0.5, 0.5], [2., 2.], [0.2, 0.2], [5., 5.]].map(|p| p.map(f64::ln));
    // The cost is minus the weighted mean log likelihood.
    let search = parallel::minimize(
        &starts,
        BOUNDS,
        ROW_COST.saturating_mul(100 * histories.len() as u64),
        || (),
        |(), z| weights.cost(histories, parameters(z)),
    );
    let (mut solution, penalised) = (search.solution, search.penalised);
    let mut evaluations = search.evaluations;
    // The objective is locally flat to first order. Two searches can reach its
    // stopping tolerance on opposite sides of r = 1, which changes whether the
    // mean exists. Refine only in this narrow region with the analytic score.
    if solution.converged && solution.x[0].abs() <= 1e-5 && penalised == 0 {
        let derivatives = |x| screen::derivatives(x, histories, &weights.shares, scale);
        let norm = |s: [f64; 2]| s[0].abs().max(s[1].abs());
        let mut d = derivatives(solution.x);
        for _ in 0..3 {
            let [[a, b], [c, e]] = d.hessian;
            let Ok(step) =
                crate::cholesky::solver(2, &[-a, -b, -c, -e]).and_then(|s| s.solve(&d.score))
            else {
                break;
            };
            let point = [solution.x[0] + step[0], solution.x[1] + step[1]];
            if point.iter().any(|&z| !(BOUNDS.0 < z && z < BOUNDS.1)) {
                break;
            }
            let next = derivatives(point);
            if norm(next.score) >= norm(d.score) {
                break;
            }
            evaluations += 1;
            let cost = weights.cost(histories, parameters(point));
            if !cost.is_finite()
                || cost - solution.cost > 32. * f64::EPSILON * (1. + solution.cost.abs())
            {
                break;
            }
            solution.x = point;
            solution.cost = cost;
            d = next;
        }
    }
    let bounds = crate::Bound::of(solution.x, BOUNDS, 1e-4, true);
    let search_mean = -solution.cost;
    // The overflow-edge refusal, kept for uniformity with the other fitted modules, cannot trigger here: it needs a
    // value of at least about 9e307, and the weighted mean log likelihood is bounded by the largest term, below
    // about 3e8 inside the search bounds (`|ln r|` at most 12, `|ln alpha|` below 710 for a normal finite `alpha`,
    // `(r + 1) ln(1 + t / alpha)` below `(e^12 + 1) * 1420`).
    if !search_mean.is_finite() || optimizer::at_overflow_edge(penalised, search_mean) {
        return Err(crate::Error::likelihood(
            "The model likelihood could not be calculated. Check for weights or values too large to calculate with.",
        ));
    }
    // The limit models: no dropout without a counted cancellation, common dropout on flat data with one, and
    // otherwise common dropout when its mean is strictly higher than the search's.
    let limit = limits::kept(&data, scale, search_mean);
    let kept_mean = limit.map_or(search_mean, |l| l.mean);
    // On data with a counted cancellation at `t = 0`: whether the best point at the lower wall of `alpha` is at least
    // as likely as the kept point. `wall` exists there, since a cancellation is counted.
    let wall_wins = data.cancellation_at_zero
        && limits::wall(histories, &weights.shares, &data, scale)
            .is_none_or(|w| limits::wall_wins(w.mean, kept_mean));
    // The screens need the derivatives only when neither the wall, nor a kept limit model, nor a nonfinite cost of the
    // search decides the status. A search that met a nonfinite cost cannot happen for admitted data: every cost the
    // search evaluates is finite after the admission check above; the guard stays in case that argument is ever
    // broken.
    let (newton, wall) = if wall_wins || limit.is_some() || penalised > 0 {
        (screen::Screen::Pass, false)
    } else {
        screen::judge(solution.x, histories, &weights.shares, scale, search_mean)
    };
    let status = decide_status(
        wall_wins,
        limit.map(|l| l.model.limit()),
        penalised > 0,
        solution.converged,
        newton,
        wall,
    );
    // Each total is formed as the mean times the total of the relative weights, then times the largest weight.
    Ok(Fit {
        parameters: parameters(solution.x),
        log_likelihood: kept_mean * total * largest,
        mean_log_likelihood: kept_mean,
        status,
        limit_model: limit.map(|l| l.model.public()),
        search_log_likelihood: search_mean * total * largest,
        cancellation_at_zero: data.cancellation_at_zero,
        diagnostics: Diagnostics {
            bounds,
            evaluations,
        },
    })
}

/// The status of a fit, by the rules of "The status of a fit" in the documentation of [`fit`], in their order: the
/// wall of the search box beats the kept point on data with a counted cancellation at `t = 0` (`wall_wins`); a kept
/// limit model and its limit (`limit`); a search that met a nonfinite cost (`nonfinite`); whether the search met its
/// stopping rule (`stopped`); the Newton screen at its end; and the wall test there.
fn decide_status(
    wall_wins: bool,
    limit: Option<ModelLimit>,
    nonfinite: bool,
    stopped: bool,
    newton: screen::Screen,
    wall: bool,
) -> FitStatus {
    use screen::Screen;
    if wall_wins {
        FitStatus::BoxLimited
    } else if let Some(limit) = limit {
        FitStatus::AtModelLimit(limit)
    } else if nonfinite {
        FitStatus::Stalled(StallReason::NonfiniteObjective)
    } else if stopped && newton == Screen::Pass {
        FitStatus::InteriorMaximum
    } else if wall {
        FitStatus::BoxLimited
    } else if !stopped {
        FitStatus::Stalled(StallReason::SolverExhausted)
    } else if matches!(newton, Screen::NotFinite | Screen::Unreliable) {
        FitStatus::Stalled(StallReason::UnstableScore)
    } else {
        FitStatus::Stalled(StallReason::Nonstationary)
    }
}

/// Bounds of the search in `ln r` and `ln(alpha / m)`, with `m` the weighted mean time served.
const BOUNDS: (f64, f64) = (-12., 12.);

/// The refusal of the checked forecasts under [`FitStatus::BoxLimited`].
const BOX_LIMITED: &str = "The exponential-gamma fit is box limited: its search ended on a wall of its search box, \
     or the likelihood rises out of the box toward a cancellation at t = 0, so its parameters are not estimates; no \
     forecast is available.";
/// The refusal of the checked forecasts under [`FitStatus::NotIdentified`], which a fit never reports.
const NOT_IDENTIFIED: &str = "The exponential-gamma fit is not identified: the data leave a combination of its \
     parameters free; no forecast is available.";
/// The refusal of the checked forecasts under [`FitStatus::Stalled`].
const STALLED: &str = "The exponential-gamma fit stalled: its search ended at a point that is not a maximum, or that \
     its checks could not judge, so its parameters are not estimates; no forecast is available.";
/// The refusal of the checked forecasts under a status that names a model limit when [`Fit::limit_model`] does not
/// hold a model of that limit. A fit never returns such a pair; only a fit built inside the crate can.
const NO_LIMIT_MODEL: &str = "The exponential-gamma fit names a model limit but does not hold a limit model of that \
     limit; no forecast is available.";
/// The refusal of the checked forecasts under a qualified status with a mean log likelihood that is not finite.
const FAILED: &str = "The model fit failed or reached a parameter bound; no forecast is available.";

/// What a checked forecast of [`Fit`] returns: the forecast, and the warning that names a model limit when the
/// forecast is that of a limit model.
///
/// The struct is `#[non_exhaustive]`: it cannot be built outside this crate, and later versions may add fields.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FitForecast<T> {
    /// The forecast. Under [`FitStatus::InteriorMaximum`] it is the free function of the same name at
    /// [`Fit::parameters`], with the same bits; under [`FitStatus::AtModelLimit`] it is the forecast of
    /// [`Fit::limit_model`], from that model's own rate ("Forecasts at a model limit" in the module documentation).
    pub value: T,
    /// `None` for a forecast at an interior maximum. Under [`FitStatus::AtModelLimit`], the limit that the status
    /// names: the likelihood is higher at that simpler model than at the point where the search stopped, and the
    /// forecast assumes that the simpler model holds (that no customer cancels, or that every customer cancels at the
    /// same rate). "Forecasts at a model limit" in the module documentation says how far it lay from the forecast of
    /// the search's point on a measured sample.
    pub warning: Option<ModelLimit>,
}

/// Where a checked forecast comes from.
enum Source {
    /// The full model at the search's point, an interior maximum.
    Interior(Parameters),
    /// A limit model, and the limit that the status names.
    Limit(LimitModel, ModelLimit),
}

impl Fit {
    /// The point where the search stopped, under every status; [`Fit::status`] says what it is. It is an estimate
    /// only under [`FitStatus::InteriorMaximum`].
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }
    /// Total frequency-weighted log likelihood of what the fit keeps: that of [`Fit::limit_model`] when the fit keeps
    /// one, and otherwise that of [`Fit::parameters`], equal to [`Fit::search_log_likelihood`]. It is
    /// [`Fit::mean_log_likelihood`] times the total of the weights divided by the largest, times the largest weight.
    /// Not finite, or below the normal range, when the weights are so large or so small that the total is outside
    /// the binary64 range. This fit then still returns its attempt, with a finite `mean_log_likelihood`, while the
    /// other fitted modules of this crate refuse a fit whose total is not finite: here the search uses only scaled
    /// weights, so its parameters do not depend on the scale of the weights and the total plays no part in finding
    /// them. Under [`FitStatus::AtModelLimit`]`(`[`ModelLimit::NoDropout`]`)` it is zero.
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }
    /// Log likelihood per unit weight of what the fit keeps: the limit model's when [`Fit::limit_model`] holds one,
    /// and otherwise the weighted mean over the histories at the returned parameters. It is computed from the
    /// scaled weights and can differ in the last digit from the total divided by the total weight.
    pub fn mean_log_likelihood(&self) -> f64 {
        self.mean_log_likelihood
    }
    /// Whether [`Fit::status`] is [`FitStatus::InteriorMaximum`].
    ///
    /// Returns `true` only when the search met its stopping rule on data with at least one cancellation, no limit
    /// model is kept, no cancellation at `t = 0` lets the lower box wall beat the kept point, and the exact
    /// Newton screen accepts the search's point (including points within `1e-4` of a bound when the wall test
    /// does not apply and the screen accepts an interior quadratic maximum); `false` under
    /// [`FitStatus::AtModelLimit`] (although that status is qualified and its checked forecasts answer from
    /// [`Fit::limit_model`]), [`FitStatus::BoxLimited`], or [`FitStatus::Stalled`].
    pub fn converged(&self) -> bool {
        self.status == FitStatus::InteriorMaximum
    }
    /// How the fit's search ended, and what the fit returns.
    ///
    /// An exponential-gamma fit reports [`FitStatus::InteriorMaximum`],
    /// [`FitStatus::AtModelLimit`] with [`ModelLimit::NoDropout`] or
    /// [`ModelLimit::CommonDropout`], [`FitStatus::BoxLimited`] or
    /// [`FitStatus::Stalled`]; never [`FitStatus::NotIdentified`]. The rules,
    /// in their order, are those of "The status of a fit" in the documentation
    /// of [`fit`].
    pub fn status(&self) -> FitStatus {
        self.status
    }
    /// Whether the checked forecast methods can answer: [`Fit::status`] is qualified
    /// ([`FitStatus::InteriorMaximum`] or [`FitStatus::AtModelLimit`] with its matching [`Fit::limit_model`])
    /// and [`Fit::mean_log_likelihood`] is finite.
    pub fn is_qualified(&self) -> bool {
        self.source().is_ok()
    }
    /// The limit model that the fit keeps, with its own parameter, and `None` when it keeps the search's point. It
    /// is present under every [`FitStatus::AtModelLimit`], and also under [`FitStatus::BoxLimited`] when the
    /// comparison kept the common-dropout model and the lower wall of the search box was then at least as likely
    /// (data with a cancellation at `t = 0`; see [`fit`]). When it is present, [`Fit::log_likelihood`] and
    /// [`Fit::mean_log_likelihood`] are its own.
    pub fn limit_model(&self) -> Option<LimitModel> {
        self.limit_model
    }
    /// The total log likelihood at [`Fit::parameters`], the point where the search stopped, as the search itself
    /// evaluates it, on the scale of [`Fit::log_likelihood`]. It equals [`Fit::log_likelihood`] when
    /// [`Fit::limit_model`] is `None`; with a kept limit model it is lower, or equal by rounding.
    pub fn search_log_likelihood(&self) -> f64 {
        self.search_log_likelihood
    }
    /// Whether a history that the fit counts (a weight whose share is positive) is a cancellation at `t = 0`. The
    /// likelihood of such data has no maximum: it rises without bound as `alpha` falls toward zero, so a maximum
    /// that the search finds is a local one, and the fit compares it with the lower wall of its search box ("The
    /// status of a fit" in the documentation of [`fit`]). The fit sets this flag from the data; nothing reads it
    /// back. A same-day cancellation recorded at a positive time, for example half a period, does not set it.
    pub fn cancellation_at_zero(&self) -> bool {
        self.cancellation_at_zero
    }
    /// The bound side of each search coordinate and the number of evaluations.
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
    /// The source of a checked forecast, or its refusal, by the rules of "Forecasts at a model limit" in the module
    /// documentation.
    fn source(&self) -> Result<Source, crate::Error> {
        match self.status {
            FitStatus::BoxLimited => {
                Err(crate::Error::not_qualified_with(BOX_LIMITED, self.status))
            }
            FitStatus::NotIdentified => Err(crate::Error::not_qualified_with(
                NOT_IDENTIFIED,
                self.status,
            )),
            FitStatus::Stalled(_) => Err(crate::Error::not_qualified_with(STALLED, self.status)),
            FitStatus::InteriorMaximum | FitStatus::AtModelLimit(_)
                if !self.mean_log_likelihood.is_finite() =>
            {
                Err(crate::Error::not_qualified_with(FAILED, self.status))
            }
            FitStatus::InteriorMaximum => Ok(Source::Interior(self.parameters)),
            FitStatus::AtModelLimit(limit) => match self.limit_model {
                Some(model) if model.limit() == limit => Ok(Source::Limit(model, limit)),
                _ => Err(crate::Error::not_qualified_with(
                    NO_LIMIT_MODEL,
                    self.status,
                )),
            },
        }
    }
    /// A checked forecast: `interior` at the parameters of an interior maximum, `limit` from a kept limit model with
    /// the status's limit as the warning.
    fn forecast<T>(
        &self,
        interior: impl FnOnce(Parameters) -> Result<T, crate::Error>,
        limit: impl FnOnce(LimitModel) -> Result<T, crate::Error>,
    ) -> Result<FitForecast<T>, crate::Error> {
        Ok(match self.source()? {
            Source::Interior(p) => FitForecast {
                value: interior(p)?,
                warning: None,
            },
            Source::Limit(model, name) => FitForecast {
                value: limit(model)?,
                warning: Some(name),
            },
        })
    }
    /// The probability that a new customer is still a customer after time `t`. Under
    /// [`FitStatus::InteriorMaximum`] the free function [`survival`] at [`Fit::parameters`], with no warning; under
    /// [`FitStatus::AtModelLimit`] that of [`Fit::limit_model`] (`1` without dropout, `exp(-rate t)` with one common
    /// rate), with the limit as the warning; under every other status an error ("Forecasts at a model limit" in the
    /// module documentation lists the errors).
    pub fn survival(&self, t: f64) -> Result<FitForecast<f64>, crate::Error> {
        self.forecast(
            |p| survival(p, t),
            |model| limit_forecast::survival(model, t),
        )
    }
    /// The probability of still being a customer after a further `horizon`, given time `t` served. Under
    /// [`FitStatus::InteriorMaximum`] the free function [`retention`] at [`Fit::parameters`]; under
    /// [`FitStatus::AtModelLimit`] that of [`Fit::limit_model`] (`1` without dropout, `exp(-rate horizon)` with one
    /// common rate, whatever `t`), with the limit as the warning; under every other status an error.
    pub fn retention(&self, t: f64, horizon: f64) -> Result<FitForecast<f64>, crate::Error> {
        self.forecast(
            |p| retention(p, t, horizon),
            |model| limit_forecast::retention(model, t, horizon),
        )
    }
    /// The expected remaining lifetime given time `t` served, `None` when it is unbounded. Under
    /// [`FitStatus::InteriorMaximum`] the free function [`expected_remaining_lifetime`] at [`Fit::parameters`], where
    /// a fitted `r` within one billionth of 1 counts as 1: `None`. Under [`FitStatus::AtModelLimit`] that of
    /// [`Fit::limit_model`] (`None` without dropout, `Some(1 / rate)` with one common rate), with the limit as the
    /// warning; under every other status an error.
    ///
    /// Do not use this mean when `r` is near 1. It divides by `r - 1`, so a few customers decide it. In a cohort of
    /// about 2,700 customers, one more who cancelled changed the answer from `None` to 3,569. The median,
    /// [`Fit::median_remaining_lifetime`], stayed at 1.00.
    pub fn expected_remaining_lifetime(
        &self,
        t: f64,
    ) -> Result<FitForecast<Option<f64>>, crate::Error> {
        self.forecast(
            |p| {
                let mean = expected_remaining_lifetime(p, t)?;
                Ok(mean.filter(|_| crate::close_fit::above_one(p.r)))
            },
            |model| limit_forecast::expected_lifetime(model, t),
        )
    }
    /// The median remaining lifetime given time `t` served. Under [`FitStatus::InteriorMaximum`] the free function
    /// [`median_remaining_lifetime`] at [`Fit::parameters`]; under [`FitStatus::AtModelLimit`] that of
    /// [`Fit::limit_model`] (`ln 2 / rate` with one common rate, and an error without dropout, where the median is
    /// unbounded), with the limit as the warning; under every other status an error.
    pub fn median_remaining_lifetime(&self, t: f64) -> Result<FitForecast<f64>, crate::Error> {
        self.forecast(
            |p| median_remaining_lifetime(p, t),
            |model| limit_forecast::median_lifetime(model, t),
        )
    }
    /// The discounted expected remaining lifetime given time `t` served, at a continuous discount rate
    /// `continuous_rate`. Under [`FitStatus::InteriorMaximum`] the free function [`discounted_remaining_lifetime`]
    /// at [`Fit::parameters`]; under [`FitStatus::AtModelLimit`] that of [`Fit::limit_model`]
    /// (`1 / continuous_rate` without dropout, `1 / (rate + continuous_rate)` with one common rate), with the limit
    /// as the warning; under every other status an error.
    pub fn discounted_remaining_lifetime(
        &self,
        t: f64,
        continuous_rate: f64,
    ) -> Result<FitForecast<f64>, crate::Error> {
        self.forecast(
            |p| discounted_remaining_lifetime(p, t, continuous_rate),
            |model| limit_forecast::discounted_lifetime(model, t, continuous_rate),
        )
    }
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/exponential_gamma_checks.rs"]
mod checks;
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/exponential_gamma_limit_forecast_checks.rs"]
mod limit_forecast_checks;
