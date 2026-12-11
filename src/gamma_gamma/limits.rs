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

//! The two limit models of the gamma-gamma fit, their fits in closed form, the test of whether a fitted limit model
//! is a local maximum of the full model, the identification rule and the rule that chooses between the two limit
//! models and the search's point. The fit applies them after its search ("The status of a fit" in the module
//! documentation of `gamma_gamma`).
//!
//! # The limit models (derived here)
//!
//! In the model of the 2013 note a customer's purchases are gamma with shape `p` and the customer's rate `nu`, and
//! `nu` is gamma with shape `q` and rate `v` across customers. Equation 1b is the density of the average `m` of `x`
//! purchases. Two paths to the edge of the parameter range keep that density finite and positive:
//!
//! - **A common spend rate**: `q -> inf` and `v -> inf` with `q / v = nu0`. The law of `nu` has mean `nu0` and
//!   variance `nu0^2 / q -> 0`, so every customer has the rate `nu0`; the sum `x m` of `x` purchases is gamma with
//!   shape `p x` and rate `nu0`, and `m` is gamma with shape `k = p x` and rate `x nu0`:
//!   `ln f = k ln(x nu0 m) - x nu0 m - ln Gamma(k) - ln m`.
//! - **No spend variation**: `p -> inf` and `v -> 0` with `p v = kappa`. A purchase of a customer with rate `nu`
//!   has mean `mu = p / nu` and variance `mu^2 / p -> 0`, so `m = mu` whatever `x` is; `1 / mu = nu / p` is gamma with
//!   shape `q` and rate `p v = kappa`, so `m` is inverse gamma with shape `q` and scale `kappa`:
//!   `ln f = q ln kappa - ln Gamma(q) - (q + 1) ln m - kappa / m`.
//!
//! The answer key in `tests/fixtures/gamma_gamma_limit_models` of the crate's repository evaluates equation 1b at
//! `q = 10^80` (or `p = 10^80`) along each path with 240 digits and checks that it agrees with these densities to
//! `1e-30 (1 + M)`, `M` the magnitude of the mean that its README defines.
//!
//! # The fit of a limit model (derived here)
//!
//! The rows are `(x, m, f)` with `f` the customer's weight divided by the total weight; `S = sum f`.
//!
//! The scale has a closed form for each shape. A common rate: the derivative in `nu0` of the weighted mean is
//! `sum f (p x / nu0 - x m)`, zero at `nu0 = p / c` with the purchase-weighted mean `c = sum f x m / sum f x`. No
//! spend variation: the derivative in `kappa` is `sum f (q / kappa - 1 / m)`, zero at `kappa = q c` with the
//! weighted harmonic mean `c = S / sum (f / m)`. In both, write `r = m / c` (a common rate) or `r = c / m` (no
//! spend variation) and `k = p x` or `k = q`; the row's log density at that scale is
//! `k ln(k r) - k r - ln Gamma(k) - ln m`. With `ln Gamma(k) = (k - 1/2) ln k - k + ln sqrt(2 pi) + omega(k)` this
//! is, exactly,
//!
//! `1/2 ln k - ln sqrt(2 pi) - omega(k) - k phi(r - 1) - ln m`, with `phi(y) = y - ln(1 + y) >= 0`.
//!
//! The weighted mean is then `sum over x of W_x (1/2 ln(s x) - omega(s x)) - S ln sqrt(2 pi) - s D - sum f ln m`
//! for the shape `s` (`p` or `q`), with `W_x` the sum of `f` over the rows with that `x` and the deviance
//! `D = sum f x phi(m / c - 1)` for a common rate. No spend variation is the same with one group, `x = 1` and
//! `W_1 = S`, and `D = sum f phi(c / m - 1)`; its density does not depend on `x`.
//!
//! The shape. With `omega'(z) = chi(z) + 1/(2 z)` and `chi(z) = digamma(z) - ln z`, the derivative of the mean in
//! `u = ln s` is `s h(s)` with `h(s) = sum W_x x (-chi(s x)) - D`. Since `chi'(z) = trigamma(z) - 1/z > 0`
//! (`trigamma(z) = sum over j >= 0 of (z + j)^-2 > integral from 0 to inf of (z + t)^-2 dt = 1/z`), `-chi` falls
//! strictly, from `+inf` as `z -> 0` (`-chi(z) ~ 1/z`) to `0` as `z -> inf` (`-chi(z) ~ 1/(2 z)`). So `h` falls
//! strictly from `+inf` to `-D`: when `D > 0` the mean has exactly one maximum in the shape, at the root of `h`;
//! when `D = 0`, every amount of positive weight equals `c`, and the mean rises without bound as the shape grows
//! (the point mass of "The identification rule").
//!
//! Each `phi(r - 1)` is formed from `r - 1 = (m - c) / c` (or `(c - m) / m`) with an exact difference where `r` lies in
//! `[1/2, 2]`, and from the crate's series of `phi` where `|r - 1| <= 1/2`, so no term cancels. Every term of `D` is
//! nonnegative. A rounding of the center `c` by a relative `d` changes `D` only by about `d^2 / 2` times `sum f x`
//! (a common rate) or `S` (no spend variation): as a function of `ln c`, `D` has its minimum at the exact center
//! (derived here from the derivative in `c` above). The mean is then the model's mean at the rounded center, a point
//! of the model.
//!
//! # Solving for the shape
//!
//! The root of `h` in `u = ln s` is sought over the shape's range `(-40, 40)` ([`SHAPE_RANGE`]), wider than the search
//! box `(-12, 12)` of the full model: a limit model's fit is a closed form with a one-dimensional equation, which can
//! be solved where the full model's search cannot go, so that a limit model whose maximum lies beyond `e^12` is fitted
//! at its own maximum. `h` falls strictly for every positive shape (above), so the root stays unique on any range.
//! When `h(e^-40) <= 0` the root lies at or below the lower end of the range, and the fit is reported at `u = -40`
//! with [`Wall::Lower`]; when `h(e^40) >= 0` it lies at or above the upper end, and the fit is reported at `u = 40`
//! with [`Wall::Upper`]. Its mean is then the model's mean at that end, below the model's own maximum. Otherwise a
//! safeguarded Newton method keeps a bracket `[lo, hi]` with `h(lo) > 0 > h(hi)`: it takes the Newton step in `u`
//! when that step lands strictly inside the bracket and is at most half the previous step, and bisects otherwise; it
//! stops when the Newton step or the step taken is at most `4 * 2^-52 * max(1, |u|)` in `u`, returning the point
//! after that step (a Newton step that small ends the search also where it rounds onto the end of the bracket at
//! `u`, which would otherwise send the search to the bisection point), at a point where `h` is exactly zero, or
//! after 100 steps. Bisection alone, from the range's width of 80, reaches the step tolerance within 57 steps, and an
//! accepted Newton step is at most half the step before it, so the limit is a guard. (A bisection point that rounds
//! to a bracket end is a step of at most one unit in the last place of `u`, so the first rule stops it.) A `NaN` of
//! `h` makes the fit absent. The same solver on the search box `(-12, 12)` gives the fits that the first part of the
//! answer key holds.
//!
//! Why `(-40, 40)` (derived here). The closed form is accurate to the rounding of its terms at every shape of the
//! range: each term of the mean is formed to a few units of `2^-53` relative to itself, and none is larger than
//! `1/2 ln(s x) < 32` for `s <= e^40` and `x < 2^32`. What grows with the shape is the effect of the center's
//! rounding: a center rounded by a relative `d` (at most about `2 * 2^-53`) raises `D` by about `d^2 / 2` times
//! `sum f x` (or `S`), so the mean falls below the model's maximum over the center at that shape by about
//! `s d^2 / 2` times `sum f x`: at most about `6e-15 sum f x` at `e^40`, below the searches' stopping margin
//! `1e-10 (1 + |mean|)` while the purchase-weighted mean count `sum f x / S` is below about `1e4`. The same rounding
//! moves the local-maximum test's term by a part that grows like `sqrt(s)` (its section). Beyond `e^40` the limit
//! model leaves the averages a relative spread (`1 / sqrt(p x)` for a common rate, about `1 / sqrt(q)` for no spend
//! variation) below `e^-20`, about `2e-9`: the root lies there only where `D < S e^-40`, averages that agree to about
//! nine digits, and rule 1 of "Two limits and the search's point" refuses them. The lower end is not reached on
//! binary64 data in practice. `ln z - digamma(z)` is the integral from 0 to inf of `e^(-z t) g(t) dt` with
//! `g(t) = 1/(1 - e^-t) - 1/t`, which rises from `1/2` to `1`, so `1/(2 z) < -chi(z) < 1/z`; a root below `e^-40`
//! then needs `D` above `S e^40 / 2`, about `1.2e17 S`, while every term of `D` is at most `f x max(r, ln(1 / r))`
//! with `f x r <= sum f x` (a common rate; `f r <= S` for no spend variation) and `ln(1 / r)` below about `1,420`, so
//! `D` stays below `(n + 1,420) sum f x` for `n` rows, with `sum f x <= 2^32 S`: a common rate needs tens of millions
//! of rows with averages at the ends of the binary64 range, and no spend variation (`D <= (n + 1,420) S`) cannot get
//! there.
//!
//! # The local-maximum test (derived here)
//!
//! Near a limit, the full model's parameters are the limit model's two and `e = 1/q` (a common rate, with
//! `nu0 = q / v` fixed) or `e = 1/p` (no spend variation, with `kappa = p v` fixed), `e >= 0`, with `e = 0` the
//! limit. Expand equation 1b in `e` at fixed limit parameters, with
//! `ln Gamma(z + a) - ln Gamma(z) = a ln z + a (a - 1) / (2 z) + O(z^-2)` and `ln(1 + t) = t - t^2 / 2 + O(t^3)`:
//!
//! - A common rate, with `a = p x`, `y = x nu0 m` and `v = q / nu0`: `q ln v - (a + q) ln(v + x m)` is
//!   `-a ln(q / nu0) - (a + q) ln(1 + y / q) = -a ln(q / nu0) - y + (y^2 / 2 - a y) / q + O(q^-2)`, and
//!   `ln Gamma(a + q) - ln Gamma(q) = a ln q + a (a - 1) / (2 q) + O(q^-2)`, so
//!   `ln f = [the common rate's density] + e ((y - a)^2 - a) / 2 + O(e^2)`, with `y = a r`, `r = m / c`.
//! - No spend variation, with `a = p x`, `z = kappa / m` and `v = kappa / p`: `(a - 1) ln m + a ln x - (a + q)
//!   ln(v + x m)` is `-ln m - q ln(x m) - (a + q) ln(1 + z / a) = -ln m - q ln(x m) - z + (z^2 / 2 - q z) / a +
//!   O(a^-2)`, `q ln v = q ln kappa - q ln p` and `ln Gamma(a + q) - ln Gamma(a) = q ln a + q (q - 1) / (2 a) +
//!   O(a^-2)`, so `ln f = [no spend variation's density] + (e / x) ((z - q)^2 - q) / 2 + O(e^2)`, with `z = q r`,
//!   `r = c / m`.
//!
//! The derivative of the weighted mean in `e` at `e = 0` is therefore
//!
//! `T = 1/2 sum f ((p x)^2 (r - 1)^2 - p x)` (a common rate), `T = 1/2 sum f (q^2 (r - 1)^2 - q) / x` (no spend
//! variation).
//!
//! It is a score test of the limit: under a common rate `y = x nu0 m` is gamma with shape `a` and rate one, with mean
//! `a` and variance `a`; under no spend variation `z = kappa / m` is gamma with shape `q` and rate one; `T` sets the
//! observed squared deviations against the variance the limit model allows. At the limit model's fit its own score is
//! zero (the center and the shape solve their equations), so a step off the limit to a small `e > 0` changes the mean
//! by `T e` to first order. When `T > 0` the fit is not a local maximum of the full model: a finite point of the full
//! model lies above it. When `T < 0` the fit is a strict local maximum of the full model with its limits included:
//! the mean falls at first order in `e` and, by the unique maximum of the profile, at second order in the limit's own
//! parameters, and the mixed terms are smaller than both near the fit. `T = 0` is not decided at first order; the
//! rule counts it as not shown to be a maximum, as it does a `T` that is `NaN`.
//!
//! The crate forms `T = s/2 (s A - B)` ([`LimitFit::inward`]) at the fitted shape `s`, with `A = sum f x^2 (r - 1)^2` and `B = sum f x` (a
//! common rate) or `A = sum f (r - 1)^2 / x` and `B = sum f / x` (no spend variation), each `r - 1` formed as for the
//! deviance (an exact difference where `r` lies in `[1/2, 2]`). `A` and `B` are sums of nonnegative terms, formed to a
//! few units of `2^-53`; the center's rounding by `d` moves each `r - 1` by about `d r`, so `A` by at most about
//! `2 d sqrt(A C)` with `C = sum f x^2 r^2` (or `sum f r^2 / x`): the sign of `T` is that of the exact term except
//! where `|s A - B|` is below about `d sqrt(s C / B)` times `s A + B`, about `3e-7 sqrt(C / B)` at `e^40` and
//! `5e-12 sqrt(C / B)` at `e^20`. A `T` that overflows is `+inf` or `NaN` and fails the test; the exact term is then
//! far above zero. The answer key checks `T` against the mean of equation 1b at `e = 10^-80` less the limit model's
//! mean, times `10^80`, at 240 digits.
//!
//! # The total in the caller's units
//!
//! The rows are the fit's: amounts divided by the monetary scale `sc`. The density of an amount in the caller's
//! unit is that of the divided amount divided by `sc`, so a row's log density in the caller's unit is the divided
//! one less `ln sc`, and the total is `W (mean - S ln sc)` for the total weight `W`: the sum over histories of the
//! weight times the log density, as [`super::Fit::log_likelihood`] reports it.
//!
//! The division rounds each amount once, by a relative `e_i` of at most `2^-53`, and so moves the limit model's mean
//! at its fitted point by `sum f (k (1 - r) - 1) e_i` (a common rate; `q (r - 1) - 1` for no spend variation), at
//! most about `2^-53 sqrt(2 s S sum f x)` (Cauchy-Schwarz, with `sum f k (r - 1)^2` about `2 s D` and `s D <= S` at
//! the root, since `-chi(z) < 1/z`): about `2e-12` per unit weight at `s = e^19` and one purchase per customer, and up
//! to about `5e-8 sqrt(sum f x / S)` at `e^40`. The fit fits the limit models on the caller's own amounts (a monetary
//! scale of one; the center is formed in [`Wide`], so no amount needs dividing), and has none of it.
//!
//! # The identification rule (derived here)
//!
//! When every history of positive weight has the same average `mu` (one history included), the likelihood has no
//! maximum. Each limit model's deviance `D` is then zero at its center `mu`, and its mean
//! `sum W_x (1/2 ln(s x) - omega(s x)) - S ln sqrt(2 pi) - sum f ln m` grows like `S/2 ln s` without bound as the shape
//! `s` grows (`omega(z) -> 0`); the full model comes as close as wanted to each limit model's values, so its
//! supremum is infinite too. It is approached only at the point mass at `mu` (every purchase of every customer has
//! the value `mu`), where `p` and `q` both run to infinity. No point of the full model or of a limit model is a
//! maximum; the data fix `mu` and nothing else, and the two limit models forecast differently for a history with
//! another average (`mu` for a common rate, the history's own average for no spend variation).
//!
//! With two different averages of positive weight the likelihood is bounded (derived here, a sketch). The density of
//! `t = ln(x m / v)` under equation 1b is `e^(a t) (1 + e^t)^-(a + q) / B(a, q)` with `a = p x`, log-concave in `t`,
//! with its mode at `ln(a / q)`; measured from that mode a history sits at `ln m - ln(p v / q)`, which does not
//! depend on `x`, so two different averages sit at two different points of the centred scale, at least `delta / 2`
//! from any common mode for `delta` the distance of their logarithms. A history's density (that of `m` is that of
//! `t` divided by `m`) can grow without bound only where its spread, `trigamma(a) + trigamma(q)` in variance, goes to
//! zero, which needs `q` and `a = p x` to grow; since the counts are fixed, `p` then grows for every history and all
//! spreads fall together, with bounded ratios. A log-concave density with maximum `M` falls at least exponentially,
//! at a rate proportional to `M`, away from its mode, so the history farther from the mode loses about `M delta`
//! while every history gains at most `ln M`, and the total falls to minus infinity. On every other path to the edge
//! the densities stay bounded: with `q` bounded the spread is at least `trigamma(q)`, with `p` bounded it is at least
//! `trigamma(p max x)`, and these paths end at the two limit models, or at a density that goes to zero. Each limit
//! model then has `D > 0` and one finite maximum ("The fit of a limit model"). The answer key checks both cases along
//! the path `p = q -> inf` at high precision.
//!
//! Data in which every history has `x = 1` are not a special case: they are draws from one law, `m / v` beta prime
//! with shapes `p` and `q`, and different parameters give different laws. The key checks an interior maximum with a
//! negative definite Hessian on such a base at 50 digits.
//!
//! The rule the fit can call, [`averages_all_equal`], compares the averages of the histories of positive weight as
//! the caller gave them. Status: `NotIdentified`. That is the careful option: there is no maximum, no
//! parameter of the full model or of either limit model is an estimate, and the checked forecasts would have to
//! choose between two limits that the data cannot rank. The alternative, `AtModelLimit(CommonSpendRate)` with the
//! common rate's fit at the upper end of its range, would forecast `mu` for every history; it is not chosen because
//! it answers for histories with another average, which the data say nothing about. An `Error` is not chosen because
//! the fit has a point to return. The fit fits the limit models on the amounts as the caller gave them, so
//! averages that differ there give a positive `D` in exact arithmetic. On rows divided by a monetary scale, averages
//! that differ as the caller gave them but round to the same divided amount would give both limit models `D = 0` and
//! both shapes at the upper end of their range; the rule of the next section then keeps no limit model, and gives
//! `BoxLimited` when either beats the search's point.
//!
//! # Two limits and the search's point
//!
//! Neither limit model is nested in the other: a common rate removes the spread across customers and keeps the
//! spread of a customer's purchases, whose average then spreads less as `x` grows; no spend variation does the
//! reverse, and its law of `m` does not depend on `x`. The model nested in both is the point mass, whose likelihood
//! is finite only on the data of the identification rule. So the nested step of a BG/NBD fit has no counterpart
//! here. [`choose`] applies this rule (derived here) to the two fitted limit models and the total of the search's
//! point. A limit model is kept only when it is strictly higher than the search's point and is a local maximum of the
//! full model by the test above.
//!
//! 1. **A limit model at an end of its shape's range is never kept.** Its root lies beyond the end, so its total is
//!    below its own maximum, and the range hides more than that. At the upper end `D < S e^-40`: the averages agree
//!    to about nine digits, where two limits at once, the point mass, is near (its likelihood is finite only on equal
//!    averages), and the data can be fitted best by the full model with both spreads small but not zero, at `p` and
//!    `q` both beyond the box, by either limit model beyond `e^40`, or by the point mass's neighbourhood; at those
//!    shapes the center's rounding moves the total and the test's term (above), so the fit does not tell these
//!    apart. The lower end is not reached in practice ("Solving for the shape") and is treated the same way. So when
//!    a limit model at an end of its range has a total strictly higher than the search's point ([`limit_wins`]), the
//!    rule returns [`Choice::BeyondRange`]: the likelihood rises beyond the box toward a point or a limit that the fit
//!    does not hold. Status: `BoxLimited`, with no limit model kept (the careful option; the checked
//!    forecasts refuse). The alternative, naming the limit at its end (for example a common rate, whose forecast,
//!    the pooled center, is the point mass's for every history), is not chosen because the fit cannot show that the
//!    limit, and not a point beyond the range or beyond the box, holds the maximum.
//! 2. Otherwise, of the limit models inside their ranges with a finite total, the leader is no spend variation when
//!    its total exceeds that of a common rate, `t`, by more than `1e-10 (W + |t|)` for the total weight `W`; otherwise
//!    a common rate, or the one inside its range when only one is. The margin is the searches' stopping tolerance,
//!    `1e-10 (1 + |mean|)` on a mean. The two totals are closed forms, accurate to rounding, but the platform's `ln`
//!    and `exp` move their last bits, and the total they are compared with next is known only to that tolerance;
//!    within it the choice does not depend on those bits. A common rate leads on a tie because its forecast for every
//!    history is the pooled center `c`, while no spend variation forecasts each history's own average: where the data
//!    cannot rank the two, the forecast that does not rest on one customer's average alone is the careful one.
//! 3. When the leader's total is not strictly higher than the total of the search's point ([`limit_wins`], with no
//!    tolerance, as a BG/NBD fit compares them; a `NaN` total of the point loses), the rule returns
//!    [`Choice::Search`], and the search's point is judged on its own. The full model reaches a limit model's values
//!    only in the limit, so on a ridge toward a limit the point's total differs from the limit model's by terms that
//!    are typically of order `W / q` or `W / p` at the wall of the search, about `6e-6 W` at `e^12`, far above the
//!    rounding of either total.
//! 4. When the leader is higher than the search's point but fails the local-maximum test (`T >= 0`, or `T` not a
//!    number), the rule returns [`Choice::RisesInward`], and no limit model is kept: a finite point of the full model
//!    lies above the leader, so above the search's point and above the other limit model where that is within the
//!    margin, and the search did not reach it. Status: `BoxLimited`, both when the search's point lies on a wall of
//!    the search box, where the search stopped on its way toward that point or toward the limit, and when the screen
//!    would accept the search's point as an interior maximum: the fit then knows of a point higher than the one it
//!    returns, which it did not reach, and that point lies near the limit, so usually beyond the box. The checked
//!    forecasts refuse. The alternative for an accepted interior point, `InteriorMaximum` (a local maximum, which that
//!    status allows to be not the highest), is not chosen because the forecasts would then answer from a point the
//!    fit knows is not the highest. The alternative, keeping the leader, is not chosen because it is not a maximum and
//!    its parameters estimate nothing.
//! 5. Otherwise the rule returns [`Choice::Limit`] with the leader: a local maximum of the full model with its limits,
//!    strictly higher than the search's point. The other limit model takes no part in this step, whether or not it
//!    is a local maximum: one that fails the test and is lower than the leader by more than the margin shows a point
//!    above itself, not above the leader.
//!
//! Under `Choice::Limit` the status names the kept model's limit, `AtModelLimit(CommonSpendRate)` or
//! `AtModelLimit(NoSpendVariation)`, and the fit's limit model is the kept one with its own parameters, all of them
//! estimates since its shape lies inside its range and it is a local maximum. Its shape can lie beyond the search
//! box: the limit model's parameters are its own, not the full model's.
//!
//! `Choice::BeyondRange` and `Choice::RisesInward` name no limit model: the model that is higher at the end of its
//! range, or the leader that rises inward, need not be the limit near which the maximum lies (on 199 histories at
//! 9.99 and one at 0.50 more on one purchase, a common rate is higher at the end of the search box while the maximum
//! is no spend variation's), so a warning must not be built from it.
//!
//! What the rule does not test. A kept limit model is a local maximum strictly above the search's point; a higher
//! maximum of the full model elsewhere, at a point that neither the search nor the limit's neighbourhood reaches, is
//! not excluded, as for every maximum a search returns. A limit model below the search's point takes no part, whether
//! or not it rises inward.

use super::{
    History, LN_SQRT_2PI, LimitModel, Wide, chi, chi_prime, deviance_series, omega, scale, split,
    two_sum,
};

/// The range of `u = ln s` over which a limit model's shape is solved ("Solving for the shape" in the module
/// documentation): wider than the search box `(-12, 12)` of the full model.
pub(crate) const SHAPE_RANGE: (f64, f64) = (-40., 40.);

/// Which of the two limit models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// One spend rate for every customer: `m` is gamma with shape `p x` and rate `x nu0`.
    CommonSpendRate,
    /// All of a customer's purchases have one value: `m` is inverse gamma with shape `q` and scale `kappa`.
    NoSpendVariation,
}

/// The end of the range of the shape (the shape's wall) at or beyond which the root of the shape equation lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wall {
    /// The lower end of the range (`ln s = -40` for [`SHAPE_RANGE`]): the model's maximum lies at a smaller shape.
    Lower,
    /// The upper end of the range (`ln s = 40` for [`SHAPE_RANGE`]): the model's maximum lies at a larger shape.
    Upper,
}

/// The fit of one limit model on the fit's rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LimitFit {
    pub(crate) kind: Kind,
    /// `ln p` for a common rate, `ln q` for no spend variation; an end of the range when [`LimitFit::wall`] is set.
    pub(crate) log_shape: f64,
    pub(crate) wall: Option<Wall>,
    /// The closed-form center in the rows' amount unit: the purchase-weighted mean `c = p / nu0` for a common
    /// rate, the weighted harmonic mean `c = kappa / q` for no spend variation.
    pub(crate) center: Wide,
    /// The weighted mean log likelihood `sum f ln f(m)` at the fitted shape and center, in the rows' amount unit.
    pub(crate) mean: f64,
    /// `S = sum f`, the sum of the rows' weights.
    pub(crate) fractions: f64,
    /// `T`, the first-order term of the full model's weighted mean log likelihood in `1/q` (a common rate) or `1/p`
    /// (no spend variation) at the fitted shape and center ("The local-maximum test" in the module documentation).
    pub(crate) inward: f64,
}

impl LimitFit {
    /// Whether the fit passes the local-maximum test: `T < 0`, so that a step off the limit into the full model lowers
    /// the likelihood. `T = 0` and a `T` that is `NaN` do not pass.
    pub(crate) fn is_local_maximum(&self) -> bool {
        self.inward < 0.
    }

    /// The total log likelihood in the caller's amount unit, for rows whose amounts are the caller's divided by
    /// `monetary_scale` and whose weights are the caller's divided by `weight`: `weight (mean - S ln monetary_scale)`.
    pub(crate) fn total(&self, weight: f64, monetary_scale: f64) -> f64 {
        weight * (self.mean - self.fractions * monetary_scale.ln())
    }

    /// The fitted model with its parameters in the caller's amount unit, for rows whose amounts are the caller's
    /// divided by `monetary_scale`; `None` when a parameter is not a positive finite binary64 number.
    pub(crate) fn public(&self, monetary_scale: f64) -> Option<LimitModel> {
        let shape = self.log_shape.exp();
        let center = self.center.times(monetary_scale).value();
        let model = match self.kind {
            Kind::CommonSpendRate => LimitModel::CommonSpendRate {
                p: shape,
                rate: shape / center,
            },
            Kind::NoSpendVariation => LimitModel::NoSpendVariation {
                q: shape,
                scale: shape * center,
            },
        };
        let (a, b) = match model {
            LimitModel::CommonSpendRate { p, rate } => (p, rate),
            LimitModel::NoSpendVariation { q, scale } => (q, scale),
        };
        [a, b, center]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
            .then_some(model)
    }
}

/// A sum with its rounding errors carried along (Neumaier's form of compensated summation).
#[derive(Clone, Copy, Default)]
struct Sum {
    high: f64,
    low: f64,
}

impl Sum {
    fn add(&mut self, value: f64) {
        let (high, error) = two_sum(self.high, value);
        self.high = high;
        self.low += error;
    }
    fn value(self) -> f64 {
        self.high + self.low
    }
}

/// `sum c_i a_i` for nonnegative finite `c_i` and positive `a_i`, formed on the `a_i` scaled by the power of two of
/// the largest, so that no product overflows; `None` when the sum is not positive and finite.
fn wide_sum(terms: &[(f64, Wide)]) -> Option<Wide> {
    let top = terms.iter().map(|(_, a)| a.exponent).max()?;
    let mut sum = Sum::default();
    for (c, a) in terms {
        sum.add(c * scale(a.significand, a.exponent - top));
    }
    let value = sum.value();
    (value.is_finite() && value > 0.).then(|| {
        let (significand, exponent) = split(value);
        Wide {
            significand,
            exponent: exponent + top,
        }
    })
}

/// `phi(r - 1) = r - 1 - ln r` for `r = a / b`. Where `r` lies in `[1/2, 2]`, `a - b` is formed exactly on the
/// significands at a common exponent (Sterbenz), so `r - 1` is rounded once; where `|r - 1| <= 1/2` the crate's
/// series of `phi` is used. Elsewhere `phi` is at least `ln 2 - 1/2` and is formed from `r` and `ln r` directly; it
/// is infinite where `r` overflows.
fn deviance(a: Wide, b: Wide) -> f64 {
    let shift = a.exponent - b.exponent;
    if (-1..=1).contains(&shift) {
        let top = scale(a.significand, shift);
        let bottom = b.significand;
        if top >= 0.5 * bottom && top <= 2. * bottom {
            let y = (top - bottom) / bottom;
            return if y.abs() <= 0.5 {
                deviance_series(y)
            } else {
                y - y.ln_1p()
            };
        }
    }
    let ratio = a.over(b);
    (ratio.value() - 1.) - ratio.ln()
}

/// `r - 1` for `r = a / b`: where `r` lies in `[1/2, 2]`, `a - b` is formed exactly on the significands at a common
/// exponent (Sterbenz), as in [`deviance`], so the result is rounded once; elsewhere it is `r` rounded, less one.
fn excess(a: Wide, b: Wide) -> f64 {
    let shift = a.exponent - b.exponent;
    if (-1..=1).contains(&shift) {
        let top = scale(a.significand, shift);
        let bottom = b.significand;
        if top >= 0.5 * bottom && top <= 2. * bottom {
            return (top - bottom) / bottom;
        }
    }
    a.over(b).value() - 1.
}

/// The weighted mean of a limit model as a function of its shape, at a fixed center.
pub(crate) struct Profile {
    kind: Kind,
    center: Wide,
    /// `(x, W_x)`: the sum of the weights of the rows with each repeat count, in increasing `x`; one group
    /// `(1, S)` for no spend variation.
    groups: Vec<(f64, f64)>,
    /// `D`, the weighted deviance of the amounts from the center.
    deviance: f64,
    /// `sum f ln m`.
    log_amounts: f64,
    fractions: f64,
    /// `A` of the local-maximum test: `sum f x^2 (r - 1)^2` (a common rate) or `sum f (r - 1)^2 / x`.
    spread: f64,
    /// `B` of the local-maximum test: `sum f x` (a common rate) or `sum f / x`.
    counts: f64,
}

impl Profile {
    /// The profile of `kind` on `rows` `(x, m, f)` (rows of weight zero are ignored) at the given center, or at the
    /// closed-form center when `center` is `None`. `None` when there is no row of positive weight, or a sum or the
    /// deviance is not finite (amounts whose ratio to the center overflows, for example).
    pub(crate) fn new(kind: Kind, rows: &[(f64, Wide, f64)], center: Option<Wide>) -> Option<Self> {
        let rows: Vec<_> = rows.iter().filter(|r| r.2 > 0.).copied().collect();
        let mut fractions = Sum::default();
        let mut log_amounts = Sum::default();
        for &(_, m, f) in &rows {
            fractions.add(f);
            log_amounts.add(f * m.ln());
        }
        let (fractions, log_amounts) = (fractions.value(), log_amounts.value());
        let center = match (center, kind) {
            (Some(c), _) => c,
            (None, Kind::CommonSpendRate) => {
                let amounts: Vec<_> = rows.iter().map(|&(x, m, f)| (f * x, m)).collect();
                let mut counts = Sum::default();
                for &(x, _, f) in &rows {
                    counts.add(f * x);
                }
                wide_sum(&amounts)?.over(positive(counts.value())?)
            }
            (None, Kind::NoSpendVariation) => {
                let reciprocals: Vec<_> =
                    rows.iter().map(|&(_, m, f)| (f, reciprocal(m))).collect();
                positive(fractions)?.over(wide_sum(&reciprocals)?)
            }
        };
        let mut deviance = Sum::default();
        let mut spread = Sum::default();
        let mut counts = Sum::default();
        let mut groups: Vec<(f64, f64)> = Vec::new();
        match kind {
            Kind::CommonSpendRate => {
                for &(x, m, f) in &rows {
                    deviance.add(f * x * self::deviance(m, center));
                    let t = x * excess(m, center);
                    spread.add(f * t * t);
                    counts.add(f * x);
                }
                let mut counts: Vec<(f64, f64)> = rows.iter().map(|&(x, _, f)| (x, f)).collect();
                counts.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut sum = Sum::default();
                for (i, &(x, f)) in counts.iter().enumerate() {
                    sum.add(f);
                    if counts.get(i + 1).is_none_or(|next| next.0 != x) {
                        groups.push((x, sum.value()));
                        sum = Sum::default();
                    }
                }
            }
            Kind::NoSpendVariation => {
                for &(x, m, f) in &rows {
                    deviance.add(f * self::deviance(center, m));
                    let y = excess(center, m);
                    spread.add(f * y * y / x);
                    counts.add(f / x);
                }
                groups.push((1., fractions));
            }
        }
        let (spread, counts) = (spread.value(), counts.value());
        let deviance = deviance.value();
        (!rows.is_empty() && deviance.is_finite() && log_amounts.is_finite() && fractions > 0.)
            .then_some(Self {
                kind,
                center,
                groups,
                deviance,
                log_amounts,
                fractions,
                spread,
                counts,
            })
    }

    /// `h` and its derivative in `u` at `u = ln s`: `h = sum W_x x (-chi(s x)) - D` and
    /// `dh/du = -sum W_x x (s x) chi'(s x)`.
    fn score(&self, u: f64) -> (f64, f64) {
        let s = u.exp();
        let mut value = Sum::default();
        let mut slope = Sum::default();
        for &(x, w) in &self.groups {
            let k = s * x;
            value.add(-(w * x) * chi(k));
            slope.add(-(w * x) * (k * chi_prime(k)));
        }
        (value.value() - self.deviance, slope.value())
    }

    /// The weighted mean log likelihood at the shape `e^u` and the profile's center.
    pub(crate) fn mean(&self, u: f64) -> f64 {
        let s = u.exp();
        let mut sum = Sum::default();
        for &(x, w) in &self.groups {
            let k = s * x;
            sum.add(w * (0.5 * k.ln() - omega(k)));
        }
        sum.add(-self.fractions * LN_SQRT_2PI);
        sum.add(-s * self.deviance);
        sum.add(-self.log_amounts);
        sum.value()
    }

    /// `T = s/2 (s A - B)` of the local-maximum test at the shape `e^u` and the profile's center.
    pub(crate) fn inward(&self, u: f64) -> f64 {
        let s = u.exp();
        0.5 * s * (s * self.spread - self.counts)
    }

    /// The fit at the root of the shape equation over [`SHAPE_RANGE`], or at the end beyond which the root lies.
    pub(crate) fn fit(&self) -> Option<LimitFit> {
        self.fit_in(SHAPE_RANGE)
    }

    /// The fit at the root of the shape equation over `range` in `ln` shape, or at the end beyond which the root
    /// lies.
    pub(crate) fn fit_in(&self, range: (f64, f64)) -> Option<LimitFit> {
        let start = (self.fractions / (2. * self.deviance)).ln();
        let (log_shape, wall) = match solve(|u| self.score(u), start, range)? {
            Root::Inside(u) => (u, None),
            Root::Wall(Wall::Lower) => (range.0, Some(Wall::Lower)),
            Root::Wall(Wall::Upper) => (range.1, Some(Wall::Upper)),
        };
        let mean = self.mean(log_shape);
        mean.is_finite().then_some(LimitFit {
            kind: self.kind,
            log_shape,
            wall,
            center: self.center,
            mean,
            fractions: self.fractions,
            inward: self.inward(log_shape),
        })
    }
}

/// `1 / a`, rounded once in the significand.
fn reciprocal(a: Wide) -> Wide {
    Wide::new(1.).over(a)
}

/// `value` as a [`Wide`] when it is positive and finite.
fn positive(value: f64) -> Option<Wide> {
    (value.is_finite() && value > 0.).then(|| Wide::new(value))
}

/// Fits the limit model `kind` to the fit's rows `(x, m / scale, weight / total)` over [`SHAPE_RANGE`]; `None` where
/// [`Profile::new`] is `None`, the shape equation gives `NaN`, or the mean is not finite. The rows can also carry the
/// caller's own amounts (a scale of one), which avoids the rounding of the division ("The total in the caller's
/// units" in the module documentation).
pub(crate) fn fit(kind: Kind, rows: &[(f64, Wide, f64)]) -> Option<LimitFit> {
    Profile::new(kind, rows, None)?.fit()
}

/// Where the root of a falling function lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Root {
    Inside(f64),
    Wall(Wall),
}

/// The most steps of [`solve`].
const STEPS: usize = 100;
/// A step of at most this times `max(1, |u|)` ends [`solve`].
const STEP_TOLERANCE: f64 = 4. * f64::EPSILON;

/// The root in `u` of a function `h` that falls on `range`, from its value and derivative `(h, h')`, by the
/// safeguarded Newton method of "Solving for the shape" in the module documentation. `None` when `h` is `NaN` at a
/// point it needs.
pub(crate) fn solve(h: impl Fn(f64) -> (f64, f64), start: f64, range: (f64, f64)) -> Option<Root> {
    let (low, high) = range;
    let at_low = h(low).0;
    let at_high = h(high).0;
    if at_low.is_nan() || at_high.is_nan() {
        return None;
    }
    if at_low <= 0. {
        return Some(Root::Wall(Wall::Lower));
    }
    if at_high >= 0. {
        return Some(Root::Wall(Wall::Upper));
    }
    let (mut lo, mut hi) = (low, high);
    let mut u = if start > lo && start < hi {
        start
    } else {
        0.5 * (lo + hi)
    };
    let mut last = hi - lo;
    for _ in 0..STEPS {
        let (value, slope) = h(u);
        if value.is_nan() {
            return None;
        }
        if value == 0. {
            return Some(Root::Inside(u));
        }
        if value > 0. {
            lo = u;
        } else {
            hi = u;
        }
        let newton = u - value / slope;
        let tolerance = STEP_TOLERANCE * u.abs().max(1.);
        // A Newton step below the tolerance ends the search, also where it rounds onto the bracket end `u`.
        if (newton - u).abs() <= tolerance && newton >= lo && newton <= hi {
            return Some(Root::Inside(newton));
        }
        let next = if newton > lo && newton < hi && (newton - u).abs() <= 0.5 * last {
            newton
        } else {
            lo + 0.5 * (hi - lo)
        };
        let step = (next - u).abs();
        if step <= tolerance {
            return Some(Root::Inside(next));
        }
        last = step;
        u = next;
    }
    Some(Root::Inside(u))
}

/// The identification rule of the module documentation: whether every history of positive weight has the same
/// average `m`, compared as the caller gave it; then the likelihood has no maximum. `false` without a history of
/// positive weight.
pub(crate) fn averages_all_equal(histories: &[History]) -> bool {
    let mut counted = histories.iter().filter(|h| h.weight > 0.);
    let Some(first) = counted.next() else {
        return false;
    };
    counted.all(|h| h.m == first.m)
}

/// The searches' stopping tolerance on a mean, `1e-10 (1 + |mean|)`, as a margin on a total: `1e-10 (W + |t|)`.
pub(crate) const KEEP_MARGIN: f64 = 1e-10;

/// A fitted limit model with its total in the caller's unit ([`LimitFit::total`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fitted {
    pub(crate) fit: LimitFit,
    pub(crate) total: f64,
}

/// What [`choose`] keeps.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Choice {
    /// No limit model is higher than the search's point: the search's point is judged on its own.
    Search,
    /// The leader of the limit models inside their ranges is higher than the search's point and a local maximum:
    /// the fit keeps it.
    Limit(Fitted),
    /// A limit model at an end of its shape's range has a total above the search's point: the likelihood rises
    /// beyond the box. The fit keeps no limit model. No limit is named: the model at the end of its range need not be
    /// the limit near which the maximum lies.
    BeyondRange,
    /// The leader is higher than the search's point but not a local maximum of the full model: a finite point lies
    /// above it, which the search did not reach. The fit keeps no limit model. No limit is named, for the same
    /// reason as under [`Choice::BeyondRange`].
    RisesInward,
}

/// The rule of "Two limits and the search's point" in the module documentation, for the fitted limit models
/// `common` and `none`, the total `search` of the search's point and the total weight `weight`:
/// [`Choice::BeyondRange`] when a limit model at an end of its range has a finite total strictly above `search`;
/// otherwise the leader of the limit models inside their ranges with a finite total, no spend variation when its
/// total exceeds that of a common rate by more than `KEEP_MARGIN (weight + |t|)`, `t` the common rate's total, else a
/// common rate, or the only one; [`Choice::Search`] when there is none or its total is not strictly above `search`;
/// [`Choice::RisesInward`] when it fails the local-maximum test ([`LimitFit::is_local_maximum`]);
/// [`Choice::Limit`] with it otherwise.
pub(crate) fn choose(
    common: Option<Fitted>,
    none: Option<Fitted>,
    search: f64,
    weight: f64,
) -> Choice {
    let finite = |f: Option<Fitted>| f.filter(|f| f.total.is_finite());
    let (common, none) = (finite(common), finite(none));
    let at_end =
        |f: Option<Fitted>| f.is_some_and(|f| f.fit.wall.is_some() && limit_wins(f.total, search));
    if at_end(common) || at_end(none) {
        return Choice::BeyondRange;
    }
    let inside = |f: Option<Fitted>| f.filter(|f| f.fit.wall.is_none());
    let leader = match (inside(common), inside(none)) {
        (Some(c), Some(n)) => {
            if n.total > c.total + KEEP_MARGIN * (weight + c.total.abs()) {
                n
            } else {
                c
            }
        }
        (Some(f), None) | (None, Some(f)) => f,
        (None, None) => return Choice::Search,
    };
    if !limit_wins(leader.total, search) {
        Choice::Search
    } else if leader.fit.is_local_maximum() {
        Choice::Limit(leader)
    } else {
        Choice::RisesInward
    }
}

/// Whether a limit model's total `limit` wins over the total `point` of the search's point: only when it is
/// strictly higher, so that equality keeps the search's point; a total of the point that is `NaN` loses to any
/// finite limit total.
pub(crate) fn limit_wins(limit: f64, point: f64) -> bool {
    point.is_nan() || point < limit
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/gamma_gamma_limit_checks.rs"]
mod tests;
