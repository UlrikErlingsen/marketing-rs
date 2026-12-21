//! BG/NBD for irregular repeat purchases, without a spending model.
//!
//! Supply [`History`] fields `repeat_purchases` (`x`) after acquisition,
//! `last_repeat_age` (`tx`) from acquisition to the last repeat purchase, and
//! `observed_age` (`T`), in one time unit. Include customers with no repeats.
//! History weights pool identical customers; a single-history likelihood or
//! prediction does not multiply its answer by that weight. How a fit uses the
//! weights is under "Weighted fits" below.
//! Observation age must be positive, with `0 <= tx <= T`. Prior-only, zero-age
//! histories are outside this API's accepted range. With no repeats, `tx` must be zero.
//!
//! Active customers buy according to a stationary Poisson process with gamma
//! heterogeneity. Permanent dropout occurs after purchases with beta-distributed
//! probability, independently of purchase rate. Seasonality, marketing effects,
//! changing customer behavior and reactivation are outside the model. Do not use
//! it for contractual cancellations. Estimates require representative histories
//! and enough repeat-purchase variation; a successful optimizer is not evidence
//! that these assumptions hold. Extreme parameter magnitudes are not qualified.
//!
//! The zero-repeat convention gives probability active = 1. A zero horizon has
//! zero expected purchases. Outputs are conditional means, not individual
//! prediction intervals or monetary values.
//!
//! # Numerical limits of the forecast
//!
//! The forecast is equation 10 of the source, evaluated in one of two ways.
//!
//! - Within `|a - 1| <= 1/64`, a series with the factor `a - 1` removed. At
//!   `a = 1` it gives the continuous limit. It returns an error when its rounding
//!   estimate exceeds 1e-11 of the expected purchases if active. After such a
//!   refusal, a positive purchase-count mixture answers zero-repeat histories
//!   with `tx = 0` and `0 < r <= 1` when its whole-tail and rounding allowance
//!   fits the same 1e-11 tolerance.
//! - Elsewhere, the ordinary forecast described below, which returns a value only
//!   when an enclosure shows it within 1e-9 of the model's exact value.
//!
//! The forecast series have a 100,000-term cap. The ratio `horizon / (alpha + T)`
//! helps determine the work. It is independent of the time unit in the model, but
//! rounding can change the term count. A measured case, with `r = 0.243`,
//! `alpha = 4.414`, `a = 2.3`, `b = 2.426`, `x = 0` and `T = 39` weeks: the
//! Euler series uses all 100,000 terms at a horizon of 168,254 weeks, 3,876 times
//! `alpha + T`, about 3,200 years. Beyond it the untransformed series answers,
//! with 99,123 terms at 184,000 weeks, and at 188,000 weeks, 4,330 times
//! `alpha + T`, the forecast refuses. Inside the near-one band the forecast
//! refuses at a horizon of 1e9 for `r = 1.1`, `alpha = 2`, `a = 1`,
//! `b = 2.8`, `T = 3`. For the first customer, a monthly walk of 12,000 months,
//! about 52,000 weeks, stays below the cap; other parameters reach it sooner or
//! later. Nonrepresentable time combinations and nonfinite calculated
//! values return errors. Inside `|a - 1| <= 1/64`, the positive purchase-count
//! mixture covers only `x = 0`, `tx = 0`, and `0 < r <= 1`, so ordinary
//! `r > 1` inputs (including moderate `r` around `15..=25` over ordinary
//! horizons such as 26 to 52 weeks) or long horizons that bring
//! `horizon / (alpha + T + horizon)` close to one can still refuse with
//! `"unstable BG/NBD near-one series or numerical range"` even where just
//! outside the band (`|a - 1| > 1/64`) answers: for example `(0, 0, 13)` with
//! `b = 0.76`, `a = 1.0` refuses at `r = alpha = 50` for `h = 13, 26, 52` (and
//! at band endpoints `a = 63/64`, `65/64` for `h = 52`), while `a = 0.98` and
//! `1.02` answer (`3.720122398365241` and `3.5273631619523016`); `r = alpha = 25`
//! answers `2.397528977952734` at `h = 13` and refuses at `h = 26, 52`;
//! `r = alpha = 15` answers through `h = 52` and refuses at `h = 104`; and
//! `r = alpha = 1000` on `(3, 10, 13)` refuses at `h = 13`. Version 0.2.0 answered some of the
//! long-horizon `r <= 1` cases. For example, `r = 0.1704`, `alpha = 5.92`,
//! `a = 1.012`, `b = 7.727`, `x = 0`, `T = 2.383` answered at horizon 100 and
//! refused from horizon 108 in versions 0.2.1 and 0.2.2. That input is one draw
//! of a seeded pseudo-random sample of log-uniform parameters, rounded to four
//! significant digits, and not a fit to any data. The positive-mixture
//! fallback (which covers `x = 0`, `tx = 0`, `0 < r <= 1`) now answers it. At
//! horizon 200 it returns 2.146765109831461, where
//! the value at 60 digits is 2.1467651098325126, a relative error of 4.9e-13.
//! The near-one band keeps its own tolerance and has no enclosure.
//!
//! # The ordinary forecast
//!
//! The forecast first computes a candidate, exactly as version 0.2.2 did: the
//! Euler-transformed hypergeometric series when its rounding guard passes,
//! otherwise the untransformed series with its own rounding check, and for a
//! zero-repeat history that both refuse a short alternating series of the
//! posterior. Version 0.2.2 returned the candidate. The guard does not cover the
//! final subtraction `1 - weight * series`, and it treats the rounded shapes of
//! the Euler series, such as `a + b - r - 1`, as exact. So it also accepted values
//! that were far from the model's value: on the 103 short- and long-horizon keys
//! in `tests/fixtures/bgnbd_accuracy` of the crate's repository, 71 of the
//! values of version 0.2.2 were more than 1e-9 off, the shortest horizons with
//! no correct digit.
//!
//! The forecast now encloses the model's exact value, computed from the exact
//! binary64 inputs, between two binary64 numbers. Every operation of an
//! enclosure rounds its end points outwards, from the formation of `r + x`,
//! `a + b + x` and the time ratio to the final products. The routes, tried in
//! order: a one-pass bound of the rounding of the candidate's own series; the
//! alternating series of the posterior expectation `E[(1 - (1 + p u)^-(r+x)) / p]`
//! over `p ~ Beta(a, b + x)`, with `u = horizon / (alpha + T)` (the posterior is
//! derived here: given that the customer is active, the likelihood of the
//! history factorises as `lambda^x e^(-lambda T) (1 - p)^x`, so the beta prior on
//! `p` updates to `Beta(a, b + x)`); interval
//! recurrences of the Euler and the untransformed series; and the posterior
//! series at any horizon, whose remainder after `N` terms is at most its first
//! omitted term by Taylor's theorem. Then:
//!
//! - When an enclosure shows that every field of the candidate is within 1e-9 of
//!   the exact value, the forecast returns the candidate bit for bit. For a value
//!   below `2^-1022` the allowance is absolute, `1e-9 * 2^-1022`: a binary64
//!   number cannot hold 1e-9 relative precision there.
//! - When an enclosure proves the conditional mean more than 1e-9 off, the
//!   forecast takes the untransformed series in place of an Euler candidate, or
//!   else the midpoint of the enclosure, and returns it only when the same rule
//!   holds for it and for its product with the probability of being active.
//! - When no enclosure qualifies the candidate or proves it wrong, the forecast
//!   refines an enclosure of the conditional mean by the posterior series, for at
//!   most 256 terms, until its midpoint `m` qualifies at
//!   2.5e-10: `max(m - lo, hi - m) <= 2.5e-10 lo`, with the end points rounded
//!   outwards. The exact value `y` lies in `[lo, hi]`, so
//!   `|m - y| <= 2.5e-10 lo <= 2.5e-10 y` (derived here). It returns `m` only
//!   when the forecast built from it, with the same probability of being active,
//!   passes the same check of all three fields against 1e-9.
//! - Otherwise it refuses.
//!
//! This guarantee is derived here, and it is conditional. It assumes IEEE
//! binary64 arithmetic with rounding to nearest and gradual underflow, and that
//! the platform's `exp` and `ln_1p` return a normal result within four machine
//! epsilons of the exact one. Rust does not promise that bound, so the guarantee
//! is not a portable proof. Under rounding to nearest, an operation whose exact
//! result `x` is a normal number returns `x (1 + d)` with `|d| <= u = 2^-53`.
//! Two facts follow from that model and are derived here. First, such an
//! operation moves the logarithm of its result by `|ln(1 + d)| <= -ln(1 - u)`,
//! and `-ln(1 - u) = u + u^2/2 + ... <= u + u^2 + ... = u/(1 - u)`. Second, a sum
//! formed term by term, `s'_k = (s'_(k-1) + t_k)(1 + d_k)`, differs from the exact
//! sum by at most `u/(1 - u)` times the sum of the computed partial sums
//! `|s'_k|`: step `k` adds the error `(d_k / (1 + d_k)) s'_k`.
//!
//! Error variants from this rule:
//!
//! - `"unqualified BG/NBD original-parameter enclosure"`: no enclosure qualifies
//!   the candidate or proves it wrong within 100,000 terms and no enclosure is
//!   narrow enough for its midpoint, a replacement does not meet the rule, or the
//!   enclosure of the probability of being active rejects the probability that
//!   the forecast computed.
//! - `"unqualified BG/NBD active-posterior enclosure"`: the probability of being
//!   active of a repeat history cannot be enclosed.
//!
//! In a pseudo-random sample of 300,000 forecasts whose inputs are built from
//! exact binary64 operations, in eight families (ordinary, wide, the corner of
//! the fit box, large repeat counts, zero and one repeat, near `a = 1`, tiny and
//! long horizons, large `r`), with parameters from about 1e-12 to 2e12, repeat
//! counts up to `u32::MAX` and horizons from about 8e-22 to 5e15, 11,467 values
//! of version 0.2.2 refuse now. Each of them has at
//! least 8.4 million repeat purchases (10,132 of them), 1,000 or more repeat
//! purchases or a parameter outside 1e-4 to 1e4 (1,020), or a horizon of 1e5
//! weeks or more (315). In the same sample 115,452 forecasts change against
//! version 0.2.2 in at least one field: 60,693 in the conditional mean, and
//! 68,146 in the probability of being active (below). Where both versions check
//! the forecast, a positive horizon outside the near-one band (52,777 of them),
//! the largest change of a field is 9.985e-10 relative, within the derived bound
//! of 2e-9 below. Where neither checks it, at horizon zero and inside the band,
//! the earlier probability in 0.2.2 was up to 8.8e-6 off. 282 forecasts that
//! previously refused with `"unstable BG/NBD hypergeometric series"` now answer,
//! within 6.3e-12 on the 113 of them that mpmath resolved. On sampled cases of
//! the 300,000-forecast benchmark where version 0.2.2 differed or refused: of
//! 240 sampled refusals resolved at 110 digits in mpmath (172 resolved), 152 of
//! version 0.2.2's values were more than 1e-9 off and 20 within it; of 365
//! sampled changes in the conditional mean (357 resolved), every value of version
//! 0.2.2 was 1.01e-9 to 7.1e6 relative off, and every enclosed value here is
//! within 5.6e-10.
//!
//! A candidate whose error lies within about 1e-5 of the allowance, between
//! about 0.99999e-9 and 1.00001e-9, can be neither qualified nor proved wrong
//! with binary64 end points. For such a candidate the forecast returns the
//! midpoint of a narrower enclosure, by the rule above, within 2.5e-10 of the
//! exact conditional mean, or refuses when it finds none. Example:
//! `r = 8.935821462095497`, `alpha = 80.77814651041318`,
//! `a = 6.171999213973479e-6`, `b = 8866065.392940124`, `x = 3`,
//! `tx = 39.42857142857143`, `T = 41.285714285714285`, at horizon
//! 160.88392857142856, which is 37 months of 365.25/12/7 weeks. The parameters
//! are a converged fit of a simulated customer base in which almost no customer
//! drops out, not of a published data set. Version 0.2.2 returned
//! 15.731780372449942 for the expected purchases if active, 0.99999905e-9 from
//! the exact 15.731780356718176; the midpoint here is 15.731780356811537,
//! 5.9e-12 from the exact value. Such inputs lie near the corner of the fit
//! box, `a` near `e^-12` and `b` near `e^16`, where customer bases with little
//! visible dropout fit, and such fits are realistic. On the 13 knife-edge
//! forecasts of `tests/fixtures/bgnbd_boundary_fits` in the crate's repository,
//! the conditional mean is within 1.16e-10 of the key.
//!
//! # The probability of being active
//!
//! The probability of being active is derived here as the expectation of (A2)
//! over the joint posterior (A5) of Fader, Hardie and Lee (2005, *Marketing Science*),
//! yielding the reciprocal of the denominator of equation (10),
//! `1 / (1 + a / (b + x - 1) ((alpha + T) / (alpha + tx))^(r + x))` for `x > 0`
//! (also stated as equation (2) in Fader, Hardie and Lee, December 2008,
//! "Computing P(alive) Using the BG/NBD Model", technical note, not peer reviewed).
//! The forecast forms its log odds as
//! `ln a - ln(b + (x - 1)) + (r + x) ln_1p((T - tx) / (alpha + tx))`. The
//! difference `x - 1` is exact, so a small `b` keeps its digits at `x = 1`, and
//! the time ratio enters through `ln_1p` of `(T - tx) / (alpha + tx)`, so a large
//! `alpha` does not round the ratio to a number near one before its logarithm is
//! taken. Version 0.2.2 formed `ln(b + x - 1)` and
//! `ln((alpha + T) / (alpha + tx))`. The first lost the digits of a small `b`:
//! at `b = 1e-8` (`r = 0.243`, `alpha = 4.414`, `a = 0.793`, `x = 1`, `tx = 20`,
//! `T = 39`) the probability was 6.1e-9 relative too low, where it is now
//! 2.3e-15 off, and with `b = 1e-17` and `T = 38` it came out as zero, where the
//! exact value is 6.3469933014597478e-18 and this version is 2.3e-15 off. The
//! second loses digits when `alpha` is large: at fits of regular buyers, with
//! `alpha` near the upper bound of the fit box and `r` in the millions, the
//! rounding of the ratio, multiplied by `r + x`, put the probability up to
//! 1.84e-9 off on the key named below, and the forecast at a positive horizon refused
//! such customers.
//!
//! This repair changes only the probability of being active, and the expected
//! purchases through it: the conditional mean keeps its bits. The expected
//! purchases stay within the 1e-9 allowance, which the forecast checks for every
//! answer at a positive horizon outside the near-one band. Where version 0.2.2
//! also checked it, the two lie within 1e-9 of the same exact value and so
//! differ by at most 2e-9 of it (derived here). Because only the probability is
//! repaired, the expected purchases can move slightly either way: where the
//! earlier error of the probability had cancelled part of the error of the
//! conditional mean, the product moves slightly farther from the exact value,
//! and then carries the conditional mean's own error. Observations, not bounds,
//! each on data in the crate's repository, measured against version 0.2.2 with
//! `tools/reference/bgnbd_boundary_fits/measure.py`:
//!
//! - The twelve regular-buyer bases of `tests/fixtures/bgnbd_customer_bases`
//!   (3,372 histories), at the parameters of their fits and at horizons 0, 13,
//!   26, 39, 52, 78 and 104 weeks: the largest error of the probability fell to
//!   1.7e-14 (vs 1.84e-9 from `ln((alpha + T) / (alpha + tx))`).
//! - The 297 forecasts of `tests/fixtures/bgnbd_boundary_fits` (fits at the alpha
//!   bound, at the corner of the fit box, with one repeat purchase and a small
//!   `b`): the largest error of the probability fell to 1.4e-14.
//! - On the 300,000-forecast sample above, every evaluated probability in 0.3.0
//!   stays within 2.7e-13 of the exact value.
//!
//! At horizon zero, inside the near-one band and in
//! [`Predictor::probability_active`] the probability is returned without an
//! enclosure. Inside the near-one band a forecast refuses when the probability
//! is positive and its product with the conditional mean falls below the normal
//! range. In the whole-range block of the sample, 20 near-one forecasts with one
//! repeat purchase and `b` from about 4e-323 to 2.7e-64 refuse for that reason
//! now, where earlier versions returned a probability of exactly zero. For 18 of
//! them that zero was wrong, since the exact probability is positive and above
//! the absolute allowance `1e-9 * 2^-1022`; for the other 2 the exact probability
//! lies below that allowance, so the zero was admissible there.
//!
//! # Many horizons, and the covariance of a fit
//!
//! [`Predictor`] forecasts one history at many horizons, one horizon at a time
//! with [`Predictor::predict`] or [`LANES`] at a time with
//! [`Predictor::predict_lanes`]. For each horizon it returns what [`predict`]
//! returns, the same bits or the same error; it does the work that does not
//! depend on the horizon once.
//!
//! A fit whose status is [`FitStatus::InteriorMaximum`] carries
//! [`Fit::log_covariance`], the inverse of the observed information in the log
//! parameters, formed from the exact Hessian of "The Newton screen and the wall
//! test" ("The covariance of a fit" below). It is absent for any other status,
//! when the crate's Cholesky solver refuses minus that Hessian, and when an
//! entry of the inverse overflows; its documentation gives the details
//! and the accuracy.
//!
//! # The status of a fit
//!
//! [`Fit::status`] says what the fit returns, as a [`FitStatus`]. After its
//! search ("The time unit of the search", "Weighted fits") the fit also fits
//! the nine limit models of "The limit models" below, and keeps the one with
//! the highest total log likelihood when that total is strictly higher than the
//! total at the search's point, or in its place a limit model nested in it
//! whose total lies at most `1e-10 (W + |t|)` below that highest total `t` (a
//! tie rule at the searches' stopping tolerance, given there).
//!
//! Second search from starts near the limit models. On data that pass the
//! identification rule below (data that are `NotIdentified` are not searched,
//! since no point can change their status), the fit then runs one more search
//! of the full model on the times of the kept search, with the same objective,
//! optimiser and search box, from one start near each limit model that the fit
//! fitted (the seven limit models other than immediate dropout, which
//! identified data rule out). Each start lies three log units inside the search
//! box along that limit's path ("The limit models" below): gamma rates and beta
//! shapes keep the limit model's own coordinates; a common purchase rate `mu`
//! becomes `ln r = 3`, `ln alpha = 3 - ln mu`; a common dropout probability `m`
//! becomes `a + b = e^3` with `a / (a + b) = m`, and a polarized share `a + b =
//! e^-3`; no dropout becomes `ln a = -3`, `ln b = 0` (and immediate dropout,
//! when present, `ln a = 0`, `ln b = -3`); each coordinate is clamped into
//! `[-12, 16]`. The best end of those starts replaces the first search's end
//! only when both hold:
//!
//! - its weighted mean cost is lower than the first end's mean cost `m` by more
//!   than `1e-10 (1 + |m|)` (the margin of the fit's choice between its two
//!   time scales; a failed second search with nonfinite cost never wins); and
//! - where the first comparison kept a limit model, re-comparing the already
//!   fitted limit models against the new end changes the outcome (either no
//!   limit model is kept, or a different model, point or total is kept).
//!
//! When the second end replaces the first, [`Fit::parameters`] and
//! [`Fit::search_log_likelihood`] update to that end (scaling `alpha` back to
//! the caller's time unit, and refusing with the nonfinite-likelihood error if
//! the new total overflows on the caller's weight scale). Otherwise the fit
//! keeps every bit of the first search's end. All status rules below, the exact
//! covariance and the checked forecasts then apply unchanged to the kept end.
//! The status is decided in this order:
//!
//! 1. [`FitStatus::NotIdentified`] when no history that the fit counts has
//!    three or more repeat purchases (`x >= 3`), or two (`x = 2`) with the last
//!    one before the end of its observation (`tx < T`, compared as the caller
//!    gave them). The fit counts a history when its weight divided by the
//!    largest weight is positive (see "Weighted fits"), so a history of weight
//!    zero does not count, and neither does one whose weight is so small
//!    against the largest that the ratio rounds to zero. This rule wins over a
//!    kept limit model.
//! 2. [`FitStatus::AtModelLimit`] when the fit keeps a limit model. The status
//!    names the dropout limit of that model ([`ModelLimit::NoDropout`],
//!    [`ModelLimit::CommonDropout`] or [`ModelLimit::PolarizedDropout`]) when
//!    its dropout law is not beta, also when its purchase rate is common as
//!    well, and otherwise [`ModelLimit::CommonPurchaseRate`]. A fit never
//!    reports [`ModelLimit::ImmediateDropout`]: it fits that model only on data
//!    without a counted history of `x >= 2`, which rule 1 makes
//!    `NotIdentified` first; such a fit can still hold it in
//!    [`Fit::limit_model`]. [`Fit::limit_model`] holds the kept
//!    model with its own parameters, so a caller sees both limits of a model
//!    that has two.
//! 3. [`FitStatus::InteriorMaximum`] when the kept search met its stopping rule
//!    and the Newton screen of "The Newton screen and the wall test" passes at
//!    its point.
//! 4. [`FitStatus::BoxLimited`] when the wall test of that section passes: the
//!    point lies within 1e-4 of a wall of the search box in some log parameter,
//!    the likelihood rises out of the box in each such parameter, and the
//!    Newton screen passes on the others.
//! 5. [`FitStatus::Stalled`] otherwise: with [`StallReason::SolverExhausted`]
//!    when the search did not meet its stopping rule; with
//!    [`StallReason::UnstableScore`] when the screen could not judge the point,
//!    because a score or Hessian entry is not finite or the crate's Cholesky
//!    solver refuses minus the Hessian as too ill-conditioned; and with
//!    [`StallReason::Nonstationary`] when the screen finds that the point is not
//!    a maximum. A BG/NBD fit does not report [`StallReason::NonfiniteObjective`]:
//!    a search that finds no finite likelihood is an error.
//!
//! What the fit returns under each status. [`Fit::parameters`] are always the
//! point where the kept search stopped, and [`Fit::search_log_likelihood`] is
//! their total. They are estimates under `InteriorMaximum` only. Under
//! `AtModelLimit` the estimates are those of [`Fit::limit_model`], and
//! [`Fit::parameters`] are where the search stopped, often on the way to that
//! limit; under the other statuses they are not estimates.
//! [`Fit::log_likelihood`] is the total of what the fit keeps: that of the limit
//! model whenever [`Fit::limit_model`] holds one, under `AtModelLimit` and also
//! under `NotIdentified`, and that of the search's point otherwise. Under
//! `NotIdentified` with a kept limit model it can be lower than
//! [`Fit::search_log_likelihood`] by the search's rounding (see "The limit
//! models").
//! [`Fit::converged`] is `true` exactly when the status is `InteriorMaximum`,
//! and only then can [`Fit::log_covariance`] be present. The checked forecast
//! [`Fit::predict`] answers for `InteriorMaximum`, from [`Fit::parameters`],
//! and for every `AtModelLimit`, from [`Fit::limit_model`] with a warning that
//! names the limit ("Forecasts at a model limit" below); it refuses under every
//! status that is not qualified.
//!
//! What the rules do not test. The fit compares its kept search's end (after
//! the fixed starts and, on identified data, the starts near the fitted limit
//! models) with the fitted limit models, and nothing else. A reported limit
//! model or interior maximum can therefore still lie below a higher point of
//! the likelihood, at another point of the box or toward another limit, where
//! neither search went; the status says only that the likelihood is not higher
//! at the points the fit compared.
//! Observation, on named samples (Linux x86_64): on the 20,000 small
//! bases of `tools/reference/bgnbd_two_starts` (seed 20261124, 2 to 30
//! customers, unequal weights) and 35 large bases
//! (`tools/reference/bgnbd_two_starts/generate.py large` together with
//! `tools/reference/bgnbd_second_search/large_seeds.py`, 100 to 100,000
//! customers, each a concatenation of small bases whose fit ends at
//! `AtModelLimit(CommonDropout)`), the independent multi-start search
//! `tools/reference/bgnbd_second_search/oracle.rs` and 50-digit certification
//! `certify.py` in the crate's repository (up to 192 Halton starts, the fixed
//! starts, and starts near the oracle's own limit fits, with a 60-digit second
//! route in `second_route.py`) found a higher interior maximum before the
//! second search for at least 77 of the 20,000 small bases (65 of 17,078 at
//! `AtModelLimit(CommonDropout)`, 6 of 348 at `AtModelLimit(NoDropout)`, 4 of
//! 175 at `AtModelLimit(PolarizedDropout)`, 2 of 1,896 at `InteriorMaximum`,
//! and 0 of 12 at `CommonPurchaseRate` and 491 at `NotIdentified`) and 0 of
//! the 35 large bases. After the second search, 0 of the 20,000 small bases
//! and 0 of the 35 large bases remain missed against that oracle: all 77
//! missed small bases become `InteriorMaximum` at the certified maximum, and
//! every other fit of the two samples keeps every bit. Every count, before and
//! after, is a lower bound on its sample: the oracle can miss a higher point
//! too, and the 35 large bases come from one generator.
//! Each limit model is fitted from three starts (and not refitted from the
//! second search's end) and can itself end below its own highest point. The
//! second search runs on the kept search's time scale only, so the fit stays
//! dependent on the time unit as "The time unit of the search" describes.
//! Where the search ran so far along a ridge toward a limit that the totals of
//! its point and of the limit model differ only by rounding, for example with
//! `a` at the lower wall of its box and `b` at the upper one, the last bits of
//! the two totals decide between `AtModelLimit` and `BoxLimited` or `Stalled`,
//! so that choice can change with the platform's maths library and with the
//! order of the rows. The Newton screen judges the point to the search's own
//! tolerance: a point that the search left short of a maximum by more than that
//! tolerance is `Stalled` with `Nonstationary`, also when the maximum is near.
//!
//! Why the first rule holds (derived here). The likelihood of one history, as
//! [`log_likelihood`] evaluates it, is
//!
//! `L = Gamma(r + x) alpha^r / Gamma(r) * B(a, b + x) / B(a, b) * ((alpha + T)^-(r + x) + [x > 0] a / (b + x - 1) * (alpha + tx)^-(r + x))`,
//!
//! with `B` the beta function and `[x > 0]` one for a history with a repeat
//! purchase and zero otherwise. The dropout shapes `a` and `b` enter only
//! through `B(a, b + x) / B(a, b)`, the product of `(b + j) / (a + b + j)` over
//! `j = 0, ..., x - 1`, and through `a / (b + x - 1)`. For `x = 0` the product is
//! empty and the second term is absent, so `a` and `b` do not enter at all. For
//! `x = 1` the product is `b / (a + b)` and the second factor is `a / b`, so the
//! two terms carry `b / (a + b)` and `a / (a + b)`, which depend on `a` and `b`
//! only through `a / b`. For `x = 2` and `tx = T` the two terms carry the same
//! time factor, and their dropout factors add up to
//! `(B(a, b + 2) + B(a + 1, b + 1)) / B(a, b) = B(a, b + 1) / B(a, b) = b / (a + b)`
//! by the recurrence `B(u, v + 1) + B(u + 1, v) = B(u, v)` of the beta
//! function, at `u = a` and `v = b + 1`; again only `a / b` enters. (In the
//! notation of "The limit models" below, `M(0, 2) + M(1, 1)`, the mean of
//! `(1 - p)^2 + p (1 - p)`, is `M(0, 1)`.) So when no counted history has
//! `x >= 3`, or `x = 2` with `tx < T`, the total
//! likelihood is the same at `(r, alpha, c a, c b)` as at `(r, alpha, a, b)` for
//! every `c > 0`: only `a / b` is identified, the information in the log
//! parameters has the zero direction `(0, 0, 1, 1)`, and no point is an
//! isolated maximum. Where the search stops along that line depends on its
//! starts and on rounding. The forecast is not a function of `a / b` alone, so
//! two equally likely points give different forecasts, and the checked forecast
//! refuses. A history with `x = 2` and `tx < T` brings in the factor
//! `b (b + 1) / ((a + b) (a + b + 1))` with a time factor of its own, and one
//! with `x >= 3` and `tx = T` the factor `B(a, b + x - 1) / B(a, b)`, the
//! product of `(b + j) / (a + b + j)` over `j = 0, ..., x - 2`; each changes
//! along that line, and the rule does not apply. The rule compares `tx` with
//! `T` as the caller gave them: dividing both by the time scale of "The time
//! unit of the search" rounds equal numbers alike, so a history with `tx = T`
//! keeps it on the divided times. That does not prove that the parameters are then
//! identified: the rule is a sufficient condition for `NotIdentified`, and a fit
//! that passes it can still have a likelihood that is nearly flat in some
//! direction. The rule counts a history by its weight ratio alone, so a counted
//! history that lifts the rule but whose contribution to the total log likelihood is lost
//! to rounding, against histories of much larger weight, makes the fit pass the
//! rule although the likelihood as calculated is as flat along that line as
//! without it: the rule is sufficient, not necessary. The same holds for a
//! history with `x = 2` whose `tx` lies below `T` by so little that its two
//! time factors round alike. The tests in
//! `tests/fit_status.rs` of the crate's repository check the line through
//! [`log_likelihood`] and the different forecasts through [`predict`] at one
//! history.
//!
//! # The limit models
//!
//! The likelihood of one history above is, written another way (derived here),
//!
//! `L = G(x, T) M(0, x) + [x > 0] G(x, tx) M(1, x - 1)`,
//!
//! where `G(x, t)` is the mean of `lambda^x e^(-lambda t)` over the purchase
//! rates `lambda` of active customers, `Gamma(r + x) alpha^r / (Gamma(r)
//! (alpha + t)^(r + x))` for gamma rates, and `M(i, j)` is the mean of
//! `p^i (1 - p)^j` over the dropout probabilities `p`, `B(a + i, b + j) /
//! B(a, b)` for beta probabilities: `M(1, x - 1)` is `B(a, b + x) / B(a, b)`
//! times `a / (b + x - 1)`. The first term is a customer still active at `T`,
//! the second one who left right after the purchase at `tx`.
//!
//! A limit model replaces a mixing law by a simpler one. One common purchase
//! rate `mu`, the limit of the gamma law as `r` and `alpha` grow with
//! `r / alpha = mu`, gives `G(x, t) = mu^x e^(-mu t)`. The dropout laws are one
//! common probability `m`, the limit as `a + b` grows with `a / (a + b) = m`,
//! with `M(i, j) = m^i (1 - m)^j`; a polarized law, a share `m` of customers
//! with `p = 1` and the rest with `p = 0`, the limit as `a + b` goes to zero with
//! `a / (a + b) = m`, with `M(i, j) = m [j = 0] + (1 - m) [i = 0]`; no dropout,
//! `p = 0`, the limit as `a` goes to zero, with `M(i, j) = [i = 0]`; and
//! immediate dropout, `p = 1`, the limit as `b` goes to zero, with
//! `M(i, j) = [j = 0]`. Here `[j = 0]` is one when `j = 0` and zero otherwise.
//! Two purchase laws and five dropout laws make ten models; gamma rates with
//! beta probabilities is the full model, and the other nine are the limit
//! models, [`Dropout`] and [`PurchaseRates`] in [`LimitModel`]. That each
//! simpler law is the limit of its mixing law along the path named is derived
//! here; the answer key `tests/fixtures/bgnbd_limit_models` in the crate's
//! repository checks every limit likelihood of its cases against the full
//! model along that path at high precision.
//!
//! Which data rule a limit model out (derived here). Under immediate dropout a
//! history with `x >= 2` has `M(0, x) = M(1, x - 1) = 0`: a customer who leaves
//! at the first chance makes at most one repeat purchase. The fit leaves that
//! model out of the comparison when a counted history has `x >= 2`, which is
//! every fit that is not `NotIdentified` and some that are. Every other limit model gives every
//! history a positive likelihood at every one of its points.
//!
//! How each limit model is fitted. On the times of the kept search ("The time
//! unit of the search"), by the same search as the full model, with its
//! stopping rule, over its own coordinates: `ln r` and `ln alpha` or `ln mu`,
//! and `ln a` and `ln b` or the log odds `ln(m / (1 - m))`. `ln r`, `ln alpha`,
//! `ln a` and `ln b` keep the box `[-12, 16]`; `ln mu` and the log odds run over
//! `[-28, 28]`, the range that `ln r - ln alpha` and `ln a - ln b` cover in the
//! full model's box. Each search starts from three points of the full model
//! projected onto its coordinates (`ln mu = ln r - ln alpha`, log odds
//! `ln a - ln b`): the kept search's point, and the second and third of the
//! fixed starts of the full search from the plain median observation age. These
//! choices are this crate's own. For gamma purchase rates without dropout
//! and at most 512 repeats per counted history, a final Newton step refines
//! the two log parameters. It uses the purchase score and Hessian. The step
//! must stay inside the search box, move each coordinate by less than 1e-4
//! and preserve the mean log likelihood within rounding.
//!
//! The comparison. The totals compared are over the relative weights (each
//! weight divided by the largest) and in the caller's time unit: a model's
//! weighted mean log likelihood on the kept search's times, times the total of
//! the relative weights, less `sum(w x) ln c` for that search's time scale `c`.
//! The conversion holds for every model, because a common rate gives
//! `mu^x e^(-mu t) = c^-x (c mu)^x e^(-(c mu) (t / c))`, the factor `c^-x` that
//! "The time unit of the search" derives for gamma rates (derived here). The
//! search's point is evaluated by the same arithmetic as the limit models,
//! which forms `r ln alpha - (r + x) ln(alpha + t)` as
//! `-r ln(1 + t / alpha) - x ln(alpha + t)` and `ln(b + x - 1)` with `x - 1`
//! added to `b` in one rounding. Both stay accurate where the search's own
//! objective loses digits: it forms `r ln alpha` and `(r + x) ln(alpha + t)`
//! apart and subtracts them, and on a ridge toward a common purchase rate, with
//! `r` and `alpha` near `e^16`, each is about 1.4e8 and rounds by up to about
//! 1.6e-8, so a history's term can lose several times that, of the order of
//! 1e-7 (derived here from the size of the terms); and it forms `(b + x) - 1`, which loses about
//! the unit roundoff divided by `b`, about 4e-11 at `b = e^-12`, for each
//! history with `x = 1`. For a history with more than 512 repeat purchases the
//! kernel forms the rising factorials as differences of `ln Gamma`, which lose
//! more digits than the sums it uses below that count where `r` is large, as
//! near `e^16`; this can decide only a tie at the level of rounding. The highest of the
//! nine limit totals wins among them, the earlier in the order no dropout,
//! common, polarized and immediate dropout with gamma rates, then a common rate
//! with beta, no, common, polarized and immediate dropout, on a tie; the fit
//! keeps it only when it is strictly higher than the total of the search's
//! point, and keeps the search's point on equality. When a limit model nested
//! in the winner, one whose laws are the winner's or their limits (one rate for
//! gamma rates; no or immediate dropout for any other dropout law; one or a
//! polarized probability for beta dropout), has a total at most
//! `1e-10 (W + |t|)` below the winner's total `t`, with `W` the total of the
//! relative weights, and strictly above the search's point, the fit keeps that
//! nested model instead, the one with the fewest coordinates and the earlier in
//! the order above on a tie. This is a tie rule of this crate at the searches'
//! stopping tolerance. A nested model is the limit of the winner's model along
//! a path of its parameters (derived here), so the winner's highest total is at
//! least the nested model's, and where the winner's own point runs toward that
//! limit, as a polarized share that runs toward zero runs toward no dropout,
//! the two totals differ only by where the searches stopped. The margin is the
//! searches' stopping tolerance, `1e-10 (1 + |m|)` on a mean `m`, that is about
//! `1e-10 (W + |t|)` on a total ("The time unit of the search"). That tolerance
//! bounds the spread of a search's last simplex, not its distance from the
//! highest point, which can be larger ("What the rules do not test" above):
//! the rule does not show that the two highest totals are equal, only that the
//! searches did not separate them. Without it the status would name the limit
//! that the searches' last bits decide. [`Fit::log_likelihood`] is
//! then the kept limit model's total times the largest weight, and
//! [`Fit::search_log_likelihood`] is always the search's own total, as the fit
//! reported it before the limit models. The two come from different
//! arithmetic, so `search_log_likelihood` can exceed `log_likelihood` of a kept
//! limit model by the search's rounding, of the sizes given above per history.
//! This happens where the two are equal up to that rounding: on a ridge toward
//! a limit, and on data that are `NotIdentified`, where the full model and the
//! limits of common and polarized dropout share their highest value along the
//! line of equal `a / b` (derived under "The status of a fit").
//!
//! # Forecasts at a model limit
//!
//! Under [`FitStatus::AtModelLimit`] the checked forecast [`Fit::predict`]
//! returns the forecast of the kept [`Fit::limit_model`], from that model's own
//! parameters, never from [`Fit::parameters`], with
//! [`FitPrediction::warning`] set to the limit. The warning means that the data
//! reach the boundary of BG/NBD: the simpler model fits them at least as well
//! as the kept search's end, and the forecast assumes that the simpler model
//! holds, for example that every customer buys at the same rate, or that no
//! customer leaves. Even after the second search from starts near the fitted
//! limit models ("The status of a fit"), a reported limit can still be lower
//! than an interior maximum that neither search reached, and the forecast is
//! then that of the lower model, which can differ much from that of the higher
//! one ("The status of a fit" gives the measured lower-bound counts on named
//! samples before and after the second search, 77 of 20,000 small bases and 0
//! of 35 large bases before, 0 after, with the programs that measure them).
//! This crate has not measured how well such a forecast predicts
//! later purchases, and states no accuracy claim for it.
//!
//! The forecasts (derived here). For a history `(x, tx, T)`, write the
//! likelihood as under "The limit models", `A + B` with `A = G(x, T) M(0, x)`
//! and `B = [x > 0] G(x, tx) M(1, x - 1)`. The probability of being active at
//! `T` is `A / (A + B)`, or `1 / (1 + e^d)` with `d = ln B - ln A`; it is one
//! for `x = 0`, since a customer can leave only after a repeat purchase. Given
//! that the customer is active, the weight `lambda^x e^(-lambda T) (1 - p)^x`
//! of `A` factorises, so the rate and the dropout probability are independent
//! with the laws of the prior times `lambda^x e^(-lambda T)` and times
//! `(1 - p)^x`. A customer with rate `lambda` and probability `p` who is active
//! at `T` makes the `(n + 1)`-th of the `N ~ Poisson(lambda h)` purchase events
//! in `(T, T + h]` exactly when `N >= n + 1` and he stayed through `n` chances
//! to leave, so he makes `sum over n >= 0 of P(N >= n + 1) (1 - p)^n =
//! E[(1 - (1 - p)^N) / p] = (1 - e^(-lambda p h)) / p` purchases in expectation,
//! and `lambda h` at `p = 0`. The forecast is the mean of that over the laws
//! given activity. With `u = h / (alpha + T)` and, for gamma rates, the law of
//! `lambda` given activity gamma with shape `r + x` and rate `alpha + T`, so
//! that the mean of `e^(-lambda v)` is `(1 + v / (alpha + T))^-(r + x)`:
//!
//! | Dropout law given activity | Gamma rates `r`, `alpha` | One rate `mu` |
//! |---|---|---|
//! | `p = 0`: no dropout, and polarized with `x >= 1` | `(r + x) u` | `mu h` |
//! | `p = m`: one probability | `(1 - (1 + m u)^-(r + x)) / m` | `(1 - e^(-mu m h)) / m` |
//! | `p = 1` with probability `m`, else 0: polarized with `x = 0` | `(1 - m) r u + m (1 - (1 + u)^-r)` | `(1 - m) mu h + m (1 - e^(-mu h))` |
//! | `p = 1`: immediate dropout with `x = 0` | `1 - (1 + u)^-r` | `1 - e^(-mu h)` |
//! | `Beta(a, b + x)`: beta dropout | the full model | `sum over k >= 1 of P(N = k) W_k` |
//!
//! In the last cell `N ~ Poisson(mu h)` and `W_k` is the sum over `n < k` of
//! `w_n = (b + x)_n / (a + b + x)_n`, the mean of `(1 - p)^n` under
//! `Beta(a, b + x)`, with `(c)_n = c (c + 1) ... (c + n - 1)`; it is the sum
//! above with the two sums exchanged. A polarized customer who has made a
//! repeat purchase and is active is one who never leaves, and with `x = 0` the
//! prior is unchanged. In `d`, the purchase law gives
//! `(r + x) ln(1 + (T - tx) / (alpha + tx))` for gamma rates and
//! `mu (T - tx)` for one rate, and the dropout law gives `ln a - ln(b + x - 1)`
//! for beta, `ln(m / (1 - m))` for one probability and for polarized dropout
//! with `x = 1`; with no dropout, and polarized dropout with `x >= 2`, `B = 0`
//! and the probability is one.
//!
//! Each of these is the limit of the full model's forecast along the path of
//! "The limit models" that leads to the model: the law of `lambda` given
//! activity, gamma with mean `(r + x) / (alpha + T)` and variance `(r + x) /
//! (alpha + T)^2`, tends to the point `mu` as `r` and `alpha` grow with
//! `r / alpha = mu`, and `Beta(a, b + x)` tends to the point `m` as `a + b` grows
//! with `a / (a + b) = m`, to the point 0 as `a` goes to zero with `b` fixed or,
//! for `x >= 1`, as `a + b` goes to zero, and for `x = 0` to the two-point law of
//! the polarized model; the moments that the forecast takes converge with them
//! (derived here). The answer key `tests/fixtures/bgnbd_limit_forecasts` in the
//! crate's repository checks every formula by a second route that sums or
//! integrates over the mixing law instead, and checks that equation 10 of the
//! source, evaluated at points along each path, closes in on it; a test checks
//! that [`predict`] near each limit closes in on the forecast of the limit
//! model.
//!
//! Refusals. Immediate dropout gives a history with `x >= 2` probability zero,
//! and for `x = 1` it gives the probability of being active zero while the law
//! of `p` given activity, `Beta(a, 1)` along the path `b -> 0`, depends on `a`,
//! which the limit model does not have; the forecast refuses both with
//! `"The BG/NBD limit model of immediate dropout gives a history with two or
//! more repeat purchases probability zero, ..."`. A fit keeps that model only on
//! data without a counted history of `x >= 2`, which are `NotIdentified`, so the
//! checked forecast refuses there before. With one rate and beta dropout the
//! forecast refuses when `mu h`, formed in binary64, exceeds 65,536, with
//! `"The BG/NBD limit model of one purchase rate with beta dropout needs more
//! than 65,536 expected purchase events ..."`: the sum then needs more than
//! about 68,000 terms. At one purchase a week, 65,536 weeks are about 1,260
//! years; the bound is this crate's own choice. A value that is not finite
//! refuses with `"The BG/NBD limit forecast exceeds the finite numerical
//! range."`, and a limit model with a parameter outside its range, which a fit
//! does not return, with `"The BG/NBD limit model has a parameter outside its
//! range; ..."`. The checks of the history and the horizon are those of
//! [`predict`], with the same messages.
//!
//! How each formula is evaluated, and its accuracy (derived here, under the
//! assumptions of "The ordinary forecast", with `exp_m1` and `ln` added to the
//! functions assumed within four machine epsilons, and with `u = 2^-53`).
//! `1 - (1 + q u)^-n` is formed as `-exp_m1(-n ln_1p(q u))` and `1 - e^-v` as
//! `-exp_m1(-v)`; `ln_1p` of a positive argument, `1 - e^-v` for `v >= 0`, sums
//! of positive terms, products and quotients each pass a relative error on
//! with a factor of at most one, so each closed form of the table is within
//! `24 u` of its exact value at the binary64 inputs, to first order, where each
//! value formed on the way is a normal number. Where one is not, at horizons far
//! below any time unit, the forecast takes the first-order form of the cell
//! (derived here). With gamma rates, when `h / (alpha + T)` is below `2^-1022`,
//! every cell is `(r + x) h / (alpha + T)` (polarized and immediate dropout
//! reach that cell only with `x = 0`), with the ratio formed from `h 2^1000` and
//! the product multiplied by `2^-1000`, both exact; with gamma rates and one
//! probability `m`, `(r + x) h / (alpha + T)` when `m h / (alpha + T)` is below
//! `2^-1022`, and `(r + x) ln(1 + m h / (alpha + T)) / m` when the numerator of
//! that is; with one rate and one probability, `mu h` when `mu h m` is below
//! `2^-1022`. The error of each step, with `n = r + x` and `z` the product
//! below `2^-1022`: `1 - (1 + z)^-n` lies between `n z (1 - (n + 1) z / 2)` and
//! `n z`, from `(1 + z)^-n >= 1 - n z` and from `1 - e^-v >= v - v^2 / 2` at
//! `v = n ln(1 + z) >= n (z - z^2 / 2)`, so the first form is high by at most
//! `(n + 1) z / (2 - (n + 1) z)` relative, below `2^-53` for `r + x < 2^969`;
//! and `(1 - e^-v) / v` lies between `1 - v / 2` and 1, so the other two are
//! high by less than `2^-1023` relative. With their roundings each such form is
//! within `16 u` of the exact value, or within a few times `2^-1074` where it is
//! itself below `2^-1022`. In the cells of polarized and immediate dropout,
//! `r ln(1 + u)` below `2^-1022` leaves the term `1 - (1 + u)^-r` below it as
//! well, with an error of a few times `2^-1074`; that is at most a few `u`
//! relative to a cell that is a normal number, and within the absolute
//! allowance below otherwise;
//! the same holds for `mu h` below `2^-1022` with one rate. A fit returns `r` at most `e^16` and `x`
//! is at most `2^32 - 1`, so `r + x` stays far below `2^969` for every limit
//! model that a fit returns; for a larger `r`, which only a model changed by
//! hand can have, the bound below is not derived. `1 - m` is
//! formed from the binary64 `m`; it is exact for `m >= 1/2`. The log odds
//! `ln(m / (1 - m))` is `ln m - ln_1p(-m)`, `ln(b + x - 1)` adds the exact
//! `x - 1` to `b`, and the time ratio enters through `ln_1p`, as in the forecast
//! of the full model; each part of `d` is then within `16 u` of its own size,
//! so `d` is within `16 u (1 + |G| + L)` absolutely, with `G` the purchase part
//! of `d` and `L` the sum of the absolute values of the logarithms in its
//! dropout part. The probability, `e^-d / (1 + e^-d)` for `d > 0` and
//! `1 / (1 + e^d)` otherwise, has a relative error of at most `1 - P` times the
//! error of `d`, plus `10 u`. Where it is a normal number, `d <= 745`; `L` is at
//! most about 2,200 and `|G| <= d + L`, so the probability is within about
//! `1e-11` relative. The sum of the last cell has positive terms only. Its
//! Poisson weights are formed relative to the weight at the mode `floor(mu h)`
//! by the recurrences `P(N = k + 1) = P(N = k) mu h / (k + 1)` and back, and the
//! sum is divided by the total of the weights formed, so no weight underflows
//! or overflows; it stops on each side of the mode at the first weight below
//! `2^-60` of the mode's, and the weights left out add less than `1e-15` of the
//! sum (derived from their geometric decay beyond that point, at most about
//! `9.2 sqrt(mu h)` terms from the mode). Each `w_n` is formed by `n` steps of
//! at most `5 u` each and each `W_k` by `k` more additions; the rounding of
//! `b + x` moves each `w_n` by at most `n u`, since the derivative of
//! `ln w_n` in `ln(b + x)` lies between 0 and `n`. So with `K` the last index
//! and `M` the number of terms summed, the sum is within `(7 K + 10 M + 4) u`
//! relative, about `6e-11` at the bound of 65,536 and `4e-13` at `mu h = 100`. The expected purchases are the product of the
//! probability and the conditional mean, within the sum of their errors plus
//! `u`; where the probability is below the normal range they are formed as
//! `e^(ln P + ln E)` from the logarithm `-ln(1 + e^d)` of the probability, which
//! keeps their relative accuracy where they are normal. So where a field is a
//! normal number it is within `1e-10` relative of the limit model's exact value
//! at the binary64 inputs, and below the normal range within `1e-9 * 2^-1022`
//! absolutely, the allowance of the forecast of the full model. The key's test
//! applies these bounds case by case. Unlike [`predict`], the forecast at a
//! limit forms no enclosure and makes no check of its own while it runs: the
//! bound is a derivation, conditional on those assumptions.
//!
//! # The Newton screen and the wall test
//!
//! Let `g` and `H` be the score and the Hessian of the weighted mean log
//! likelihood in `(ln r, ln alpha, ln a, ln b)` at the kept search's point `z`,
//! on that search's times, and `tau = 1e-10 (1 + |l|)` with `l` the weighted
//! mean log likelihood there, the tolerance of the search's own stopping rule
//! on that mean. The Newton screen passes when minus the Hessian is positive
//! definite by the crate's Cholesky solver, which also refuses a matrix whose
//! condition number, scaled to a unit diagonal, exceeds `1e10`; when the Newton
//! step `d = (-H)^-1 g` leaves every coordinate of `z + d` strictly inside
//! `(-12, 16)`; and when the gain that the step predicts, `g'd / 2`, lies in
//! `[0, tau]`. The wall test takes the coordinates of `z` within 1e-4 of a wall
//! of the box; it passes when there is at least one, when at each of them `g`
//! points out of the box (positive at the upper wall, negative at the lower),
//! and when the Newton screen passes on the other coordinates alone. These
//! tests and their tolerances are this crate's own choice; `tau` is the
//! search's tolerance, and the margin of 1e-4 and the condition limit are those
//! the crate already uses.
//!
//! The derivatives, in closed form (derived here). Write the likelihood of a
//! history as `e^u1 + e^u2` with `u1 = ln G(x, T) + ln M(0, x)` and, for
//! `x > 0`, `u2 = ln G(x, tx) + ln M(1, x - 1)`; with `g1`, `g2`, `H1` and `H2`
//! their derivatives and `w2 = 1 - w1 = e^u2 / (e^u1 + e^u2)`, the history adds
//! `w1 g1 + w2 g2` to the score and `w1 H1 + w2 H2 + w1 w2 (g1 - g2) (g1 - g2)'`
//! to the Hessian, each times its relative weight, and the sums are divided by
//! the total of the relative weights. With `s = a + b` and every sum over
//! `j < x` unless named otherwise:
//!
//! - `ln G(x, t)` in `(ln r, ln alpha)` has the score
//!   `(sum r / (r + j) - r ln(1 + t / alpha), (r t - x alpha) / (alpha + t))`
//!   and the Hessian entries `sum r j / (r + j)^2 - r ln(1 + t / alpha)`,
//!   `r t / (alpha + t)` and `-(r + x) alpha t / (alpha + t)^2`.
//! - `ln M(0, x) = sum (ln(b + j) - ln(s + j))` in `(ln a, ln b)` has the score
//!   `(-a sum 1 / (s + j), a b sum 1 / ((b + j) (s + j)))` and the Hessian
//!   entries `-a sum (b + j) / (s + j)^2`, `a b sum 1 / (s + j)^2` and
//!   `a b sum (j (a + j) - b^2) / ((b + j)^2 (s + j)^2)`.
//! - `ln M(1, x - 1) = ln(a / s) + sum over j < x - 1 of
//!   (ln(b + j) - ln(s + 1 + j))`. The first term has the score `(b / s, -b / s)`
//!   and the Hessian entries `-a b / s^2`, `a b / s^2` and `-a b / s^2`; the
//!   sum, over `j < x - 1`, has the score
//!   `(-a sum 1 / (s + 1 + j), b (a + 1) sum 1 / ((b + j) (s + 1 + j)))` and
//!   the Hessian entries `-a sum (b + 1 + j) / (s + 1 + j)^2`,
//!   `a b sum 1 / (s + 1 + j)^2` and
//!   `b (a + 1) sum (j (a + 1 + j) - b^2) / ((b + j)^2 (s + 1 + j)^2)`.
//! - `g1 - g2` is formed directly as
//!   `(-r ln(1 + (T - tx) / (alpha + tx)), (r + x) alpha (T - tx) / ((alpha + T) (alpha + tx)), -1, b / (b + x - 1))`,
//!   and `w2 / w1 = e^delta` with
//!   `delta = ln a - ln(b + x - 1) + (r + x) ln(1 + (T - tx) / (alpha + tx))`.
//!
//! Each sum depends only on `x` and the parameters, so the fit forms them once,
//! running `j` up to the largest repeat count of a counted history: the work is
//! proportional to the number of histories plus that count. The answer key
//! `tests/fixtures/bgnbd_limit_models` in the crate's repository checks the
//! score and Hessian against a numerical differentiation of the likelihood at
//! 50 digits. The fit uses these derivatives for its status and, at an
//! interior maximum, for [`Fit::log_covariance`] ("The covariance of a fit"
//! below).
//!
//! # The covariance of a fit
//!
//! Derived here. Let `H` be the Hessian of the weighted mean log likelihood
//! `m(z) = sum_i rho_i l_i(z) / W` in `z = (ln r, ln alpha, ln a, ln b)`, over
//! the weight ratios `rho_i = w_i / w` (`w` the largest weight, `W` the total
//! of the ratios), at the kept search's point on its own times: the matrix that
//! the Newton screen gives to the crate's Cholesky solver as `-H`. The total
//! log likelihood over the caller's weights is `w W m(z)` plus a constant (the
//! `-sum(w x) ln c` of "The time unit of the search", which has no derivative),
//! so the total observed information is `I = -w W H`, and its inverse is
//! `(-H)^-1 / (W w)`. The fit forms it as `((-H)^-1 / W) / w`, entry by entry
//! in that order, from the inverse that the solver returns. The search's log
//! parameters differ from the caller's only by `ln c` added to `ln alpha`, a
//! translation, so the matrix is the covariance in the caller's log
//! parameters.
//!
//! The rule. The covariance is returned when the status is
//! [`FitStatus::InteriorMaximum`], the solver accepts `-H` (every entry of its
//! lower triangle finite, every diagonal entry positive, every pivot positive
//! and above `4 eps` times its diagonal entry, `eps` = `f64::EPSILON`, the
//! inverse finite, and the 1-norm condition number of `-H` scaled to a unit
//! diagonal at most `1e10`), and every entry of the result is finite. The
//! solver's module documentation derives the floor of the pivots from J.
//! Demmel (October 1989), "On Floating Point Errors in Cholesky", LAPACK Working Note
//! 14, Lemma 2.1, and the limit of the condition number from its Theorem 2.1
//! (full citation in the README Sources).
//! The Newton screen that an `InteriorMaximum` needs asks the same solver about
//! the same matrix, so at every `InteriorMaximum` the solver accepts it, and
//! the final division by the weight scale can still overflow. In real arithmetic
//! multiplying all weights by a positive factor divides the covariance by that
//! factor. Rounded weight ratios can also change the fit and the covariance test.
//!
//! The accuracy, derived here. Let `I*` be the exact information at the point
//! and `C*` its inverse, `S*` the matrix `-H` would be without rounding, scaled
//! to a unit diagonal by `D = diag(sqrt(-H_jj))`, `kappa = kappa_2(S*)` (at
//! most the 1-norm condition number), and `eps_H` the error of the computed
//! `-H` in that scaling, `||D^-1 (-H - (-H*)) D^-1||_2`. Demmel's Theorem 2.1,
//! as quoted in the solver's module documentation, gives each computed column
//! of the inverse a backward error `F_j` with `||D^-1 F_j D^-1||_2 <= phi`,
//! `phi = 1.155e-14` for order 4. With `G_j` the sum of the two errors, the
//! column is `(-H* + G_j)^-1 e_j`, and
//! `(A + G)^-1 - A^-1 = -(A + G)^-1 G A^-1`. Write
//! `R* = D_C^-1 C* D_C^-1` with `D_C = diag(sqrt(C*_ii))`, the correlation
//! matrix, whose 2-norm is at most its trace, 4; the products
//! `sqrt(C*_ii I*_ii)` are the square roots of the diagonal of `S*^-1` (`I*`
//! is `-H*` times the positive number `W w`, so it scales to the same `S*`),
//! so at most `sqrt(kappa)`, because `||S*||_2 >= 1` with a unit diagonal.
//! Each error matrix, scaled by `D_C` on both sides, then has 2-norm at most
//! `kappa (eps_H + phi)`, and the correlation matrix on either side adds at
//! most a factor 4 each. So
//!
//! `e = max_ij |C_ij - C*_ij| / sqrt(C*_ii C*_jj)
//!    <= 16 kappa (eps_H + phi) / (1 - kappa (eps_H + phi)) + 3 u`,
//!
//! where `3 u` (`u = 2^-53`) covers the two divisions by `W` and `w`. The
//! inversion alone gives at most about `1.85e-13 kappa`. `eps_H` comes from the
//! rounding of the closed form and of the sums over the histories and is not
//! bounded here; the answer key `tests/fixtures/bgnbd_covariance` in the
//! crate's repository measures it at its points (the unit tests print the
//! largest), and [`Fit::log_covariance`] gives what the key shows.
//!
//! # The time unit of the search
//!
//! The model depends on the time unit only through `alpha`, but the fit's
//! search does not: it holds each log parameter within `[-12, 16]`, starts
//! `alpha` from the median observation age, and takes the same steps in every
//! unit. In seconds or milliseconds the maximum can put `alpha` beyond `e^16`,
//! where such a search cannot reach it. [`fit`] therefore searches on the times
//! divided by a constant `c` of the data, and then, when `c` is not 1, once more
//! on the times as given.
//!
//! The constant is the pooled gap between repeat purchases,
//!
//! `c = sum(w tx) / sum(w x)`,
//!
//! both sums over the histories with a positive weight ratio `w` (the weight
//! divided by the largest weight) and `x > 0`, in the caller's unit. A history
//! with `x` repeat purchases has `x` gaps between its purchases, which add up to
//! `tx`, so `c` is the mean over all those gaps. In the model the purchase
//! rates of active customers are gamma distributed with shape `r` and rate
//! `alpha`, so with mean `r / alpha`, and a typical gap is of the order of
//! `alpha / r`; on the times
//! divided by `c` the maximum puts `alpha` near `r` rather than near the size
//! of the times. That is a heuristic of this crate, not a bound. The constant
//! is exactly 1 when no counted history has a repeat purchase; the fit then
//! runs one search, on the times as given. It is moved, only as far as needed,
//! so that every starting value of `ln alpha` on the divided times lies at
//! least one log unit inside the box: the largest, from twice the larger of the
//! two median observation ages, at most 15, and then the smallest, from a tenth
//! of the smaller median, at least -11, which wins when the two conflict. The
//! constant so moved is then set to 1 when it is not a positive finite number,
//! when `e^-12 c` or `e^16 c` leaves the normal binary64 range, or when a
//! history of positive weight, with its times divided by `c`, fails
//! [`History::validate`]. The move comes first: where every counted history
//! with a repeat purchase has `tx = 0`, the gap is 0 and is raised to the
//! smallest constant that keeps the largest start at 15, not set to 1. These
//! limits are this crate's own choice.
//!
//! Back to the caller's unit (derived here). Write a history's times as
//! `tx = c tx'` and `T = c T'` and set `alpha = c alpha'`. In the likelihood of
//! one history given under "The status of a fit", `alpha^r` becomes
//! `c^r alpha'^r`, and `(alpha + T)^-(r + x)` and `(alpha + tx)^-(r + x)`
//! become `c^-(r + x)` times the same powers of `alpha' + T'` and
//! `alpha' + tx'`; nothing else depends on the times or on `alpha`. So the
//! likelihood of the history in the caller's unit is `c^-x` times its
//! likelihood on the divided times, at the same `r`, `a`, `b`, and the total
//! log likelihood over weights `w` is the total on the divided times less
//! `sum(w x) ln c`. The fit returns `alpha` as `c` times the `alpha` of the
//! search and [`Fit::log_likelihood`] in the caller's unit by that rule. In the
//! log parameters the two problems differ by the constant `ln c` added to
//! `ln alpha` and by a constant in the log likelihood, so the Hessian at
//! corresponding points is the same matrix, and [`Fit::log_covariance`], which
//! the fit forms from the exact Hessian at the kept search's point on its own
//! times, is the covariance in the caller's log parameters. The divided times are rounded
//! once each, so the search sees the likelihood of times that differ from the
//! caller's by at most one rounding in the last place; the status and the
//! covariance are those of the kept search, and the search box of `ln alpha`,
//! in the caller's unit, is `[-12 + ln c, 16 + ln c]` when the search on the
//! divided times is kept.
//!
//! Which search the fit keeps. Both searches are those of the next section,
//! one on each set of times. Let `l` be the total log likelihood of the search
//! on the divided times, in the caller's unit, over the weight ratios (each
//! weight divided by the largest; with a largest weight of 1 this is
//! [`Fit::log_likelihood`] itself), and `u` that of the search on the times as
//! given. The fit keeps the search on the times as given only when
//! `u > l + 1e-10 (1 + |l|)`, evaluated in binary64, and otherwise the search
//! on the divided times; a search on the divided times that found no usable
//! value loses to any finite `u`. The margin uses the cost part of the simplex
//! convergence test. Convergence also requires coordinate spread below `1e-6`.
//! A start can exhaust 3,000 iterations without convergence. The margin is
//! applied to the computed totals and gives no bound on optimization error.
//!
//! Changing time units can affect the pooled gap, its clamps and the scaled
//! observations, even for a power of two. The search on unscaled times can
//! also finish at a different point or win in only one unit. On 2,000 small bases of 2
//! to 30 customers with unequal weights, drawn by
//! `tools/reference/bgnbd_two_starts` in the crate's repository from seed
//! 20261202, read as weeks and fitted in weeks, days, seconds and milliseconds
//! on Linux x86_64 (`tools/reference/bgnbd_time_scale/units.py` there), 1,935
//! bases gave the same fit in all four units after converting each to weeks
//! (the same `converged`, totals within 1e-10 (1 + |l|), log parameters within
//! 1e-4). On 46 the totals differed by more than 1e-10 (1 + |l|), on 5 by more
//! than 1e-3, by at most 0.586; on each of those 5 one unit's fit ended higher
//! than the other three. `converged` differed between units on 13 bases.
//! These are observations on that sample.
//!
//! The second search costs a second run when `c` is not 1, about twice the
//! time of one; "Cost" below gives measured times.
//!
//! # Weighted fits
//!
//! [`fit`] divides every weight by the largest weight before any sum, adds the
//! log likelihood of each history times its ratio, and divides that sum by the
//! total of the ratios. The search therefore sees the weighted mean log
//! likelihood. Each ratio lies between 0 and 1 and their total between 1 and the
//! number of histories, so the scale of the weights cannot make a sum overflow.
//! Each run of the search, on the divided times and on the times as given (see
//! "The time unit of the search"), works as follows. It starts from the plain
//! median observation age of the histories of
//! positive weight, each counted once. When the weights differ, a second search
//! starts from the weighted median, and the run keeps the search that ends with
//! the higher total log likelihood; on a tie it keeps the first. Both searches
//! use the same objective, so a run never ends lower than its search from the
//! plain median. When every positive weight is the same, or when the two medians
//! are the same number, the run does one search; otherwise it does up to twice
//! the work. On a likelihood with a ridge or several maxima the two searches can
//! end at different points. The measurements in the rest of this paragraph
//! compare one run of the two searches on the times as given, without the
//! division by the pooled gap, with the search from the weighted median alone.
//! On 20,000 small bases of 2 to 30 customers with
//! unequal weights, drawn by `tools/reference/bgnbd_two_starts` in the crate's
//! repository and fitted on macOS arm64, the search from the weighted median
//! alone ended more than 1e-3 below the run on 22 bases, by up to 3.41 in the
//! total log likelihood. On bases of 1,000 to 1,000,000 customers drawn the
//! same way, the run took 1.9 to 2.1 times as long as that one search, 120 ms
//! for 1,000 customers and 115 s for 1,000,000. These are observations on that
//! sample; that a run never ends lower than either of its searches alone
//! follows from the rule.
//!
//! The weight checks in `tests/weighted_fits.rs` use these properties:
//!
//! - A valid zero-weight history contributes nothing to the objective.
//! - Equal positive weights yield unit ratios. More generally, common scaling
//!   leaves the search inputs unchanged when the computed ratios and starts
//!   are unchanged. Even a power of two can round a subnormal weight.
//! - The reported total and covariance use the caller's scale. Rounding or
//!   overflow there can change a result or its availability.
//!
//! A rounded ratio can move the solution. On 88 customer bases, 44 simulated
//! from this model and 44 from the BG/BB model, pooled into integer counts up to
//! 1e9 (`tools/reference/weighted_fits/study` in the crate's repository, run on
//! macOS arm64), the factors 0.1, 7.3, 1/sqrt(2), 1e-150, 3.3e200 and 1e-300
//! moved the logarithms of the parameters of converged fits by at most 5.7e-6;
//! the tests use 1e-4 as their tolerance. That is an observation on bases like
//! the model's own, made with one run of the search, on the times as given.
//!
//! On a flat likelihood a fit can land elsewhere while its forecasts agree, and
//! a fit near the edge of the status tests can change [`Fit::status`] and
//! [`Fit::converged`]. Because the sums of the objective run in the order of
//! the rows, reordering the rows can move the last digits of the fit and, on a
//! ridge near a limit, its status; sort the rows before the fit if you need the
//! same answer for every order. The row-order run of the same folder illustrates
//! sensitivity to grouping on 16 simulated bases of 100 to 800 customers with
//! integer weights from 1 to 7. The forecasts it compares are the probability of being
//! active and the expected purchases over 52 periods, for each distinct history.
//! One row per customer in place of a row weighted by its count (each row
//! repeated as many times as its weight, each copy with weight one) moved the
//! logarithms of the parameters by 7.12e-3 on the one base whose likelihood
//! rises slowly toward the edge of the search box, and changed its `converged`,
//! with forecasts at most 8.36e-8 relative apart; on the other 15 bases it moved
//! them by at most 4.09e-5, with forecasts at most 3.79e-6 apart.
//!
//! [`Fit::log_likelihood`] is on the caller's scale: the weighted mean times the
//! total of the ratios times the largest weight. The fit returns an error when
//! that total is not finite, for example with a weight of 1e308 and a mean log
//! likelihood of magnitude above about 1.8. Reducing the weights can make the
//! total representable.
//! When the second search ("The status of a fit") finds a higher maximum whose
//! total overflows on the caller's weight scale where a lower limit model stayed
//! finite, the fit likewise refuses with that error rather than returning the
//! lower model (for example the
//! relative weights of base 4556 of seed 20261124 times `2^1023`, where common
//! dropout has total about `1.506 * 2^1023` and the interior maximum has total
//! about `2.233 * 2^1023 > f64::MAX`).
//! [`Fit::log_covariance`] is the inverse of the total observed information
//! over the caller's weights ("The covariance of a fit"). Shrinking the
//! weights can make its entries overflow. In the tests, the pooled
//! counts of one answer-key case times a factor that makes the largest weight
//! subnormal give entries beyond the largest binary64 number, and no
//! covariance. In real arithmetic, integer weights and the same rows
//! repeated as often as their weight give, at the same point, the covariance of
//! the same data; the fits of the two can stop at slightly different points.
//!
//! # Cost
//!
//! Measured in release on one Linux x86_64 server, best of five runs. These are
//! observations on the inputs named, not bounds.
//!
//! - One forecast in version 0.2.2 took 161 ns on an ordinary repeat history
//!   (`r = 0.243`, `alpha = 4.414`, `a = 0.793`, `b = 2.426`, `x = 2`, horizon
//!   52 weeks) and 107 ns at the corner of the fit box. The checked forecast of
//!   this version takes longer: the last item of this list gives 479 ns per
//!   forecast on the interior base `m03`.
//! - The cached forecast was not faster than one forecast per horizon when it
//!   was measured, on 13 November 2026 and before the last changes to the
//!   forecast: 1,000 monthly horizons of the ordinary history took 2.80 ms
//!   through [`Predictor`] and 2.55 ms one at a time, and building a
//!   [`Predictor`] cost about 2.5 microseconds.
//! - The covariance reuses the derivatives of the Newton screen and adds one
//!   inverse of order 4 ("The covariance of a fit").
//! - The run on the times divided by the pooled gap between repeat purchases
//!   ("The time unit of the search") adds a second run to every fit with a
//!   repeat purchase.
//! - The limit models and the Newton screen ("The status of a fit") add the
//!   searches of up to nine models of one to three coordinates, from three
//!   starts each, and one pass of the exact derivatives.
//! - The second search from starts near the fitted limit models ("The status of
//!   a fit") adds a search of the full model from seven starts on every
//!   identified fit.
//! - A whole call of [`fit`] in this version, with every step above included.
//!   Its time depends on the base. Measured on Linux x86_64 (`rustc 1.100.0`,
//!   release) with `tools/reference/bgnbd_limit_models/status_study.rs` and the
//!   bases of `tools/reference/bgnbd_two_starts/generate.py` in the crate's
//!   repository: one base each of 100, 1,000 and 10,000 customers (`large`,
//!   median of five runs) took 63.6 ms, 607 ms, and 6.60 s; one base of
//!   100,000 customers (median of three runs) took 75.7 s; all 20,000 small
//!   bases of seed 20261124 took 391.8 s. Each of the four large bases ends at
//!   `AtModelLimit(CommonDropout)`. On the other simulated bases that the
//!   changelog compares with version 0.2.2, a fit of 1,000, 10,000 and 100,000
//!   customers took 0.30 s, 3.6 s and 34 s (0.044 s, 0.50 s and 5.2 s in
//!   version 0.2.2).
//! - The checked forecast at a model limit ("Forecasts at a model limit"),
//!   measured with `tools/reference/bgnbd_limit_forecasts/forecast_study.rs`
//!   in the crate's repository (every history of a fixture base at six
//!   horizons from 13 to 104 weeks, median of five runs): 16 ns per forecast
//!   on `l15` (no dropout), 32 ns on `l00` (polarized dropout), 35 and 37 ns on
//!   `m05` and `m17` (one dropout probability) and 145 to 261 ns on `r05`,
//!   `r10` and `r00` (one purchase rate with beta dropout). An interior
//!   forecast on `m03` took 479 ns.
//!
//! # What the model assumes, and what the data must show
//!
//! While active, a customer buys at random times, as a Poisson process. The
//! model has no term for regular gaps between purchases, so nearly fixed
//! inter-purchase intervals over short histories violate its assumptions and can
//! distort forecasts, particularly for slower buyers. Use longer observation
//! windows and check held-out predictions when timing may be regular. A fit
//! whose [`r`](Parameters::r) runs very large
//! ([`Fit::purchase_rate_spread_not_identified`]) says that the data do not
//! determine how much purchase rates differ between customers; it does not
//! detect regular timing.
//!
//! A fit can qualify on a small base or a short history before cohort or
//! individual forecasts stabilize. Check a held-out period before relying on
//! a forecast.
//!
//! # Source
//!
//! Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005),
//! "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model,
//! *Marketing Science* 24(2), 275–284. <https://doi.org/10.1287/mksc.1040.0098>.
//! The gamma distribution of the purchase rate is equation (1) and the beta
//! distribution of the dropout probability equation (2), both on page 277. The
//! likelihood of one history is equation (6) on page 278, and the sum over
//! customers that [`fit`] maximizes equation (7). The forecast is equation (10)
//! on page 279. The probability of being active is the reciprocal of the
//! denominator of equation (10); the article gives it no number of its own, and
//! (A2) on page 283 states it for one customer. The weights, the bounded search,
//! the covariance and the numerical routes are this crate's own.
//!
//! Symbols: the article writes a customer's history as `(X = x, t_x, T)`, the
//! purchase rate as lambda, the dropout probability as `p`, and the forecast
//! period as `t`. The parameters keep the article's names: [`r`](Parameters::r)
//! and [`alpha`](Parameters::alpha) are the shape and rate of the gamma
//! distribution of lambda, and [`a`](Parameters::a) and [`b`](Parameters::b) the
//! shapes of the beta distribution of `p`. This crate's [`History`] names the
//! history [`repeat_purchases`](History::repeat_purchases),
//! [`last_repeat_age`](History::last_repeat_age) and
//! [`observed_age`](History::observed_age): both ages run from acquisition, not
//! from the last purchase, so [`observed_age`](History::observed_age) is the
//! article's `T`. The forecast period that the article calls `t` is the
//! argument `horizon` of [`predict`], [`Fit::predict`] and
//! [`Predictor::predict`]. [`weight`](History::weight) has no counterpart in the
//! article.
//!
//! The values `r = 0.243`, `alpha = 4.414`, `a = 0.793` and `b = 2.426` in the
//! measured cases above are the estimates that article reports for its CDNOW
//! sample of 2,357 customers (Table 2, p. 281). A case that names another value for one of them
//! changes that value only.
//!
//! ```
//! use marketing::bgnbd::{self, History, Parameters};
//! let p = Parameters { r: 0.8, alpha: 7.5, a: 1.4, b: 3.2 };
//! let h = History::new(3, 8.0, 12.0);
//! let result = bgnbd::predict(p, h, 6.0)?;
//! assert!(result.expected_purchases.is_finite());
//! # Ok::<(), marketing::Error>(())
//! ```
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

use crate::optimizer;
use crate::{FitStatus, ModelLimit, StallReason};
use statrs::function::gamma::ln_gamma;
#[derive(Debug, Clone, Copy)]
/// Positive model parameters; functions validate them before calculation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Parameters {
    /// Gamma shape of the active purchase-rate distribution.
    pub r: f64,
    /// Gamma rate parameter for purchase-rate heterogeneity, in the history time unit.
    pub alpha: f64,
    /// First shape of the beta dropout-probability distribution.
    pub a: f64,
    /// Second shape of the beta dropout-probability distribution.
    pub b: f64,
}
impl Parameters {
    /// Check that model parameters and their required sums are positive and finite.
    pub fn validate(self) -> Result<(), crate::Error> {
        if self.array().iter().any(|v| !v.is_finite() || *v <= 0.) || !(self.a + self.b).is_finite()
        {
            Err(crate::Error::invalid(
                "BG/NBD parameters must be positive and finite, with a finite dropout-shape sum",
            ))
        } else {
            Ok(())
        }
    }
    pub(crate) fn array(self) -> [f64; 4] {
        [self.r, self.alpha, self.a, self.b]
    }
    pub(crate) fn from_log(z: [f64; 4]) -> Self {
        let [r, alpha, a, b] = z.map(f64::exp);
        Self { r, alpha, a, b }
    }
}
#[derive(Debug, Clone, Copy)]
/// One summarized history, with an optional frequency weight.
///
/// Symbols: Fader, Hardie and Lee (2005) write the history as `(x, t_x, T)`. Here `x` is
/// `repeat_purchases`, `t_x` is `last_repeat_age` and `T` is `observed_age`. Both ages run from
/// acquisition; neither is the time since the last purchase, which [`crate::rfm::scores`] takes.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct History {
    /// `x`: the number of repeat purchases after acquisition. The first purchase is not counted.
    pub repeat_purchases: u32,
    /// `t_x`: the age at the last repeat purchase, measured from acquisition; zero when
    /// `repeat_purchases` is zero.
    pub last_repeat_age: f64,
    /// `T`: the age at the end of observation, measured from acquisition, in the same time unit as
    /// `last_repeat_age` and the forecast horizon.
    pub observed_age: f64,
    /// Finite nonnegative frequency weight; used only when fitting pooled histories.
    #[cfg_attr(feature = "serde", serde(default = "crate::unit_weight"))]
    pub weight: f64,
}
impl History {
    /// A history of weight 1: `repeat_purchases` repeat purchases after acquisition, the last at age
    /// `last_repeat_age` (zero when there is none), observed up to age `observed_age`. Both ages are
    /// measured from acquisition, in the time unit of the forecast horizon.
    ///
    /// Measure `last_repeat_age` from acquisition. Substituting time since the last purchase
    /// can pass validation and silently change the forecast.
    pub fn new(repeat_purchases: u32, last_repeat_age: f64, observed_age: f64) -> Self {
        Self {
            repeat_purchases,
            last_repeat_age,
            observed_age,
            weight: 1.,
        }
    }
    /// The same history with frequency weight `weight`, for a fit of pooled histories.
    pub fn with_weight(self, weight: f64) -> Self {
        Self { weight, ..self }
    }
    /// Check history dimensions, consistency and finite input ranges.
    pub fn validate(self) -> Result<(), crate::Error> {
        if !self.last_repeat_age.is_finite()
            || !self.observed_age.is_finite()
            || !self.weight.is_finite()
            || self.last_repeat_age < 0.
            || self.last_repeat_age > self.observed_age
            || self.observed_age <= 0.
            || self.weight < 0.
        {
            Err(crate::Error::invalid(
                "BG/NBD requires x>=0, 0<=tx<=T, T>0 and finite nonnegative weights",
            ))
        } else if self.repeat_purchases == 0 && self.last_repeat_age != 0. {
            Err(crate::Error::invalid("BG/NBD: tx must be 0 when x = 0."))
        } else {
            Ok(())
        }
    }
}
#[derive(Debug, Clone, Copy)]
/// Conditional activity probability and expected purchases.
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Prediction {
    /// Conditional probability the customer is still active.
    pub probability_active: f64,
    /// Expected purchases over the horizon conditional on being active.
    pub expected_if_active: f64,
    /// Expected purchases over the horizon given the history: `probability_active * expected_if_active`.
    pub expected_purchases: f64,
}
/// What [`Fit::predict`] returns: the forecast, and the warning that names a model limit when the forecast is that of
/// a limit model.
///
/// The struct is `#[non_exhaustive]`: it cannot be built outside this crate, and later versions may add fields.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FitPrediction {
    /// The forecast. Under [`FitStatus::InteriorMaximum`] it is that of [`predict`] at [`Fit::parameters`]; under
    /// [`FitStatus::AtModelLimit`] it is that of [`Fit::limit_model`], from that model's own parameters ("Forecasts
    /// at a model limit" in the module documentation).
    pub prediction: Prediction,
    /// `None` for a forecast at an interior maximum. Under [`FitStatus::AtModelLimit`], the limit that the status
    /// names: the data reach the boundary of BG/NBD at that simpler model, the forecast assumes that the simpler
    /// model holds (for example that every customer buys at the same rate, or that no customer leaves), and its
    /// parameters, not [`Fit::parameters`], give the forecast. Even after the second search from starts near the
    /// fitted limit models, a model limit can still be reported where a higher interior maximum exists that neither
    /// search reached, and the forecast can then differ much from that of the higher maximum; "The status of a fit" in
    /// the module documentation gives the measured lower-bound counts on named samples before and after the second
    /// search (77 of 20,000 small bases and 0 of 35 large bases before; 0 of both after), with the programs that
    /// measure them.
    pub warning: Option<ModelLimit>,
}
/// The law of the purchase rates of active customers in a [`LimitModel`], in the caller's time unit.
///
/// The enum is `#[non_exhaustive]`: a `match` on it needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum PurchaseRates {
    /// Gamma distributed rates with shape `r` and rate `alpha`, as in the full model.
    Gamma {
        /// Shape of the gamma law.
        r: f64,
        /// Rate of the gamma law, in the caller's time unit.
        alpha: f64,
    },
    /// One purchase rate for every active customer, in purchases per unit of the caller's time: the limit of the
    /// full model as `r` and `alpha` grow without bound with `r / alpha` equal to this rate.
    Common {
        /// The common purchase rate.
        rate: f64,
    },
}

/// The law of the dropout probabilities in a [`LimitModel`].
///
/// The enum is `#[non_exhaustive]`: a `match` on it needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum Dropout {
    /// Beta distributed probabilities with shapes `a` and `b`, as in the full model.
    Beta {
        /// First shape of the beta law.
        a: f64,
        /// Second shape of the beta law.
        b: f64,
    },
    /// One dropout probability `p` after each purchase for every customer: the limit of the full model as `a + b`
    /// grows without bound with `a / (a + b) = p`.
    Common {
        /// The common dropout probability.
        p: f64,
    },
    /// A share of customers who leave at their first repeat purchase, and the rest never: the limit of the full
    /// model as `a + b` goes to zero with `a / (a + b)` equal to the share.
    Polarized {
        /// The share of customers who leave at the first chance.
        share: f64,
    },
    /// No customer leaves: the limit of the full model as `a` goes to zero.
    Never,
    /// Every customer leaves at the first repeat purchase: the limit of the full model as `b` goes to zero.
    Immediate,
}

/// A limit model of BG/NBD that a fit keeps because its likelihood is higher than that of the search's point, with
/// its own fitted parameters in the caller's time unit. "The limit models" in the module documentation defines the
/// nine.
///
/// The struct is `#[non_exhaustive]`: it cannot be built outside this crate.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LimitModel {
    /// The purchase rates of the limit model.
    pub purchase: PurchaseRates,
    /// The dropout probabilities of the limit model.
    pub dropout: Dropout,
}

impl LimitModel {
    /// The limit that [`Fit::status`] names for this model: its dropout limit when the dropout law is not beta, also
    /// when the purchase rate is common as well, and otherwise [`ModelLimit::CommonPurchaseRate`].
    pub fn limit(&self) -> ModelLimit {
        match self.dropout {
            Dropout::Never => ModelLimit::NoDropout,
            Dropout::Common { .. } => ModelLimit::CommonDropout,
            Dropout::Polarized { .. } => ModelLimit::PolarizedDropout,
            Dropout::Immediate => ModelLimit::ImmediateDropout,
            Dropout::Beta { .. } => ModelLimit::CommonPurchaseRate,
        }
    }
}

#[derive(Debug, Clone)]
/// A bounded maximum-likelihood attempt. Its fields are private, so that a fit cannot be edited into one
/// that qualifies; read them with the methods, and use the checked forecast method [`Fit::predict`], which
/// answers at an interior maximum and, with a warning, at a model limit.
///
/// ```compile_fail
/// let mut fit = marketing::bgnbd::fit(&[marketing::bgnbd::History::new(1, 1.0, 2.0)])?;
/// fit.log_likelihood = 0.0;
/// # Ok::<(), marketing::Error>(())
/// ```
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Fit {
    parameters: Parameters,
    log_likelihood: f64,
    status: FitStatus,
    log_covariance: Option<[[f64; 4]; 4]>,
    limit_model: Option<LimitModel>,
    search_log_likelihood: f64,
    diagnostics: Diagnostics,
}

/// The search diagnostics of a BG/NBD fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Diagnostics {
    /// The side of the search box of `ln r`, `ln alpha`, `ln a` and `ln b`, from -12 to 16; a coordinate
    /// within 1e-4 of a bound counts as at it.
    pub bounds: [crate::Bound; 4],
    /// The number of likelihood evaluations of the searches, the covariance excluded.
    pub evaluations: usize,
}
fn logadd(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}
// ln(1 + numerator/denominator), including ratios too large to divide first.
fn log_one_plus_ratio(numerator: f64, denominator: f64) -> f64 {
    let ratio = numerator / denominator;
    if ratio.is_finite() {
        ratio.ln_1p()
    } else {
        numerator.ln() - denominator.ln()
    }
}

// Stirling correction on the positive axis. At t >= 16 the first
// omitted term bounds the remainder, 691/(360360*16^11) < 1.1e-16.
fn stirling_tail(t: f64) -> f64 {
    let u = 1. / (t * t);
    (1. / 12. + u * (-1. / 360. + u * (1. / 1260. + u * (-1. / 1680. + u / 1188.)))) / t
}

// ln((z)_n / scale^n), evaluated without forming either product. In
// particular, a common purchase rate close to one can make the two powers
// almost equal even when their logs are large.
fn log_rising_scaled(z: f64, n: u32, scale: f64) -> f64 {
    let log_ratio = |v: f64| {
        let diff = v - scale;
        if diff.abs() <= 0.5 * scale {
            (diff / scale).ln_1p()
        } else {
            v.ln() - scale.ln()
        }
    };
    if n <= 512 {
        return (0..n).map(|j| log_ratio(z + f64::from(j))).sum();
    }
    let x = f64::from(n);
    if z < 16. {
        // Only the upper gamma argument is large here. Shift a small lower
        // argument before taking ln Gamma so reflection cannot round pi*z
        // to a handful of subnormal units. Keep x ln((z+x)/(e scale))
        // together when the two large powers almost cancel.
        let log_gamma = if z < 0.5 {
            ln_gamma(1. + z) - z.ln()
        } else {
            ln_gamma(z)
        };
        let t = z + x;
        let ratio = t / scale;
        let centered = if (2.0..4.0).contains(&ratio) {
            // Leading and trailing parts of exp(1), rounded to binary64.
            const E: f64 = std::f64::consts::E;
            const E_LO: f64 = 1.4456468917292502e-16;
            let difference = (-E).mul_add(scale, x) + (-E_LO).mul_add(scale, z);
            (difference / (E * scale)).ln_1p()
        } else {
            log_ratio(t) - 1.
        };
        return x * centered + (z - 0.5) * t.ln() - z
            + 0.5 * std::f64::consts::TAU.ln()
            + stirling_tail(t)
            - log_gamma;
    }
    // Subtract the Stirling expansions symbolically.
    let u = x / z;
    let residual = if u < 0.001 {
        // ((1+u) ln(1+u) - u)/u through u^5. Next term <= u^6/42.
        let series = u * (0.5 + u * (-1. / 6. + u * (1. / 12. + u * (-1. / 20. + u / 30.))));
        x * series - 0.5 * u.ln_1p()
    } else {
        (z + x - 0.5) * u.ln_1p() - x
    };
    x * log_ratio(z) + residual + (stirling_tail(z + x) - stirling_tail(z))
}

// The purchase shape can bring a subnormal (or rounded-to-zero) time
// ratio back into range. There ln(1 + u) differs from u by at most
// u^2/2. Multiply before dividing if that gives a normal product.
// If the product is tiny too, t > 0 implies alpha > 2^-52 and the
// product bound makes shape / alpha finite.
fn scaled_log_time(shape: f64, t: f64, alpha: f64) -> f64 {
    let log_time = log_one_plus_ratio(t, alpha);
    if t > 0. && log_time < f64::MIN_POSITIVE {
        let product = shape * t;
        if product.is_normal() {
            product / alpha
        } else {
            (shape / alpha) * t
        }
    } else {
        shape * log_time
    }
}

// ln((b)_n / (a+b)_n). Subtracting the logs of the two rising
// products can discard the whole dropout effect when a is small.
// For b >= 16 collect the four Stirling expansions by their coefficients
// b-1/2, a and n. The first ratio is
// (b+n)(b+a)/(b*(b+a+n)) = 1 + (n/b) * a/(b+a+n).
fn log_repeat_survival(a: f64, b: f64, n: u32) -> f64 {
    let head = if n < 512 {
        n
    } else if b < 16. {
        16
    } else {
        0
    };
    let prefix = (0..head)
        .map(|j| -log_one_plus_ratio(a, b + f64::from(j)))
        .sum::<f64>();
    if n == head {
        return prefix;
    }
    let b = b + f64::from(head);
    let m = f64::from(n - head);
    let share = a / (a + b + m);
    // If a/(a+b+m) underflows, m*a is safe because a must be small.
    let weighted = if share.is_normal() {
        m * share
    } else {
        (m * a) / (a + b + m)
    };
    let tail = (stirling_tail(b + m) - stirling_tail(b))
        - (stirling_tail(a + b + m) - stirling_tail(a + b));
    prefix
        + (scaled_log_time(b - 0.5, weighted, b)
            - scaled_log_time(a, m, a + b)
            - scaled_log_time(m, a, b + m))
        + tail
}

// The beta terms are products of conditional survival probabilities. The
// final repeat contributes either survival or dropout. Computing the latter
// directly also avoids dividing by a rounded (b + 1) - 1.
fn concentrated_likelihood(p: Parameters, h: History) -> f64 {
    let n = h.repeat_purchases;
    if n == 0 {
        return -scaled_log_time(p.r, h.observed_age, p.alpha);
    }
    let x = f64::from(n);
    let preceding = log_repeat_survival(p.a, p.b, n - 1);
    let purchase = |t: f64| {
        let scale = p.alpha + t;
        // If adding t loses it, keep the n powers of (1 + t/alpha)
        // in the time term, along with the r powers already there.
        let shape = if scale == p.alpha { p.r + x } else { p.r };
        log_rising_scaled(p.r, n, scale) - scaled_log_time(shape, t, p.alpha)
    };
    // At the observation boundary the two final paths have identical
    // timing. Their probabilities sum to one, even for very short times.
    if h.last_repeat_age == h.observed_age {
        return preceding + purchase(h.observed_age);
    }
    let last = p.b + (x - 1.);
    preceding
        + logadd(
            purchase(h.observed_age) - log_one_plus_ratio(p.a, last),
            purchase(h.last_repeat_age) - log_one_plus_ratio(last, p.a),
        )
}

/// Log likelihood for one history, ignoring its frequency weight.
///
/// For concentrated shapes (`r > 1024` or `a + b > 1024`) use log products
/// and ratios. At 1024 the individual log gamma values are already above
/// 6000, with spacing near 1e-12. Differencing them loses increasing precision
/// as a fit approaches a common rate. The ratio form also covers a tiny `b`
/// at the first repeat purchase.
///
/// # Errors
///
/// - The errors of [`Parameters::validate`] and [`History::validate`].
/// - `"The BG/NBD time combination exceeds the finite numerical range."` when `alpha + T` is not finite.
/// - `"The BG/NBD likelihood exceeds the finite numerical range."` when the log likelihood
///   or the log gamma normalizer of the purchase or dropout terms is not finite.
pub fn log_likelihood(p: Parameters, h: History) -> Result<f64, crate::Error> {
    p.validate()?;
    h.validate()?;
    if !(p.alpha + h.observed_age).is_finite() {
        return Err(crate::Error::out_of_range(
            "The BG/NBD time combination exceeds the finite numerical range.",
        ));
    }
    // Scaled products avoid subtracting the log gamma normalizers. Preserve
    // the finite range of those terms even when their ratio would fit.
    // For z >= 2, ln Gamma(z) <= z ln z, and ln(f64::MAX) < 1024.
    // The largest shape covers both gamma factors and the beta denominator.
    let largest = p.r.max(p.a + p.b);
    if largest > f64::MAX / 1024. && !ln_gamma(largest).is_finite() {
        return Err(crate::Error::out_of_range(
            "The BG/NBD likelihood exceeds the finite numerical range.",
        ));
    }
    let value = if p.r > 1024. || p.a + p.b > 1024. || (h.repeat_purchases == 1 && p.b < 1e-4) {
        concentrated_likelihood(p, h)
    } else {
        let x = f64::from(h.repeat_purchases);
        let a1 = ln_gamma(p.r + x) - ln_gamma(p.r) + p.r * p.alpha.ln();
        let a2 = ln_gamma(p.a + p.b) + ln_gamma(p.b + x) - ln_gamma(p.b) - ln_gamma(p.a + p.b + x);
        let a3 = -(p.r + x) * (p.alpha + h.observed_age).ln();
        let a4 = if h.repeat_purchases > 0 {
            p.a.ln() - (p.b + x - 1.).ln() - (p.r + x) * (p.alpha + h.last_repeat_age).ln()
        } else {
            f64::NEG_INFINITY
        };
        a1 + a2 + logadd(a3, a4)
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(crate::Error::out_of_range(
            "The BG/NBD likelihood exceeds the finite numerical range.",
        ))
    }
}
/// Largest accepted rounding bound of a forecast series, and the relative accuracy of an ordinary forecast. See the
/// module documentation.
const SERIES_TOLERANCE: f64 = 1e-9;
/// Rounding of one series step: eight rounded operations in the term recurrence and one in the sum, each at most
/// half an epsilon, so k+1 steps lose at most 4.5*(k+1) epsilons of the absolute sum. Eight epsilons per step,
/// counted over k+2 steps, leaves room for the second-order terms.
const ROUNDING: f64 = 8. * f64::EPSILON;
/// An upper bound on u/(1-u) for the unit roundoff u = 2^-53. One rounded binary64 operation with a normal result
/// is x(1+d) with |d| <= u, so it moves the logarithm of the exact value by at most -ln(1-u) <= u/(1-u), derived
/// here from the series -ln(1-u) = u + u^2/2 + ... (see the module documentation). The constant exceeds u/(1-u) by
/// 8%, which covers the rounding of the few operations that form each error bound below.
const UNIT_LOG: f64 = 1.2e-16;
/// The plain series of [`hypergeometric`] and of the direct series, with what a running error bound needs: the
/// last term t_n and its index n, the sum of |t_j|, and whether every rounded step and term stayed normal, so that
/// each rounding was relative.
#[derive(Clone, Copy, Debug)]
struct SeriesSum {
    sum: f64,
    rounding: f64,
    term: f64,
    index: f64,
    absolute: f64,
    normal: bool,
}
/// The Euler-transformed series 2F1(a, b; c; z), with the operations and their order of version 0.2.2. The forecast
/// uses Euler's transformation 2F1(A, B; C; z) = (1-z)^(C-A-B) 2F1(C-A, C-B; C; z), the last equality of
/// F. W. J. Olver et al., eds., *NIST Digital Library of Mathematical Functions*, <https://dlmf.nist.gov/>,
/// Release 1.2.8 of 2026-09-15, equation 15.8.1, valid for |ph(1-z)| < pi.
fn euler_sum(a: f64, b: f64, c: f64, z: f64) -> Option<SeriesSum> {
    let (mut term, mut sum, mut absolute, mut normal) = (1., 1., 1., true);
    for k in 0..100000 {
        let k = k as f64;
        let denominator = (c + k) * (k + 1.);
        if denominator == 0. {
            return None;
        }
        let step = (a + k) * (b + k) / denominator * z;
        term *= step;
        normal &= step.is_normal() && term.is_normal();
        sum += term;
        absolute += f64::abs(term);
        if !sum.is_finite() {
            return None;
        }
        if term.abs() <= 2e-15 * sum.abs() {
            let rounding = ROUNDING * (k + 2.) * absolute;
            return Some(SeriesSum {
                sum,
                rounding,
                term,
                index: k + 1.,
                absolute,
                normal,
            });
        }
    }
    None
}
/// The Euler-transformed series 2F1(a, b; c; z), with a bound on the rounding error of the returned sum.
#[cfg(test)]
fn hypergeometric(a: f64, b: f64, c: f64, z: f64) -> Option<(f64, f64)> {
    euler_sum(a, b, c, z).map(|s| (s.sum, s.rounding))
}
/// The logarithmic error of one factor X+j that binary64 forms as fl(X'+j), where X' is within `e` of the exact X.
/// With F' = fl(X'+j) = (X'+j)(1+d), the exact factor is F = X'+j-(X'-X), so F'/F = (1+d)(1+(X'-X)/F) and
/// |X+j| >= |F'|/(1+u) - e. The second factor moves the logarithm by at most rho/(1-rho) with rho = e/|X+j|.
/// Infinite unless rho <= 1/100, so that the sign of F' is the sign of F and the bound is formed accurately.
fn factor_error(formed: f64, e: f64) -> f64 {
    let floor = formed.abs() * (1. - UNIT_LOG) - e;
    let rho = e / floor;
    // NaN and negative floors fail this range test too.
    if floor > 0. && (0. ..=0.01).contains(&rho) {
        rho / (1. - rho) + UNIT_LOG
    } else {
        f64::INFINITY
    }
}
/// Which series a [`Formation`] describes. The Euler series forms its ratio j from (A'+j)(B'+j)/((C'+j)(j+1)), the
/// direct series from (k'+j)(beta'+j)/((s'+(j-1))(j+1)); the primes are the binary64 shape values.
#[derive(Clone, Copy)]
enum Shape {
    Euler,
    Direct,
}
/// Horizon-independent formation errors of the series ratios: entry j of `prefix` is the sum of the logarithmic
/// errors of ratios 0..j-1, so term t_n of the computed recurrence is within a factor exp(prefix[n] + n*z_error) of
/// the exact term. The exact factors are those of the original parameters, so a rounded shape such as A' = a+b-r-1
/// carries its own formation error e_A.
struct Formation {
    factors: [(f64, f64); 3],
    offset: f64,
    /// Ratio-by-ratio sums 0..j-1, kept only when `cached`: the scalar forecast sums on the fly and allocates
    /// nothing, the cached lanes keep the sums for every later horizon. Both add the same terms in the same order.
    prefix: Vec<f64>,
    cached: bool,
    /// From this index on every exact factor is at least one and grows by one per index (see [`Formation::total`]).
    start: Option<usize>,
    /// Horizon-independent closed-form tail constants `(d, first / (1 - first))` for [`Formation::total`] once
    /// `start < n`, precomputed so repeated horizons do not recompute them.
    tail_terms: Option<[(f64, f64); 3]>,
}
impl Formation {
    fn new(p: Parameters, h: History, shape: Shape, cached: bool) -> Self {
        let x = f64::from(h.repeat_purchases);
        let ab = p.a + p.b;
        let factors = match shape {
            Shape::Euler => {
                // A' = ((a+b)-r)-1, B' = a-1 and C' = ((a+b)+x)-1, each rounding at most u of its result.
                let (s2, s3) = (ab - p.r, ab + x);
                let (a0, b0, c0) = (s2 - 1., p.a - 1., s3 - 1.);
                [
                    (a0, UNIT_LOG * (ab.abs() + s2.abs() + a0.abs())),
                    (b0, UNIT_LOG * b0.abs()),
                    (c0, UNIT_LOG * (ab.abs() + s3.abs() + c0.abs())),
                ]
            }
            Shape::Direct => {
                let (k, beta, s) = (p.r + x, p.b + x, ab + x);
                [
                    (k, UNIT_LOG * k.abs()),
                    (beta, UNIT_LOG * beta.abs()),
                    (s, UNIT_LOG * (ab.abs() + s.abs())),
                ]
            }
        };
        let offset = if matches!(shape, Shape::Euler) {
            0.
        } else {
            -1.
        };
        // X+j >= X'+j-e >= 1 once j >= 1+e-X'; the third factor is X3+(j+offset).
        let mut start = 0f64;
        for (i, &(x, e)) in factors.iter().enumerate() {
            let shift = if i == 2 { offset } else { 0. };
            start = start.max((1. + e - x - shift).ceil());
        }
        let small = factors
            .iter()
            .all(|&(x, e)| x.abs() <= 1e100 && e <= 1e-6 * (1. + x.abs()));
        let start = (small && (0. ..=100_000.).contains(&start)).then_some(start as usize);
        let tail_terms = start.and_then(|start| {
            let mut terms = [(0., 0.); 3];
            for (i, &(x, e)) in factors.iter().enumerate() {
                let shift = if i == 2 { offset } else { 0. };
                let d = x + shift + start as f64 - e;
                let first = e / d;
                if !(d >= 1. && first <= 0.01) {
                    return None;
                }
                terms[i] = (d, first / (1. - first));
            }
            Some(terms)
        });
        Self {
            factors,
            offset,
            prefix: Vec::new(),
            cached,
            start,
            tail_terms,
        }
    }
    /// Ratio j: three formed factors, five products, quotients and term updates, and the three roundings of
    /// z = horizon/((alpha+T)+horizon), each with a normal result. Infinite if any of these is not normal.
    fn ratio(&self, j: f64) -> f64 {
        let [(x1, e1), (x2, e2), (x3, e3)] = self.factors;
        let (f1, f2, f3) = (x1 + j, x2 + j, x3 + (j + self.offset));
        let (numerator, denominator) = (f1 * f2, f3 * (j + 1.));
        let coefficient = numerator / denominator;
        if !(numerator.is_normal() && denominator.is_normal() && coefficient.is_normal()) {
            return f64::INFINITY;
        }
        factor_error(f1, e1) + factor_error(f2, e2) + factor_error(f3, e3) + 8. * UNIT_LOG
    }
    /// The summed error of ratios 0..n-1: ratio by ratio, in index order, up to index J = `start`; beyond it a
    /// closed form. For j >= J each exact factor X+j is at least D+(j-J) with D = X'+J-e >= 1, so its rho is at most
    /// e/(D+j-J), and the sum of 1/(D+t) over t = 0..T is at most 1/D + ln(1+T/D). Each rho/(1-rho) is at most
    /// rho/(1-rho_J). With every factor at least one and at most 1e100+100000, all products and quotients of a
    /// ratio are normal. The factor 1+1e-6 covers the rounding of this bound. Callers with any `n` get the same
    /// value, so cached and scalar forecasts agree.
    fn total(&mut self, n: usize) -> f64 {
        if let Some(start) = self.start.filter(|&j| j < n)
            && let Some(terms) = self.tail_terms
        {
            let head = self.explicit(start);
            let t = (n - 1 - start) as f64;
            // Eleven roundings per ratio: the three factor additions, five products, quotients and term updates,
            // and the three of z.
            let mut tail = 11. * UNIT_LOG * (n - start) as f64;
            for &(d, coeff) in &terms {
                tail += coeff * (1. + d * (t / d).ln_1p());
            }
            return head + tail * (1. + 1e-6);
        }
        self.explicit(n)
    }
    /// The summed error of ratios 0..n-1, accumulated ratio by ratio in index order.
    fn explicit(&mut self, n: usize) -> f64 {
        if !self.cached {
            let mut sum = 0.;
            for j in 0..n {
                sum += self.ratio(j as f64);
            }
            return sum;
        }
        if self.prefix.is_empty() {
            self.prefix.push(0.);
        }
        while self.prefix.len() <= n {
            let j = (self.prefix.len() - 1) as f64;
            let next = self.prefix[self.prefix.len() - 1] + self.ratio(j);
            self.prefix.push(next);
        }
        self.prefix[n]
    }
}
/// Horizon-independent enclosures and checks of one history, shared across every horizon and lane of [`Predictor`].
/// Every field is formed with the exact same interval operations and order as the scalar frame, ratio bound, and
/// pole check, so sharing it across horizons changes no bit.
#[derive(Clone, Copy)]
struct QuickBase {
    k: Enclosure,
    beta: Enclosure,
    s: Enclosure,
    q: Enclosure,
    base: Enclosure,
    prefactor: Enclosure,
    prefactor_ok: bool,
    ab_minus_r: Enclosure,
    d: Enclosure,
    e: Enclosure,
    pole: bool,
}
impl QuickBase {
    fn new(p: Parameters, h: History) -> Self {
        let f = Enclosure::point;
        let x = f(f64::from(h.repeat_purchases));
        let k = f(p.r).add(x);
        let beta = f(p.b).add(x);
        let s = f(p.a).add(beta);
        let c = s.sub(f(1.));
        let q = f(p.a).sub(f(1.));
        let base = f(p.alpha).add(f(h.observed_age));
        let prefactor = c.div(q);
        let prefactor_ok = prefactor.finite() && c.finite() && (c.lo > 0. || c.hi < 0.);
        let ab_minus_r = f(p.a).add(f(p.b)).sub(f(p.r));
        let a0 = ab_minus_r.sub(f(1.));
        let d = k.sub(f(p.a)).add(f(2.));
        let e = c.sub(a0.mul(q));
        Self {
            k,
            beta,
            s,
            q,
            base,
            prefactor,
            prefactor_ok,
            ab_minus_r,
            d,
            e,
            pole: pole(p, h),
        }
    }
    fn euler_frame(&self, horizon: f64) -> Option<EulerFrame> {
        if !self.prefactor_ok {
            return None;
        }
        let f = Enclosure::point;
        let u = f(horizon).div(self.base);
        let z = f(horizon).div(self.base.add(f(horizon)));
        if !z.finite() || z.lo <= 0. || z.hi >= 1. {
            return None;
        }
        let log_weight = self.q.mul(u.log1p()?).neg();
        let weight = log_weight.exp();
        log_weight.finite().then_some(EulerFrame {
            prefactor: self.prefactor,
            z,
            log_weight,
            weight,
        })
    }
    fn direct_frame(&self, horizon: f64) -> Option<DirectFrame> {
        if !self.prefactor_ok {
            return None;
        }
        let f = Enclosure::point;
        let u = f(horizon).div(self.base);
        let z = f(horizon).div(self.base.add(f(horizon)));
        if !z.finite() || z.lo <= 0. || z.hi >= 1. {
            return None;
        }
        let log_weight = self.k.mul(u.log1p()?).neg();
        log_weight.finite().then_some(DirectFrame {
            prefactor: self.prefactor,
            z,
            log_weight,
        })
    }
    /// Ratio bound for the Euler series after its term m >= 1, from the original parameters as in [`enclosed_euler`]:
    /// every later ratio z(A+j)(B+j)/((C+j)(j+1)), j >= m, has positive factors and is at most rho. It is at most z
    /// when (C+1-A-B)j + C-AB >= 0 from j = m on; otherwise each of (A+j)/(C+j) and (B+j)/(j+1) is monotone in j and
    /// tends to one, so its supremum is the larger of one and its value at j = m.
    fn euler_rho(&self, p: Parameters, z: Enclosure, m: f64) -> Option<f64> {
        let f = Enclosure::point;
        let back = f(m - 1.);
        let aa = self.ab_minus_r.add(back);
        let bb = f(p.a).add(back);
        let cc = self.s.add(back);
        if !aa.finite() || !bb.finite() || !cc.finite() || cc.lo <= 0. || bb.lo <= 0. {
            return None;
        }
        if aa.lo <= 0. {
            // Before A+j turns positive the ratios change sign. While A+j < 0, |A+j| falls and C+j rises, so
            // |A+j|/(C+j) falls; once A+j >= 0 it is below one, because C-A = r+x > 0. So every later |A+j|/(C+j) is
            // at most the larger of one and its value at j = m, and (B+j)/(j+1) is monotone as below.
            let r1 = f(aa.magnitude()).div(cc);
            let r2 = bb.div(f(m + 1.));
            if !r1.finite() || !r2.finite() {
                return None;
            }
            let rho = z.mul(f(r1.hi.max(1.))).mul(f(r2.hi.max(1.)));
            return (rho.finite() && rho.lo >= 0. && rho.hi < 1.).then_some(rho.hi);
        }
        let rho = if self.d.lo >= 0. && self.d.mul(f(m)).add(self.e).lo >= 0. {
            z
        } else {
            let (r1, r2) = (aa.div(cc), bb.div(f(m + 1.)));
            if !r1.finite() || !r2.finite() {
                return None;
            }
            z.mul(f(r1.hi.max(1.))).mul(f(r2.hi.max(1.)))
        };
        (rho.finite() && rho.lo >= 0. && rho.hi < 1.).then_some(rho.hi)
    }
    /// Ratio bound for the direct series after its term m >= 1, as in [`enclosed_direct_until`]: every later ratio
    /// z(k+j)(beta+j)/((s+j-1)(j+1)) has positive factors, and (k+j)/(j+1) and (beta+j)/(s+j-1) are monotone in j and
    /// tend to one, so each is at most the larger of one and its value at j = m.
    fn direct_rho(&self, z: Enclosure, m: f64) -> Option<f64> {
        let f = Enclosure::point;
        let r1 = self.k.add(f(m)).div(f(m + 1.));
        let r2 = self.beta.add(f(m)).div(self.s.add(f(m - 1.)));
        if !r1.finite() || !r2.finite() || r1.lo <= 0. || r2.lo <= 0. {
            return None;
        }
        let rho = z.mul(f(r1.hi.max(1.))).mul(f(r2.hi.max(1.)));
        (rho.finite() && rho.lo >= 0. && rho.hi < 1.).then_some(rho.hi)
    }
}
/// Work shared by every horizon of one history: the formation errors of both series, the horizon-independent
/// intervals of the one-pass bound, and the active posterior.
struct Shared {
    euler: Formation,
    direct: Formation,
    quick: Option<QuickBase>,
    active: Option<Option<Scaled>>,
    active_admitted: Option<(u64, bool)>,
}
impl Shared {
    /// `cached` keeps the formation sums for later horizons; the scalar forecast passes false and allocates nothing.
    fn new(p: Parameters, h: History, cached: bool) -> Self {
        let euler = Formation::new(p, h, Shape::Euler, cached);
        Self {
            euler,
            direct: Formation::new(p, h, Shape::Direct, cached),
            quick: None,
            active: None,
            active_admitted: None,
        }
    }
    fn quick(&mut self, p: Parameters, h: History) -> QuickBase {
        *self.quick.get_or_insert_with(|| QuickBase::new(p, h))
    }
    fn active(&mut self, p: Parameters, h: History) -> Option<Scaled> {
        *self.active.get_or_insert_with(|| enclosed_active(p, h))
    }
    fn admits_active(&mut self, active: Scaled, alive: f64) -> bool {
        let bits = alive.to_bits();
        if let Some((cached_bits, ok)) = self.active_admitted
            && cached_bits == bits
        {
            return ok;
        }
        let ok = admits(active, alive);
        self.active_admitted = Some((bits, ok));
        ok
    }
}
/// Enclosure of an infinite series from its computed partial sum t'_0 + ... + t'_n, where t'_0 = 1 is exact and
/// every computed term is within exp(lambda) of its exact term (lambda bounds the logarithmic error of t'_n and,
/// because the ratio errors add up, of every earlier term). The exact partial sum differs from the computed one by
/// at most (exp(lambda)-1) sum|t'_j| from the terms and by u/(1-u) times the sum of the n partial sums from the
/// additions, derived here: the addition s'_k = (s'_(k-1) + t'_k)(1+d_k) adds the error (d_k/(1+d_k)) s'_k, whose
/// size is at most u/(1-u) |s'_k|. Each partial sum is at most sum|t'_j|, which the computed `absolute`
/// underestimates by at most a factor (1+u)^n. With n <= 100001, the factor 1+1e-10 covers (1+u)^(2n), and
/// exp(lambda)-1 <= lambda/(1-lambda). `tail` bounds the exact remainder after t_n.
fn running_enclosure(s: &SeriesSum, lambda: f64, tail: f64) -> Option<Enclosure> {
    if !s.normal || !(0. ..1e-3).contains(&lambda) || !s.sum.is_finite() || !s.absolute.is_finite()
    {
        return None;
    }
    let terms = lambda / (1. - lambda) + UNIT_LOG * s.index;
    let error = (terms * s.absolute * (1. + 1e-10) * (1. + 1e-6)).next_up();
    let spread = (error + tail).next_up();
    let out = Enclosure {
        lo: (s.sum - spread).next_down(),
        hi: (s.sum + spread).next_up(),
    };
    out.finite().then_some(out)
}
#[cfg(test)]
fn euler_rho(p: Parameters, h: History, z: Enclosure, m: f64) -> Option<f64> {
    QuickBase::new(p, h).euler_rho(p, z, m)
}
#[cfg(test)]
fn direct_rho(p: Parameters, h: History, z: Enclosure, m: f64) -> Option<f64> {
    QuickBase::new(p, h).direct_rho(z, m)
}
/// The geometric remainder after a term whose exact magnitude is at most |t'| exp(lambda) <= |t'|/(1-lambda).
fn remainder(term: f64, lambda: f64, rho: f64) -> f64 {
    let f = Enclosure::point;
    let magnitude = (term.abs() / (1. - lambda) * (1. + 1e-6)).next_up();
    f(magnitude).mul(f(rho)).div(f(1.).sub(f(rho))).hi
}
/// The conditional mean from the computed Euler sum, enclosed in one pass using the shared horizon-independent
/// intervals of `base`: the running bound of [`running_enclosure`] replaces the term-by-term interval recurrence of
/// [`enclosed_euler`], whose weight and prefactor it shares. `formation` is the formation error of ratios 0..n-1; the
/// three roundings of z add 3u per ratio.
fn quick_euler_with(
    base: &QuickBase,
    p: Parameters,
    horizon: f64,
    s: &SeriesSum,
    formation: f64,
) -> Option<Enclosure> {
    let frame = base.euler_frame(horizon)?;
    let lambda = formation;
    let tail = remainder(s.term, lambda, base.euler_rho(p, frame.z, s.index)?);
    let hyper = running_enclosure(s, lambda, tail)?;
    let out = frame
        .prefactor
        .mul(Enclosure::point(1.).sub(frame.weighted(hyper)?));
    out.finite().then_some(out)
}
#[cfg(test)]
fn quick_euler(
    p: Parameters,
    h: History,
    horizon: f64,
    s: &SeriesSum,
    formation: f64,
) -> Option<Enclosure> {
    quick_euler_with(&QuickBase::new(p, h), p, horizon, s, formation)
}
/// The same for the direct series. Its terms are rescaled by exact powers of two, which change no relative error,
/// and its weight carries the scale as in [`enclosed_direct_until`].
fn quick_direct_with(
    base: &QuickBase,
    horizon: f64,
    d: &DirectSum,
    formation: f64,
) -> Option<Enclosure> {
    let frame = base.direct_frame(horizon)?;
    let lambda = formation;
    let tail = remainder(
        d.series.term,
        lambda,
        base.direct_rho(frame.z, d.series.index)?,
    );
    let hyper = running_enclosure(&d.series, lambda, tail)?;
    let out = frame
        .prefactor
        .mul(Enclosure::point(1.).sub(frame.weighted(d.rescales, hyper)?));
    out.finite().then_some(out)
}
#[cfg(test)]
fn quick_direct(
    p: Parameters,
    h: History,
    horizon: f64,
    d: &DirectSum,
    formation: f64,
) -> Option<Enclosure> {
    quick_direct_with(&QuickBase::new(p, h), horizon, d, formation)
}
/// Alternating posterior expansion for an otherwise unqualified short ordinary forecast. It is the candidate only for
/// a zero-repeat history that both earlier series refuse.
fn short_conditional(p: Parameters, h: History, horizon: f64) -> Option<f64> {
    let x = f64::from(h.repeat_purchases);
    let k = p.r + x;
    let base = p.alpha + h.observed_age;
    let u = horizon / base;
    let c = p.a + p.b + x;
    let rho = u * k.max(1.);
    let rho_in_range = rho > 0. && rho <= 0.125;
    if k > 1024.
        || !base.is_normal()
        || !u.is_normal()
        || !c.is_finite()
        || c - 1. == 0.
        || !rho_in_range
    {
        return None;
    }
    let mut term = k * u;
    if !term.is_normal() {
        return None;
    }
    let (mut sum, mut correction, mut absolute) = (term, 0., term);
    for n in 1..=256 {
        let nf = f64::from(n);
        let ratio = u * ((k + nf) / (nf + 1.)) * ((p.a + (nf - 1.)) / (c + (nf - 1.)));
        if !ratio.is_finite() || !(0. ..0.126).contains(&ratio) {
            return None;
        }
        let next_term = -term * ratio;
        // An alternating, decreasing series has remainder at most the first omitted term.
        // Inflate by recurrence roundoff and charge all computed positive magnitudes.
        let e = (64. * nf + 128.) * f64::EPSILON;
        let gamma = (e / (1. - e)).next_up();
        let error =
            (next_term.abs() * (1. + gamma) + gamma * absolute + 8. * f64::EPSILON * sum.abs())
                .next_up();
        if error <= 1e-11 * sum.abs() && sum.is_normal() && sum > 0. {
            return Some(sum);
        }
        if !next_term.is_normal() {
            return None;
        }
        let add = next_term - correction;
        let next = sum + add;
        correction = (next - sum) - add;
        sum = next;
        absolute += next_term.abs();
        term = next_term;
    }
    None
}
/// Where a candidate came from: the Euler or the direct series of version 0.2.2, or the short posterior series for a
/// zero-repeat history that both refuse.
enum Source {
    Euler(SeriesSum),
    Direct(DirectSum),
    Short,
}
/// The direct series at the shapes of version 0.2.2.
fn direct_of(p: Parameters, h: History, horizon: f64, z: f64) -> Option<DirectSum> {
    direct_of_capped(p, h, horizon, z, DIRECT_TERMS)
}
/// The direct series stopped after `limit` terms (`<= DIRECT_TERMS`). Callers pass a smaller `limit` only when a
/// valid enclosure already proves no index `k >= limit` can certify a candidate that the enclosure fails to prove
/// wrong.
fn direct_of_capped(
    p: Parameters,
    h: History,
    horizon: f64,
    z: f64,
    limit: u32,
) -> Option<DirectSum> {
    if limit == 0 {
        return None;
    }
    let x = f64::from(h.repeat_purchases);
    let log_weight = -(p.r + x) * (horizon / (p.alpha + h.observed_age)).ln_1p();
    direct_evaluation_capped(p.r + x, p.b + x, p.a + p.b + x, z, log_weight, limit)
}
/// Upper bound on the iteration count `k + 1` at which [`direct_evaluation`] could still return a certified bracket
/// that `interval` does not prove wrong at [`SERIES_TOLERANCE`].
///
/// Proof:
/// Let `scale = c / (a - 1)` be the binary64 prefactor of [`from_bracket`], with `scale` normal, and let
/// `interval = [lo1, hi1]` be a valid outward enclosure of the exact conditional mean (`lo1 > 0`, `hi1` normal).
/// If `second = from_bracket(..., bracket)` is not proved wrong by `interval`, then `conditional = scale * bracket`
/// satisfies `0 < conditional <= hi1 * (1 + 2 * SERIES_TOLERANCE)`. A subnormal `conditional` cannot satisfy
/// [`Enclosure::qualifies`], so any qualifiable candidate has normal `conditional`, giving
/// `|bracket| <= (hi1 / |scale|) * (1 + 1e-5) <= b_max` via outward interval arithmetic.
/// When `b_max < 0.5`, `bracket = 1 - weighted` implies `|weighted| >= 1 - b_max - 1e-6 = w_min > 0`.
/// In [`direct_evaluation`], for every `0 <= k < DIRECT_TERMS` with finite nonzero `sum`, outward accumulation of
/// `absolute` against `sum` satisfies `absolute / |sum| >= (1 - u)^k / (1 + u)^k > 0.999`, and `exponent >= 0`, so
/// `rounding >= ROUNDING * (0.999 * (k + 2) + |log_weight| + 1)`.
/// Certification `rounding * |weighted| <= SERIES_TOLERANCE * |bracket|` therefore requires
/// `0.999 * (k + 2) + |log_weight| + 1 <= (SERIES_TOLERANCE * b_max) / (ROUNDING * w_min) * (1 + 1e-5)`.
/// No larger `k` can certify a candidate that `interval` fails to prove wrong, so capping at `limit` (and skipping
/// `direct_evaluation` when `limit == 0`) preserves every returned bit and error identically.
fn direct_term_cap(p: Parameters, h: History, horizon: f64, interval: Enclosure) -> u32 {
    if !interval.finite() || interval.lo <= 0. || !interval.hi.is_normal() {
        return DIRECT_TERMS;
    }
    let x = f64::from(h.repeat_purchases);
    let c = p.a + p.b + x - 1.;
    let scale = c / (p.a - 1.);
    if !scale.is_normal() {
        return DIRECT_TERMS;
    }
    let b_max = Enclosure::point(interval.hi)
        .div(Enclosure::point(scale.abs()))
        .mul(Enclosure::point(1. + 1e-5))
        .hi;
    if !b_max.is_finite() || b_max >= 0.5 {
        return DIRECT_TERMS;
    }
    let w_min = 1. - b_max - 1e-6;
    let log_weight = -(p.r + x) * (horizon / (p.alpha + h.observed_age)).ln_1p();
    if !log_weight.is_finite() {
        return DIRECT_TERMS;
    }
    let budget = (SERIES_TOLERANCE * b_max) / (ROUNDING * w_min) * (1. + 1e-5);
    let max_k = (budget - (log_weight.abs() + 1.)) / 0.999 - 2.;
    if !max_k.is_finite() {
        return DIRECT_TERMS;
    }
    if max_k < 0. {
        return 0;
    }
    let cap = max_k.floor();
    if cap >= f64::from(DIRECT_TERMS) {
        DIRECT_TERMS
    } else {
        (cap as u32).saturating_add(1).min(DIRECT_TERMS)
    }
}
/// The forecast of eq. 10 from a bracket, with the checks and clamps of version 0.2.2.
fn from_bracket(
    p: Parameters,
    h: History,
    alive: f64,
    bracket: f64,
) -> Result<Prediction, crate::Error> {
    let c = p.a + p.b + f64::from(h.repeat_purchases) - 1.;
    let conditional = c / (p.a - 1.) * bracket;
    let expected = alive * conditional;
    if !expected.is_finite() || !conditional.is_finite() || expected < -1e-8 {
        return Err(crate::Error::precision("unstable BG/NBD forecast"));
    }
    Ok(Prediction {
        probability_active: alive,
        expected_if_active: conditional.max(0.),
        expected_purchases: expected.max(0.),
    })
}
/// The candidate forecast, bit for bit and refusal for refusal what version 0.2.2 returned: the Euler series when
/// its rounding guard passes, otherwise the direct series. A zero-repeat
/// history that both refuse takes the short posterior series as its candidate. Only an enclosure decides whether a
/// candidate is returned; the guard only chooses it, since it also passed values that an enclosure proves wrong.
fn ordinary_candidate(
    p: Parameters,
    h: History,
    alive: f64,
    horizon: f64,
    z: f64,
    euler: Option<SeriesSum>,
) -> Result<(Prediction, Source), crate::Error> {
    if let Some(s) = euler {
        let weight = (1. - z).powf(p.a - 1.);
        let product = weight * s.sum;
        let unstable = weight * s.rounding > SERIES_TOLERANCE * product.abs().max(1.);
        if !unstable {
            return from_bracket(p, h, alive, 1. - product).map(|v| (v, Source::Euler(s)));
        }
    }
    if let Some(d) = direct_of(p, h, horizon, z) {
        return from_bracket(p, h, alive, d.bracket).map(|v| (v, Source::Direct(d)));
    }
    if h.repeat_purchases == 0
        && h.last_repeat_age == 0.
        && let Some(short) = short_conditional(p, h, horizon)
    {
        let short = Prediction {
            probability_active: 1.,
            expected_if_active: short,
            expected_purchases: short,
        };
        return Ok((short, Source::Short));
    }
    Err(crate::Error::precision(
        "unstable BG/NBD hypergeometric series",
    ))
}

/// Outward binary64 enclosures. Every elementary result includes adjacent floats,
/// including an absolute underflow allowance. Nonfinite endpoints refuse.
#[derive(Clone, Copy, Debug)]
struct Enclosure {
    lo: f64,
    hi: f64,
}
impl Enclosure {
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }
    fn invalid() -> Self {
        Self {
            lo: f64::NAN,
            hi: f64::NAN,
        }
    }
    fn finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }
    fn add(self, b: Self) -> Self {
        Self {
            lo: (self.lo + b.lo).next_down(),
            hi: (self.hi + b.hi).next_up(),
        }
    }
    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }
    fn sub(self, b: Self) -> Self {
        self.add(b.neg())
    }
    fn mul(self, b: Self) -> Self {
        if !self.finite() || !b.finite() {
            return Self::invalid();
        }
        let v = [
            self.lo * b.lo,
            self.lo * b.hi,
            self.hi * b.lo,
            self.hi * b.hi,
        ];
        Self {
            lo: v.into_iter().fold(f64::INFINITY, f64::min).next_down(),
            hi: v.into_iter().fold(f64::NEG_INFINITY, f64::max).next_up(),
        }
    }
    fn div(self, b: Self) -> Self {
        if !self.finite() || !b.finite() || (b.lo <= 0. && b.hi >= 0.) {
            return Self::invalid();
        }
        let v = [
            self.lo / b.lo,
            self.lo / b.hi,
            self.hi / b.lo,
            self.hi / b.hi,
        ];
        Self {
            lo: v.into_iter().fold(f64::INFINITY, f64::min).next_down(),
            hi: v.into_iter().fold(f64::NEG_INFINITY, f64::max).next_up(),
        }
    }
    fn magnitude(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
    fn log1p(self) -> Option<Self> {
        if !self.finite() || self.lo < 2. * f64::MIN_POSITIVE {
            return None;
        }
        let (a, b) = (self.lo.ln_1p(), self.hi.ln_1p());
        if !a.is_normal() || !b.is_normal() {
            return None;
        }
        // Explicit relative-libm premise, applied only in its normal-result domain.
        let e = 4. * f64::EPSILON;
        Some(Self {
            lo: (a / (1. + e)).next_down(),
            hi: (b / (1. - e)).next_up(),
        })
    }
    fn exp(self) -> Option<Self> {
        // These exact integer limits ensure true and computed exponentials are normal
        // before invoking the relative-error premise. Scaling handles larger exponents.
        if !self.finite() || self.lo < -700. || self.hi > 700. {
            return None;
        }
        let (a, b) = (self.lo.exp(), self.hi.exp());
        let e = 4. * f64::EPSILON;
        let out = Self {
            lo: (a / (1. + e)).next_down(),
            hi: (b / (1. - e)).next_up(),
        };
        (out.lo.is_normal() && out.hi.is_normal()).then_some(out)
    }
    fn qualifies(self, value: f64, tolerance: f64) -> bool {
        self.finite()
            && self.lo > 0.
            && value.is_normal()
            && value > 0.
            && (value - self.lo)
                .abs()
                .next_up()
                .max((self.hi - value).abs().next_up())
                <= (tolerance * self.lo.min(value)).next_down()
    }
    fn proves_wrong(self, value: f64, tolerance: f64) -> bool {
        if !self.finite() || self.lo <= 0. || !value.is_finite() {
            return false;
        }
        if value <= 0. {
            return tolerance < 1.;
        }
        if value < self.lo {
            return (self.lo - value).next_down() > (tolerance * self.lo).next_up();
        }
        if value > self.hi {
            return (value - self.hi).next_down() > (tolerance * self.hi).next_up();
        }
        false
    }
    fn midpoint(self, tolerance: f64) -> Option<f64> {
        let m = self.lo + (self.hi - self.lo) * 0.5;
        self.qualifies(m, tolerance).then_some(m)
    }
}
/// The midpoint rule: a candidate's conditional mean changes only when `interval` proves it wrong, and then only to
/// the midpoint of `interval`, which must itself qualify. Without that proof the candidate is kept or refused, never
/// replaced. The forecast built from the midpoint must still pass [`completed`]: its active probability is the
/// candidate's and must be admitted, and its unconditional mean, the probability times the midpoint, must be
/// admitted too.
fn corrected_mean(interval: Enclosure, old: f64) -> Option<f64> {
    if !interval.proves_wrong(old, SERIES_TOLERANCE) {
        return None;
    }
    interval.midpoint(SERIES_TOLERANCE)
}
/// The smallest magnitude in an interval that excludes zero, and zero otherwise.
fn magnitude_floor(e: Enclosure) -> f64 {
    if e.lo > 0. {
        e.lo
    } else if e.hi < 0. {
        -e.hi
    } else {
        0.
    }
}
/// An upper bound of the conditional mean: E[(1 - (1+p u)^-k)/p] <= k u, since (1+y)^-k >= 1 - k y for y >= 0.
fn mean_cap(p: Parameters, h: History, horizon: f64) -> f64 {
    let f = Enclosure::point;
    let u = f(horizon).div(f(p.alpha).add(f(h.observed_age)));
    f(p.r).add(f(f64::from(h.repeat_purchases))).mul(u).hi
}
/// Whether an interval loop can still accept. Its partial-sum interval only widens, so every later output is at
/// least `floor` wide, the smallest magnitudes of the prefactor and the weight times the partial sum's width. A
/// qualification needs a width of at most 2e-9 times the target, a midpoint after a proof of error at most 5e-10
/// times the value, which is at most `cap`. Beyond 2.03e-9 max(target, cap) the loop can only end without an
/// interval, so it ends now with the same result.
fn beyond_reach(floor: f64, target: f64, cap: f64) -> bool {
    floor.is_finite() && floor * (1. - 1e-12) > 2.03 * SERIES_TOLERANCE * target.abs().max(cap)
}
/// An interval loop can stop once its remainder allowance is under 1% of the width of `out` and the width exceeds
/// twice the largest width that any acceptance (a qualification, or a midpoint after a proof of error) admits.
/// Later terms then only widen the partial sum, so the loop cannot succeed; stopping refuses sooner, never wrongly.
fn exhausted(out: Enclosure, spread: f64, target: f64) -> bool {
    let width = out.hi - out.lo;
    out.finite()
        && spread <= 0.01 * width
        && width > 4. * SERIES_TOLERANCE * out.magnitude().max(target.abs())
}
/// The short posterior series encloses the exact original parameters, including
/// k=r+x, c=a+b+x, base and u formation. A first-omitted-term enclosure is used. Its terms alternate in sign and
/// each ratio is at most u*max(k,1)*(a+n-1)/(c+n-1) < u*max(k,1); while that is below one the terms decrease, so
/// the first omitted term bounds the remainder. The enclosure accepts ratios up to 1/2, the candidate series of
/// [`short_conditional`] only up to 1/8.
fn enclosed_short(p: Parameters, h: History, horizon: f64, target: f64) -> Option<Enclosure> {
    posterior_series(p, h, horizon, target, true, |out| {
        out.qualifies(target, SERIES_TOLERANCE)
    })
}
/// The same posterior series without a ratio gate, for any u = horizon/(alpha+T). Its remainder bound comes from
/// Taylor's theorem rather than from alternation: with h(y) = 1 - (1+y)^-k, the n-th derivative is
/// (-1)^(n-1) (k)_n (1+y)^(-k-n), so the remainder after N terms is
/// R_N(y) = integral from 0 to y of h^(N+1)(t) (y-t)^N / N! dt, and |h^(N+1)(t)| <= (k)_(N+1) for t >= 0 gives
/// |R_N(y)| <= (k)_(N+1) y^(N+1) / (N+1)! for every y >= 0. The conditional mean is E[h(p u)/p] over the
/// posterior Beta(a, b+x) of p (derived here: given that the customer is active, the likelihood factorises as
/// lambda^x e^(-lambda T) (1-p)^x, so the beta prior on p updates to Beta(a, b+x)), so the exact remainder of the series is at most
/// (k)_(N+1) u^(N+1) E[p^N] / (N+1)!, the magnitude of the first omitted term, however large u is. The series need
/// not converge: it is used only up to the first N whose enclosure qualifies the target or proves it wrong.
/// It is tried after every other route, so it never replaces an interval those routes find.
fn enclosed_posterior(p: Parameters, h: History, horizon: f64, target: f64) -> Option<Enclosure> {
    posterior_series(p, h, horizon, target, false, |out| {
        out.qualifies(target, SERIES_TOLERANCE)
    })
}
/// A cheap test, in plain binary64 and without any claim of accuracy, of whether the posterior series reaches a
/// term below 1e-12 of its partial sum within its 256 terms. It only decides whether [`ordinary_prediction`] tries
/// that series before the interval recurrences; every value it lets through is still proved by the enclosure.
fn posterior_settles(p: Parameters, h: History, horizon: f64) -> bool {
    let x = f64::from(h.repeat_purchases);
    let (k, c, u) = (p.r + x, p.a + p.b + x, horizon / (p.alpha + h.observed_age));
    let mut term = k * u;
    let mut sum = term;
    for n in 1..=256 {
        let nf = f64::from(n);
        term *= -u * ((k + nf) / (nf + 1.)) * ((p.a + (nf - 1.)) / (c + (nf - 1.)));
        if !term.is_finite() || !sum.is_finite() {
            return false;
        }
        if term.abs() <= 1e-12 * sum.abs() {
            return true;
        }
        sum += term;
    }
    false
}
fn posterior_series(
    p: Parameters,
    h: History,
    horizon: f64,
    target: f64,
    gated: bool,
    accepts: impl Fn(Enclosure) -> bool,
) -> Option<Enclosure> {
    posterior_until(p, h, horizon, target, gated, true, accepts)
}
/// The posterior series loop. `disproves` also returns an interval that proves `target` wrong.
fn posterior_until(
    p: Parameters,
    h: History,
    horizon: f64,
    target: f64,
    gated: bool,
    disproves: bool,
    accepts: impl Fn(Enclosure) -> bool,
) -> Option<Enclosure> {
    let f = Enclosure::point;
    let x = f(f64::from(h.repeat_purchases));
    let k = f(p.r).add(x);
    let c = f(p.a).add(f(p.b).add(x));
    let base = f(p.alpha).add(f(h.observed_age));
    let u = f(horizon).div(base);
    if !u.finite() || u.lo <= 0. || !k.finite() || !c.finite() {
        return None;
    }
    let rho = u.mul(f(k.hi.max(1.))).hi;
    if gated && !(rho > 0. && rho <= 0.5) {
        return None;
    }
    let mut term = k.mul(u);
    let mut sum = term;
    // Every valid enclosure of the exact conditional mean y satisfies lo <= y <= upper, where `upper` starts at
    // (k * u).hi >= y (see `mean_cap`) and tightens with each finite enclosure `out.hi >= y`. Every acceptance
    // (`qualifies` at SERIES_TOLERANCE, `midpoint` at MIDPOINT_TOLERANCE, or `disproves` with midpoint at 1e-11)
    // requires out.hi - out.lo <= 2 * SERIES_TOLERANCE * out.lo <= 2 * SERIES_TOLERANCE * upper. Outward interval
    // addition never narrows `sum`, so every later `out` is at least `sum.hi - sum.lo` wide; once that width
    // exceeds `beyond_reach` (or overflows to infinity), no later iteration can accept and the loop exits early
    // with the same `None`.
    let mut upper = term.hi;
    for n in 1..=256 {
        let nf = f64::from(n);
        let nm = f(nf - 1.);
        let ratio = u
            .mul(k.add(f(nf)).div(f(nf + 1.)))
            .mul(f(p.a).add(nm).div(c.add(nm)));
        if !ratio.finite() || ratio.lo < 0. || (gated && ratio.hi > 0.50000000000001) {
            return None;
        }
        let next = term.mul(ratio).neg();
        let tail = next.magnitude();
        let out = sum.add(Enclosure {
            lo: -tail,
            hi: tail,
        });
        if accepts(out)
            || (disproves
                && out.proves_wrong(target, SERIES_TOLERANCE)
                && out.midpoint(1e-11).is_some())
        {
            return Some(out);
        }
        // When `disproves` is false, the only caller (`ordinary_checked`) accepts solely `out.qualifies(target,
        // SERIES_TOLERANCE)`. Once a valid outward enclosure `out` proves `target` wrong at `SERIES_TOLERANCE`, no
        // later valid outward enclosure can ever qualify `target` (same lemma as in `disproved`), so returning `None`
        // here avoids running the remaining iterations to 256 with the exact same result.
        if !disproves && out.proves_wrong(target, SERIES_TOLERANCE) {
            return None;
        }
        if out.finite() && out.hi > 0. {
            upper = upper.min(out.hi);
        }
        term = next;
        sum = sum.add(term);
        if !sum.finite() {
            return None;
        }
        let width = sum.hi - sum.lo;
        if !width.is_finite() || beyond_reach(width, 0., upper) {
            return None;
        }
    }
    None
}
/// exp(exponent) * hyper. Below the range of the exponential premise a power of two 2^j moves from the sum into the
/// exponent: exp(E) S = exp(E + j ln 2) (S / 2^j), with the division enclosed outward. When even that cannot help,
/// because exp(E.hi) |S| <= exp(E.hi + ln|S|) is below exp(-700) (the logarithm with a margin of one), the product
/// is enclosed by [-exp(-700), exp(-700)], using the upper end of the enclosure of exp(-700).
fn scaled_product(exponent: Enclosure, hyper: Enclosure) -> Option<Enclosure> {
    let f = Enclosure::point;
    if !exponent.finite() || !hyper.finite() {
        return None;
    }
    if exponent.lo >= -700. {
        return Some(exponent.exp()?.mul(hyper));
    }
    let size = hyper.magnitude();
    if size == 0. {
        return Some(f(0.));
    }
    if exponent.hi + size.ln() + 1. < -700. {
        let bound = f(-700.).exp()?.hi;
        return Some(Enclosure {
            lo: -bound,
            hi: bound,
        });
    }
    let shift = ((-690. - exponent.lo) / std::f64::consts::LN_2).ceil();
    if !(1. ..=1000.).contains(&shift) {
        return None;
    }
    let moved = hyper.div(f(power_of_two(shift as i32)));
    Some(exponent.add(f(shift).mul(LOG_TWO)).exp()?.mul(moved))
}
/// An enclosure of ln 2, rather than its rounded constant treated as exact.
const LOG_TWO: Enclosure = Enclosure {
    lo: 0.6931471805599452,
    hi: 0.6931471805599454,
};
/// The horizon-dependent parts of the direct equation-10 enclosure, from original inputs.
struct DirectFrame {
    prefactor: Enclosure,
    z: Enclosure,
    log_weight: Enclosure,
}
impl DirectFrame {
    /// The weight (1+u)^-(r+x), times 2^(600*rescales) to undo the rescaling, times the rescaled sum `hyper`.
    fn weighted(&self, rescales: f64, hyper: Enclosure) -> Option<Enclosure> {
        scaled_product(
            self.log_weight
                .add(Enclosure::point(rescales * 600.).mul(LOG_TWO)),
            hyper,
        )
    }
}
fn direct_frame(p: Parameters, h: History, horizon: f64) -> Option<DirectFrame> {
    QuickBase::new(p, h).direct_frame(horizon)
}
/// Direct equation-10 enclosure, formed from original inputs. This avoids using
/// rounded Euler A/B/C as if they were exact model parameters.
fn enclosed_direct(p: Parameters, h: History, horizon: f64, target: f64) -> Option<Enclosure> {
    enclosed_direct_until(p, h, horizon, target, |out| {
        out.qualifies(target, SERIES_TOLERANCE)
    })
}
// A composition can need a narrower interval than its conditional field alone.
// Continue the same certified recurrence until the caller's complete goal fits.
fn enclosed_direct_until(
    p: Parameters,
    h: History,
    horizon: f64,
    target: f64,
    accepts: impl Fn(Enclosure) -> bool,
) -> Option<Enclosure> {
    let f = Enclosure::point;
    let frame = direct_frame(p, h, horizon)?;
    let (prefactor, z) = (frame.prefactor, frame.z);
    let x = f(f64::from(h.repeat_purchases));
    let k = f(p.r).add(x);
    let beta = f(p.b).add(x);
    let s = f(p.a).add(beta);
    let c = s.sub(f(1.));
    let (mut term, mut sum, mut rescales) = (f(1.), f(1.), 0u32);
    let cap = mean_cap(p, h, horizon);
    // The smallest weight times 2^(600 rescales), where that exponential lies inside its premise range.
    let scale = |rescales: u32| {
        let exponent = frame
            .log_weight
            .add(f(f64::from(rescales) * 600.).mul(LOG_TWO));
        exponent.exp().map(|w| magnitude_floor(prefactor) * w.lo)
    };
    let mut floor = scale(0);
    for n in 0..100000 {
        let nf = f64::from(n);
        let denominator = if n == 0 { c } else { s.add(f(nf - 1.)) }.mul(f(nf + 1.));
        let ratio = k.add(f(nf)).mul(beta.add(f(nf))).div(denominator).mul(z);
        term = term.mul(ratio);
        sum = sum.add(term);
        if !sum.finite() || !term.finite() {
            return None;
        }
        if sum.magnitude().max(term.magnitude()) > RESCALE {
            sum = sum.div(f(RESCALE));
            term = term.div(f(RESCALE));
            rescales += 1;
            floor = scale(rescales);
        }
        if floor.is_some_and(|floor| beyond_reach(floor * (sum.hi - sum.lo), target, cap)) {
            return None;
        }
        let next = f(nf + 1.);
        let r1 = k.add(next).div(f(nf + 2.));
        let r2 = beta.add(next).div(s.add(f(nf)));
        if !r1.finite() || !r2.finite() {
            return None;
        }
        let rho = z.mul(f(r1.hi.max(1.))).mul(f(r2.hi.max(1.)));
        if !rho.finite() || rho.hi >= 1. || rho.lo < 0. {
            continue;
        }
        let tail = f(term.magnitude())
            .mul(f(rho.hi))
            .div(f(1.).sub(f(rho.hi)))
            .hi;
        if !tail.is_finite() {
            continue;
        }
        let rest = if c.lo > 0. {
            Enclosure { lo: 0., hi: tail }
        } else {
            Enclosure { lo: -tail, hi: 0. }
        };
        let hyper = sum.add(rest);
        if let Some(product) = frame.weighted(f64::from(rescales), hyper) {
            let out = prefactor.mul(f(1.).sub(product));
            if accepts(out)
                || (out.proves_wrong(target, SERIES_TOLERANCE)
                    && out.midpoint(SERIES_TOLERANCE * 0.25).is_some())
            {
                return Some(out);
            }
            if exhausted(
                out,
                prefactor.magnitude() * product.magnitude() / hyper.magnitude() * tail,
                target,
            ) {
                return None;
            }
        }
    }
    None
}
/// The horizon-dependent parts of the Euler enclosure, from original inputs.
struct EulerFrame {
    prefactor: Enclosure,
    z: Enclosure,
    log_weight: Enclosure,
    weight: Option<Enclosure>,
}
impl EulerFrame {
    /// The weight (1-z)^(a-1) = exp(-(a-1) log1p(u)) times `hyper`.
    fn weighted(&self, hyper: Enclosure) -> Option<Enclosure> {
        match self.weight {
            Some(weight) => Some(weight.mul(hyper)),
            None => scaled_product(self.log_weight, hyper),
        }
    }
}
fn euler_frame(p: Parameters, h: History, horizon: f64) -> Option<EulerFrame> {
    QuickBase::new(p, h).euler_frame(horizon)
}
/// Euler enclosure with original-parameter recurrence factors. In particular,
/// B+j=a+(j-1) and C+j=a+b+x+(j-1), rather than adding j to rounded B/C.
fn enclosed_euler(p: Parameters, h: History, horizon: f64, target: f64) -> Option<Enclosure> {
    let f = Enclosure::point;
    let frame = euler_frame(p, h, horizon)?;
    let (prefactor, z) = (frame.prefactor, frame.z);
    let x = f(f64::from(h.repeat_purchases));
    let k = f(p.r).add(x);
    let s = f(p.a).add(f(p.b).add(x));
    let c = s.sub(f(1.));
    let q = f(p.a).sub(f(1.));
    let a0 = f(p.a).add(f(p.b)).sub(f(p.r)).sub(f(1.));
    let (mut term, mut sum) = (f(1.), f(1.));
    let cap = mean_cap(p, h, horizon);
    let scale = frame.weight.map(|w| magnitude_floor(prefactor) * w.lo);
    for n in 0..100000 {
        let nf = f64::from(n);
        let an = if n == 0 {
            a0
        } else {
            f(p.a).add(f(p.b)).sub(f(p.r)).add(f(nf - 1.))
        };
        let bn = if n == 0 { q } else { f(p.a).add(f(nf - 1.)) };
        let cn = if n == 0 { c } else { s.add(f(nf - 1.)) };
        term = term.mul(an.mul(bn).div(cn.mul(f(nf + 1.))).mul(z));
        sum = sum.add(term);
        if !term.finite() || !sum.finite() {
            return None;
        }
        if scale.is_some_and(|scale| beyond_reach(scale * (sum.hi - sum.lo), target, cap)) {
            return None;
        }
        let next = f(nf + 1.);
        let aa = f(p.a).add(f(p.b)).sub(f(p.r)).add(f(nf));
        let bb = f(p.a).add(f(nf));
        let cc = s.add(f(nf));
        if !aa.finite() || !bb.finite() || !cc.finite() {
            return None;
        }
        if aa.lo <= 0. || bb.lo <= 0. || cc.lo <= 0. {
            continue;
        }
        let d = k.sub(f(p.a)).add(f(2.));
        let e = c.sub(a0.mul(q));
        let rho = if d.lo >= 0. && d.mul(next).add(e).lo >= 0. {
            z
        } else {
            let r1 = aa.div(cc);
            let r2 = bb.div(f(nf + 2.));
            if !r1.finite() || !r2.finite() {
                return None;
            }
            z.mul(f(r1.hi.max(1.))).mul(f(r2.hi.max(1.)))
        };
        if !rho.finite() || rho.lo < 0. || rho.hi >= 1. {
            continue;
        }
        let tail = f(term.magnitude())
            .mul(f(rho.hi))
            .div(f(1.).sub(f(rho.hi)))
            .hi;
        if !tail.is_finite() {
            continue;
        }
        let hyper = sum.add(Enclosure {
            lo: -tail,
            hi: tail,
        });
        let Some(product) = frame.weighted(hyper) else {
            continue;
        };
        let out = prefactor.mul(f(1.).sub(product));
        if out.qualifies(target, SERIES_TOLERANCE)
            || (out.proves_wrong(target, SERIES_TOLERANCE)
                && out.midpoint(SERIES_TOLERANCE * 0.25).is_some())
        {
            return Some(out);
        }
        if exhausted(
            out,
            2. * prefactor.magnitude() * product.magnitude() / hyper.magnitude() * tail,
            target,
        ) {
            return None;
        }
    }
    None
}

/// Preserve the established unrelated pole refusal even if a removable product
/// could be algebraically recovered. Near-one forecasts retain their own policy.
fn pole(p: Parameters, h: History) -> bool {
    let c = Enclosure::point(p.a)
        .add(Enclosure::point(p.b))
        .add(Enclosure::point(f64::from(h.repeat_purchases)))
        .sub(Enclosure::point(1.));
    c.lo <= 0. && c.hi >= 0.
}
fn enclosed_conditional(p: Parameters, h: History, horizon: f64, target: f64) -> Option<Enclosure> {
    if pole(p, h) {
        return None;
    }
    enclosed_routes(p, h, horizon, target).or_else(|| enclosed_posterior(p, h, horizon, target))
}
/// The routes in their order before the posterior series without a gate was added.
fn enclosed_routes(p: Parameters, h: History, horizon: f64, target: f64) -> Option<Enclosure> {
    enclosed_short(p, h, horizon, target).or_else(|| {
        if p.a + p.b - p.r - 1. < -4. {
            enclosed_direct(p, h, horizon, target).or_else(|| enclosed_euler(p, h, horizon, target))
        } else {
            enclosed_euler(p, h, horizon, target).or_else(|| enclosed_direct(p, h, horizon, target))
        }
    })
}
/// A nonnegative exact value enclosed as `y * 2^-shift`. The scale lets a probability of being active that lies
/// below the binary64 range, or in its subnormal part, still be bounded with relative precision.
#[derive(Clone, Copy, Debug)]
struct Scaled {
    y: Enclosure,
    shift: i32,
}
/// 2^e as a binary64 number: exact for -1074 <= e <= 1023, zero below and infinite above.
fn power_of_two(e: i32) -> f64 {
    if e > 1023 {
        f64::INFINITY
    } else if e >= -1022 {
        f64::from_bits(((1023 + e) as u64) << 52)
    } else if e >= -1074 {
        f64::from_bits(1u64 << (e + 1074))
    } else {
        0.
    }
}
/// v * 2^shift in exact power-of-two steps; each step is exact unless it overflows to infinity.
fn scale_up(v: f64, shift: i32) -> f64 {
    let (mut v, mut left) = (v, shift);
    while left > 0 && v.is_finite() && v != 0. {
        let step = left.min(1000);
        v *= power_of_two(step);
        left -= step;
    }
    v
}
/// Whether a returned value `v` meets the accuracy this module guarantees for the exact value y enclosed by `s`:
/// |v - y| <= 1e-9 max(y, 2^-1022). Where every enclosed value is at least 2^-1022, the smallest normal number,
/// this is the 1e-9 relative qualification used for every other output. Below it a binary64 number cannot hold
/// 1e-9 relative precision, so the bound becomes absolute, 1e-9 * 2^-1022 (about 2.2e-317, or 4.5 million
/// subnormal spacings), and stays continuous at 2^-1022. A true value below 2^-1075, half the smallest subnormal,
/// rounds to 0, which this rule admits. |v - y| - 1e-9 max(y, 2^-1022) is convex on each side of 2^-1022, so the
/// rule holds on the whole enclosure if it holds at both ends and at 2^-1022 when that lies inside.
fn admits(s: Scaled, v: f64) -> bool {
    let (y, shift) = (s.y, s.shift);
    if !y.finite() || y.lo < 0. || !v.is_finite() || v < 0. {
        return false;
    }
    if shift > 2045 {
        // 2^(shift-1022) would overflow. Every enclosed value is below 2^(1024-shift) <= 2^-1022, so the rule is
        // the absolute allowance F = 1e-9 * 2^-1022, checked in unscaled units: v <= F covers y below v (y >= 0),
        // and an upper bound of y, scaled down with each step rounded up, covers y above v.
        let allowance = (SERIES_TOLERANCE * f64::MIN_POSITIVE).next_down();
        let (mut top, mut left) = (y.hi, shift);
        while left > 0 {
            let step = left.min(1000);
            top = (top * power_of_two(-step)).next_up();
            left -= step;
        }
        return v <= allowance && (top - v).max(0.).next_up() <= allowance;
    }
    let value = scale_up(v, shift);
    if !value.is_finite() {
        return false;
    }
    let normal = power_of_two(shift - 1022);
    if y.lo >= normal {
        return y.qualifies(value, SERIES_TOLERANCE);
    }
    let holds = |point: f64| {
        (value - point).abs().next_up() <= (SERIES_TOLERANCE * point.max(normal)).next_down()
    };
    holds(y.lo) && holds(y.hi) && (y.hi < normal || holds(normal))
}
/// Stable active-posterior enclosure. b+(x-1) avoids losing b at x=1. With E = (r+x) ln((alpha+T)/(alpha+tx)) and
/// odds = a/(b+x-1), the probability is 1/(1+odds e^E). For E up to 700 it is enclosed directly. Beyond, an
/// integer m <= E/ln 2 gives P 2^m = 1/(odds e^(E-m ln 2) + 2^-m), which keeps every intermediate normal however
/// small P is.
fn enclosed_active(p: Parameters, h: History) -> Option<Scaled> {
    let f = Enclosure::point;
    if h.repeat_purchases == 0 {
        return Some(Scaled { y: f(1.), shift: 0 });
    }
    let k = f(p.r).add(f(f64::from(h.repeat_purchases)));
    let beta = f(p.b).add(f(f64::from(h.repeat_purchases - 1)));
    let base = f(p.alpha).add(f(h.last_repeat_age));
    let delta = if h.observed_age == h.last_repeat_age {
        f(0.)
    } else {
        f(h.observed_age).sub(f(h.last_repeat_age))
    };
    // Equal recency has an exact zero ratio; generic outward division would
    // introduce a negative subnormal endpoint and refuse this identity.
    let u = if h.observed_age == h.last_repeat_age {
        f(0.)
    } else {
        delta.div(base)
    };
    if !u.finite() || u.lo < 0. {
        return None;
    }
    let log_ratio = if u.hi <= 1e-15 {
        // u/(1+u) <= log1p(u) <= u, including subnormal u.
        Enclosure {
            lo: u.div(f(1.).add(u)).lo.max(0.),
            hi: u.hi,
        }
    } else {
        u.log1p()?
    };
    let exponent = k.mul(log_ratio);
    let odds = f(p.a).div(beta);
    if !exponent.finite() || !odds.finite() {
        return None;
    }
    if exponent.hi <= 700. {
        let inverse = exponent.neg().exp()?;
        let active = inverse.div(inverse.add(odds));
        return active.finite().then_some(Scaled {
            y: active,
            shift: 0,
        });
    }
    let shift = (exponent.lo / std::f64::consts::LN_2).floor() - 1.;
    if !(1. ..=1e9).contains(&shift) {
        return None;
    }
    let grown = exponent.sub(f(shift).mul(LOG_TWO)).exp()?;
    let shift = shift as i32;
    let unit = if shift <= 1074 {
        f(power_of_two(-shift))
    } else {
        Enclosure {
            lo: 0.,
            hi: f64::from_bits(1),
        }
    };
    let y = f(1.).div(odds.mul(grown).add(unit));
    y.finite().then_some(Scaled { y, shift })
}
/// Whether the active probability and the unconditional mean of `old` both meet [`admits`], with the conditional
/// mean enclosed by `out`.
fn whole(active: Scaled, out: Enclosure, old: Prediction) -> bool {
    out.qualifies(old.expected_if_active, SERIES_TOLERANCE)
        && admits(
            Scaled {
                y: active.y.mul(out),
                shift: active.shift,
            },
            old.expected_purchases,
        )
}
/// Returns `old` once its conditional mean is qualified by `interval` and its other two fields are admitted.
fn completed(
    p: Parameters,
    h: History,
    horizon: f64,
    old: Prediction,
    interval: Enclosure,
    shared: &mut Shared,
) -> Result<Prediction, crate::Error> {
    if !interval.qualifies(old.expected_if_active, SERIES_TOLERANCE) {
        return Err(crate::Error::precision(
            "unqualified BG/NBD original-parameter enclosure",
        ));
    }
    if h.repeat_purchases == 0
        && old.probability_active == 1.
        && old.expected_if_active.to_bits() == old.expected_purchases.to_bits()
    {
        return Ok(old);
    }
    let active = shared.active(p, h).ok_or(crate::Error::precision(
        "unqualified BG/NBD active-posterior enclosure",
    ))?;
    if shared.admits_active(active, old.probability_active) {
        if whole(active, interval, old) {
            return Ok(old);
        }
        // A correct candidate can need a narrower interval for its conditional mean before the product with the
        // active probability fits the same total budget. Refine the direct series, then the posterior series.
        let complete = |out: Enclosure| whole(active, out, old);
        if enclosed_direct_until(p, h, horizon, old.expected_if_active, complete)
            .is_some_and(complete)
        {
            return Ok(old);
        }
        // The posterior series of [`enclosed_posterior`] refines last, so it changes no earlier answer.
        if posterior_series(p, h, horizon, old.expected_if_active, false, complete)
            .is_some_and(complete)
        {
            return Ok(old);
        }
    }
    Err(crate::Error::precision(
        "unqualified BG/NBD original-parameter enclosure",
    ))
}
/// The one-pass enclosure of `old` from the series that produced it, if that encloses it narrowly enough.
fn quick_interval(
    p: Parameters,
    h: History,
    horizon: f64,
    old: Prediction,
    source: &Source,
    shared: &mut Shared,
) -> Option<Enclosure> {
    let quick = match source {
        Source::Euler(s) => {
            let base = shared.quick(p, h);
            let formation = shared.euler.total(s.index as usize);
            quick_euler_with(&base, p, horizon, s, formation)
        }
        Source::Direct(d) => {
            let base = shared.quick(p, h);
            let formation = shared.direct.total(d.series.index as usize);
            quick_direct_with(&base, horizon, d, formation)
        }
        Source::Short => None,
    };
    quick.filter(|out| out.qualifies(old.expected_if_active, SERIES_TOLERANCE))
}
/// The conditional mean of `old` enclosed: first in one pass with the series that produced it, then, when that
/// bound is too wide, by the interval routes. Returns an interval that qualifies `old` or proves it wrong.
fn conditional_interval(
    p: Parameters,
    h: History,
    horizon: f64,
    old: Prediction,
    source: &Source,
    shared: &mut Shared,
) -> Option<Enclosure> {
    quick_interval(p, h, horizon, old, source, shared)
        .or_else(|| enclosed_conditional(p, h, horizon, old.expected_if_active))
}
/// The tolerance at which the midpoint of an undecided forecast must qualify: a quarter of [`SERIES_TOLERANCE`],
/// 2.5e-10. A power-of-two fraction, so the product is exact.
const MIDPOINT_TOLERANCE: f64 = SERIES_TOLERANCE * 0.25;
/// The ordinary forecast. When [`ordinary_checked`] refuses with the original-parameter error, and `midpoint` is
/// true, [`undecided_midpoint`] may answer instead. Every other result of [`ordinary_checked`] is returned as it is,
/// so the midpoint changes only inputs that would otherwise refuse. Only the tests pass `midpoint = false`.
#[allow(clippy::too_many_arguments)]
fn ordinary_prediction(
    p: Parameters,
    h: History,
    alive: f64,
    horizon: f64,
    z: f64,
    euler: Option<SeriesSum>,
    shared: &mut Shared,
    midpoint: bool,
) -> Result<Prediction, crate::Error> {
    let first = ordinary_checked(p, h, alive, horizon, z, euler, shared);
    match first {
        Err(e)
            if midpoint
                && e == crate::Error::precision(
                    "unqualified BG/NBD original-parameter enclosure",
                ) =>
        {
            undecided_midpoint(p, h, alive, horizon, z, euler, shared).ok_or(first.unwrap_err())
        }
        other => other,
    }
}
/// The midpoint of a narrow enclosure, for a candidate that no enclosure qualifies or proves wrong, as at the
/// knife-edge described in the module documentation. The enclosure contains the exact conditional mean `y`. Its
/// midpoint `m` must qualify at [`MIDPOINT_TOLERANCE`]: `max(m - lo, hi - m) <= 2.5e-10 lo`, checked with the end
/// points rounded outwards, so `|m - y| <= 2.5e-10 lo <= 2.5e-10 y` (derived here). The forecast built from `m` and
/// the candidate's probability of being active must then pass [`completed`], the same check of all three fields
/// against 1e-9 that every other answer passes. The enclosure comes from the posterior series, which refines until the
/// midpoint qualifies or its 256 terms end. A pole keeps its refusal.
fn undecided_midpoint(
    p: Parameters,
    h: History,
    alive: f64,
    horizon: f64,
    z: f64,
    euler: Option<SeriesSum>,
    shared: &mut Shared,
) -> Option<Prediction> {
    let out = undecided_enclosure(p, h, alive, horizon, z, euler)?;
    midpoint_answer(p, h, alive, horizon, out, shared)
}
/// The enclosure of the exact conditional mean that [`undecided_midpoint`] takes its midpoint from: the posterior
/// series, stopped at the first enclosure whose midpoint qualifies at [`MIDPOINT_TOLERANCE`]. `None` at a pole, when
/// the candidate cannot be formed, or when the series ends first.
fn undecided_enclosure(
    p: Parameters,
    h: History,
    alive: f64,
    horizon: f64,
    z: f64,
    euler: Option<SeriesSum>,
) -> Option<Enclosure> {
    if pole(p, h) {
        return None;
    }
    let (old, _) = ordinary_candidate(p, h, alive, horizon, z, euler).ok()?;
    let target = old.expected_if_active;
    let narrow = |out: Enclosure| out.midpoint(MIDPOINT_TOLERANCE).is_some();
    posterior_series(p, h, horizon, target, false, narrow).filter(|&out| narrow(out))
}
/// The forecast from the midpoint of `out`, an enclosure of the exact conditional mean: `None` when the midpoint
/// does not qualify at [`MIDPOINT_TOLERANCE`], or when the forecast built from it does not pass [`completed`].
fn midpoint_answer(
    p: Parameters,
    h: History,
    alive: f64,
    horizon: f64,
    out: Enclosure,
    shared: &mut Shared,
) -> Option<Prediction> {
    let mean = out.midpoint(MIDPOINT_TOLERANCE)?;
    let corrected = Prediction {
        probability_active: alive,
        expected_if_active: mean,
        expected_purchases: alive * mean,
    };
    completed(p, h, horizon, corrected, out, shared).ok()
}
/// The ordinary forecast without the midpoint of an undecided forecast: the candidate when an enclosure qualifies
/// it, a replacement when an enclosure proves it wrong, and otherwise the original-parameter error.
fn ordinary_checked(
    p: Parameters,
    h: History,
    alive: f64,
    horizon: f64,
    z: f64,
    euler: Option<SeriesSum>,
    shared: &mut Shared,
) -> Result<Prediction, crate::Error> {
    let original = || crate::Error::precision("unqualified BG/NBD original-parameter enclosure");
    // The candidate is never its own accuracy reference. Its refusals are kept before an enclosure from the
    // original parameters is tried.
    let (old, source) = ordinary_candidate(p, h, alive, horizon, z, euler)?;
    let target = old.expected_if_active;
    // Where the posterior series settles quickly (at the corner of the fit box, where 1 - w 2F1 cancels about
    // eight digits), it is tried right after the one-pass bound. Qualifying the candidate returns its own bits.
    // Disproving it is used only where the rules before the midpoint rule covered every history would have
    // refused unless the direct candidate qualified: not for a zero-repeat history at zero recency, whose midpoint
    // must come from the routes in their usual order. Anything else falls through to those routes.
    let quick = quick_interval(p, h, horizon, old, &source, shared);
    let is_pole = shared.quick(p, h).pole;
    if quick.is_none() && !is_pole && posterior_settles(p, h, horizon) {
        let disproves = h.repeat_purchases != 0 || h.last_repeat_age != 0.;
        let qualifies = |out: Enclosure| out.qualifies(target, SERIES_TOLERANCE);
        if let Some(out) = posterior_until(p, h, horizon, target, false, disproves, qualifies) {
            if qualifies(out) {
                if let Ok(v) = completed(p, h, horizon, old, out, shared) {
                    return Ok(v);
                }
            } else {
                return disproved(p, h, alive, horizon, z, old, &source, out, shared);
            }
        }
    }
    // An interval that only the posterior series without a gate finds, appended last, keeps the refusal text of
    // a missing interval if the forecast still refuses.
    let routes = if is_pole {
        None
    } else {
        quick.or_else(|| enclosed_routes(p, h, horizon, target))
    };
    let (interval, late) = match routes {
        Some(interval) => (interval, false),
        None if is_pole => return Err(original()),
        None => (
            enclosed_posterior(p, h, horizon, target).ok_or_else(original)?,
            true,
        ),
    };
    if interval.qualifies(target, SERIES_TOLERANCE) {
        return completed(p, h, horizon, old, interval, shared)
            .map_err(|e| if late { original() } else { e });
    }
    disproved(p, h, alive, horizon, z, old, &source, interval, shared)
}
/// The forecast once `interval` proves the candidate `old` wrong.
#[allow(clippy::too_many_arguments)]
fn disproved(
    p: Parameters,
    h: History,
    alive: f64,
    horizon: f64,
    z: f64,
    old: Prediction,
    source: &Source,
    interval: Enclosure,
    shared: &mut Shared,
) -> Result<Prediction, crate::Error> {
    let original = || crate::Error::precision("unqualified BG/NBD original-parameter enclosure");
    // The direct series, the other route of version 0.2.2, is the next candidate, with the same proof required.
    //
    // Lemma (skipping impossible direct-candidate interval retries):
    // `interval` = [lo1, hi1] is a valid outward enclosure of the exact conditional mean y (lo1 <= y <= hi1).
    // Suppose `interval.proves_wrong(v, tau)` holds for v = second.expected_if_active and tau = SERIES_TOLERANCE < 1.
    // Then lo1 > 0, and one of three cases holds in exact real arithmetic (from outward rounding in `proves_wrong`):
    //   (a) v <= 0, which no enclosure can qualify because `qualifies` requires v > 0;
    //   (b) 0 < v < lo1 with lo1 - v > tau * lo1, giving y - v >= lo1 - v > tau * lo1 > tau * v; or
    //   (c) v > hi1 with v - hi1 > tau * hi1, giving v - y >= v - hi1 > tau * hi1 >= tau * y.
    // If any valid outward enclosure `out` = [lo2, hi2] of y (lo2 <= y <= hi2) qualified v at tolerance tau,
    // then v > 0, lo2 > 0, and |v - y| <= max(|v - lo2|, |hi2 - v|) <= tau * min(lo2, v) <= tau * min(y, v),
    // contradicting (a), (b), and (c). Thus `out.qualifies(v, tau)` is necessarily false, `completed` would always
    // refuse `second`, and skipping `conditional_interval` preserves every returned bit and error identically.
    if let Source::Euler(_) = source
        && let Some(d) =
            direct_of_capped(p, h, horizon, z, direct_term_cap(p, h, horizon, interval))
        && let Ok(second) = from_bracket(p, h, alive, d.bracket)
        && !interval.proves_wrong(second.expected_if_active, SERIES_TOLERANCE)
        && let Some(out) = conditional_interval(p, h, horizon, second, &Source::Direct(d), shared)
        && let Ok(v) = completed(p, h, horizon, second, out, shared)
    {
        return Ok(v);
    }
    // For x = 0 the probability is exactly 1, so the unconditional mean is the midpoint's own bits.
    let mean = corrected_mean(interval, old.expected_if_active).ok_or_else(original)?;
    let corrected = Prediction {
        probability_active: alive,
        expected_if_active: mean,
        expected_purchases: alive * mean,
    };
    // A refusal here keeps the text it had before the rule covered every history.
    completed(p, h, horizon, corrected, interval, shared).map_err(|_| original())
}

/// 2^600, an exact power of two, so rescaling by it rounds nothing.
const RESCALE: f64 = f64::from_bits(0x6570_0000_0000_0000);
const LOG_RESCALE: f64 = 600. * std::f64::consts::LN_2;
/// The direct series never runs longer than the Euler series may.
const DIRECT_TERMS: u32 = 100000;
/// The direct series as version 0.2.2 computes it: its bracket, its rescaled sum and the number of rescalings.
#[derive(Clone, Copy, Debug)]
struct DirectSum {
    bracket: f64,
    series: SeriesSum,
    rescales: f64,
}
/// `1 - w * 2F1(a, b; s-1; z)` with `w = exp(log_weight)`, from the untransformed series of
/// Fader, Hardie and Lee (2005, *Marketing Science*), eq. 10. From the second term on, every term has the same sign, so the sum does not cancel the way the Euler series
/// does at large r. Refuses unless the rounding bound of `w * 2F1` is within the tolerance of the returned value.
///
/// The third argument is s = c+1, and the series forms c+k as s+(k-1). With x = 0 and a tiny a+b, c is close to -1
/// and c+1 would keep only the rounding of a+b, in the denominator of every term after the first.
#[cfg(test)]
fn direct_evaluation(a: f64, b: f64, s: f64, z: f64, log_weight: f64) -> Option<DirectSum> {
    direct_evaluation_capped(a, b, s, z, log_weight, DIRECT_TERMS)
}
fn direct_evaluation_capped(
    a: f64,
    b: f64,
    s: f64,
    z: f64,
    log_weight: f64,
    limit: u32,
) -> Option<DirectSum> {
    let (mut term, mut sum, mut absolute, mut rescales, mut normal) =
        (1.0_f64, 1.0_f64, 1.0_f64, 0.0_f64, true);
    for k in 0..limit {
        let k = f64::from(k);
        let denominator = (s + (k - 1.)) * (k + 1.);
        if denominator == 0. {
            return None;
        }
        let step = (a + k) * (b + k) / denominator * z;
        term *= step;
        normal &= step.is_normal() && term.is_normal();
        sum += term;
        absolute += term.abs();
        if !absolute.is_finite() {
            return None;
        }
        // The terms can exceed the binary64 range before they shrink. Keep them in range; the weight absorbs the
        // scale.
        if absolute > RESCALE {
            term /= RESCALE;
            sum /= RESCALE;
            absolute /= RESCALE;
            rescales += 1.;
            normal &= term.is_normal() && (sum == 0. || sum.is_normal());
        }
        // Every later term ratio is at most `bound`, because both factors fall towards one or stay below it. The
        // remaining tail is then at most term * bound / (1 - bound). The first test is a cheap necessary condition.
        let next = k + 1.;
        if term.abs() * z <= 1e-17 * absolute {
            // c + next = s + k, which is positive because s is.
            let bound = z * ((a + next) / (next + 1.)).max(1.) * ((b + next) / (s + k)).max(1.);
            if bound < 1. && term.abs() * bound <= 1e-17 * absolute * (1. - bound) {
                let exponent = rescales * LOG_RESCALE;
                let weighted = (log_weight + exponent).exp() * sum;
                let bracket = 1. - weighted;
                // Relative rounding of the sum, and of the exponent, which becomes relative once exponentiated.
                let rounding = ROUNDING * (k + 2.) * absolute / sum.abs()
                    + ROUNDING * (log_weight.abs() + exponent + 1.);
                let certified = rounding * weighted.abs() <= SERIES_TOLERANCE * bracket.abs();
                let series = SeriesSum {
                    sum,
                    rounding,
                    term,
                    index: k + 1.,
                    absolute,
                    normal,
                };
                return (certified && bracket.is_finite()).then_some(DirectSum {
                    bracket,
                    series,
                    rescales,
                });
            }
        }
    }
    None
}
#[cfg(test)]
fn direct_bracket(a: f64, b: f64, s: f64, z: f64, log_weight: f64) -> Option<f64> {
    direct_evaluation(a, b, s, z, log_weight).map(|d| d.bracket)
}
/// Evaluate fixed parameters over the supplied nonnegative future horizon.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::predict`], which refuses a fit that did not qualify.
///
/// # Errors
///
/// - The errors of [`Parameters::validate`] and [`History::validate`].
/// - `"future horizon must be finite and nonnegative"`.
/// - `"The BG/NBD time combination exceeds the finite numerical range."` when `alpha + T + horizon` overflows.
/// - `"The BG/NBD activity probability exceeds the finite numerical range."` when the probability of being active
///   is not finite.
/// - Inside the band `|a - 1| <= 1/64`: `"unstable BG/NBD near-one series or numerical range"` (occurs for long
///   horizons or ordinary `r > 1` such as `r = 15..=25` over multi-quarter horizons when rounding exceeds `1e-11`,
///   because the positive-mixture fallback applies only to `x = 0, tx = 0, 0 < r <= 1`; see module documentation).
/// - Outside it, where the candidate cannot be formed: `"unstable BG/NBD hypergeometric series"` (including the
///   preserved hypergeometric pole when `x = 0` and `a + b = 1` in binary64, where the exact model limit is finite)
///   and `"unstable BG/NBD forecast"`, as in version 0.2.2.
/// - `"unqualified BG/NBD original-parameter enclosure"` (also returned for `x = 0` within roughly `1e-7` of `a + b = 1`
///   near the preserved pole) and `"unqualified BG/NBD active-posterior enclosure"`,
///   when no enclosure shows the forecast within 1e-9 of the exact value; see the module documentation.
///
/// Invalid arguments give `InvalidInput`. Overflow in the time sum or a nonfinite
/// activity probability gives `OutOfRange`. The series and enclosure failures above
/// give `InsufficientPrecision`.
pub fn predict(p: Parameters, h: History, horizon: f64) -> Result<Prediction, crate::Error> {
    forecast(p, h, horizon, true)
}
/// [`predict`], with the midpoint of an undecided ordinary forecast when `midpoint` is true.
fn forecast(
    p: Parameters,
    h: History,
    horizon: f64,
    midpoint: bool,
) -> Result<Prediction, crate::Error> {
    p.validate()?;
    h.validate()?;
    if !horizon.is_finite() || horizon < 0. {
        return Err(crate::Error::invalid(
            "future horizon must be finite and nonnegative",
        ));
    }
    if !(p.alpha + h.observed_age + horizon).is_finite() {
        return Err(crate::Error::out_of_range(
            "The BG/NBD time combination exceeds the finite numerical range.",
        ));
    }
    let x = f64::from(h.repeat_purchases);
    let log_factor = if h.repeat_purchases == 0 {
        f64::NEG_INFINITY
    } else {
        p.a.ln() - (p.b + (x - 1.)).ln()
            + (p.r + x)
                * ((h.observed_age - h.last_repeat_age) / (p.alpha + h.last_repeat_age)).ln_1p()
    };
    let alive = if log_factor > 0. {
        let e = (-log_factor).exp();
        e / (1. + e)
    } else {
        1. / (1. + log_factor.exp())
    };
    if !alive.is_finite() {
        return Err(crate::Error::out_of_range(
            "The BG/NBD activity probability exceeds the finite numerical range.",
        ));
    }
    if horizon == 0. {
        return Ok(Prediction {
            probability_active: alive,
            expected_if_active: 0.,
            expected_purchases: 0.,
        });
    }
    let z = horizon / (p.alpha + h.observed_age + horizon);
    if near_one(p) {
        return finish_near(p, h, alive, horizon, near_sum(p, h, z));
    }
    // Euler transform absorbs (1-z)^(r+x), avoiding enormous intermediate series for high x.
    let euler = euler_sum(p.a + p.b - p.r - 1., p.a - 1., p.a + p.b + x - 1., z);
    ordinary_prediction(
        p,
        h,
        alive,
        horizon,
        z,
        euler,
        &mut Shared::new(p, h, false),
        midpoint,
    )
}

// This local branch avoids division by q in the cancelled numerator of Fader, Hardie and Lee (2005, *Marketing Science*), eq. 10.
// The exact binary threshold covers both sides of one while leaving ordinary forecasts unchanged.
const NEAR_ONE: f64 = 1. / 64.;
fn near_one(p: Parameters) -> bool {
    (p.a - 1.).abs() <= NEAR_ONE
}
fn near_shapes(p: Parameters, h: History) -> (f64, f64, f64) {
    let q = p.a - 1.;
    (q + p.b - p.r, q, q + (p.b + f64::from(h.repeat_purchases)))
}
fn near_coefficient(p: Parameters, h: History, k: usize) -> Option<f64> {
    let (a, q, c) = near_shapes(p, h);
    // c*S has no initial 1/c. Preserve refusal of the unrelated c=0 hypergeometric pole.
    if !a.is_finite() || !c.is_finite() || c == 0. {
        return None;
    }
    if k == 0 {
        return Some(a);
    }
    let k = k as f64;
    let denominator = (c + k) * (k + 1.);
    (denominator != 0. && denominator.is_finite()).then(|| (a + k) * (q + k) / denominator)
}
#[derive(Clone, Copy)]
struct NearSum {
    term: f64,
    sum: f64,
    compensation: f64,
    absolute_sum: f64,
    error: f64,
}
impl NearSum {
    fn new() -> Self {
        Self {
            term: 1.,
            sum: 0.,
            compensation: 0.,
            absolute_sum: 0.,
            error: 0.,
        }
    }
    fn step(&mut self, coefficient: f64, z: f64, k: usize, a: f64, c: f64) -> Option<bool> {
        self.term *= coefficient * z;
        let adjusted = self.term - self.compensation;
        let next = self.sum + adjusted;
        self.compensation = (next - self.sum) - adjusted;
        self.sum = next;
        self.absolute_sum += self.term.abs();
        if !self.sum.is_finite() || !self.absolute_sum.is_finite() {
            return None;
        }
        let n = (k + 1) as f64;
        // After the sign-changing factors, every subsequent ratio is in [0,z]:
        // A <= c and q < 1. Bound the entire tail, not just the last term.
        let tail = if self.term == 0. {
            0.
        } else if a + n >= 0. && c + n > 0. {
            self.term.abs() * z / (1. - z)
        } else {
            return Some(false);
        };
        self.error = tail + 8. * f64::EPSILON * (n + 1.) * self.absolute_sum;
        Some(tail <= 2e-16 * self.sum.abs())
    }
}
fn near_sum(p: Parameters, h: History, z: f64) -> Option<NearSum> {
    if !(z > 0. && z < 1.) {
        return None;
    }
    let (a, _, c) = near_shapes(p, h);
    let mut sum = NearSum::new();
    for k in 0..100000 {
        if sum.step(near_coefficient(p, h, k)?, z, k, a, c)? {
            return Some(sum);
        }
    }
    None
}
fn near_prediction(
    p: Parameters,
    h: History,
    alive: f64,
    horizon: f64,
    series: NearSum,
) -> Result<Prediction, crate::Error> {
    let (_, q, c) = near_shapes(p, h);
    // Equal to log1p(-z), without losing the small 1-z at large finite horizons.
    let log = -(horizon / (p.alpha + h.observed_age)).ln_1p();
    let w = q * log;
    let exprel = if w == 0. { 1. } else { w.exp_m1() / w };
    // 2F1(A,q;c;z) = 1 + q*S. At q=0 the limit is -c*log(1-z) - c*S.
    // Accumulate c*S directly, and never form 1 - exp(q*log)*2F1.
    let first = -c * log * exprel;
    let second = w.exp() * series.sum;
    let conditional = first - second;
    let error = w.exp() * series.error + 16. * f64::EPSILON * (first.abs() + second.abs());
    let expected = alive * conditional;
    if !conditional.is_normal()
        || conditional <= 0.
        || !expected.is_finite()
        || (alive > 0. && expected < f64::MIN_POSITIVE)
        || !error.is_finite()
        || error > 1e-11 * conditional
    {
        return Err(crate::Error::precision(
            "unstable BG/NBD near-one series or numerical range",
        ));
    }
    Ok(Prediction {
        probability_active: alive,
        expected_if_active: conditional,
        expected_purchases: expected,
    })
}
/// Positive-mixture fallback for refused near-one forecasts with r+x <= 1.
/// A gamma-mixed potential purchase count is NB(k,z). Conditional on count n,
/// expected purchases before dropout are sum_{j=0}^{n-1} (b+x)_j/(a+b+x)_j.
/// All terms are nonnegative. The old accepted path is evaluated first.
fn near_positive_prediction(
    p: Parameters,
    h: History,
    alive: f64,
    horizon: f64,
) -> Result<Prediction, crate::Error> {
    let refuse = || crate::Error::precision("unstable BG/NBD near-one series or numerical range");
    let k = p.r + f64::from(h.repeat_purchases);
    let base = p.alpha + h.observed_age;
    let u = horizon / base;
    let z = horizon / (base + horizon);
    let c = p.a + p.b + f64::from(h.repeat_purchases);
    // For k<=1 every NB mass decreases. Keep the established large-r refusals,
    // finite-range policy and unrelated hypergeometric-pole refusal unchanged.
    if h.repeat_purchases != 0
        || h.last_repeat_age != 0.
        || !(k > 0. && k <= 1.)
        || p.b - p.r == p.b
        || !base.is_normal()
        || !u.is_normal()
        || !(z > 0. && z < 1.)
        || !c.is_finite()
        || near_shapes(p, h).2 == 0.
    {
        return Err(refuse());
    }
    let log_mass = -k * u.ln_1p();
    let mut mass = log_mass.exp();
    if !mass.is_normal() {
        return Err(refuse());
    }
    let (mut moment, mut subtotal, mut subtotal_correction) = (1., 0., 0.);
    let (mut sum, mut correction, mut rounding) = (0., 0., 0.);
    let start_work = 32. * (log_mass.abs() + k + 4.);
    for n in 1..=100_000 {
        let nf = f64::from(n);
        mass *= (k + (nf - 1.)) / nf * z;
        if !mass.is_normal() {
            return Err(refuse());
        }
        let add = moment - subtotal_correction;
        let next = subtotal + add;
        subtotal_correction = (next - subtotal) - add;
        subtotal = next;
        let term = mass * subtotal;
        let add = term - correction;
        let next = sum + add;
        correction = (next - sum) - add;
        sum = next;
        // Each term has its own recurrence length. Weight its roundoff allowance
        // by its contribution rather than charging the last index to the whole sum.
        // The libm log1p/exp allowance uses the same small-ulp assumption as the
        // existing forecast bounds; this is not interval arithmetic.
        let operations = start_work + 32. * nf;
        let e = operations * f64::EPSILON;
        if e >= 0.01 || !sum.is_normal() {
            return Err(refuse());
        }
        let gamma = (e / (1. - e)).next_up();
        let relative = (gamma / (1. - gamma)).next_up();
        rounding = (rounding + relative * term * (1. + 8. * f64::EPSILON)).next_up();
        // S_n <= n. For all subsequent j, (j+1)P_{j+1}/(jP_j)
        // is bounded by rho=z*(1+k/n), decreasing towards z.
        let rho = (z * (1. + k / nf) * (1. + 16. * f64::EPSILON)).next_up();
        if rho < 1. {
            let tail = (nf * mass * rho / ((1. - rho) * (1. - gamma)) * (1. + 16. * f64::EPSILON))
                .next_up();
            let error = (rounding + tail + 8. * f64::EPSILON * sum).next_up();
            if error <= 1e-11 * sum {
                let expected = alive * sum;
                if expected.is_normal() && expected > 0. && alive.is_finite() {
                    return Ok(Prediction {
                        probability_active: alive,
                        expected_if_active: sum,
                        expected_purchases: expected,
                    });
                }
                return Err(refuse());
            }
        }
        let j = nf - 1.;
        moment *= (p.b + f64::from(h.repeat_purchases) + j) / (c + j);
        if !moment.is_normal() || !rounding.is_finite() {
            return Err(refuse());
        }
    }
    Err(refuse())
}
fn finish_near(
    p: Parameters,
    h: History,
    alive: f64,
    horizon: f64,
    series: Option<NearSum>,
) -> Result<Prediction, crate::Error> {
    if let Some(prediction) =
        series.and_then(|series| near_prediction(p, h, alive, horizon, series).ok())
    {
        return Ok(prediction);
    }
    near_positive_prediction(p, h, alive, horizon)
}

/// The number of horizons that [`Predictor::predict_lanes`] evaluates in one call. Their series run side by side.
/// On the measurements in the module documentation this was not faster than one horizon at a time.
pub const LANES: usize = 8;
/// The forecast of [`predict`] for one history at many horizons, with the work that does not depend on the horizon
/// done once.
///
/// For every horizon, [`Predictor::predict_lanes`] returns what [`predict`] returns for the same parameters,
/// history and horizon: the same bits in all three fields, or the same error. The work kept between horizons is the
/// coefficients of the series, the sums of their formation errors and the enclosure of the probability of being
/// active. Each horizon uses them in the same operations and the same order as the scalar forecast, so the order
/// of the horizons and repeated horizons change no result. The crate's repository checks this bit for bit, with
/// one horizon and with thousands, in increasing, decreasing and scrambled order and with repeats.
///
/// The memory held grows with the longest series met: at most 100,000 coefficients and two lists of at most
/// 100,001 error sums, about 2.4 MB.
///
/// ```
/// use marketing::bgnbd::{self, History, LANES, Parameters, Predictor};
/// let p = Parameters { r: 0.8, alpha: 7.5, a: 1.4, b: 3.2 };
/// let h = History::new(3, 8.0, 12.0);
/// let mut predictor = Predictor::new(p, h)?;
/// // Twelve monthly horizons in weeks, LANES at a time.
/// let months: Vec<f64> = (1..=12).map(|k| f64::from(k) * 365.25 / 12. / 7.).collect();
/// for chunk in months.chunks(LANES) {
///     let mut horizons = [0.; LANES];
///     horizons[..chunk.len()].copy_from_slice(chunk);
///     let mut out = [bgnbd::predict(p, h, 0.); LANES];
///     predictor.predict_lanes(&horizons, chunk.len(), &mut out);
///     for (&horizon, forecast) in chunk.iter().zip(&out) {
///         let scalar = bgnbd::predict(p, h, horizon)?;
///         assert_eq!((*forecast)?.expected_purchases.to_bits(), scalar.expected_purchases.to_bits());
///     }
/// }
/// # Ok::<(), marketing::Error>(())
/// ```
pub struct Predictor {
    p: Parameters,
    h: History,
    alive: f64,
    /// Horizon-independent recurrence factors for the ordinary or near-one series.
    coefficients: Vec<f64>,
    zero_denominator: bool,
    shared: Shared,
}
impl Predictor {
    /// Check the parameters and the history as [`predict`] does, in the same order and with the same errors, and
    /// compute the probability of being active.
    pub fn new(p: Parameters, h: History) -> Result<Self, crate::Error> {
        let alive = predict(p, h, 0.)?.probability_active;
        Ok(Self {
            p,
            h,
            alive,
            coefficients: Vec::new(),
            zero_denominator: false,
            shared: Shared::new(p, h, true),
        })
    }
    /// The probability that the customer is still active, as every forecast of this history returns it. It is the
    /// value [`predict`] returns at horizon zero, without an enclosure; the module documentation describes how it is
    /// formed.
    pub fn probability_active(&self) -> f64 {
        self.alive
    }
    /// The forecast at one horizon: what [`predict`] returns for the same parameters, history and horizon, the
    /// same bits or the same error, with the coefficients kept for the next call. It is
    /// [`Predictor::predict_lanes`] with one lane.
    ///
    /// ```
    /// use marketing::bgnbd::{self, History, Parameters, Predictor};
    /// let p = Parameters { r: 0.8, alpha: 7.5, a: 1.4, b: 3.2 };
    /// let h = History::new(3, 8.0, 12.0);
    /// let mut predictor = Predictor::new(p, h)?;
    /// for week in [4.0, 13.0, 26.0, 52.0] {
    ///     let cached = predictor.predict(week)?;
    ///     let scalar = bgnbd::predict(p, h, week)?;
    ///     assert_eq!(cached.expected_purchases.to_bits(), scalar.expected_purchases.to_bits());
    /// }
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn predict(&mut self, horizon: f64) -> Result<Prediction, crate::Error> {
        let mut horizons = [0.; LANES];
        horizons[0] = horizon;
        let mut out = [Err(crate::Error::invalid("untouched")); LANES];
        self.predict_lanes(&horizons, 1, &mut out);
        out[0]
    }
    /// Extends the coefficients to cover index `k` if they can; false once a zero denominator or the 100000-term cap
    /// stops them.
    fn extend_to(&mut self, k: usize) -> bool {
        if k < self.coefficients.len() {
            return true;
        }
        if self.zero_denominator {
            return false;
        }
        let (p, x) = (self.p, f64::from(self.h.repeat_purchases));
        let (a, b, c) = (p.a + p.b - p.r - 1., p.a - 1., p.a + p.b + x - 1.);
        let target = (k + 1024).min(100000);
        while self.coefficients.len() < target {
            if near_one(p) {
                let Some(coefficient) = near_coefficient(p, self.h, self.coefficients.len()) else {
                    self.zero_denominator = true;
                    break;
                };
                self.coefficients.push(coefficient);
                continue;
            }
            let k = self.coefficients.len() as f64;
            let denominator = (c + k) * (k + 1.);
            if denominator == 0. {
                self.zero_denominator = true;
                break;
            }
            self.coefficients.push((a + k) * (b + k) / denominator);
        }
        k < self.coefficients.len()
    }
    /// `euler_sum(.., z[l])` for every lane in `pending`, in lockstep. Branch-free per lane: a finished lane
    /// keeps its values, so each lane performs exactly the operations its own series would.
    fn euler_lanes(
        &mut self,
        z: &[f64; LANES],
        pending: [bool; LANES],
    ) -> [Option<SeriesSum>; LANES] {
        let (mut term, mut sum, mut absolute, mut last) =
            ([1.; LANES], [1.; LANES], [1.; LANES], [0.; LANES]);
        let (mut live, mut converged, mut normal) = (pending, [false; LANES], [true; LANES]);
        let mut k = 0;
        while live.iter().any(|&l| l) && self.extend_to(k) {
            let end = self.coefficients.len();
            for &coefficient in &self.coefficients[k..end] {
                for l in 0..LANES {
                    let step = coefficient * z[l];
                    let t = term[l] * step;
                    let s = sum[l] + t;
                    let finite = s.is_finite();
                    let done = !finite || t.abs() <= 2e-15 * s.abs();
                    normal[l] &= !live[l] || (step.is_normal() && t.is_normal());
                    term[l] = if live[l] { t } else { term[l] };
                    sum[l] = if live[l] { s } else { sum[l] };
                    absolute[l] = if live[l] {
                        absolute[l] + t.abs()
                    } else {
                        absolute[l]
                    };
                    last[l] = if live[l] { k as f64 } else { last[l] };
                    converged[l] |= live[l] && finite && done;
                    live[l] &= !done;
                }
                k += 1;
                if !live.iter().any(|&l| l) {
                    break;
                }
            }
        }
        std::array::from_fn(|l| {
            (pending[l] && converged[l]).then_some(SeriesSum {
                sum: sum[l],
                rounding: ROUNDING * (last[l] + 2.) * absolute[l],
                term: term[l],
                index: last[l] + 1.,
                absolute: absolute[l],
                normal: normal[l],
            })
        })
    }
    /// The sum and rounding bound of [`Predictor::euler_lanes`], as [`hypergeometric`] returns them.
    #[cfg(test)]
    fn series(&mut self, z: &[f64; LANES], pending: [bool; LANES]) -> [Option<(f64, f64)>; LANES] {
        self.euler_lanes(z, pending)
            .map(|s| s.map(|s| (s.sum, s.rounding)))
    }
    fn near_series(
        &mut self,
        z: &[f64; LANES],
        pending: [bool; LANES],
    ) -> [Option<NearSum>; LANES] {
        let (a, _, c) = near_shapes(self.p, self.h);
        let mut sums = [NearSum::new(); LANES];
        let mut live: [bool; LANES] = std::array::from_fn(|l| pending[l] && z[l] > 0. && z[l] < 1.);
        let mut converged = [false; LANES];
        let mut k = 0;
        while live.iter().any(|&l| l) && self.extend_to(k) {
            for &coefficient in &self.coefficients[k..] {
                for l in 0..LANES {
                    if live[l] {
                        match sums[l].step(coefficient, z[l], k, a, c) {
                            Some(false) => {}
                            done => {
                                converged[l] = done == Some(true);
                                live[l] = false;
                            }
                        }
                    }
                }
                k += 1;
                if !live.iter().any(|&l| l) {
                    break;
                }
            }
        }
        std::array::from_fn(|l| converged[l].then_some(sums[l]))
    }
    /// Set `out[l]` to `predict(p, h, horizons[l])` for each lane `l` below `count`, and leave the other entries of
    /// `out` as they were.
    ///
    /// # Panics
    ///
    /// Panics if `count` exceeds [`LANES`].
    pub fn predict_lanes(
        &mut self,
        horizons: &[f64; LANES],
        count: usize,
        out: &mut [Result<Prediction, crate::Error>; LANES],
    ) {
        let (p, h, alive) = (self.p, self.h, self.alive);
        let (mut z, mut pending) = ([0.; LANES], [false; LANES]);
        for l in 0..count {
            let horizon = horizons[l];
            if !horizon.is_finite() || horizon < 0. {
                out[l] = Err(crate::Error::invalid(
                    "future horizon must be finite and nonnegative",
                ));
            } else if !(p.alpha + h.observed_age + horizon).is_finite() {
                out[l] = Err(crate::Error::out_of_range(
                    "The BG/NBD time combination exceeds the finite numerical range.",
                ));
            } else if horizon == 0. {
                out[l] = Ok(Prediction {
                    probability_active: alive,
                    expected_if_active: 0.,
                    expected_purchases: 0.,
                });
            } else {
                z[l] = horizon / (p.alpha + h.observed_age + horizon);
                pending[l] = true;
            }
        }
        if near_one(p) {
            let series = self.near_series(&z, pending);
            for l in (0..count).filter(|&l| pending[l]) {
                out[l] = finish_near(p, h, alive, horizons[l], series[l]);
            }
            return;
        }
        let euler = self.euler_lanes(&z, pending);
        for l in (0..count).filter(|&l| pending[l]) {
            out[l] = ordinary_prediction(
                p,
                h,
                alive,
                horizons[l],
                z[l],
                euler[l],
                &mut self.shared,
                true,
            );
        }
    }
}

/// The two median observation ages the fit's search starts from: the plain median over the histories of positive
/// weight, each counted once, and the weighted median. When every positive weight is the same the two are the
/// same number. A history of weight zero enters neither, so it changes nothing.
fn start_medians(histories: &[History]) -> (f64, f64) {
    let ages: Vec<(f64, f64)> = histories
        .iter()
        .map(|h| (h.observed_age, h.weight))
        .collect();
    let counted: Vec<(f64, f64)> = histories
        .iter()
        .map(|h| (h.observed_age, if h.weight > 0. { 1. } else { 0. }))
        .collect();
    (
        optimizer::weighted_median(&counted),
        optimizer::weighted_median(&ages),
    )
}

/// The four starting points of one search, in the logarithms of `(r, alpha, a, b)`, from a median observation age.
fn starts(median: f64) -> [[f64; 4]; 4] {
    [
        [0.5, median / 2., 1.5, 3.],
        [1., median, 2., 4.],
        [0.2, median / 10., 0.8, 2.],
        [2., median * 2., 3., 3.],
    ]
    .map(|p| p.map(f64::ln))
}

/// Fit with bounded multistart likelihood optimization. Read [`Fit::status`] before using the parameters, and use the
/// checked forecast methods.
///
/// The fit searches on every time divided by the pooled gap between repeat purchases and, when that gap is not 1,
/// once more on the times as given; it keeps the search on the times as given only when its total log likelihood is
/// higher by more than a margin. "The time unit of the search" in the module documentation gives the rules, the
/// conversion back to the caller's unit, and what this does not make independent of the time unit.
///
/// The search uses each weight divided by the largest; "Weighted fits" in the
/// module documentation says what that guarantees. The exact Newton screen also builds
/// prefix tables up to the largest `repeat_purchases` among positive-weight histories,
/// so qualification work scales linearly with that maximum repeat count. The fit returns an error for
/// no histories, for a history that [`History::validate`] refuses, when no
/// weight is positive, and when the likelihood could not be calculated: the
/// search found no finite value, or the total log likelihood over the caller's
/// weights is not finite.
pub fn fit(histories: &[History]) -> Result<Fit, crate::Error> {
    fit_with(histories, |_| {})
}

/// `e^-15` and `e^11`, rounded to the nearest binary64 number: the time scale keeps the largest starting value of
/// `ln alpha` at most 15 and the smallest at least -11 (see [`time_scale`]).
const EXP_MINUS_15: f64 = 3.059023205018258e-7;
const EXP_11: f64 = 59874.14171519782;
/// `e^16` and `e^-12`, rounded to the nearest binary64 number: the search box of `alpha` on the rescaled times.
const EXP_16: f64 = 8886110.520507872;
const EXP_MINUS_12: f64 = 6.14421235332821e-6;

/// The constant `c` that the first search divides every time by: the pooled gap between repeat purchases,
/// `sum(w tx) / sum(w x)` over the histories with a positive relative weight `w` and `x > 0`. A history with `x`
/// repeat purchases, the first purchase at time zero and the last at `tx`, has `x` gaps between purchases that add
/// up to `tx`, so `c` is the mean gap over all those gaps. "The time unit of the search" in the module
/// documentation says why the gap is the unit.
///
/// It is 1 when no such history exists. It is moved, only as far as needed, so that the starting values of
/// `ln alpha` on the rescaled times lie at least one log unit inside the search box: the largest, from twice the
/// larger median observation age, at most 15, and then the smallest, from a tenth of the smaller median, at least
/// -11, which wins when the two conflict. After that move it is 1 when it is not a positive finite number, when the box of
/// `alpha`, `e^-12 c` to `e^16 c`, does not lie within the normal binary64 numbers, or when a history with a
/// positive weight, with its times divided by `c`, fails [`History::validate`]. These limits are this crate's own
/// choice.
fn time_scale(histories: &[History], relative: &[f64]) -> f64 {
    let (mut gaps, mut repeats) = (0., 0.);
    for (h, &w) in histories.iter().zip(relative) {
        if w > 0. && h.repeat_purchases > 0 {
            gaps += w * h.last_repeat_age;
            repeats += w * f64::from(h.repeat_purchases);
        }
    }
    if repeats == 0. {
        return 1.;
    }
    let (plain, weighted) = start_medians(histories);
    let c = (gaps / repeats)
        .max(2. * plain.max(weighted) * EXP_MINUS_15)
        .min(plain.min(weighted) / 10. * EXP_11);
    let valid = c.is_finite()
        && c > 0.
        && (c * EXP_16).is_finite()
        && c * EXP_MINUS_12 >= f64::MIN_POSITIVE
        && histories
            .iter()
            .filter(|h| h.weight > 0.)
            .all(|&h| rescaled(h, c).validate().is_ok());
    if valid { c } else { 1. }
}

/// A history with its times divided by `scale`.
fn rescaled(h: History, scale: f64) -> History {
    History {
        last_repeat_age: h.last_repeat_age / scale,
        observed_age: h.observed_age / scale,
        ..h
    }
}

/// The histories with every time divided by `scale`, or the histories themselves when `scale` is 1.
fn in_unit(histories: &[History], scale: f64) -> std::borrow::Cow<'_, [History]> {
    if scale == 1. {
        std::borrow::Cow::Borrowed(histories)
    } else {
        std::borrow::Cow::Owned(histories.iter().map(|&h| rescaled(h, scale)).collect())
    }
}

/// Run the checks that [`fit`] runs before its search: at least one history, every history valid by
/// [`History::validate`], and a positive largest weight. Each refusal is
/// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput). A set of histories that passes can still
/// end in a fit error when its likelihood cannot be calculated.
pub fn validate_histories(histories: &[History]) -> Result<(), crate::Error> {
    if histories.is_empty() {
        return Err(crate::Error::invalid("no BG/NBD histories"));
    }
    for &h in histories {
        h.validate()?;
    }
    if histories.iter().map(|h| h.weight).fold(0., f64::max) <= 0. {
        return Err(crate::Error::invalid("no positive finite history weight"));
    }
    Ok(())
}

/// The weighted mean negative log likelihood of `histories` at `p`, over the relative weights `relative` with
/// total `total`, using the caller-owned caches `r_cache` and `beta_cache` of length `max_x + 1`.
fn mean_cost_with_caches(
    histories: &[History],
    relative: &[f64],
    total: f64,
    p: Parameters,
    max_x: usize,
    r_cache: &mut [f64],
    beta_cache: &mut [f64],
) -> f64 {
    let r_ln_alpha = p.r * p.alpha.ln();
    let ln_a = p.a.ln();
    let mut r_acc = 0.;
    let mut beta_acc = 0.;
    r_cache[0] = (0. + r_ln_alpha) + 0.;
    beta_cache[0] = 0.;
    for k in 1..=max_x {
        let x = k as f64;
        let j = (k - 1) as f64;
        r_acc += (p.r + j).ln();
        beta_acc = (beta_acc + (p.b + j).ln()) - (p.a + p.b + j).ln();
        r_cache[k] = (r_acc + r_ln_alpha) + beta_acc;
        beta_cache[k] = ln_a - (p.b + x - 1.).ln();
    }
    // A history whose relative weight is zero adds nothing and is skipped, so that its likelihood, even one
    // that cannot be calculated, cannot reach the sum.
    -histories
        .iter()
        .zip(relative)
        .filter(|(_, w)| **w > 0.)
        .map(|(&h, &w)| {
            let x_idx = h.repeat_purchases as usize;
            let ll = if x_idx == 0 {
                let a3 = -p.r * (p.alpha + h.observed_age).ln();
                let tail = if a3.is_finite() {
                    a3 + 0.
                } else {
                    logadd(a3, f64::NEG_INFINITY)
                };
                r_cache[0] + tail
            } else if x_idx <= max_x {
                let rx = p.r + f64::from(h.repeat_purchases);
                let a3 = -rx * (p.alpha + h.observed_age).ln();
                let a4 = beta_cache[x_idx] - rx * (p.alpha + h.last_repeat_age).ln();
                r_cache[x_idx] + logadd(a3, a4)
            } else {
                log_likelihood(p, h).unwrap_or(f64::NEG_INFINITY)
            };
            w * ll
        })
        .sum::<f64>()
        / total
}

/// The objective of a search: minus the weighted mean log likelihood over the relative weights, on the histories as
/// they are passed (with times divided by a scale or not).
fn objective<'a>(
    histories: &'a [History],
    relative: &'a [f64],
    total: f64,
) -> impl FnMut([f64; 4]) -> f64 + 'a {
    let max_x = histories
        .iter()
        .filter(|h| h.weight > 0.)
        .map(|h| h.repeat_purchases as usize)
        .max()
        .unwrap_or(0)
        .min(512);
    let mut r_cache = vec![0.; max_x + 1];
    let mut beta_cache = vec![0.; max_x + 1];

    let active_len = relative.iter().filter(|&&w| w > 0.).count();
    let has_zero_weights = active_len < histories.len();
    let mut w_active = Vec::new();
    let mut h_active = Vec::new();
    let mut group_of = Vec::new();
    let mut zero_t = Vec::new();
    let mut zero_idx = Vec::new();
    let mut nz_x = Vec::new();
    let mut nz_tx = Vec::new();
    let mut nz_t = Vec::new();
    let mut nz_idx = Vec::new();
    let mut tail_h = Vec::new();
    let mut tail_idx = Vec::new();
    let mut eval_ll = Vec::new();
    let mut use_groups = false;

    if active_len >= 16_384 {
        w_active.reserve(active_len);
        let mut keyed: Vec<(u32, u64, u64, usize)> = Vec::with_capacity(active_len);
        for (&h, &w) in histories.iter().zip(relative) {
            if w > 0. {
                let pos = w_active.len();
                w_active.push(w);
                let txb = if h.repeat_purchases == 0 {
                    0u64
                } else {
                    h.last_repeat_age.to_bits()
                };
                keyed.push((h.repeat_purchases, txb, h.observed_age.to_bits(), pos));
            }
        }
        keyed.sort_unstable();
        let mut u_count = 0usize;
        let mut i = 0;
        while i < keyed.len() {
            let (x, txb, tb, _) = keyed[i];
            u_count += 1;
            i += 1;
            while i < keyed.len() && keyed[i].0 == x && keyed[i].1 == txb && keyed[i].2 == tb {
                i += 1;
            }
        }
        use_groups = u_count * 2 <= active_len;
        if use_groups {
            group_of.resize(active_len, 0usize);
            let mut uid = 0usize;
            let mut k = 0;
            while k < keyed.len() {
                let (x, txb, tb, first_pos) = keyed[k];
                if x == 0 {
                    zero_t.push(f64::from_bits(tb));
                    zero_idx.push(uid);
                } else if x as usize <= max_x {
                    nz_x.push(x);
                    nz_tx.push(f64::from_bits(txb));
                    nz_t.push(f64::from_bits(tb));
                    nz_idx.push(uid);
                } else {
                    tail_h.push(History {
                        repeat_purchases: x,
                        last_repeat_age: f64::from_bits(txb),
                        observed_age: f64::from_bits(tb),
                        weight: 1.,
                    });
                    tail_idx.push(uid);
                }
                group_of[first_pos] = uid;
                k += 1;
                while k < keyed.len() && keyed[k].0 == x && keyed[k].1 == txb && keyed[k].2 == tb {
                    group_of[keyed[k].3] = uid;
                    k += 1;
                }
                uid += 1;
            }
            eval_ll.resize(u_count, 0.);
        } else {
            w_active = Vec::new();
        }
    }

    if !use_groups && has_zero_weights {
        w_active.reserve(active_len);
        h_active.reserve(active_len);
        for (&h, &w) in histories.iter().zip(relative) {
            if w > 0. {
                h_active.push(h);
                w_active.push(w);
            }
        }
    }

    move |z: [f64; 4]| {
        if !use_groups {
            let (hs, rs) = if has_zero_weights {
                (&h_active[..], &w_active[..])
            } else {
                (histories, relative)
            };
            return mean_cost_with_caches(
                hs,
                rs,
                total,
                Parameters::from_log(z),
                max_x,
                &mut r_cache,
                &mut beta_cache,
            );
        }
        let p = Parameters::from_log(z);
        let r_ln_alpha = p.r * p.alpha.ln();
        let ln_a = p.a.ln();
        let mut r_acc = 0.;
        let mut beta_acc = 0.;
        r_cache[0] = (0. + r_ln_alpha) + 0.;
        beta_cache[0] = 0.;
        for k in 1..=max_x {
            let x = k as f64;
            let j = (k - 1) as f64;
            r_acc += (p.r + j).ln();
            beta_acc = (beta_acc + (p.b + j).ln()) - (p.a + p.b + j).ln();
            r_cache[k] = (r_acc + r_ln_alpha) + beta_acc;
            beta_cache[k] = ln_a - (p.b + x - 1.).ln();
        }
        let r_c0 = r_cache[0];
        for (&t, &slot) in zero_t.iter().zip(&zero_idx) {
            let a3 = -p.r * (p.alpha + t).ln();
            let tail = if a3.is_finite() {
                a3 + 0.
            } else {
                logadd(a3, f64::NEG_INFINITY)
            };
            eval_ll[slot] = r_c0 + tail;
        }
        for (((&x, &tx), &t), &slot) in nz_x.iter().zip(&nz_tx).zip(&nz_t).zip(&nz_idx) {
            let xi = x as usize;
            let rx = p.r + f64::from(x);
            let a3 = -rx * (p.alpha + t).ln();
            let a4 = beta_cache[xi] - rx * (p.alpha + tx).ln();
            eval_ll[slot] = r_cache[xi] + logadd(a3, a4);
        }
        for (&h, &slot) in tail_h.iter().zip(&tail_idx) {
            eval_ll[slot] = log_likelihood(p, h).unwrap_or(f64::NEG_INFINITY);
        }
        let sum: f64 = w_active
            .iter()
            .zip(&group_of)
            .map(|(&w, &gid)| w * eval_ll[gid])
            .sum();
        -sum / total
    }
}

/// The total frequency-weighted log likelihood of `histories` at `p`, summed as [`fit`] sums it on the
/// caller's times: at the parameters of a fit whose kept run used the caller's times, it equals
/// [`Fit::search_log_likelihood`] (and [`Fit::log_likelihood`] when no limit model is kept) bit for bit.
/// It runs [`validate_histories`] first, and returns
/// [`ErrorKind::LikelihoodNotComputable`](crate::ErrorKind::LikelihoodNotComputable) when the total is not
/// finite.
pub fn total_log_likelihood(p: Parameters, histories: &[History]) -> Result<f64, crate::Error> {
    p.validate()?;
    validate_histories(histories)?;
    let largest = histories.iter().map(|h| h.weight).fold(0., f64::max);
    let relative: Vec<f64> = histories.iter().map(|h| h.weight / largest).collect();
    let total: f64 = relative.iter().sum();
    let max_x = histories
        .iter()
        .filter(|h| h.weight > 0.)
        .map(|h| h.repeat_purchases as usize)
        .max()
        .unwrap()
        .min(512);
    let (mut r_cache, mut beta_cache) = (vec![0.; max_x + 1], vec![0.; max_x + 1]);
    let cost = mean_cost_with_caches(
        histories,
        &relative,
        total,
        p,
        max_x,
        &mut r_cache,
        &mut beta_cache,
    );
    let value = -(cost * total) * largest;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(LIKELIHOOD_FAILED)
    }
}

/// One run of the fit's search on the times divided by `scale`: the search from the plain median, the search from
/// the weighted median when the two medians differ, the one the run keeps, and that one's total log likelihood.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(test), allow(dead_code))] // the searches other than the kept one are read by the tests
struct Run {
    scale: f64,
    plain: optimizer::Solution<4>,
    weighted: Option<optimizer::Solution<4>>,
    kept: optimizer::Solution<4>,
    /// The total log likelihood of the kept search over the relative weights (each weight divided by the largest),
    /// in the caller's time unit: minus its mean cost times the total of the relative weights, less `sum(w x) ln
    /// scale` (derived in "The time unit of the search"). Minus infinity when the search found no usable value.
    total: f64,
}

/// Clamps starting points to [`SEARCH_BOX`] and drops any later duplicate that clamps to the exact same coordinates.
fn dedup_clamped_starts(starts: &[[f64; 4]]) -> Vec<[f64; 4]> {
    let mut unique = Vec::with_capacity(starts.len());
    for &s in starts {
        let clamped = s.map(|v| v.clamp(SEARCH_BOX.0, SEARCH_BOX.1));
        if !unique.contains(&clamped) {
            unique.push(clamped);
        }
    }
    unique
}

/// The run of the search on `histories` with every time divided by `scale`. `repeats` is `sum(w x)` over the
/// relative weights `w`.
fn run(
    histories: &[History],
    relative: &[f64],
    total: f64,
    repeats: f64,
    scale: f64,
    evaluations: &mut usize,
) -> Run {
    let unit = in_unit(histories, scale);
    let (plain, weighted) = start_medians(&unit);
    let mut base = objective(&unit, relative, total);
    let mut counted = |z: [f64; 4]| {
        *evaluations += 1;
        base(z)
    };
    // Unequal weights can put the weighted median far from the plain one, and on a likelihood with several
    // maxima or a ridge the two searches can end at different points. Both run, and the run keeps the one with
    // the lower mean negative log likelihood, which is the higher total. A tie keeps the search from the plain
    // median. Equal weights give one median and one search.
    let plain_starts = dedup_clamped_starts(&starts(plain));
    let (first, _) = optimizer::minimize_counted(&plain_starts, SEARCH_BOX, &mut counted);
    let second = (weighted != plain).then(|| {
        let weighted_starts = dedup_clamped_starts(&starts(weighted));
        optimizer::minimize_counted(&weighted_starts, SEARCH_BOX, &mut counted).0
    });
    let kept = keep(first, second);
    let total = caller_total(kept.cost, total, repeats, scale);
    Run {
        scale,
        plain: first,
        weighted: second,
        kept,
        total,
    }
}

/// The total log likelihood over the relative weights, in the caller's time unit, of a weighted mean cost `cost`
/// on the times divided by `scale`: minus the cost times the total `total` of the relative weights, less
/// `repeats ln scale` with `repeats = sum(w x)` (derived in "The time unit of the search"; it holds for every limit
/// model too, see "The limit models"). Minus infinity for an infinite cost.
fn caller_total(cost: f64, total: f64, repeats: f64, scale: f64) -> f64 {
    if scale == 1. {
        -(cost * total)
    } else {
        -(cost * total + repeats * scale.ln())
    }
}

/// How much higher, relative to `1 + |l|`, the total of the run on the times as given must be for the fit to keep
/// it, with `l` the total of the run on the rescaled times.
const KEEP_MARGIN: f64 = 1e-10;

/// Whether the fit keeps the run on the times as given, whose total log likelihood over the relative weights in
/// the caller's unit is `unscaled`, over the run on the rescaled times, whose total is `rescaled`: only when
/// `unscaled > rescaled + KEEP_MARGIN (1 + |rescaled|)`, evaluated in binary64. A rescaled run that found no usable
/// value has a total of minus infinity, and then any finite total is kept.
fn keeps_unscaled(unscaled: f64, rescaled: f64) -> bool {
    if rescaled.is_finite() {
        unscaled > rescaled + KEEP_MARGIN * (1. + rescaled.abs())
    } else {
        unscaled > rescaled
    }
}

/// The runs of one fit: the run on the rescaled times, the run on the times as given when the time scale is not 1
/// (when it is 1, the first run is on the times as given and is the only one), and the run the fit keeps.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(test), allow(dead_code))] // read by the tests of the kept search
struct Searches {
    rescaled: Run,
    unscaled: Option<Run>,
    kept: Run,
}

/// The search a run keeps: the one with the lower mean cost, which is the higher total log likelihood, and the
/// search from the plain median when the costs are equal. A search that found no usable value has an infinite
/// cost, so the other is kept.
fn keep(
    plain: optimizer::Solution<4>,
    weighted: Option<optimizer::Solution<4>>,
) -> optimizer::Solution<4> {
    match weighted {
        Some(w) if w.cost < plain.cost => w,
        _ => plain,
    }
}

/// [`fit`], with `seen` called once with the runs before the result is formed from the kept one.
fn fit_with(histories: &[History], mut seen: impl FnMut(&Searches)) -> Result<Fit, crate::Error> {
    validate_histories(histories)?;
    // Every weight is finite and nonnegative after the checks above. Each is
    // divided by the largest before any sum, so every relative weight lies in
    // [0, 1] and their total in [1, n]: no weighted sum below can overflow
    // because of the weights' scale.
    let largest = histories.iter().map(|h| h.weight).fold(0., f64::max);
    let relative: Vec<f64> = histories.iter().map(|h| h.weight / largest).collect();
    let total: f64 = relative.iter().sum();
    let repeats: f64 = histories
        .iter()
        .zip(&relative)
        .filter(|(_, w)| **w > 0.)
        .map(|(h, w)| w * f64::from(h.repeat_purchases))
        .sum();
    // The first run divides every time by the pooled gap between repeat purchases; when that is not 1, a second
    // run searches on the times as given, and the fit keeps it only when its total is higher by more than the
    // margin. See "The time unit of the search" in the module documentation.
    let scale = time_scale(histories, &relative);
    let mut search_evaluations = 0;
    let first = run(
        histories,
        &relative,
        total,
        repeats,
        scale,
        &mut search_evaluations,
    );
    let second = (scale != 1.).then(|| {
        run(
            histories,
            &relative,
            total,
            repeats,
            1.,
            &mut search_evaluations,
        )
    });
    let kept = match second {
        Some(s) if keeps_unscaled(s.total, first.total) => s,
        _ => first,
    };
    seen(&Searches {
        rescaled: first,
        unscaled: second,
        kept,
    });
    let mut solution = kept.kept;
    let mut parameters = Parameters::from_log(solution.x);
    parameters.alpha *= kept.scale;
    // Back on the caller's scale: the total over the relative weights, in the caller's time unit, times the
    // largest weight.
    let mut search_log_likelihood = kept.total * largest;
    if !search_log_likelihood.is_finite() {
        return Err(LIKELIHOOD_FAILED);
    }
    let unit = in_unit(histories, kept.scale);
    let identified = identified(histories, &relative);
    // The limit models, on the kept run's times, and the one with the highest total if it is strictly higher than
    // the search's point, both evaluated by the same kernel. See "The limit models" in the module documentation.
    let mut kernel = limits::Kernel::new(&unit, &relative, total);
    let fitted = fit_limits(
        &mut kernel,
        &unit,
        &relative,
        total,
        repeats,
        kept.scale,
        solution.x,
    );
    let mut limit = kept_limit(&fitted, &mut kernel, total, repeats, kept.scale, solution.x);
    // Second search of the full model from one start near each fitted limit model, on the kept run's times.
    // Replaces the search's end only when its mean cost is lower by more than KEEP_MARGIN (1 + |m|) and, where
    // the fit keeps a limit model, the comparison with the limit models at the new end changes the outcome.
    // Not run on data that are NotIdentified, whose status no point can change.
    let starts = dedup_clamped_starts(&second_search_starts(identified, &fitted));
    if !starts.is_empty() {
        let mut base = objective(&unit, &relative, total);
        let (other, _) = optimizer::minimize_counted(&starts, SEARCH_BOX, |z| {
            search_evaluations += 1;
            base(z)
        });
        if second_wins(other.cost, solution.cost) {
            let other_limit = kept_limit(&fitted, &mut kernel, total, repeats, kept.scale, other.x);
            if limit.is_none() || !same_limit(other_limit, limit) {
                solution = other;
                limit = other_limit;
                parameters = Parameters::from_log(solution.x);
                parameters.alpha *= kept.scale;
                search_log_likelihood =
                    caller_total(solution.cost, total, repeats, kept.scale) * largest;
                if !search_log_likelihood.is_finite() {
                    return Err(LIKELIHOOD_FAILED);
                }
            }
        }
    }
    let log_likelihood = limit.map_or(search_log_likelihood, |(_, t)| t * largest);
    if !log_likelihood.is_finite() {
        return Err(LIKELIHOOD_FAILED);
    }
    // The Newton screen and the wall test need the derivatives only when neither the identification rule nor a kept
    // limit model decides the status.
    let (screen, wall, derivatives) = if identified && limit.is_none() {
        let d = screen::derivatives(solution.x, &unit, &relative, total);
        let tau = screen_tolerance(solution.cost);
        (
            screen::newton(solution.x, &d, &[0, 1, 2, 3], tau),
            screen::on_a_wall(solution.x, &d, tau),
            Some(d),
        )
    } else {
        (screen::Screen::Pass, false, None)
    };
    let status = decide_status(
        identified,
        limit.map(|(l, _)| l.point.family.limit()),
        solution.converged,
        screen,
        wall,
    );
    // The inverse of minus the exact Hessian that the Newton screen accepted, scaled to the total information over
    // the caller's weights. The kept run's log parameters differ from the caller's only by `ln scale` added to
    // `ln alpha` and its log likelihood by a constant, so its Hessian is the caller's. An `InteriorMaximum` always
    // has the derivatives: it needs an identified fit without a kept limit model.
    let log_covariance = match &derivatives {
        Some(d) if status.is_interior() => screen::covariance(d, total, largest),
        _ => None,
    };
    let bounds = crate::Bound::of(solution.x, SEARCH_BOX, WALL_MARGIN, true);
    Ok(Fit {
        parameters,
        log_likelihood,
        status,
        log_covariance,
        limit_model: limit.map(|(l, _)| public_limit(l.point, kept.scale)),
        search_log_likelihood,
        diagnostics: Diagnostics {
            bounds,
            evaluations: search_evaluations,
        },
    })
}

/// The binary64 number nearest `e^12`. It lies below `e^12`, so `r > E12_BELOW` is `r >= e^12` exactly.
const E12_BELOW: f64 = 162_754.791_419_003_92;

/// The tolerance `tau = 1e-10 (1 + |l|)` of the Newton screen and the wall test, for the weighted mean cost `cost`
/// that the kept search ends with (minus the weighted mean log likelihood `l`): the tolerance of the search's own
/// stopping rule on that mean ("The Newton screen and the wall test" in the module documentation).
fn screen_tolerance(cost: f64) -> f64 {
    KEEP_MARGIN * (1. + cost.abs())
}

/// The refusal of a fit whose total log likelihood is not finite.
const LIKELIHOOD_FAILED: crate::Error = crate::Error::likelihood(
    "The model likelihood could not be calculated. Check for weights or values too large to calculate with.",
);

/// Fits every limit model that the counted histories allow, on the histories as passed (the kept run's times,
/// divided by `scale`), from three starts each: the projection of the kept search's point `z` and of the second and
/// third fixed starts of [`starts`] from the plain median observation age of these times. Returns each fit with its
/// total log likelihood over the relative weights in the caller's unit ([`caller_total`]), in the order of
/// [`limits::FAMILIES`].
fn fit_limits(
    kernel: &mut limits::Kernel<'_>,
    histories: &[History],
    relative: &[f64],
    total: f64,
    repeats: f64,
    scale: f64,
    z: [f64; 4],
) -> Vec<(limits::LimitSearch, f64)> {
    let (plain, _) = start_medians(histories);
    let fixed = starts(plain);
    let from = [z, fixed[1], fixed[2]];
    let mut fitted = Vec::with_capacity(limits::FAMILIES.len());
    for family in limits::FAMILIES {
        if !family.possible(histories, relative) {
            continue;
        }
        let search = limits::fit_family(family, kernel, &from);
        let t = caller_total(search.cost, total, repeats, scale);
        fitted.push((search, t));
    }
    fitted
}

/// Of the `fitted` limit models, the one with the highest total, the earlier of [`limits::FAMILIES`] on a tie, with
/// that total, when that total is strictly higher than the total of the full model at `z`, evaluated by the same
/// kernel, and then the nested model of [`nested`] in its place when there is one; otherwise `None`.
fn kept_limit(
    fitted: &[(limits::LimitSearch, f64)],
    kernel: &mut limits::Kernel<'_>,
    total: f64,
    repeats: f64,
    scale: f64,
    z: [f64; 4],
) -> Option<(limits::LimitSearch, f64)> {
    let mut best: Option<(limits::LimitSearch, f64)> = None;
    for &(search, t) in fitted {
        if replaces(t, best.map(|(_, b)| b)) {
            best = Some((search, t));
        }
    }
    let point = -kernel.mean(limits::Point::at(limits::FULL, &z));
    let finite = caller_total(point, total, repeats, scale);
    best.filter(|(_, t)| limit_wins(*t, finite))
        .map(|kept| nested(kept, fitted, total, finite))
}

/// Whether the end of the second search, with the weighted mean cost `second`, replaces the end of the fit's search,
/// with the mean cost `first`, on the same times: only when it is lower by more than [`KEEP_MARGIN`] `(1 + |first|)`.
fn second_wins(second: f64, first: f64) -> bool {
    second < first - KEEP_MARGIN * (1. + first.abs())
}

/// Whether two outcomes of the comparison with the limit models keep the same model at the same point (bit for bit)
/// with the same total.
fn same_limit(
    a: Option<(limits::LimitSearch, f64)>,
    b: Option<(limits::LimitSearch, f64)>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        // The unused coordinates of a point are NaN, so the coordinates are compared by their bits.
        (Some((x, s)), Some((y, t))) => {
            let bits = |p: limits::Point| (p.rates.map(f64::to_bits), p.loss.map(f64::to_bits));
            x.point.family == y.point.family && bits(x.point) == bits(y.point) && s == t
        }
        _ => false,
    }
}

/// The starts of the second search: one start near each fitted limit model on identified data, and none on data
/// that are not identified (whose status no point can change).
fn second_search_starts(identified: bool, fitted: &[(limits::LimitSearch, f64)]) -> Vec<[f64; 4]> {
    if identified {
        limit_starts(fitted)
    } else {
        Vec::new()
    }
}

/// One start of the full model for each fitted limit model, three log units inside the box from that limit, along
/// the path of "The limit models" in the module documentation. Gamma rates and beta shapes keep the model's own
/// coordinates. A common rate `mu` becomes `ln r = 3` and `ln alpha = 3 - ln mu`; a common probability `m` becomes
/// `a + b = e^3` with `a / (a + b) = m`, and a polarized share `a + b = e^-3`; no dropout becomes `ln a = -3`,
/// `ln b = 0`, and immediate dropout `ln a = 0`, `ln b = -3`. Each coordinate is clamped into the search box. These
/// choices are this crate's own.
fn limit_starts(fitted: &[(limits::LimitSearch, f64)]) -> Vec<[f64; 4]> {
    const DEPTH: f64 = 3.;
    let clamp = |v: f64| v.clamp(SEARCH_BOX.0, SEARCH_BOX.1);
    fitted
        .iter()
        .map(|(search, _)| {
            let p = search.point;
            let [lr, la] = match p.family.purchase {
                limits::Purchase::Gamma => p.rates,
                limits::Purchase::Common => [DEPTH, DEPTH - p.rates[0]],
            };
            let [lsa, lsb] = match p.family.loss {
                limits::Loss::Beta => p.loss,
                limits::Loss::Common | limits::Loss::Polarized => {
                    let depth = if p.family.loss == limits::Loss::Common {
                        DEPTH
                    } else {
                        -DEPTH
                    };
                    let l = p.loss[0];
                    // ln m and ln(1 - m) for the log odds l of m.
                    let ln_m = -((-l).max(0.) + (-l.abs()).exp().ln_1p());
                    let ln_rest = -(l.max(0.) + (-l.abs()).exp().ln_1p());
                    [depth + ln_m, depth + ln_rest]
                }
                limits::Loss::Never => [-DEPTH, 0.],
                limits::Loss::Immediate => [0., -DEPTH],
            };
            [lr, la, lsa, lsb].map(clamp)
        })
        .collect()
}

/// The limit model that the fit keeps in place of the most likely one, `kept`: among the `fitted` models nested in
/// `kept` ([`limits::Family::nested_in`]) whose totals lie at most the searches' stopping tolerance below that of `kept`,
/// [`KEEP_MARGIN`] times the sum of the total `total` of the relative weights and the magnitude of the kept total,
/// and strictly above the total `finite` of the search's point, the one with the fewest coordinates, the earlier of
/// [`limits::FAMILIES`] on a tie; `kept` itself when there is none. "The limit models" in the module documentation
/// gives the reason (derived here).
fn nested(
    kept: (limits::LimitSearch, f64),
    fitted: &[(limits::LimitSearch, f64)],
    total: f64,
    finite: f64,
) -> (limits::LimitSearch, f64) {
    let margin = KEEP_MARGIN * (total + kept.1.abs());
    let outer = kept.0.point.family;
    fitted
        .iter()
        .filter(|(s, t)| {
            s.point.family.nested_in(outer) && *t >= kept.1 - margin && limit_wins(*t, finite)
        })
        .min_by_key(|(s, _)| s.point.family.dimension())
        .copied()
        .unwrap_or(kept)
}

/// Whether a limit model's total `t` replaces the best so far among the limit models: only a finite total that is
/// strictly higher, so that a tie keeps the earlier model.
fn replaces(t: f64, best: Option<f64>) -> bool {
    t.is_finite() && best.is_none_or(|b| t > b)
}

/// Whether the best limit model's total `limit` wins over the total `point` of the search's point: only when it is
/// strictly higher, so that equality keeps the search's point; a total of the point that the kernel cannot
/// calculate (minus infinity or NaN) loses to any finite limit total.
fn limit_wins(limit: f64, point: f64) -> bool {
    point.is_nan() || point < limit
}

/// A limit model's point, on times divided by `scale`, as the public [`LimitModel`] in the caller's unit.
fn public_limit(p: limits::Point, scale: f64) -> LimitModel {
    let share = |l: f64| 1. / (1. + (-l).exp());
    LimitModel {
        purchase: match p.family.purchase {
            limits::Purchase::Gamma => PurchaseRates::Gamma {
                r: p.rates[0].exp(),
                alpha: p.rates[1].exp() * scale,
            },
            limits::Purchase::Common => PurchaseRates::Common {
                rate: p.rates[0].exp() / scale,
            },
        },
        dropout: match p.family.loss {
            limits::Loss::Beta => Dropout::Beta {
                a: p.loss[0].exp(),
                b: p.loss[1].exp(),
            },
            limits::Loss::Common => Dropout::Common {
                p: share(p.loss[0]),
            },
            limits::Loss::Polarized => Dropout::Polarized {
                share: share(p.loss[0]),
            },
            limits::Loss::Never => Dropout::Never,
            limits::Loss::Immediate => Dropout::Immediate,
        },
    }
}

/// The search box of the fit in each log parameter, and how close to a wall a point counts as on it.
const SEARCH_BOX: (f64, f64) = (-12., 16.);
const WALL_MARGIN: f64 = 1e-4;

/// The identification rule of "The status of a fit" in the module documentation: whether some history that the
/// fit counts, one whose weight ratio to the largest weight is positive, has three or more repeat purchases, or two
/// with `last_repeat_age < observed_age`. The objective sums exactly these histories. Without one, the likelihood
/// depends on `a` and `b` only through `a / b` (derived in the module documentation), so `a + b` is not identified.
fn identified(histories: &[History], relative: &[f64]) -> bool {
    histories.iter().zip(relative).any(|(h, w)| {
        *w > 0.
            && (h.repeat_purchases >= 3
                || (h.repeat_purchases == 2 && h.last_repeat_age < h.observed_age))
    })
}

/// The status of a fit from the identification rule, the limit of the kept limit model if one is kept, whether the
/// kept search met its stopping rule, the Newton screen at its point and the wall test there. The rules apply in the
/// order of "The status of a fit".
fn decide_status(
    identified: bool,
    limit: Option<ModelLimit>,
    stopped: bool,
    newton: screen::Screen,
    wall: bool,
) -> FitStatus {
    use screen::Screen;
    if !identified {
        FitStatus::NotIdentified
    } else if let Some(limit) = limit {
        FitStatus::AtModelLimit(limit)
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

/// The refusal of the checked forecast of a fit whose status is [`FitStatus::NotIdentified`].
const NOT_IDENTIFIED: &str = "The BG/NBD fit is not identified: no history that the fit counts has three or more \
     repeat purchases, or two with the last before the end of its observation, so the data fix only a / b and not \
     a + b; no forecast is available.";

/// The refusal of the checked forecast of a fit whose status names a model limit that [`Fit::limit_model`] does not
/// hold. A fit never returns such a pair; only a fit built inside the crate can.
const NO_LIMIT_MODEL: &str = "The BG/NBD fit names a model limit but does not hold a limit model of that limit; no \
     forecast is available.";

/// The refusal of the checked forecast for a status that is not qualified, and for a log likelihood that is not
/// finite, unchanged since version 0.2.2.
const FAILED: &str = "The model fit failed or reached a parameter bound; no forecast is available.";

impl Fit {
    /// The point where the kept search stopped (either the first search or, when it replaces that end, the second
    /// search from starts near the fitted limit models), under every status; [`Fit::status`] says what it is, so read
    /// it before using it. It is an estimate under [`FitStatus::InteriorMaximum`] only; under
    /// [`FitStatus::AtModelLimit`] the estimates are those of [`Fit::limit_model`].
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }
    /// Total frequency-weighted log likelihood of what the fit keeps, over the
    /// weights as given and in the caller's time unit: that of
    /// [`Fit::limit_model`] when the fit keeps one, and otherwise that of
    /// [`Fit::parameters`], equal to [`Fit::search_log_likelihood`].
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }
    /// How the fit's search ended, and what the fit returns.
    ///
    /// A BG/NBD fit reports [`FitStatus::NotIdentified`],
    /// [`FitStatus::AtModelLimit`], [`FitStatus::InteriorMaximum`],
    /// [`FitStatus::BoxLimited`] or [`FitStatus::Stalled`] with
    /// [`StallReason::SolverExhausted`], [`StallReason::UnstableScore`] or
    /// [`StallReason::Nonstationary`]. "The status of a fit" in the module
    /// documentation gives the rules, in their order, and what they do not
    /// test; "The limit models" and "The Newton screen and the wall test" give
    /// the comparison and the tests they use. [`Fit::predict`] answers for
    /// `InteriorMaximum` and, with a warning, for `AtModelLimit`, and
    /// [`Fit::log_covariance`] is present only with `InteriorMaximum`.
    pub fn status(&self) -> FitStatus {
        self.status
    }
    /// Whether [`Fit::status`] is [`FitStatus::InteriorMaximum`].
    ///
    /// `true` means that the data pass the identification rule of "The status of
    /// a fit" in the module documentation, that no limit model has a strictly
    /// higher total, that the kept search met its stopping rule, a simplex whose
    /// points lie within 1e-6 of its best point in every log parameter and whose
    /// mean costs differ by less than 1e-10 times one plus the best cost, and
    /// that the Newton screen passes at its point ("The Newton screen and the
    /// wall test" there). The flag is stricter than in version 0.2.2, which had
    /// neither the identification rule nor the limit models nor the screen: a
    /// fit that heads for a limit of the model, or whose point the screen does
    /// not accept, could be `true` there and is `false` now. It is `false` under
    /// [`FitStatus::AtModelLimit`], although that status is qualified.
    pub fn converged(&self) -> bool {
        self.status == FitStatus::InteriorMaximum
    }
    /// Whether the checked forecast [`Fit::predict`] can answer: [`Fit::status`] is
    /// [`FitStatus::InteriorMaximum`] or [`FitStatus::AtModelLimit`] with its matching [`Fit::limit_model`],
    /// and [`Fit::log_likelihood`] is finite.
    pub fn is_qualified(&self) -> bool {
        if !self.log_likelihood.is_finite() {
            return false;
        }
        match self.status {
            FitStatus::InteriorMaximum => true,
            FitStatus::AtModelLimit(limit) => self.limit_model.is_some_and(|m| m.limit() == limit),
            _ => false,
        }
    }
    /// The bound side of each log parameter and the number of evaluations.
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
    /// Covariance matrix of `(ln r, ln alpha, ln a, ln b)` at the returned
    /// parameters, rows and columns in that order: the inverse of the Hessian
    /// of the negative total log likelihood in the log parameters, the
    /// observed information, over the weights as given.
    ///
    /// The Hessian is the exact one of "The Newton screen and the wall test"
    /// in the module documentation, the closed form that the screen uses at the
    /// kept search's point, on the times that search ran on; it is the Hessian
    /// in the caller's log parameters ("The time unit of the search" there).
    /// `None` unless [`Fit::status`] is [`FitStatus::InteriorMaximum`], when the
    /// solver refuses `-H`, or when an entry of the result is not finite.
    ///
    /// Abraham Wald (1943), "Tests of Statistical Hypotheses Concerning Several
    /// Parameters When the Number of Observations is Large", *Transactions of
    /// the American Mathematical Society* 54(3), 426–482,
    /// <https://doi.org/10.1090/S0002-9947-1943-0012401-3> (not opened).
    /// This covariance is a large-sample approximation that treats the estimate
    /// as normal. The parameters are the logarithms of `r`,
    /// `alpha`, `a` and `b`, the covariance uses the observed information of the
    /// weighted histories, and nothing checks whether the conditions of a
    /// large-sample approximation hold for a given set of histories.
    ///
    /// An interval built from this covariance at a nominal level can cover the
    /// true parameters much less often than that level on a small base observed
    /// over a short history, where the large-sample normal approximation can be inaccurate.
    pub fn log_covariance(&self) -> Option<[[f64; 4]; 4]> {
        self.log_covariance
    }
    /// The limit model that the fit keeps, with its own parameters, when its total log likelihood is strictly
    /// higher than that of the search's point; `None` when the fit keeps the search's point. "The limit models" in
    /// the module documentation says how the nine are fitted and compared. When it is present,
    /// [`Fit::log_likelihood`] is its total, and under [`FitStatus::AtModelLimit`] [`Fit::predict`] forecasts from it.
    pub fn limit_model(&self) -> Option<LimitModel> {
        self.limit_model
    }
    /// The total log likelihood at [`Fit::parameters`], the point where the kept search stopped (the first search, or
    /// the second search from starts near the fitted limit models when that search replaces the first end), as the
    /// search itself evaluates it, on the scale of [`Fit::log_likelihood`]. It equals [`Fit::log_likelihood`] when
    /// [`Fit::limit_model`] is `None`. With a kept limit model the fit compares the two totals in other arithmetic,
    /// and this one can be higher than [`Fit::log_likelihood`] by rounding ("The limit models" in the module
    /// documentation gives the size).
    pub fn search_log_likelihood(&self) -> f64 {
        self.search_log_likelihood
    }
    /// Whether the data leave undetermined how much purchase rates differ between customers: true when the
    /// fitted gamma shape `r` is at least `e^12`, about 162,755, whatever the status.
    ///
    /// The purchase rates of the fitted model follow a gamma distribution with shape `r`, whose coefficient
    /// of variation is `1 / sqrt(r)` (derived here from the gamma distribution's mean `r / alpha` and
    /// variance `r / alpha^2`). At `r >= e^12` it is at most `e^-6`, so the forecasts are those of a model in
    /// which the rates hardly differ. The likelihood is then nearly flat in `r`, and the data do not say
    /// how much the rates of these customers differ; a large `r` is not evidence that they buy at one rate.
    /// The flag says nothing about the timing of purchases: customers who buy at regular intervals can give
    /// such a fit, and so can other data. The threshold `e^12` is this crate's choice. For Pareto/NBD,
    /// whose search caps `r` at `e^9`, the status [`FitStatus::BoxLimited`] plays
    /// this role.
    pub fn purchase_rate_spread_not_identified(&self) -> bool {
        spread_not_identified(self.parameters.r)
    }
    /// The checked forecast: it answers for [`FitStatus::InteriorMaximum`] and for every
    /// [`FitStatus::AtModelLimit`], when the log likelihood is finite, and refuses otherwise with
    /// [`ErrorKind::FitNotQualified`](crate::ErrorKind::FitNotQualified).
    ///
    /// Under `InteriorMaximum` the forecast is that of [`predict`] at [`Fit::parameters`], with no warning. Under
    /// `AtModelLimit(limit)` it is that of the kept [`Fit::limit_model`], from that model's own parameters, and
    /// [`FitPrediction::warning`] is `Some(limit)`; "Forecasts at a model limit" in the module documentation derives
    /// the forecasts, their accuracy and their refusals.
    ///
    /// Errors: "The BG/NBD fit is not identified: ..." when the status is [`FitStatus::NotIdentified`]; "The model
    /// fit failed or reached a parameter bound; no forecast is available." when the status is not qualified or the
    /// log likelihood is not finite; under `InteriorMaximum` every error of [`predict`]; under `AtModelLimit` the
    /// errors of [`predict`]'s checks of the history and the horizon, and the refusals of "Forecasts at a model
    /// limit".
    pub fn predict(&self, history: History, horizon: f64) -> Result<FitPrediction, crate::Error> {
        if self.status == FitStatus::NotIdentified {
            return Err(crate::Error::not_qualified_with(
                NOT_IDENTIFIED,
                self.status,
            ));
        }
        if !self.log_likelihood.is_finite() || !self.status.is_qualified() {
            return Err(crate::Error::not_qualified_with(FAILED, self.status));
        }
        match self.status {
            FitStatus::AtModelLimit(limit) => {
                let model = self.limit_model.filter(|m| m.limit() == limit).ok_or(
                    crate::Error::not_qualified_with(NO_LIMIT_MODEL, self.status),
                )?;
                Ok(FitPrediction {
                    prediction: limit_forecast::forecast(&model, history, horizon)?,
                    warning: Some(limit),
                })
            }
            _ => Ok(FitPrediction {
                prediction: predict(self.parameters, history, horizon)?,
                warning: None,
            }),
        }
    }
}

fn spread_not_identified(r: f64) -> bool {
    r > E12_BELOW
}

#[cfg(test)]
/// Inputs of `guard_keeps_the_old_arithmetic_bit_for_bit` whose candidate, which the rounding guard accepts, is
/// 1.1e-9 to 2.4e-8 from the true value. Their keys are in tests/fixtures/bgnbd_ordinary_repair of the crate's
/// repository, and a test in tests/support/bgnbd_key_checks.rs checks them.
const DISPROVED: [usize; 17] = [
    632, 1392, 1424, 4168, 5200, 6176, 6944, 8402, 8768, 8856, 12296, 12680, 14064, 16066, 16104,
    17288, 17392,
];
#[cfg(test)]
mod tests {
    // Parameters r = 0.243, alpha = 4.414, a = 0.793, b = 2.426 below are the CDNOW estimates of Fader, Hardie and Lee
    // (2005), "Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model, Marketing Science
    // 24(2), Table 2, p. 281. A test that names another value for one of them changes that
    // one. The repeat history (2, 24.5, 43.125) is the seeded history of tests/fixtures/bgnbd_synthetic_history.
    fn solution(x: f64, cost: f64, converged: bool) -> optimizer::Solution<4> {
        optimizer::Solution {
            x: [x; 4],
            cost,
            converged,
        }
    }

    #[test]
    fn the_lower_cost_is_kept_and_a_tie_keeps_the_plain_median_search() {
        let plain = solution(1., 2.5, false);
        let x = |s: optimizer::Solution<4>| s.x[0];
        // Equal cost bits keep the plain median's search, whatever the flags.
        assert_eq!(x(super::keep(plain, Some(solution(2., 2.5, true)))), 1.);
        // One unit in the last place lower is enough for the weighted median's search.
        assert_eq!(
            x(super::keep(
                plain,
                Some(solution(2., 2.5f64.next_down(), false))
            )),
            2.
        );
        assert_eq!(
            x(super::keep(
                plain,
                Some(solution(2., 2.5f64.next_up(), true))
            )),
            1.
        );
        assert_eq!(x(super::keep(plain, None)), 1.);
        // A search that found no usable value has an infinite cost.
        assert_eq!(
            x(super::keep(plain, Some(solution(2., f64::INFINITY, true)))),
            1.
        );
        let none = solution(1., f64::INFINITY, false);
        assert_eq!(x(super::keep(none, Some(solution(2., 3., false)))), 2.);
    }

    #[test]
    fn the_status_follows_its_rules_in_their_order() {
        use super::screen::Screen;
        use super::{FitStatus, ModelLimit, StallReason, decide_status};
        let screens = [
            Screen::Pass,
            Screen::NotFinite,
            Screen::Unreliable,
            Screen::Indefinite,
            Screen::Moves,
        ];
        let limits = [
            None,
            Some(ModelLimit::NoDropout),
            Some(ModelLimit::CommonPurchaseRate),
        ];
        for identified in [false, true] {
            for limit in limits {
                for stopped in [false, true] {
                    for screen in screens {
                        for wall in [false, true] {
                            let want = if !identified {
                                // Not identified wins over everything, a kept limit model included.
                                FitStatus::NotIdentified
                            } else if let Some(l) = limit {
                                FitStatus::AtModelLimit(l)
                            } else if stopped && screen == Screen::Pass {
                                FitStatus::InteriorMaximum
                            } else if wall {
                                FitStatus::BoxLimited
                            } else if !stopped {
                                FitStatus::Stalled(StallReason::SolverExhausted)
                            } else if matches!(screen, Screen::NotFinite | Screen::Unreliable) {
                                FitStatus::Stalled(StallReason::UnstableScore)
                            } else {
                                FitStatus::Stalled(StallReason::Nonstationary)
                            };
                            assert_eq!(
                                decide_status(identified, limit, stopped, screen, wall),
                                want,
                                "{identified} {limit:?} {stopped} {screen:?} {wall}"
                            );
                        }
                    }
                }
            }
        }
        // The stopping rule is needed for an interior maximum even where the screen passes, and the screen even
        // where the search stopped.
        assert_eq!(
            decide_status(true, None, false, Screen::Pass, false),
            FitStatus::Stalled(StallReason::SolverExhausted)
        );
        assert_eq!(
            decide_status(true, None, true, Screen::Moves, false),
            FitStatus::Stalled(StallReason::Nonstationary)
        );
        assert_eq!(
            decide_status(true, None, true, Screen::Indefinite, false),
            FitStatus::Stalled(StallReason::Nonstationary)
        );
    }

    /// Derivatives of a quadratic mean log likelihood `-0.5 (z - m)' D (z - m)` with `D = diag(d)`, at `z`.
    fn quadratic(z: [f64; 4], m: [f64; 4], d: [f64; 4]) -> super::screen::Derivatives {
        super::screen::Derivatives {
            score: std::array::from_fn(|i| -d[i] * (z[i] - m[i])),
            hessian: std::array::from_fn(|i| {
                std::array::from_fn(|j| if i == j { -d[i] } else { 0. })
            }),
        }
    }

    #[test]
    fn a_strictly_higher_total_wins_and_a_tie_keeps_the_earlier() {
        use super::{limit_wins, replaces};
        // Among the limit models: the first finite total, then only a strictly higher one.
        assert!(replaces(-5., None));
        assert!(!replaces(f64::NEG_INFINITY, None) && !replaces(f64::NAN, None));
        assert!(!replaces(-5., Some(-5.)));
        assert!(replaces((-5f64).next_up(), Some(-5.)));
        assert!(!replaces((-5f64).next_down(), Some(-5.)));
        assert!(!replaces(f64::NAN, Some(-5.)));
        // Against the search's point: equality keeps the point.
        assert!(!limit_wins(-5., -5.));
        assert!(limit_wins((-5f64).next_up(), -5.));
        assert!(!limit_wins((-5f64).next_down(), -5.));
        assert!(limit_wins(-5., f64::NEG_INFINITY) && limit_wins(-5., f64::NAN));
    }

    /// Small base 10474 of `tools/reference/bgnbd_two_starts` (seed 20261124): three histories whose search runs to
    /// `r` and `alpha` near `e^16` toward one purchase rate and one dropout probability. There the search's own
    /// objective rounds `r ln alpha` and `(r + x) ln(alpha + t)`, each near 1.4e8, and its total of the point lies above every fitted
    /// limit model; evaluated in the kernel of the limit models, the point lies below the best of them, and the fit
    /// keeps that model. The values are those of Linux x86_64, where they were measured.
    #[test]
    fn the_search_s_rounding_does_not_decide_the_comparison() {
        let rows = [
            History {
                repeat_purchases: 2,
                last_repeat_age: 2.9,
                observed_age: 6.14,
                weight: 1.,
            },
            History {
                repeat_purchases: 1,
                last_repeat_age: 7.67,
                observed_age: 8.48,
                weight: 1.,
            },
            History {
                repeat_purchases: 1,
                last_repeat_age: 14.99,
                observed_age: 73.76,
                weight: 2.46,
            },
        ];
        let mut seen = None;
        let fit = super::fit_with(&rows, |s| seen = Some(*s)).unwrap();
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            let kept = seen.unwrap().kept;
            assert!(kept.kept.x[0] > 15.5, "{:?}", kept.kept.x);
            assert!(fit.search_log_likelihood > fit.log_likelihood, "{fit:?}");
            assert_eq!(
                fit.status,
                FitStatus::AtModelLimit(ModelLimit::CommonDropout)
            );
        }
    }

    #[test]
    fn the_newton_screen_tests_definiteness_the_box_and_the_gain() {
        use super::screen::{Derivatives, Screen, newton};
        let all = [0, 1, 2, 3];
        let d = [1., 2., 3., 4.];
        let m = [0.5, 1.5, -2., 3.];
        // At the maximum: no step, no gain.
        assert_eq!(newton(m, &quadratic(m, m, d), &all, 1e-10), Screen::Pass);
        // A step of 1e-6 in the first coordinate predicts the gain 0.5e-12.
        let z = [m[0] + 1e-6, m[1], m[2], m[3]];
        assert_eq!(newton(z, &quadratic(z, m, d), &all, 1e-12), Screen::Pass);
        assert_eq!(newton(z, &quadratic(z, m, d), &all, 0.4e-12), Screen::Moves);
        // The gain bound is inclusive: one coordinate, d = 1, a step of 0.5 predicts exactly 0.125.
        let one = [1., 1., 1., 1.];
        let z = [0.5, 0., 0., 0.];
        assert_eq!(
            newton(z, &quadratic(z, [0.; 4], one), &all, 0.125),
            Screen::Pass
        );
        assert_eq!(
            newton(z, &quadratic(z, [0.; 4], one), &all, 0.125f64.next_down()),
            Screen::Moves
        );
        // The Newton point must lie strictly inside the box, also when the gain is small.
        // A curvature of 2^-100 makes the step exact: the score, the pivot and both solves are exact.
        let flat = [2f64.powi(-100), 1., 1., 1.];
        for (target, inside) in [
            (16., false),
            (16f64.next_down(), true),
            (-12., false),
            ((-12f64).next_up(), true),
        ] {
            let z = [0., 0., 0., 0.];
            let got = newton(z, &quadratic(z, [target, 0., 0., 0.], flat), &all, 1e-10);
            assert_eq!(got == Screen::Pass, inside, "{target}");
        }
        // Minus the Hessian must be positive definite: a minimum, a saddle and a flat direction fail.
        let z = [0.1, 0.2, 0.3, 0.4];
        assert_eq!(
            newton(z, &quadratic(z, m, [-1., 2., 3., 4.]), &all, 1.),
            Screen::Indefinite
        );
        assert_eq!(
            newton(z, &quadratic(z, m, [1., 2., 0., 4.]), &all, 1.),
            Screen::Indefinite
        );
        // A scaled condition number above the solver's limit of 1e10 cannot be judged; one below it can.
        let correlated = |rho: f64| Derivatives {
            score: [0.; 4],
            hessian: [
                [-1., -rho, 0., 0.],
                [-rho, -1., 0., 0.],
                [0., 0., -1., 0.],
                [0., 0., 0., -1.],
            ],
        };
        assert_eq!(
            newton(z, &correlated(1. - 1e-12), &all, 1.),
            Screen::Unreliable
        );
        assert_eq!(newton(z, &correlated(1. - 1e-8), &all, 1.), Screen::Pass);
        // Entries that are not finite.
        for bad in [f64::NAN, f64::INFINITY] {
            let mut q = quadratic(z, z, d);
            q.score[2] = bad;
            assert_eq!(newton(z, &q, &all, 1.), Screen::NotFinite);
            let mut q = quadratic(z, z, d);
            q.hessian[3][1] = bad;
            assert_eq!(newton(z, &q, &all, 1.), Screen::NotFinite);
        }
        // On a subset of the coordinates only those enter, and an empty subset passes.
        let z = [0., 0., 0., 0.];
        let q = quadratic(z, [20., 0., 0., 0.], one);
        assert_eq!(newton(z, &q, &all, 1e-10), Screen::Moves);
        assert_eq!(newton(z, &q, &[1, 2, 3], 1e-10), Screen::Pass);
        assert_eq!(
            newton(
                z,
                &Derivatives {
                    score: [f64::NAN; 4],
                    hessian: [[0.; 4]; 4]
                },
                &[],
                1.
            ),
            Screen::NotFinite
        );
        assert_eq!(newton(z, &q, &[], 1e-10), Screen::Pass);
    }

    #[test]
    fn the_wall_test_needs_a_wall_an_outward_score_and_the_screen_on_the_rest() {
        use super::screen::on_a_wall;
        let d = [1., 2., 3., 4.];
        let (lo, hi) = (-12. + 1e-4, 16. - 1e-4);
        for i in 0..4 {
            for (wall, beyond) in [(lo, -13.), (-12., -13.), (hi, 17.), (16., 17.)] {
                // The maximum of the quadratic lies beyond the wall in coordinate i and at 0.5 in the others.
                let mut z = [0.5; 4];
                z[i] = wall;
                let mut m = [0.5; 4];
                m[i] = beyond;
                assert!(on_a_wall(z, &quadratic(z, m, d), 1e-10), "{i} {wall}");
                // The score points into the box: no.
                m[i] = 0.;
                assert!(!on_a_wall(z, &quadratic(z, m, d), 1e-10), "{i} {wall}");
                // A zero score at the wall: no.
                m[i] = wall;
                assert!(!on_a_wall(z, &quadratic(z, m, d), 1e-10), "{i} {wall}");
                // The other coordinates are not stationary: no.
                m[i] = beyond;
                m[(i + 1) % 4] = 3.;
                assert!(!on_a_wall(z, &quadratic(z, m, d), 1e-10), "{i} {wall}");
            }
            // Just outside the margin a coordinate is free, and with every coordinate free there is no wall.
            for inside in [lo.next_up(), hi.next_down()] {
                let mut z = [0.5; 4];
                z[i] = inside;
                let mut m = [0.5; 4];
                m[i] = if inside < 0. { -13. } else { 17. };
                assert!(!on_a_wall(z, &quadratic(z, m, d), 1e-10), "{i} {inside}");
            }
        }
        // At an interior maximum the screen passes on every coordinate, and with no coordinate on a wall the wall
        // test fails.
        let z = [0.5; 4];
        assert_eq!(
            super::screen::newton(z, &quadratic(z, z, d), &[0, 1, 2, 3], 1e-10),
            super::screen::Screen::Pass
        );
        assert!(!on_a_wall(z, &quadratic(z, z, d), 1e-10));
        // Two walls at once, both with outward scores.
        let z = [-12., 16., 0.5, 0.5];
        assert!(on_a_wall(z, &quadratic(z, [-13., 17., 0.5, 0.5], d), 1e-10));
        assert!(!on_a_wall(
            z,
            &quadratic(z, [-13., 15., 0.5, 0.5], d),
            1e-10
        ));
    }

    /// The tolerance of the screen is `1e-10 (1 + |l|)` of the mean log likelihood `l`, not `1e-10`: a predicted
    /// gain of 5e-10 passes at a mean cost of 9 and fails at a mean cost of 0. On the fits of the 20,000 small bases
    /// of `tools/reference/bgnbd_two_starts` (seed 20261124) that are interior maxima, the predicted gain was at most
    /// 2.6e-4 of `tau` (an observation on Linux x86_64), so this test, and not a fit, pins the tolerance.
    #[test]
    fn the_screen_tolerance_is_relative_to_one_plus_the_mean() {
        use super::screen::{Screen, newton};
        use super::screen_tolerance;
        assert_eq!(screen_tolerance(0.), 1e-10);
        assert_eq!(screen_tolerance(9.).to_bits(), (1e-10f64 * 10.).to_bits());
        assert_eq!(screen_tolerance(-9.).to_bits(), (1e-10f64 * 10.).to_bits());
        // One coordinate with curvature 1, a step of sqrt(1e-9): the predicted gain is 5e-10.
        let z = [1e-9f64.sqrt(), 0., 0., 0.];
        let q = quadratic(z, [0.; 4], [1.; 4]);
        assert_eq!(
            newton(z, &q, &[0, 1, 2, 3], screen_tolerance(9.)),
            Screen::Pass
        );
        assert_eq!(
            newton(z, &q, &[0, 1, 2, 3], screen_tolerance(0.)),
            Screen::Moves
        );
    }

    /// A one-probability dropout law fitted where the maximum puts the log odds far below -12, the end of the box of
    /// the full model's log parameters: the search runs over the log odds `[-28, 28]` of "The limit models". The data
    /// (derived here): one history `(200, 100, 100)` of weight 1e6, which has `tx = T`, so its likelihood is
    /// `(1 - m)^199 G(200, 100)` and it adds about `-199e6 m` to the total; and one history `(2, 1, 100)`, a customer
    /// who left after the purchase at 1, whose likelihood is about `m G(2, 1)` at the rate of the first, since its
    /// other branch carries `e^-198` of that. The total is then largest near `m = 1 / 199e6`, a log odds near -19.1.
    #[test]
    fn a_limit_model_s_log_odds_runs_beyond_the_box_of_the_full_model() {
        let rows = [
            History {
                repeat_purchases: 200,
                last_repeat_age: 100.,
                observed_age: 100.,
                weight: 1e6,
            },
            History {
                repeat_purchases: 2,
                last_repeat_age: 1.,
                observed_age: 100.,
                weight: 1.,
            },
        ];
        let mut seen = None;
        super::fit_with(&rows, |s| seen = Some(*s)).unwrap();
        let kept = seen.unwrap().kept;
        let relative = [1., 1e-6];
        let total = 1. + 1e-6;
        let unit = super::in_unit(&rows, kept.scale);
        let mut kernel = super::limits::Kernel::new(&unit, &relative, total);
        let (plain, _) = super::start_medians(&unit);
        let fixed = super::starts(plain);
        for purchase in [
            super::limits::Purchase::Gamma,
            super::limits::Purchase::Common,
        ] {
            let family = super::limits::Family {
                purchase,
                loss: super::limits::Loss::Common,
            };
            let search =
                super::limits::fit_family(family, &mut kernel, &[kept.kept.x, fixed[1], fixed[2]]);
            let odds = search.point.loss[0];
            assert!((odds + 19.1).abs() < 0.5, "{purchase:?}: {odds}");
            let mut at_box = search.point;
            at_box.loss[0] = -12.;
            assert!(-search.cost > kernel.mean(at_box), "{purchase:?}");
        }
    }

    /// A start of a limit model's search is the projection of a point of the full model: the search's coordinates
    /// of that projection give back `ln r - ln alpha` as the log rate and `ln a - ln b` as the log odds, and `ln r`,
    /// `ln alpha`, `ln a` and `ln b` as they are, at points of the full model's box, its corners included. The points
    /// are chosen so that every step of the projection and back is exact in binary64.
    #[test]
    fn a_projected_start_is_the_point_s_own_limit_coordinates() {
        use super::limits::{FAMILIES, Point, Purchase};
        for z in [
            [0.25, 2.125, -1.25, 0.75],
            [-12., 16., -12., 16.],
            [16., -12., 16., -12.],
            [5.5, 5.5, -3., -3.],
        ] {
            for family in FAMILIES {
                let p = Point::at(family, &Point::project(family, z));
                match family.purchase {
                    Purchase::Gamma => assert_eq!(p.rates[..], z[..2], "{family:?}"),
                    Purchase::Common => assert_eq!(p.rates[0], z[0] - z[1], "{family:?} {z:?}"),
                }
                match family.dimension()
                    - if family.purchase == Purchase::Gamma {
                        2
                    } else {
                        1
                    } {
                    2 => assert_eq!(p.loss[..], z[2..], "{family:?}"),
                    1 => assert_eq!(p.loss[0], z[2] - z[3], "{family:?} {z:?}"),
                    _ => {}
                }
            }
        }
    }

    /// Nine of the 20,000 small bases of `tools/reference/bgnbd_two_starts` (seed 20261124), by index. In each the
    /// limit model with the highest total, polarized dropout or one purchase rate with beta dropout, runs toward the
    /// edge of its own range toward no dropout (a polarized share near `e^-28`, or `a` near `e^-12`), and its total
    /// lies above that of the no-dropout model by less than the searches' stopping tolerance. The fit names the nested
    /// model, [`ModelLimit::NoDropout`], and keeps it ("The limit models" in the module documentation). On the first
    /// base, `(15, 49.3, 56.99)` of weight 2.95 and `(0, 0, 15.9)`, the polarized likelihood falls with the share `m`
    /// as `2.95 ln(1 - m)` at fixed rates (derived here), so its highest value is the no-dropout model's.
    #[test]
    fn a_limit_model_tied_with_a_nested_one_names_the_nested_model() {
        let h = |x, tx, t, weight| History {
            repeat_purchases: x,
            last_repeat_age: tx,
            observed_age: t,
            weight,
        };
        let bases: Vec<(&str, Vec<History>)> = vec![
            ("286", vec![h(15, 49.3, 56.99, 2.95), h(0, 0.0, 15.9, 1.0)]),
            (
                "1291",
                vec![h(55, 31.42, 32.93, 1.0), h(0, 0.0, 2.03, 0.89)],
            ),
            ("1473", vec![h(23, 61.03, 70.11, 1.0), h(0, 0.0, 1.0, 2.14)]),
            (
                "4256",
                vec![h(52, 31.73, 32.62, 2.54), h(2, 1.33, 1.33, 1.0)],
            ),
            (
                "8967",
                vec![h(0, 0.0, 1.26, 2.33), h(37, 53.02, 58.66, 1.0)],
            ),
            (
                "16139",
                vec![
                    h(0, 0.0, 14.48, 2.5),
                    h(1, 2.81, 4.37, 1.0),
                    h(4, 68.12, 96.45, 1.0),
                ],
            ),
            (
                "18978",
                vec![h(20, 15.87, 15.89, 2.5), h(0, 0.0, 2.82, 1.0)],
            ),
            (
                "2186",
                vec![
                    h(2, 39.14, 75.53, 1.0),
                    h(0, 0.0, 89.47, 1.0),
                    h(0, 0.0, 1.76, 1.0),
                    h(1, 22.07, 52.5, 1.04),
                    h(0, 0.0, 44.32, 1.0),
                ],
            ),
            (
                "14127",
                vec![
                    h(1, 26.72, 26.82, 1.0),
                    h(0, 0.0, 1.0, 3.76),
                    h(0, 0.0, 95.83, 1.0),
                    h(1, 78.48, 85.9, 4.52),
                    h(2, 1.75, 4.63, 1.0),
                    h(0, 0.0, 1.0, 0.21),
                ],
            ),
        ];
        let mut stepped = 0;
        for (id, rows) in &bases {
            let mut seen = None;
            let fit = super::fit_with(rows, |s| seen = Some(*s)).unwrap();
            assert_eq!(
                fit.status,
                FitStatus::AtModelLimit(ModelLimit::NoDropout),
                "{id}: {fit:?}"
            );
            let model = fit.limit_model.unwrap();
            assert_eq!(model.dropout, Dropout::Never, "{id}");
            // The highest total among the limit models, before the nested step, and the nested model's total.
            let kept = seen.unwrap().kept;
            let largest = rows.iter().map(|h| h.weight).fold(0., f64::max);
            let relative: Vec<f64> = rows.iter().map(|h| h.weight / largest).collect();
            let total: f64 = relative.iter().sum();
            let repeats: f64 = rows
                .iter()
                .zip(&relative)
                .map(|(h, w)| w * f64::from(h.repeat_purchases))
                .sum();
            let unit = super::in_unit(rows, kept.scale);
            let mut kernel = super::limits::Kernel::new(&unit, &relative, total);
            let (plain, _) = super::start_medians(&unit);
            let fixed = super::starts(plain);
            let mut best: Option<(super::limits::LimitSearch, f64)> = None;
            for f in super::limits::FAMILIES {
                if !f.possible(&unit, &relative) {
                    continue;
                }
                let s =
                    super::limits::fit_family(f, &mut kernel, &[kept.kept.x, fixed[1], fixed[2]]);
                let t = super::caller_total(s.cost, total, repeats, kept.scale);
                if best.is_none_or(|(_, b)| t > b) {
                    best = Some((s, t));
                }
            }
            let (top, t) = best.unwrap();
            if top.point.family.loss != super::limits::Loss::Never {
                stepped += 1;
                let kept_total = fit.log_likelihood / largest;
                assert!(
                    kept_total <= t && t - kept_total <= 1e-10 * (total + t.abs()),
                    "{id}: {kept_total} {t}"
                );
            }
        }
        eprintln!("{stepped} of 9 needed the nested step");
        assert!(stepped > 0);
    }

    /// The nested step on hand-made totals: a model nested in the best one is kept when its total lies at most
    /// `1e-10 (W + |t|)` below the best total `t` and strictly above the search's point, the one with the fewest
    /// coordinates; a model that is not nested, or lower by more than that, or not above the point, is not.
    #[test]
    fn the_nested_step_keeps_a_nested_model_within_the_margin() {
        use super::limits::{Family, LimitSearch, Loss, Point, Purchase};
        let model = |purchase, loss| LimitSearch {
            point: Point {
                family: Family { purchase, loss },
                rates: [0.; 2],
                loss: [0.; 2],
            },
            cost: 0.,
        };
        let family = |k: (LimitSearch, f64)| k.0.point.family;
        let (total, t) = (3., -100.);
        let margin = 1e-10 * (total + 100.);
        let best = (model(Purchase::Gamma, Loss::Polarized), t);
        let never = model(Purchase::Gamma, Loss::Never);
        let common_never = model(Purchase::Common, Loss::Never);
        let beta = model(Purchase::Common, Loss::Beta);
        let inside = t - 0.9 * margin;
        let outside = t - 1.1 * margin;
        let pick = |fitted: &[(LimitSearch, f64)], finite: f64| {
            family(super::nested(best, fitted, total, finite))
        };
        assert_eq!(pick(&[best, (never, inside)], -200.), never.point.family);
        assert_eq!(pick(&[best, (never, outside)], -200.), best.0.point.family);
        // Not above the search's point: not kept.
        assert_eq!(pick(&[best, (never, inside)], inside), best.0.point.family);
        // Not nested in polarized dropout with gamma rates.
        assert_eq!(pick(&[best, (beta, t)], -200.), best.0.point.family);
        // Two nested models within the margin: the one with fewer coordinates.
        assert_eq!(
            pick(&[best, (never, inside), (common_never, inside)], -200.),
            common_never.point.family
        );
        assert!(never.point.family.nested_in(best.0.point.family));
        assert!(common_never.point.family.nested_in(beta.point.family));
        assert!(
            model(Purchase::Common, Loss::Common)
                .point
                .family
                .nested_in(beta.point.family)
        );
        assert!(!beta.point.family.nested_in(beta.point.family));
        assert!(
            !model(Purchase::Gamma, Loss::Never)
                .point
                .family
                .nested_in(beta.point.family)
        );
        // A polarized or one dropout probability runs to immediate dropout as its probability goes to one, and the
        // step keeps that model too.
        let polarized = (model(Purchase::Common, Loss::Polarized), t);
        let immediate = model(Purchase::Common, Loss::Immediate);
        assert_eq!(
            family(super::nested(
                polarized,
                &[polarized, (immediate, inside)],
                total,
                -200.
            )),
            immediate.point.family
        );
        // The whole relation, pair by pair, over the full model and the nine limit models: each law is the same as
        // the outer one or one of its limits, and the two models differ.
        let laws = [
            Loss::Beta,
            Loss::Common,
            Loss::Polarized,
            Loss::Never,
            Loss::Immediate,
        ];
        let loss_limit = |inner: Loss, outer: Loss| {
            inner == outer
                || matches!(
                    (outer, inner),
                    (
                        Loss::Beta,
                        Loss::Common | Loss::Polarized | Loss::Never | Loss::Immediate
                    ) | (
                        Loss::Common | Loss::Polarized,
                        Loss::Never | Loss::Immediate
                    )
                )
        };
        for op in [Purchase::Gamma, Purchase::Common] {
            for ol in laws {
                for ip in [Purchase::Gamma, Purchase::Common] {
                    for il in laws {
                        let (inner, outer) = (
                            Family {
                                purchase: ip,
                                loss: il,
                            },
                            Family {
                                purchase: op,
                                loss: ol,
                            },
                        );
                        let want = (ip == op || (ip == Purchase::Common && op == Purchase::Gamma))
                            && loss_limit(il, ol)
                            && inner != outer;
                        assert_eq!(inner.nested_in(outer), want, "{inner:?} in {outer:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_identification_rule_counts_positive_ratios() {
        use super::identified;
        let h = |x, weight| History {
            repeat_purchases: x,
            last_repeat_age: 1.,
            observed_age: 2.,
            weight,
        };
        let ratios = |rows: &[History]| {
            let largest = rows.iter().map(|h| h.weight).fold(0., f64::max);
            rows.iter().map(|h| h.weight / largest).collect::<Vec<_>>()
        };
        let check = |rows: &[History]| identified(rows, &ratios(rows));
        // Three or more rows, the deciding row first, in the middle or last.
        assert!(!check(&[h(1, 1.), h(0, 1.), h(1, 3.)]));
        assert!(check(&[h(2, 1.), h(0, 1.), h(1, 3.)]));
        assert!(check(&[h(1, 1.), h(3, 1e-300), h(1, 3.)]));
        assert!(check(&[h(1, 1.), h(0, 1.), h(u32::MAX, 3.)]));
        assert!(!check(&[h(1, 1.), h(2, 0.), h(1, 3.)]));
        // 5e-324 / 3 rounds to zero: the row does not enter the objective, and it does not count.
        assert_eq!(5e-324 / 3., 0.);
        assert!(!check(&[h(1, 1.), h(1, 3.), h(2, 5e-324)]));
        assert!(check(&[h(1, 1.), h(1, 1.), h(2, 5e-324)]));
        // Two repeat purchases count only with tx < T; three or more count also at tx = T.
        let at = |x, tx, t| History {
            repeat_purchases: x,
            last_repeat_age: tx,
            observed_age: t,
            weight: 1.,
        };
        assert!(!check(&[at(1, 1., 2.), at(2, 2., 2.), at(0, 0., 3.)]));
        assert!(check(&[
            at(1, 1., 2.),
            at(2, 2f64.next_down(), 2.),
            at(0, 0., 3.)
        ]));
        assert!(check(&[at(1, 1., 2.), at(2, 2., 2.), at(3, 3., 3.)]));
        assert!(check(&[at(2, 2., 2.), at(u32::MAX, 3., 3.), at(2, 5., 5.)]));
        assert!(!check(&[at(2, 2., 2.), at(2, 5., 5.), at(1, 4., 5.)]));
    }

    /// Four generated bases of `tools/reference/bgnbd_two_starts/generate.py` (seed 20261124; indices 614, 1014,
    /// 831 and 4597), on which the two searches end apart. The fit returns the kept search: its point, its flag and,
    /// only when it converged, a covariance. Three of the bases have no history with two or more repeat purchases,
    /// so their fits are `NotIdentified` whatever the search did, and not converged; the fourth keeps a limit model. What the two searches do there
    /// depends on the platform's maths library, so the case each base stands for is asserted on macOS arm64, where
    /// it was measured.
    #[test]
    fn a_fit_returns_the_kept_search_with_its_flag_and_covariance() {
        let h = |x, tx, t, weight| History {
            repeat_purchases: x,
            last_repeat_age: tx,
            observed_age: t,
            weight,
        };
        let bound = |x: &[f64; 4]| x.iter().any(|v| *v <= -12. + 1e-4 || *v >= 16. - 1e-4);
        let measured = cfg!(all(target_os = "macos", target_arch = "aarch64"));
        let bases = [
            // 614: the two searches end 11.5 apart in a log parameter with the same cost bits.
            [h(0, 0., 1.3, 2.5), h(0, 0., 51.82, 1.)],
            // 1014: the search from the plain median converges, the kept one from the weighted median does not.
            [h(0, 0., 10.21, 1.), h(1, 1.54, 6., 1.62)],
            // 831: the weighted median's search ends 1.2e-8 relative lower in cost; both converge.
            [h(1, 1.38, 47.16, 2.5), h(16, 15.3, 19.09, 1.)],
            // 4597: the kept search from the weighted median converges inside the box; the search from the plain
            // median stops without converging. No history has two repeat purchases: the fit is NotIdentified.
            [h(1, 1.51, 1.7, 2.5), h(0, 0., 1.03, 1.)],
        ];
        for (case, rows) in bases.iter().enumerate() {
            let mut seen = None;
            let fit = super::fit_with(rows, |s| seen = Some(*s)).unwrap();
            let runs = seen.unwrap();
            // The run on the times as given, which is the only run when the time scale is 1: its two searches are
            // the ones each case describes.
            let s = runs.unscaled.unwrap_or(runs.rescaled);
            assert_eq!(s.scale, 1., "case {case}");
            let w = s.weighted.expect("the two medians differ");
            let kept = super::keep(s.plain, s.weighted);
            assert_eq!(
                s.kept.x.map(f64::to_bits),
                kept.x.map(f64::to_bits),
                "case {case}"
            );
            // The fit returns the kept search of the run it keeps, with alpha back in the caller's unit.
            let k = runs.kept.kept;
            let p = Parameters::from_log(k.x);
            assert_eq!(
                [
                    fit.parameters.r,
                    fit.parameters.alpha,
                    fit.parameters.a,
                    fit.parameters.b
                ]
                .map(f64::to_bits),
                [p.r, p.alpha * runs.kept.scale, p.a, p.b].map(f64::to_bits),
                "case {case}"
            );
            let identified = rows
                .iter()
                .any(|h| h.weight > 0. && h.repeat_purchases >= 2);
            // A fit that keeps a limit model is not converged, whatever its search did.
            let converged = identified && k.converged && !bound(&k.x) && fit.limit_model.is_none();
            assert_eq!(fit.converged(), converged, "case {case}");
            if case == 2 {
                // Two customers: one who left after one repeat purchase, at weight 2.5, and one with 16 who did not.
                // A polarized share of 2.5 / 3.5 is higher than the search's point by 2.9e-5 in the total.
                assert_eq!(
                    fit.status,
                    FitStatus::AtModelLimit(ModelLimit::PolarizedDropout),
                    "case {case}"
                );
            }
            if !identified {
                assert_eq!(fit.status, FitStatus::NotIdentified, "case {case}");
            }
            if !converged {
                assert!(fit.log_covariance.is_none(), "case {case}");
            }
            if measured {
                let apart = (0..4)
                    .map(|i| (s.plain.x[i] - w.x[i]).abs())
                    .fold(0., f64::max);
                let plain_converged = s.plain.converged && !bound(&s.plain.x);
                match case {
                    0 => {
                        assert_eq!(s.plain.cost.to_bits(), w.cost.to_bits());
                        assert!(apart > 10.);
                        assert_eq!(kept.x.map(f64::to_bits), s.plain.x.map(f64::to_bits));
                    }
                    1 => {
                        assert!(w.cost < s.plain.cost);
                        assert!(
                            plain_converged && !fit.converged() && fit.log_covariance.is_none()
                        );
                    }
                    3 => {
                        assert!(
                            w.cost < s.plain.cost
                                && w.converged
                                && !bound(&w.x)
                                && !s.plain.converged
                        );
                        assert!(!identified && !fit.converged() && fit.log_covariance.is_none());
                    }
                    _ => {
                        let gain = (s.plain.cost - w.cost) / s.plain.cost.abs();
                        assert!(gain > 0. && gain < 1e-6 && apart > 0.1, "{gain:e} {apart}");
                        // The search converged near the edge of the box; the fit keeps a limit model instead.
                        assert!(!fit.converged() && fit.limit_model.is_some());
                        assert_eq!(kept.x.map(f64::to_bits), w.x.map(f64::to_bits));
                    }
                }
            }
        }
    }

    /// A kept search that met its stopping rule well inside the box returns the covariance of its own point, on
    /// its own times, on every platform. The two bases are synthetic: 24 and 20 histories drawn from the model at
    /// `r = 1.5`, `alpha = 6`, `a = 1` and `b = 4`, with ages of 30 to 52, times rounded to two
    /// decimals and integer weights from 1 to 3. Their fits lie far from every wall (`r` near 1.3 and 1.4, `alpha`
    /// near 4.4 and 5.5, `a` near 0.72 and 0.57, `b` near 1.1 and 0.89), and both runs and both searches of each
    /// run take place. Which of the two searches of a run is kept depends on the last bits of their costs, so on the
    /// platform's maths library: on Linux x86_64 the first base keeps the search from the plain median and the
    /// second the search from the weighted median, so that a covariance taken at the other search's point fails
    /// there. The assertions hold whichever search is kept.
    #[test]
    fn a_kept_search_inside_the_box_returns_its_own_covariance() {
        let h = |x, tx, t, weight| History {
            repeat_purchases: x,
            last_repeat_age: tx,
            observed_age: t,
            weight,
        };
        let bases = [
            vec![
                h(1, 2.16, 49., 1.),
                h(5, 36.98, 42., 1.),
                h(9, 7.77, 50., 3.),
                h(5, 9.99, 41., 1.),
                h(1, 20.5, 49., 3.),
                h(5, 9.12, 50., 2.),
                h(1, 9.2, 41., 3.),
                h(2, 3.68, 49., 1.),
                h(2, 30.69, 52., 2.),
                h(5, 13.81, 47., 3.),
                h(1, 0.17, 38., 3.),
                h(1, 7.81, 30., 3.),
                h(3, 22.55, 44., 1.),
                h(1, 5.37, 51., 2.),
                h(2, 23.12, 50., 2.),
                h(3, 9.53, 36., 1.),
                h(6, 26.03, 33., 3.),
                h(4, 21.91, 49., 1.),
                h(0, 0., 34., 1.),
                h(1, 1.96, 33., 1.),
                h(1, 9.8, 36., 3.),
                h(1, 0.64, 45., 1.),
                h(26, 46.78, 52., 3.),
                h(1, 18.02, 34., 2.),
            ],
            vec![
                h(8, 37.46, 47., 3.),
                h(4, 29.98, 36., 1.),
                h(2, 20.18, 43., 1.),
                h(1, 2.82, 41., 2.),
                h(0, 0., 45., 3.),
                h(2, 2.5, 39., 2.),
                h(2, 7.27, 47., 2.),
                h(3, 5.73, 50., 3.),
                h(2, 4.14, 41., 3.),
                h(1, 18.63, 44., 2.),
                h(12, 5.3, 49., 1.),
                h(1, 3.74, 34., 2.),
                h(16, 45.46, 52., 3.),
                h(3, 39.53, 47., 3.),
                h(1, 2.3, 47., 3.),
                h(1, 4.5, 47., 3.),
                h(1, 7.69, 41., 2.),
                h(1, 3.25, 51., 3.),
                h(7, 42.24, 44., 3.),
                h(3, 11.69, 43., 1.),
            ],
        ];
        for (case, rows) in bases.iter().enumerate() {
            let mut seen = None;
            let fit = super::fit_with(rows, |s| seen = Some(*s)).unwrap();
            let runs = seen.unwrap();
            assert!(
                runs.unscaled.is_some() && runs.rescaled.weighted.is_some(),
                "case {case}"
            );
            let kept = runs.kept;
            assert!(kept.kept.converged, "case {case}");
            assert!(
                kept.kept.x.iter().all(|v| (-11.0..15.0).contains(v)),
                "case {case}: {:?}",
                kept.kept.x
            );
            assert_eq!(fit.status, FitStatus::InteriorMaximum, "case {case}");
            assert!(fit.converged(), "case {case}");
            // The covariance of the kept point, from the exact derivatives on the kept run's own times, with the
            // weights divided by the largest, 3.
            let relative: Vec<f64> = rows.iter().map(|h| h.weight / 3.).collect();
            let total: f64 = relative.iter().sum();
            let unit = super::in_unit(rows, kept.scale);
            let d = screen::derivatives(kept.kept.x, &unit, &relative, total);
            let want = screen::covariance(&d, total, 3.)
                .expect("the Hessian of these bases passes the pivot test");
            let got = fit
                .log_covariance
                .expect("an interior maximum of these bases has a covariance");
            assert_eq!(
                got.map(|r| r.map(f64::to_bits)),
                want.map(|r| r.map(f64::to_bits)),
                "case {case}"
            );
        }
    }

    /// The time scale: the pooled gap `sum(w tx) / sum(w x)` over the histories with a positive relative weight,
    /// exactly 1 when no such history has a repeat purchase, moved only to keep the starts inside the box, and 1
    /// when the rescaled times or the box of `alpha` would leave the range of valid histories or normal numbers.
    #[test]
    fn the_time_scale_is_the_pooled_gap_between_repeat_purchases() {
        let h = |x, tx, t, weight| History {
            repeat_purchases: x,
            last_repeat_age: tx,
            observed_age: t,
            weight,
        };
        let scale = |rows: &[History]| {
            let largest = rows.iter().map(|h| h.weight).fold(0., f64::max);
            let relative: Vec<f64> = rows.iter().map(|h| h.weight / largest).collect();
            super::time_scale(rows, &relative)
        };
        let one = 1f64.to_bits();
        // No repeat purchase, a repeat purchase only in a history of weight zero, and one only in a history whose
        // weight ratio rounds to zero: no gap, and the scale is exactly 1.
        assert_eq!(
            scale(&[h(0, 0., 3., 1.), h(0, 0., 5., 2.), h(0, 0., 8., 1.)]).to_bits(),
            one
        );
        assert_eq!(
            scale(&[h(0, 0., 3., 1.), h(4, 2., 5., 0.), h(0, 0., 8., 1.)]).to_bits(),
            one
        );
        assert_eq!(5e-324 / 3., 0.);
        assert_eq!(
            scale(&[h(0, 0., 3., 1.), h(0, 0., 8., 3.), h(4, 2., 5., 5e-324)]).to_bits(),
            one
        );
        // Three histories with repeat purchases, weights 2, 0 and 1: ratios 1, 0 and 1/2, so the gap is
        // (6 + 4 / 2) / (2 + 5 / 2) = 16 / 9. The history of weight zero, in the middle, does not count.
        let rows = [
            h(2, 6., 9., 2.),
            h(1, 7., 8., 0.),
            h(0, 0., 7., 2.),
            h(5, 4., 8., 1.),
        ];
        assert_eq!(scale(&rows).to_bits(), (16f64 / 9.).to_bits());
        // A power of two times every weight, or times every time, scales nothing or scales the gap exactly.
        let weights = rows.map(|r| History {
            weight: r.weight * 1024.,
            ..r
        });
        assert_eq!(scale(&weights).to_bits(), scale(&rows).to_bits());
        let times = rows.map(|r| History {
            last_repeat_age: r.last_repeat_age / 64.,
            observed_age: r.observed_age / 64.,
            ..r
        });
        assert_eq!(scale(&times).to_bits(), (scale(&rows) / 64.).to_bits());
        // A gap of 1e-3 in ages near 1e9 would put the largest start of ln alpha at ln(2e12) = 28.3: the scale
        // rises until it lies at 15, and the smallest start stays above -11.
        let many: Vec<History> = (0..9)
            .map(|i| h(1000, 1., 1e9 * (1. + f64::from(i) / 10.), 1.))
            .collect();
        let c = scale(&many);
        let (plain, weighted) = super::start_medians(&many);
        let ends = [plain, weighted].map(|m| {
            let s = super::starts(m / c).map(|s| s[1]);
            (
                s.into_iter().fold(f64::INFINITY, f64::min),
                s.into_iter().fold(f64::NEG_INFINITY, f64::max),
            )
        });
        assert!(
            ends.iter().all(|e| e.0 >= -11. && e.1 <= 15. + 1e-12),
            "{ends:?}"
        );
        assert!(ends.iter().any(|e| (e.1 - 15.).abs() < 1e-12), "{ends:?}");
        // Medians far apart: ages of 1 at weight 1 and one age of 1e12 at weight 100 make the plain median 1 and
        // the weighted median 1e12. The largest start would need a scale of 6.1e5, which would put the smallest
        // start at ln(0.1 / 6.1e5) = -15.6; the smallest wins, at -11, and the largest stays above 15.
        let apart = [
            h(1, 1e-3, 1., 1.),
            h(0, 0., 1., 1.),
            h(0, 0., 1., 1.),
            h(1, 1e-3, 1e12, 100.),
        ];
        let c = scale(&apart);
        assert_eq!(super::start_medians(&apart), (1., 1e12));
        assert_eq!(c.to_bits(), (1. / 10. * super::EXP_11).to_bits());
        let smallest = super::starts(1. / c)
            .map(|s| s[1])
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        let largest = super::starts(1e12 / c)
            .map(|s| s[1])
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (smallest + 11.).abs() < 1e-12 && largest > 15.,
            "{smallest} {largest}"
        );
        // The same with the medians the other way round: three ages of 1e12 at weight 1 and one age of 1 at weight
        // 100 make the plain median 1e12 and the weighted median 1. The smaller median, now the weighted one, sets
        // the smallest start, and it wins at -11.
        let reversed = [
            h(1, 1e-3, 1e12, 1.),
            h(0, 0., 1e12, 1.),
            h(0, 0., 1e12, 1.),
            h(1, 1e-3, 1., 100.),
        ];
        let c = scale(&reversed);
        assert_eq!(super::start_medians(&reversed), (1e12, 1.));
        assert_eq!(c.to_bits(), (1. / 10. * super::EXP_11).to_bits());
        // Ordinary data are left at the gap: 8 days over 4 repeat purchases in ages near 10.
        assert_eq!(
            scale(&[h(3, 6., 10., 1.), h(1, 2., 11., 1.), h(0, 0., 9., 1.)]).to_bits(),
            2f64.to_bits()
        );
        // The box of alpha would leave the binary64 range. Ages of 5e307 force a scale near 3.1e301 (the largest
        // start, ln(1e308 / c), at 15), and e^16 times that overflows. Ages of 1e-300 with a gap of 1e-305 leave the
        // scale at the gap, and e^-12 times that is below the smallest normal number.
        assert_eq!(
            scale(&[h(1, 1e-300, 5e307, 1.), h(0, 0., 5e307, 1.)]).to_bits(),
            one
        );
        assert_eq!(
            scale(&[h(1, 1e-305, 1e-300, 1.), h(0, 0., 1e-300, 1.)]).to_bits(),
            one
        );
        // A history with a positive weight whose age, divided by the scale, rounds to zero is no valid history:
        // the scale is 1. With weight zero the history does not count, and the scale is the gap.
        let tiny = [
            h(1, 1e300, 1e300, 1.),
            h(0, 0., 5e-324, 1.),
            h(0, 0., 1e300, 1.),
        ];
        assert_eq!(scale(&tiny).to_bits(), one);
        let ignored = [
            h(1, 1e300, 1e300, 1.),
            h(0, 0., 5e-324, 0.),
            h(0, 0., 1e300, 1.),
        ];
        assert_eq!(scale(&ignored).to_bits(), 1e300f64.to_bits());
    }

    /// The run on the times as given replaces the run on the rescaled times only when its total is higher by more
    /// than `1e-10 (1 + |l|)`, with `l` the rescaled run's total; a rescaled run that found nothing loses to any
    /// finite total.
    #[test]
    fn the_unscaled_run_is_kept_only_above_the_margin() {
        use super::keeps_unscaled;
        for l in [-1234.5, -1., 0., 1e-3, 3.5, 7e8] {
            let edge = l + 1e-10 * (1. + f64::abs(l));
            assert!(!keeps_unscaled(edge, l), "{l}");
            assert!(keeps_unscaled(edge.next_up(), l), "{l}");
            assert!(!keeps_unscaled(l, l), "{l}");
            assert!(!keeps_unscaled(l.next_up(), l), "{l}");
            assert!(!keeps_unscaled(l - 1., l), "{l}");
            assert!(keeps_unscaled(l, f64::NEG_INFINITY), "{l}");
            assert!(!keeps_unscaled(f64::NEG_INFINITY, l), "{l}");
        }
        assert!(!keeps_unscaled(f64::NEG_INFINITY, f64::NEG_INFINITY));
        // The margin grows with |l|: 1e-6 above a total of -1e4 is a tie, 1e-6 above -1 is not.
        assert!(!keeps_unscaled(-1e4 + 1e-6, -1e4));
        assert!(keeps_unscaled(-1. + 1e-6, -1.));
    }

    /// A base with no repeat purchase has no gap between repeat purchases: the fit runs one search, on the times as
    /// given, and returns it.
    #[test]
    fn a_base_without_repeat_purchases_runs_one_search_on_its_own_times() {
        let h = |x, tx, t, weight| History {
            repeat_purchases: x,
            last_repeat_age: tx,
            observed_age: t,
            weight,
        };
        let rows = [
            h(0, 0., 3., 1.),
            h(0, 0., 5., 2.),
            h(1, 2., 4., 0.),
            h(0, 0., 8., 1.),
            h(0, 0., 13., 1.),
        ];
        let mut seen = None;
        let fit = super::fit_with(&rows, |s| seen = Some(*s)).unwrap();
        let runs = seen.unwrap();
        assert_eq!(runs.rescaled.scale.to_bits(), 1f64.to_bits());
        assert!(runs.unscaled.is_none());
        assert_eq!(runs.kept.scale.to_bits(), 1f64.to_bits());
        assert_eq!(
            runs.kept.kept.x.map(f64::to_bits),
            runs.rescaled.kept.x.map(f64::to_bits)
        );
        let p = Parameters::from_log(runs.kept.kept.x);
        assert_eq!(fit.parameters.alpha.to_bits(), p.alpha.to_bits());
        assert_eq!(
            fit.log_likelihood.to_bits(),
            (-(runs.kept.kept.cost * 5.)).to_bits()
        );
        assert_eq!(fit.status, FitStatus::NotIdentified);
    }

    /// The runs of the fit on bases of the key in tests/fixtures/bgnbd_two_starts: on base 6145 the run on the
    /// times as given ends higher by far more than the margin and is kept; on base 18790 the two runs end at the
    /// same maximum, their totals within the margin of each other, and the run on the rescaled times is kept.
    #[cfg(repository_tests)]
    #[test]
    fn the_fit_keeps_the_run_the_rule_names_on_two_keyed_bases() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/bgnbd_two_starts/inputs.json");
        let inputs: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let rows = |id: &str| -> Vec<History> {
            let case = inputs["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["id"] == id)
                .unwrap();
            case["histories"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| History {
                    repeat_purchases: r[0].as_u64().unwrap() as u32,
                    last_repeat_age: r[1].as_f64().unwrap(),
                    observed_age: r[2].as_f64().unwrap(),
                    weight: r[3].as_f64().unwrap(),
                })
                .collect()
        };
        let runs = |id: &str| {
            let mut seen = None;
            let fit = super::fit_with(&rows(id), |s| seen = Some(*s)).unwrap();
            (fit, seen.unwrap())
        };
        let margin = |l: f64| 1e-10 * (1. + l.abs());
        let largest = |id: &str| rows(id).iter().map(|h| h.weight).fold(0., f64::max);
        let (fit, s) = runs("bgnbd-two-starts-6145");
        let u = s.unscaled.unwrap();
        assert!(s.rescaled.scale != 1. && u.scale == 1.);
        let gain = u.total - s.rescaled.total;
        assert!(gain > 0.1 && gain > margin(s.rescaled.total), "{gain}");
        assert_eq!(s.kept.kept.x.map(f64::to_bits), u.kept.x.map(f64::to_bits));
        assert_eq!(
            fit.log_likelihood.to_bits(),
            (u.total * largest("bgnbd-two-starts-6145")).to_bits()
        );
        let (fit, s) = runs("bgnbd-two-starts-18790");
        let u = s.unscaled.unwrap();
        let c = s.rescaled.scale;
        assert!(c != 1.);
        assert!((u.total - s.rescaled.total).abs() <= margin(s.rescaled.total));
        assert_eq!(
            s.kept.kept.x.map(f64::to_bits),
            s.rescaled.kept.x.map(f64::to_bits)
        );
        let p = Parameters::from_log(s.rescaled.kept.x);
        assert_eq!(fit.parameters.alpha.to_bits(), (p.alpha * c).to_bits());
        assert_eq!(
            fit.log_likelihood.to_bits(),
            (s.rescaled.total * largest("bgnbd-two-starts-18790")).to_bits()
        );
        // The total of the rescaled run in the caller's unit: the rescaled total less sum(w x) ln c.
        let h = rows("bgnbd-two-starts-18790");
        let relative: Vec<f64> = h
            .iter()
            .map(|r| r.weight / largest("bgnbd-two-starts-18790"))
            .collect();
        let total: f64 = relative.iter().sum();
        let repeats: f64 = h
            .iter()
            .zip(&relative)
            .map(|(h, w)| w * f64::from(h.repeat_purchases))
            .sum();
        assert_eq!(
            s.rescaled.total.to_bits(),
            (-(s.rescaled.kept.cost * total + repeats * c.ln())).to_bits()
        );
    }

    #[test]
    fn the_search_starts_alike_for_a_weight_and_for_copies_and_ignores_zero_weights() {
        let h = |x, tx, t, weight| History {
            repeat_purchases: x,
            last_repeat_age: tx,
            observed_age: t,
            weight,
        };
        let pooled = [
            h(0, 0., 26.5, 3.),
            h(2, 10., 39., 1.),
            h(1, 3., 52.25, 2.),
            h(4, 30., 13., 1.),
        ];
        let copies: Vec<History> = pooled
            .iter()
            .flat_map(|p| std::iter::repeat_n(History { weight: 1., ..*p }, p.weight as usize))
            .collect();
        let bits = |(a, b): (f64, f64)| (a.to_bits(), b.to_bits());
        // The weighted median here is 26.5 (cumulative 1 at age 13, then 4 of 7 at 26.5); the plain median over
        // the four rows is (26.5 + 39) / 2. The copies have equal weights, so both their medians are 26.5: the
        // pooled fit runs the copies' search and one more from the plain median.
        assert_eq!(
            bits(super::start_medians(&pooled)),
            bits(((26.5 + 39.) / 2., 26.5))
        );
        assert_eq!(bits(super::start_medians(&copies)), bits((26.5, 26.5)));
        let mut zeros = pooled.to_vec();
        zeros.insert(1, h(13, 230., 1e6, 0.));
        zeros.push(h(0, 0., 1e-3, 0.));
        // Two more on one side, so that a median which counted them would move.
        zeros.push(h(1, 5., 2e6, 0.));
        zeros.push(h(0, 0., 3e6, 0.));
        assert_eq!(
            bits(super::start_medians(&pooled)),
            bits(super::start_medians(&zeros))
        );
        // Equal weights of any size other than one give the plain median as both medians.
        let equal: Vec<History> = pooled
            .iter()
            .map(|p| History { weight: 0.3, ..*p })
            .collect();
        assert_eq!(
            bits(super::start_medians(&equal)),
            bits(((26.5 + 39.) / 2., (26.5 + 39.) / 2.))
        );
        assert_eq!(super::starts(26.5)[1][1], 26.5f64.ln());
    }

    use super::*;
    fn same(a: &Result<Prediction, crate::Error>, b: &Result<Prediction, crate::Error>) -> bool {
        match (a, b) {
            (Ok(a), Ok(b)) => [
                (a.probability_active, b.probability_active),
                (a.expected_if_active, b.expected_if_active),
                (a.expected_purchases, b.expected_purchases),
            ]
            .iter()
            .all(|(x, y)| x.to_bits() == y.to_bits()),
            (Err(a), Err(b)) => a == b,
            _ => false,
        }
    }
    // Every branch of `predict`, through the lanes: invalid and zero horizons, the a=1 limit, a zero series denominator
    // (a + b = 1 with x = 0), a series that overflows, one that needs more than 100000 terms, and ordinary ones.
    #[test]
    fn lanes_equal_predict_bit_for_bit_on_every_branch() {
        let parameters = [
            Parameters {
                r: 0.243,
                alpha: 4.414,
                a: 0.793,
                b: 2.426,
            },
            Parameters {
                r: 0.243,
                alpha: 4.414,
                a: 1.,
                b: 2.426,
            },
            Parameters {
                r: 1.1,
                alpha: 5.25,
                a: 1. - 1e-12,
                b: 2.8,
            },
            Parameters {
                r: 1.1,
                alpha: 5.25,
                a: 1. + 1e-12,
                b: 2.8,
            },
            Parameters {
                r: 1.1,
                alpha: 5.25,
                a: 1. - NEAR_ONE,
                b: 2.8,
            },
            Parameters {
                r: 1.1,
                alpha: 5.25,
                a: 1. + NEAR_ONE,
                b: 2.8,
            },
            Parameters {
                r: 0.5,
                alpha: 2.,
                a: 0.25,
                b: 0.75,
            },
            Parameters {
                r: 0.1,
                alpha: 1.,
                a: 200.,
                b: 200.,
            },
            Parameters {
                r: 3.,
                alpha: 0.01,
                a: 0.02,
                b: 0.03,
            },
            // large r: the rounding guard passes at short horizons and hands over to the direct series at long ones
            Parameters {
                r: 200.,
                alpha: 200.,
                a: 0.8,
                b: 2.5,
            },
            Parameters {
                r: 2000.,
                alpha: 20.,
                a: 3.,
                b: 0.4,
            },
        ];
        let horizons = [
            0.,
            1e-300,
            1e-3,
            1.,
            52.,
            1e4,
            1e6,
            1e9,
            f64::INFINITY,
            f64::NAN,
            -1.,
            -0.,
            f64::MIN_POSITIVE,
            4.35,
        ];
        let mut kinds = std::collections::BTreeSet::new();
        for p in parameters {
            for (x, tx, t) in [(0, 0., 39.), (2, 24.5, 43.125), (9, 1., 2.)] {
                let h = History {
                    repeat_purchases: x,
                    last_repeat_age: tx,
                    observed_age: t,
                    weight: 1.,
                };
                let mut predictor = Predictor::new(p, h).unwrap();
                for chunk in horizons.chunks(LANES) {
                    let mut lanes = [0.; LANES];
                    lanes[..chunk.len()].copy_from_slice(chunk);
                    let mut out: [Result<Prediction, crate::Error>; LANES] =
                        std::array::from_fn(|_| Err(crate::Error::invalid("untouched")));
                    predictor.predict_lanes(&lanes, chunk.len(), &mut out);
                    for (l, &horizon) in chunk.iter().enumerate() {
                        let expected = predict(p, h, horizon);
                        assert!(
                            same(&out[l], &expected),
                            "{p:?} {h:?} {horizon}: {:?} vs {expected:?}",
                            out[l]
                        );
                        kinds.insert(match &expected {
                            Ok(_) => "ok".to_string(),
                            Err(e) => e.to_string(),
                        });
                    }
                    // lanes past the count are left as they were
                    assert!(
                        out[chunk.len()..]
                            .iter()
                            .all(|o| matches!(o, Err(e) if e.to_string() == "untouched"))
                    );
                }
            }
        }
        // every refusal of `predict` was met, so each was compared
        for kind in [
            "ok",
            "future horizon must be finite and nonnegative",
            "unstable BG/NBD near-one series or numerical range",
            "unstable BG/NBD hypergeometric series",
        ] {
            assert!(
                kinds
                    .iter()
                    .any(|k| k.ends_with(kind.split(": ").last().unwrap())),
                "{kind} not met: {kinds:?}"
            );
        }
    }
    // The 100000-term cap of the Euler series, pinned: at 168000 weeks it converges after 99856 terms, at 169000 it
    // would need more than 100000 and stops. The direct series then answers 169000 within its own 100000 terms, and
    // refuses a million weeks. `predict` and the lanes agree on all three.
    #[test]
    fn the_series_cap_is_exactly_100000_terms() {
        let p = Parameters {
            r: 0.243,
            alpha: 4.414,
            a: 2.3,
            b: 2.426,
        };
        let h = History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 39.,
            weight: 1.,
        };
        let euler = |horizon: f64| {
            hypergeometric(
                p.a + p.b - p.r - 1.,
                p.a - 1.,
                p.a + p.b - 1.,
                horizon / (p.alpha + h.observed_age + horizon),
            )
        };
        assert!(euler(168000.).is_some() && euler(169000.).is_none());
        let mut predictor = Predictor::new(p, h).unwrap();
        let mut lanes = [0.; LANES];
        lanes[..3].copy_from_slice(&[168000., 169000., 1e6]);
        let mut out: [Result<Prediction, crate::Error>; LANES] =
            std::array::from_fn(|_| Err(crate::Error::invalid("untouched")));
        predictor.predict_lanes(&lanes, 3, &mut out);
        assert!(out[0].is_ok() && out[1].is_ok() && out[2].is_err());
        for (l, horizon) in [168000., 169000., 1e6].into_iter().enumerate() {
            assert!(same(&out[l], &predict(p, h, horizon)));
        }
        // The two answers lie either side of the handover. The forecast still rises by 0.00079 per 1000 weeks here:
        // 7.870977463e-4 in the key of tests/fixtures/bgnbd_large_r (case long_series, the same inputs).
        let (short, long) = (
            out[0].as_ref().unwrap().expected_if_active,
            out[1].as_ref().unwrap().expected_if_active,
        );
        assert!(
            (7.85e-4..7.9e-4).contains(&(long - short)),
            "{short} {long}"
        );
    }
    // Where the rounding guard passes, the forecast is the candidate expression, bit for bit. The inputs come from a
    // fixed linear congruential sequence over wide parameter ranges, so both sides of the guard are met.
    #[test]
    fn guard_keeps_the_old_arithmetic_bit_for_bit() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut between = |low: f64, high: f64| (low.ln() + uniform() * (high / low).ln()).exp();
        let (mut kept, mut handed_over, mut answered, mut refused) = (0, 0, 0, 0);
        for i in 0..20000 {
            let wide = i % 2 == 0;
            let p = if wide {
                Parameters {
                    r: between(1e-2, 1e4),
                    alpha: between(1e-2, 1e4),
                    a: between(0.05, 50.),
                    b: between(0.05, 100.),
                }
            } else {
                Parameters {
                    r: between(0.05, 10.),
                    alpha: between(0.5, 100.),
                    a: between(0.1, 10.),
                    b: between(0.2, 20.),
                }
            };
            let x = [0, 0, 1, 2, 5, 20, 100, 1000][i % 8];
            let t = between(1., 500.);
            let h = History {
                repeat_purchases: x,
                last_repeat_age: if x == 0 { 0. } else { t / 2. },
                observed_age: t,
                weight: 1.,
            };
            let horizon = if wide {
                between(1e-2, 1e4)
            } else {
                between(1., 520.)
            };
            if near_one(p) {
                continue;
            }
            let z = horizon / (p.alpha + h.observed_age + horizon);
            let c = p.a + p.b + f64::from(x) - 1.;
            let weight = (1. - z).powf(p.a - 1.);
            let passes =
                hypergeometric(p.a + p.b - p.r - 1., p.a - 1., c, z).filter(|(hyper, rounding)| {
                    weight * rounding <= SERIES_TOLERANCE * (weight * hyper).abs().max(1.)
                });
            let got = predict(p, h, horizon);
            match passes {
                Some(_) if DISPROVED.contains(&i) => {
                    // Only the bit-for-bit assertion is exempted; a wide zero-repeat input must still answer.
                    kept += 1;
                    assert!(!wide || i % 8 != 0 || got.is_ok(), "{p:?} {h:?}");
                }
                Some((hyper, _)) => {
                    kept += 1;
                    let old = c / (p.a - 1.) * (1. - weight * hyper);
                    match got {
                        Ok(got) => assert_eq!(
                            got.expected_if_active.to_bits(),
                            old.max(0.).to_bits(),
                            "{p:?} {h:?}"
                        ),
                        Err(_) => {
                            assert!(
                                !old.is_finite()
                                    || predict(p, h, 0.).unwrap().probability_active * old < -1e-8
                            )
                        }
                    }
                    assert!(!wide || i % 8 != 0 || got.is_ok() || !old.is_finite());
                }
                None => {
                    handed_over += 1;
                    if got.is_ok() {
                        answered += 1;
                    } else {
                        refused += 1;
                    }
                    // every ordinary input stays on the old arithmetic
                    assert!(wide, "{p:?} {h:?} {horizon}");
                }
            }
        }
        assert!(
            kept > 15000 && answered > 500 && refused > 50,
            "{kept} {handed_over} {answered} {refused}"
        );
    }
    // The lanes compute the same sum and the same rounding bound as the scalar series, so both take the same side of
    // the guard.
    #[test]
    fn lanes_series_returns_the_scalar_sum_and_bound() {
        for p in [
            Parameters {
                r: 200.,
                alpha: 200.,
                a: 0.8,
                b: 2.5,
            },
            Parameters {
                r: 0.243,
                alpha: 4.414,
                a: 0.793,
                b: 2.426,
            },
            Parameters {
                r: 30.,
                alpha: 3.,
                a: 2.5,
                b: 0.7,
            },
        ] {
            let h = History {
                repeat_purchases: 2,
                last_repeat_age: 20.,
                observed_age: 52.,
                weight: 1.,
            };
            let mut predictor = Predictor::new(p, h).unwrap();
            let z: [f64; LANES] =
                std::array::from_fn(|l| [1e-6, 0.01, 0.1, 0.3, 0.5, 0.8, 0.99, 0.9999][l]);
            let lanes = predictor.series(&z, [true; LANES]);
            let mut met = 0;
            for l in 0..LANES {
                let scalar = hypergeometric(p.a + p.b - p.r - 1., p.a - 1., p.a + p.b + 1., z[l]);
                assert_eq!(
                    lanes[l].map(|(s, b)| (s.to_bits(), b.to_bits())),
                    scalar.map(|(s, b)| (s.to_bits(), b.to_bits()))
                );
                met += usize::from(scalar.is_some());
            }
            assert!(met >= 6);
        }
    }
    // The guard's threshold, pinned from both sides with room for neither a doubled nor a halved rounding constant:
    // at horizon 26.5 the bound is 0.85 of the tolerance and the old expression answers, at 27.25 it is 1.25 of the
    // tolerance and the direct series answers.
    #[test]
    fn guard_threshold_is_pinned_from_both_sides() {
        let p = Parameters {
            r: 200.,
            alpha: 200.,
            a: 0.8,
            b: 2.5,
        };
        let h = History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 52.,
            weight: 1.,
        };
        let old = |horizon: f64| {
            let z = horizon / (p.alpha + h.observed_age + horizon);
            let c = p.a + p.b - 1.;
            let (hyper, _) = hypergeometric(p.a + p.b - p.r - 1., p.a - 1., c, z).unwrap();
            c / (p.a - 1.) * (1. - (1. - z).powf(p.a - 1.) * hyper)
        };
        let kept = predict(p, h, 26.5).unwrap().expected_if_active;
        assert_eq!(kept.to_bits(), old(26.5).to_bits());
        let direct = predict(p, h, 27.25).unwrap().expected_if_active;
        assert_ne!(direct.to_bits(), old(27.25).to_bits());
        // The cancelling series is still right to about 1e-9 here, so the two routes agree that far.
        assert!((direct - old(27.25)).abs() < 1e-7 * direct && kept < direct);
    }
    // The direct series stops at 100000 terms: 184000 weeks needs 99123 and answers, 188000 needs more and refuses.
    #[test]
    fn the_direct_series_cap_is_exactly_100000_terms() {
        let p = Parameters {
            r: 0.243,
            alpha: 4.414,
            a: 2.3,
            b: 2.426,
        };
        let h = History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 39.,
            weight: 1.,
        };
        assert!(
            hypergeometric(
                p.a + p.b - p.r - 1.,
                p.a - 1.,
                p.a + p.b - 1.,
                184000. / (p.alpha + h.observed_age + 184000.)
            )
            .is_none()
        );
        assert!(predict(p, h, 184000.).is_ok());
        assert!(predict(p, h, 188000.).is_err());
    }
    // With x = 0 and a tiny a+b, c is close to -1. The direct series keeps a+b exact in its denominators. Expected
    // values: eq. 10 with mpmath hyp2f1 at 60 and 90 digits, the same binary64 at both.
    #[test]
    fn tiny_dropout_shapes_keep_their_precision_in_the_direct_series() {
        let h = History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 52.,
            weight: 1.,
        };
        for (r, horizon, expected) in [
            (200., 104., 41.769841269678466),
            (20., 1040., 144.9444444436861),
            (2000., 13., 6.8352810158596515),
        ] {
            let p = Parameters {
                r,
                alpha: r,
                a: 1e-12,
                b: 1e-12,
            };
            let got = predict(p, h, horizon).unwrap().expected_if_active;
            assert!(
                (got - expected).abs() <= 1e-11 * expected,
                "r={r} h={horizon}: {got} vs {expected}"
            );
        }
    }
    #[test]
    fn direct_series_closed_form_rescaling_and_refusals() {
        assert_eq!(RESCALE, 2f64.powi(600));
        // 2F1(a, b; b; z) = (1-z)^-a. At a=3000 and z=1/2 the sum is 2^3000, so the terms are rescaled five times.
        let weight = |extra: f64| -3000. * std::f64::consts::LN_2 + extra;
        let half = direct_bracket(3000., 1.5, 2.5, 0.5, weight(-std::f64::consts::LN_2)).unwrap();
        assert!((half - 0.5).abs() <= 1e-11, "{half}");
        let negative =
            direct_bracket(3000., 1.5, 2.5, 0.5, weight(std::f64::consts::LN_2)).unwrap();
        assert!((negative + 1.).abs() <= 1e-11, "{negative}");
        // 1 - w*2F1 cancels to 1e-12 of its operands: the rounding bound cannot certify it.
        assert!(direct_bracket(3000., 1.5, 2.5, 0.5, weight(-1e-12)).is_none());
        // 2F1 = 0.95^-40000 has a short series and a large exponent, so the exponent carries most of the rounding
        // bound. The sum alone would certify a bracket of 0.0075. With the exponent, 0.02 passes and 0.0075 does not.
        let scaled = |target: f64| 40000. * (-0.05_f64).ln_1p() + f64::ln(target);
        assert!(direct_bracket(40000., 1.5, 2.5, 0.05, scaled(0.9925)).is_none());
        let near = direct_bracket(40000., 1.5, 2.5, 0.05, scaled(0.98)).unwrap();
        assert!((near - 0.02).abs() <= 2e-11, "{near}");
        // 2F1(1, 1; 2; z) = -ln(1-z)/z, without rescaling.
        let log = direct_bracket(1., 1., 3., 0.75, 0.5_f64.ln()).unwrap();
        assert!(
            (log - (1. - 0.5 * 4f64.ln() / 0.75)).abs() <= 1e-14,
            "{log}"
        );
        // the pole at c=0, a series longer than the limit, and a weight that overflows
        assert!(direct_bracket(2., 1., 1., 0.5, 0.).is_none());
        assert!(direct_bracket(2., 1., 3., 1. - 1e-6, -20.).is_none());
        assert!(direct_bracket(2., 1., 3., 0.5, 800.).is_none());
        // A negative c: the first term is negative and the rest follow it. Euler's transformation gives a closed form
        // when c-a = -1: 2F1(1/2, b; -1/2; z) = (1-z)^(-1-b) * (1 - (c-b)*z/c), here with b = 0.2 and z = 1/4.
        let closed = 0.75_f64.powf(-1.2) * (1. - 1.4 * 0.25);
        let got = direct_bracket(0.5, 0.2, 0.5, 0.25, 0.9_f64.ln()).unwrap();
        assert!((got - (1. - 0.9 * closed)).abs() <= 1e-14, "{got}");
    }
    #[test]
    fn near_one_boundary_and_ordinary_arithmetic() {
        let h = History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 3.,
            weight: 1.,
        };
        for sign in [-1., 1.] {
            for distance in [NEAR_ONE - 1e-8, NEAR_ONE, NEAR_ONE + 1e-8] {
                let a = 1. + sign * distance;
                // With r=a, b=1 and x=0, A=0 and the transformed hypergeometric is exactly one.
                let p = Parameters {
                    r: a,
                    alpha: 2.,
                    a,
                    b: 1.,
                };
                for horizon in [0.5, 5., 26., 1000.] {
                    let z = horizon / (p.alpha + h.observed_age + horizon);
                    let q = a - 1.;
                    let exact = -a * (q * (-z).ln_1p()).exp_m1() / q;
                    let got = predict(p, h, horizon).unwrap();
                    assert!((got.expected_if_active - exact).abs() <= 1e-12 * exact);
                    if distance > NEAR_ONE {
                        let old = (a + p.b - 1.) / q * (1. - (1. - z).powf(q));
                        assert_eq!(got.expected_if_active.to_bits(), old.to_bits());
                    }
                }
            }
        }
        for a in [0.793, 1.1557658060173543, 2.3] {
            let p = Parameters {
                r: 1.1,
                alpha: 5.25,
                a,
                b: 2.8,
            };
            for horizon in [0.5, 26., 1000.] {
                let z = horizon / (p.alpha + h.observed_age + horizon);
                let c = p.a + p.b - 1.;
                let hyper = hypergeometric(p.a + p.b - p.r - 1., p.a - 1., c, z)
                    .unwrap()
                    .0;
                let old = c / (p.a - 1.) * (1. - (1. - z).powf(p.a - 1.) * hyper);
                assert_eq!(
                    predict(p, h, horizon).unwrap().expected_if_active.to_bits(),
                    old.to_bits()
                );
            }
        }
    }
    #[test]
    fn near_one_refuses_exhaustion_and_detected_cancellation() {
        let h = History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 3.,
            weight: 1.,
        };
        // The tail remains unresolved at the fixed cap, and z rounds to one in the second case.
        let p = Parameters {
            r: 1.1,
            alpha: 2.,
            a: 1.,
            b: 2.8,
        };
        assert!(predict(p, h, 1e9).is_err());
        assert!(predict(p, h, f64::MAX).is_err());
        assert!(predict(p, h, 1e-320).is_err());
        // r is lost in A=b-r; the two final contributions coincide. Refuse rather than emit zero.
        assert!(predict(Parameters { r: 1e-20, ..p }, h, 26.).is_err());
        // Preserve the pre-existing pole refusal, rather than broadening exceptional c=0 cases.
        assert!(
            predict(
                Parameters {
                    a: 1. - NEAR_ONE,
                    b: NEAR_ONE,
                    ..p
                },
                h,
                26.
            )
            .is_err()
        );
    }
    // At horizon 168253.64836285549 the Euler series converges at its 100,000th term, the last one the cap allows.
    // The lanes must reach that coefficient too.
    #[test]
    fn the_lanes_reach_the_last_term_the_cap_allows() {
        let p = Parameters {
            r: 0.243,
            alpha: 4.414,
            a: 2.3,
            b: 2.426,
        };
        let h = History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 39.,
            weight: 1.,
        };
        let z = |horizon: f64| horizon / (p.alpha + h.observed_age + horizon);
        let series =
            |horizon: f64| euler_sum(p.a + p.b - p.r - 1., p.a - 1., p.a + p.b - 1., z(horizon));
        let last = 168253.64836285549;
        assert_eq!(series(last).map(|s| s.index), Some(100_000.));
        assert!(series(last.next_up()).is_none());
        let mut predictor = Predictor::new(p, h).unwrap();
        let mut lanes = [0.; LANES];
        lanes[0] = last;
        let mut out = [Err(crate::Error::invalid("untouched")); LANES];
        predictor.predict_lanes(&lanes, 1, &mut out);
        assert!(same(&out[0], &predict(p, h, last)));
        let z = [z(last); LANES];
        let lane = predictor.series(&z, [true; LANES]);
        assert_eq!(
            lane[0].map(|(s, _)| s.to_bits()),
            series(last).map(|s| s.sum.to_bits())
        );
    }
    // The cached sums of the formation errors equal the sums formed on the fly, for every count of ratios.
    #[test]
    fn cached_formation_sums_equal_the_sums_formed_on_the_fly() {
        for (r, a, b, x) in [
            (0.243, 0.793, 2.426, 0),
            (200., 0.8, 2.5, 3),
            (0.05, 30., 900., 0),
            (1e3, 3., 0.4, 2),
        ] {
            let p = Parameters { r, alpha: 5., a, b };
            let h = History {
                repeat_purchases: x,
                last_repeat_age: if x == 0 { 0. } else { 3. },
                observed_age: 30.,
                weight: 1.,
            };
            for shape in [Shape::Euler, Shape::Direct] {
                let (mut cached, mut plain) = (
                    Formation::new(p, h, shape, true),
                    Formation::new(p, h, shape, false),
                );
                for n in (0..400).chain([1000, 5000, 100_000]) {
                    assert_eq!(
                        cached.total(n).to_bits(),
                        plain.total(n).to_bits(),
                        "{p:?} {n}"
                    );
                    assert_eq!(
                        cached.explicit(n).to_bits(),
                        plain.explicit(n).to_bits(),
                        "{p:?} {n}"
                    );
                }
            }
        }
    }
    // A factor's formation error is charged only while e/|X+j| is at most 1/100.
    #[test]
    fn factor_errors_need_a_ratio_of_at_most_one_hundredth() {
        let e = |rho: f64| rho * (1. - UNIT_LOG) / (1. + rho);
        assert!(factor_error(1., e(0.0099)).is_finite());
        assert_eq!(factor_error(1., e(0.0101)), f64::INFINITY);
        assert_eq!(factor_error(-1., e(0.0101)), f64::INFINITY);
        assert!(factor_error(-1., e(0.0099)).is_finite());
        assert_eq!(factor_error(0., 0.), f64::INFINITY);
    }
    // `euler_rho` takes z as the ratio bound only where the linear test (C+1-A-B) j + C - AB >= 0 holds from the
    // stopping index on. Here A = 3, B = 29, C = 32, so the test is j - 55 >= 0, and the series stops at m = 46: the
    // ratios from 46 to 54 exceed z, and the bound must cover them. The key is equation 10 at 110 and 140 digits, in
    // its direct and its Euler-transformed form, which agree to every digit kept.
    #[test]
    fn the_euler_ratio_bound_covers_the_ratios_before_the_linear_test_holds() {
        let p = Parameters {
            r: 27.,
            alpha: 5.,
            a: 30.,
            b: 1.,
        };
        let h = History {
            repeat_purchases: 2,
            last_repeat_age: 10.,
            observed_age: 20.,
            weight: 1.,
        };
        let horizon = 20.;
        let z = horizon / (p.alpha + h.observed_age + horizon);
        let (a, b, c) = (p.a + p.b - p.r - 1., p.a - 1., p.a + p.b + 2. - 1.);
        let s = euler_sum(a, b, c, z).unwrap();
        assert_eq!(s.index, 46.);
        assert!(
            (c + 1. - a - b) * s.index + c - a * b < 0. && (c + 1. - a - b) * 55. + c - a * b >= 0.
        );
        let frame = euler_frame(p, h, horizon).unwrap();
        let rho = euler_rho(p, h, frame.z, s.index).unwrap();
        for j in 46..4000 {
            let j = f64::from(j);
            let ratio = frame.z.hi * (a + j) * (b + j) / ((c + j) * (j + 1.));
            assert!(ratio <= rho * (1. + 1e-12), "{j}: {ratio} > {rho}");
        }
        let mut shared = Shared::new(p, h, false);
        let out = quick_euler(p, h, horizon, &s, shared.euler.total(s.index as usize)).unwrap();
        let key = 1.103_448_069_338_087;
        assert!(out.lo <= key && key <= out.hi, "{out:?}");
    }
    #[test]
    fn direct_term_cap_skips_impossible_corner_retries_and_never_clips_certifying_terms() {
        // Corner fit (ln a < -9, ln b > 13): the direct bracket is tiny (~1e-8..1e-5), so direct_evaluation
        // cannot certify at month 1..600 and direct_term_cap returns 0 or a small cap while matching uncapped
        // direct_of identically.
        let corner = Parameters {
            r: 1.2838525894071249,
            alpha: 39.16728682077722,
            a: 6.459333634743313e-6,
            b: 8816587.779812155,
        };
        let h = History::new(1, 18.3, 32.0);
        let month = 365.25 / 12. / 7.;
        for m in [1u32, 12, 120, 600, 1200] {
            let horizon = f64::from(m) * month;
            let z = horizon / (corner.alpha + h.observed_age + horizon);
            let out = posterior_until(corner, h, horizon, 0., false, true, |_| false).unwrap();
            let cap = direct_term_cap(corner, h, horizon, out);
            assert!(cap < 100, "month {m}: expected tight cap, got {cap}");
            let uncapped = direct_of(corner, h, horizon, z);
            let capped = direct_of_capped(corner, h, horizon, z, cap);
            assert_eq!(uncapped.is_some(), capped.is_some(), "month {m}");
        }
        // Ordinary interior parameters: direct_evaluation certifies, and direct_term_cap never clips it.
        let ordinary = Parameters {
            r: 0.243,
            alpha: 4.414,
            a: 0.793,
            b: 2.426,
        };
        let h3 = History::new(3, 20., 39.);
        for horizon in [4., 13., 52., 104.] {
            let z = horizon / (ordinary.alpha + h3.observed_age + horizon);
            let pred = predict(ordinary, h3, horizon).unwrap();
            let interval = Enclosure {
                lo: pred.expected_if_active * (1. - 1e-10),
                hi: pred.expected_if_active * (1. + 1e-10),
            };
            let cap = direct_term_cap(ordinary, h3, horizon, interval);
            let uncapped = direct_of(ordinary, h3, horizon, z).unwrap();
            let capped = direct_of_capped(ordinary, h3, horizon, z, cap).unwrap();
            assert_eq!(uncapped.bracket.to_bits(), capped.bracket.to_bits());
        }
    }
    #[test]
    fn posterior_early_exit_matches_full_loop_on_divergent_and_disproved_cases() {
        // Large u with moderate k causes the alternating posterior series terms to grow and widen `sum` beyond
        // any acceptance width; early exit returns None just as the full 256-term loop does.
        let p = Parameters {
            r: 5.0,
            alpha: 2.0,
            a: 0.8,
            b: 1.5,
        };
        let h = History::new(10, 1.0, 2.0);
        let target = 1.0;
        assert!(
            posterior_until(p, h, 5000.0, target, false, true, |out| {
                out.qualifies(target, SERIES_TOLERANCE)
            })
            .is_none()
        );
        // Zero-repeat corner history with disproves = false stops as soon as `out` proves the wrong target false.
        let corner = Parameters {
            r: 1.25,
            alpha: 35.0,
            a: (-10.5_f64).exp(),
            b: (14.0_f64).exp(),
        };
        let h0 = History::new(0, 0.0, 32.0);
        let wrong_target = 100.0;
        assert!(
            posterior_until(corner, h0, 52.0, wrong_target, false, false, |out| {
                out.qualifies(wrong_target, SERIES_TOLERANCE)
            })
            .is_none()
        );
    }
    #[test]
    fn shared_quick_base_matches_uncached_one_pass_bits() {
        let p = Parameters {
            r: 0.243,
            alpha: 4.414,
            a: 0.793,
            b: 2.426,
        };
        let h = History::new(3, 20., 39.);
        let mut cached_shared = Shared::new(p, h, true);
        let base = QuickBase::new(p, h);
        for horizon in [1., 4., 13., 52., 260., 1040.] {
            let z = horizon / (p.alpha + h.observed_age + horizon);
            let s = euler_sum(p.a + p.b - p.r - 1., p.a - 1., p.a + p.b + 3. - 1., z).unwrap();
            let mut fresh_shared = Shared::new(p, h, false);
            let a = quick_euler_with(
                &base,
                p,
                horizon,
                &s,
                cached_shared.euler.total(s.index as usize),
            )
            .unwrap();
            let b = quick_euler(
                p,
                h,
                horizon,
                &s,
                fresh_shared.euler.total(s.index as usize),
            )
            .unwrap();
            assert_eq!(a.lo.to_bits(), b.lo.to_bits());
            assert_eq!(a.hi.to_bits(), b.hi.to_bits());
        }
    }
}

mod limit_forecast;
mod limits;
mod screen;

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgnbd_covariance_checks.rs"]
mod covariance_checks;
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgnbd_key_checks.rs"]
mod key_checks;
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgnbd_limit_forecast_checks.rs"]
mod limit_forecast_checks;
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgnbd_midpoint_checks.rs"]
mod midpoint_checks;
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/platform_bits.rs"]
mod platform_bits;
#[cfg(test)]
mod spread_tests {
    use super::*;
    use crate::{Bound, FitStatus};
    fn fit_with_r(r: f64) -> Fit {
        Fit {
            parameters: Parameters {
                r,
                alpha: 7.5,
                a: 1.4,
                b: 3.2,
            },
            log_likelihood: -1.,
            status: FitStatus::InteriorMaximum,
            diagnostics: Diagnostics {
                bounds: [Bound::Interior; 4],
                evaluations: 0,
            },
            log_covariance: None,
            limit_model: None,
            search_log_likelihood: -1.,
        }
    }
    #[test]
    fn the_spread_flag_starts_at_e_to_the_twelve() {
        // The nearest binary64 number to e^12 is below e^12 (by about 5.3e-12), and the next one above it.
        let above = f64::from_bits(E12_BELOW.to_bits() + 1);
        assert_eq!(above, E12_BELOW.next_up());
        assert!(!spread_not_identified(E12_BELOW));
        assert!(spread_not_identified(above));
        assert!(!fit_with_r(E12_BELOW).purchase_rate_spread_not_identified());
        assert!(fit_with_r(above).purchase_rate_spread_not_identified());
        assert!(!fit_with_r(1e5).purchase_rate_spread_not_identified());
        assert!(fit_with_r(f64::MAX).purchase_rate_spread_not_identified());
        // Its exact value: 162754.7914190039155073463916778564453125.
        assert_eq!(E12_BELOW.to_bits(), 0x4103_de16_54d3_7c9a);
    }
}

#[cfg(test)]
mod checked_tests {
    use super::*;
    use crate::{Bound, ErrorKind, FitStatus, StallReason};
    #[test]
    fn every_unqualified_status_refuses_the_checked_forecast() {
        let p = Parameters {
            r: 0.8,
            alpha: 7.5,
            a: 1.4,
            b: 3.2,
        };
        let h = History::new(3, 8., 12.);
        let fit = |status, log_likelihood| Fit {
            parameters: p,
            log_likelihood,
            status,
            diagnostics: Diagnostics {
                bounds: [Bound::Interior; 4],
                evaluations: 0,
            },
            log_covariance: None,
            limit_model: None,
            search_log_likelihood: log_likelihood,
        };
        for status in [
            FitStatus::BoxLimited,
            FitStatus::NotIdentified,
            FitStatus::Stalled(StallReason::SolverExhausted),
            FitStatus::Stalled(StallReason::Nonstationary),
            FitStatus::Stalled(StallReason::UnstableScore),
        ] {
            let e = fit(status, -1.).predict(h, 2.).unwrap_err();
            assert_eq!(
                (e.kind(), e.fit_status()),
                (ErrorKind::FitNotQualified, Some(status))
            );
        }
        for ll in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                fit(FitStatus::InteriorMaximum, ll)
                    .predict(h, 2.)
                    .unwrap_err()
                    .kind(),
                ErrorKind::FitNotQualified
            );
        }
        let ok = fit(FitStatus::InteriorMaximum, -1.).predict(h, 2.).unwrap();
        assert_eq!(
            ok.prediction.expected_purchases.to_bits(),
            predict(p, h, 2.).unwrap().expected_purchases.to_bits()
        );
        assert_eq!(ok.warning, None);
    }
}
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgnbd_second_search_checks.rs"]
mod second_search_checks;
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgnbd_status_checks.rs"]
mod status_checks;
