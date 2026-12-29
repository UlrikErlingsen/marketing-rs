//! Shifted beta-geometric retention for one observed acquisition cohort.
//!
//! Supply nonincreasing survivor counts at equal renewal intervals, beginning
//! with the original cohort size. Do not add later acquisitions. These must be
//! actual renewals/cancellations, not a curve inferred from irregular purchases.
//! Each customer has a constant churn probability with beta heterogeneity.
//! Aggregate retention rises through selection, not improving individual loyalty.
//! Reactivation and changing renewal opportunities are outside the model.
//!
//! Three counts (periods 0, 1 and 2) are the minimum accepted input, not a
//! guarantee of a reliable fit. Small cohorts or limited follow-up may not
//! identify parameters and can qualify before forecasts stabilize; check held-out
//! periods before relying on extrapolation. Read the
//! fit's status ([`Fit::status`], "The status of a fit" below) before
//! extrapolation. Extreme parameter magnitudes are not qualified. Overflowing
//! parameter sums and nonfinite calculated values are refused. Lifetime
//! includes the initial period and is unbounded when alpha <= 1; that answer
//! is `None`. A fit whose status is [`FitStatus::InteriorMaximum`] carries the
//! covariance of its log parameters ([`Fit::log_covariance`]); under every other
//! status it is `None`. This module forms no confidence intervals from it.
//!
//! Renewal indices are added to the shapes in a form that keeps a tiny `beta`
//! or `alpha + beta`. A survival or retention value is refused when it is zero
//! or a subnormal number that cannot be resolved within a relative error of
//! 2e-12. This tests the resolution of the result, without bounding every
//! rounding error in the calculation. The beta-function formula takes constant
//! time from period 129 for [`survival`] and 130 for [`duration_probability`],
//! which evaluates survival one period earlier. The likelihood uses a compensated sum of
//! `log1p` losses, and it refuses when that sum cannot be resolved within 2e-14.
//! Likelihood and fit refuse a cohort with more than 10,000 observed periods,
//! the fit before any optimization.
//!
//! Source: Peter S. Fader and Bruce G. S. Hardie (2007), How to Project Customer
//! Retention, *Journal of Interactive Marketing* 21(1), 76–90.
//! <https://doi.org/10.1002/dir.20074>. Cited for the sBG model applied to
//! customer retention; it was read in the authors' working paper of May 2006. The formulas are checked
//! against Fader and Hardie (2010), named below, equations (1) and (2) on page 87.
//! Fader, Hardie, Liu, Davin and Steenburgh (2018, not opened), "'How to Project
//! Customer Retention' Revisited: The Role of Duration Dependence", *Journal of
//! Interactive Marketing* 43, 1–16, <https://doi.org/10.1016/j.intmar.2018.01.002>,
//! is cited as further reading only.
//!
//! The shapes `alpha = 0.704, beta = 1.182` in the examples of this module
//! are the estimates for the Regular segment, first reported in Fader and Hardie
//! (2007), the source above (p. 9 of the May 2006 working paper, page 11 of the
//! PDF file).
//!
//! Symbols: Fader and Hardie (2010), "Customer-Base Valuation in a Contractual
//! Setting: The Perils of Ignoring Heterogeneity", *Marketing Science* 29(1),
//! 85–93, write one customer's churn probability as `theta`; this crate's
//! [`Geometric`] calls the constant churn probability `p`. `alpha`, `beta`, the
//! discount rate `d` and the renewal period `n` keep their names.
//!
//! ```
//! use marketing::sbg::{self, Parameters};
//! let p = Parameters { alpha: 1.5, beta: 4.5 };
//! assert!((sbg::survival(p, 2)? - 0.5892857142857143).abs() < 1e-12);
//! assert_eq!(sbg::expected_lifetime(p)?, Some(10.0));
//! # Ok::<(), marketing::Error>(())
//! ```
//!
//! # The status of a fit
//!
//! [`Fit::status`] says what [`fit`] returns, as a [`FitStatus`]. The search is
//! that of version 0.2.2: four starts, the box `(-12, 12)` in `ln alpha` and
//! `ln beta`, and its stopping rule, a simplex whose points lie within `1e-6`
//! of its best point in each log parameter and whose mean costs differ by less
//! than `1e-10 (1 + |c|)`, for the best mean cost `c` (minus the mean log
//! likelihood). Its point is returned as it is. Write `s_0, ..., s_n` for the
//! counts, `d_t = s_(t-1) - s_t`, `D = s_0 - s_n` for everyone who left,
//! `X = s_0 + ... + s_(n-1)` for the customer periods at risk, and
//! `m(t) = 1e-10 (s_0 + |t|)` for the search's stopping tolerance on the scale
//! of a total log likelihood `t`. A period `t` has anyone at risk when
//! `s_(t-1) > 0`. The status is decided in this order.
//!
//! 1. The exact rules, from the counts alone, in integer arithmetic (derived
//!    here; `tools/reference/sbg_limit_models/DERIVATION.md` in the crate's
//!    repository gives every step, and its answer key checks each rule):
//!    - nobody leaves (`D = 0`): [`FitStatus::AtModelLimit`] with
//!      [`ModelLimit::NoDropout`], keeping [`LimitModel::Never`];
//!    - everyone leaves in the first period (`s_1 = 0`):
//!      [`ModelLimit::ImmediateDropout`], keeping [`LimitModel::Immediate`];
//!    - nobody leaves after the first period (`s_1 = s_n`):
//!      [`ModelLimit::PolarizedDropout`], keeping [`LimitModel::Polarized`]
//!      with the share `d_1 / s_0`;
//!    - for every `k = 1, ..., n - 1` the share of the customer periods at risk
//!      in periods `1..k` that ended in a departure is at most the share over
//!      all periods, `(s_0 - s_k) / (s_0 + ... + s_(k-1)) <= D / X`:
//!      [`ModelLimit::CommonDropout`], keeping [`LimitModel::Common`] with
//!      `p = D / X`;
//!    - exactly two periods with anyone at risk: the likelihood has one
//!      maximum, at finite shapes `alpha = d_1 d_2 / Delta` and
//!      `beta = s_1 d_2 / Delta` with `Delta = d_1 s_1 - d_2 s_0` (the rules
//!      above have taken every such cohort whose highest value is a limit
//!      model). When `ln alpha` and `ln beta` lie strictly inside the box, the
//!      status is [`FitStatus::InteriorMaximum`] when the search met its
//!      stopping rule and its total lies within `m(t*)` of the maximum's total
//!      `t*`, and step 3 decides otherwise. The box is strict here and
//!      the wall margin of step 3 does not apply: a maximum at `ln alpha`
//!      between `12 - 1e-4` and `12` is inside the box, and the fit can be an
//!      interior maximum at a point that the wall test would count as on a
//!      wall. When they do not lie inside the box,
//!      [`FitStatus::BoxLimited`]: the search cannot reach the maximum;
//!    - the likelihood rises from common churn into the beta laws (the
//!      one-sided derivative along the path into common churn is positive): a
//!      maximum at finite shapes exists and is higher than every limit model;
//!      step 3 decides.
//!
//!    A limit model that these rules name is the highest value of the
//!    likelihood over every beta law and every limit. The fit keeps it without
//!    comparing totals: where the search ran toward that limit, its total can
//!    fall short of the limit model's or differ from it only in the last bits, in
//!    either direction, and an interior maximum can be higher than common churn by less than the
//!    rounding of the totals (the cohort `[1000000000, 500000000, 250000001]`
//!    has its maximum at `alpha = beta = 124999999.5`, outside the box, and is
//!    [`FitStatus::BoxLimited`]; there a comparison of totals in binary64
//!    could not separate the two).
//! 2. Where the rules do not decide (three or more periods with anyone at risk,
//!    the condition on the shares fails, the derivative into common churn is
//!    not positive, and someone leaves after the first period): each limit
//!    model that gives the cohort a positive likelihood is fitted in closed
//!    form, and the one with the highest total is kept when that total is
//!    strictly higher than the search's total; on equal totals the model with
//!    fewer parameters, and then the earlier in the order no churn, common,
//!    polarized, churn at once. A model nested in the kept one (no churn and
//!    churn at once are the common or polarized law with the probability or
//!    share at 0 or 1) whose total lies at most `m(t)` below the kept total
//!    `t`, and strictly above the search's total, is kept in its place: the tie
//!    rule of the BG/NBD fit at the search's stopping tolerance. On these
//!    cohorts only common churn gives a positive likelihood, so only it can be
//!    kept. A kept model gives [`FitStatus::AtModelLimit`].
//! 3. The Newton screen and the wall test of the exact score and Hessian in
//!    `(ln alpha, ln beta)` at the search's point, with the tolerance
//!    `1e-10 (1 + |c|)` of the search's stopping rule on the mean cost `c` and
//!    the wall margin `1e-4`: [`FitStatus::InteriorMaximum`] when the search
//!    met its stopping rule and the Newton screen passes (minus the Hessian is
//!    positive definite by the crate's Cholesky solver, the Newton point lies
//!    strictly inside the box, and the predicted gain lies in `[0, tau]`);
//!    otherwise [`FitStatus::BoxLimited`] when the point lies within `1e-4` of
//!    a wall in some log parameter, the likelihood rises out of the box in
//!    each such parameter, and the Newton screen passes on the other;
//!    otherwise [`FitStatus::Stalled`], with [`StallReason::SolverExhausted`]
//!    when the search did not meet its stopping rule,
//!    [`StallReason::UnstableScore`] when a score or Hessian entry is not
//!    finite or the crate's Cholesky solver refuses minus the Hessian as too
//!    ill-conditioned, and [`StallReason::Nonstationary`] when the screen finds
//!    that the point is not a maximum (minus the Hessian is not positive
//!    definite, or the Newton step leaves the box or predicts more gain than
//!    the tolerance). An sBG fit does not report
//!    [`StallReason::NonfiniteObjective`]: a search that finds no finite
//!    likelihood is an error.
//!
//! [`FitStatus::NotIdentified`] needs a cohort with one period at risk, two
//! counts, which the fit refuses; an sBG fit never reports it.
//!
//! What the fit returns under each status. [`Fit::parameters`] are the final
//! search point and [`Fit::search_log_likelihood`] is their total. They are
//! estimates under `InteriorMaximum` only. For an interior fit with two
//! renewals, the last step solves for both shapes directly from the survivor
//! counts. This keeps an exact `alpha = 1` at the lifetime threshold. With more
//! renewals, two Newton steps from the search point show how close `alpha` is
//! to 1. Within `1e-3` the fit takes both shapes from those steps, because the
//! lifetime divides by `alpha - 1`, and within `1e-6` it takes `alpha = 1`, where
//! the lifetime has no bound. An `alpha` further above 1 is that of the search.
//! With a churn of a few tenths of a percent a period it can miss by `1e-4`, and
//! a lifetime of a million periods then by a tenth. Under
//! `AtModelLimit` the estimate is [`Fit::limit_model`], with its own fitted
//! parameter, and [`Fit::log_likelihood`] is its total; [`Fit::parameters`]
//! are where the search stopped, often on the way to that limit. Under the
//! other statuses [`Fit::log_likelihood`] is the search's total and nothing is
//! an estimate. [`Fit::converged`] is `true` exactly when the status is
//! `InteriorMaximum`, and only then can [`Fit::log_covariance`] be present. The
//! checked forecasts ([`Fit::survival`], [`Fit::retention`],
//! [`Fit::expected_lifetime`] and the others) answer only under `InteriorMaximum`,
//! from [`Fit::parameters`], and under `AtModelLimit`, from [`Fit::limit_model`],
//! with a warning that names the limit ("Forecasts at a model limit" below).
//!
//! What the rules do not test. The fit runs no further search. Under the
//! exact rules of two periods with anyone at risk, the status follows from the
//! counts and the search's total. For a qualified interior fit, the last step
//! takes the analytic shapes from the counts. This keeps a lifetime at the
//! divergence threshold (`alpha = 1`) there when the cohort is replicated.
//! With three or more periods at risk, nothing here
//! proves that the likelihood has a single maximum at finite shapes, so an
//! `InteriorMaximum` is a maximum to the search's tolerance that the screen
//! accepts, and a higher point elsewhere is not looked for. On the cohorts
//! that step 2 decides, the likelihood can have two local maxima, one at
//! common churn and a higher one at finite shapes: `[5, 2, 2, 2, 2, 2, 0]`
//! has an interior maximum above common churn by about 0.029 in the total,
//! and so has a monthly cohort of 24 customers with one leaving in the first
//! period and one in the eleventh of 11 periods, by about 0.18. The fit keeps common churn
//! only when its total is strictly higher than the search's; on those cohorts
//! the search reaches the interior maximum, but a search that ended on the way
//! to common churn there would report [`ModelLimit::CommonDropout`] below a
//! higher interior maximum, and nothing here detects it. The crate's Cholesky solver refuses a
//! matrix whose condition number, scaled to a unit diagonal, exceeds `1e10`;
//! minus the Hessian at a maximum with large shapes, where customers differ
//! little in their churn, can exceed it, and the fit is then
//! [`FitStatus::Stalled`] with [`StallReason::UnstableScore`] although its
//! point can be an interior maximum. With two periods at risk the exact rule
//! decides such a cohort without the screen; with three or more the status
//! stays `Stalled`. Where the maximum lies just beyond a wall of the box, the
//! search stops on or near that wall, and where within its tolerance it stops
//! decides the status. On the wall, the wall test needs the likelihood to rise
//! out of the box in the walled parameter; along the wall that score can change
//! sign within the search's tolerance. For the monthly cohort of 48,010
//! customers in the observations below, whose maximum lies beyond the upper
//! wall of `ln beta`, the search stopped on Linux x86-64 at `ln beta = 12` and
//! `ln alpha` about 8.0213869058. There the Newton screen in `ln alpha` passes
//! (it predicts a gain of about 1.6e-15 in the mean, against a tolerance of
//! about 5.0e-10), but the mean score in `ln beta` is about -4.1e-8, pointing
//! into the box, so the wall test fails and the status is
//! [`FitStatus::Stalled`] with [`StallReason::Nonstationary`]; at `ln alpha`
//! 8.021387 on the same wall that score is about +3.2e-8 and the status would
//! be [`FitStatus::BoxLimited`] (recomputed at 50 digits in mpmath). Another
//! platform's maths library can move the stop point between the two. The
//! search can also stop just short of that wall, farther from it than the
//! margin `1e-4`, where minus the Hessian is too ill-conditioned for the
//! solver; the status is then [`FitStatus::Stalled`] with
//! [`StallReason::UnstableScore`]. For `[6373406, 5917132, 5493525, 5100246]`
//! the maximum is at `ln beta` about 12.10, beyond the wall; on Linux x86-64
//! the search stopped about 1.3e-4 short of the wall, at a scaled condition
//! number of about 1.4e11, and version 0.2.2 called that fit converged. Each of
//! these statuses, `BoxLimited` or `Stalled`, makes the checked forecasts
//! refuse.
//!
//! Observations, on Linux x86-64, with the programs of
//! `tools/reference/sbg_fit_status` in the crate's repository, which also
//! check each status at 60 digits: of 3,000 simulated cohorts (10 to 1,000,000
//! customers, 3 to 120 monthly or 3 to 20 yearly periods, falling, flat and
//! two-segment churn), 2,207 are `InteriorMaximum`, 791 `AtModelLimit` and 2
//! `Stalled(Nonstationary)`, each with its maximum beyond the upper wall of
//! `ln beta` (at 12.87 and 13.76); none is `Stalled(UnstableScore)`. Of 1,000
//! cohorts whose customers differ little in their churn (beta laws with
//! concentrations from 100 to 100,000, 10,000 to 1,000,000 customers), 1 is
//! `Stalled(UnstableScore)` at an interior maximum (18,272 customers, 11
//! yearly renewals, a scaled condition number of about 1.2e10) and 1
//! `Stalled(Nonstationary)` with its maximum beyond that wall. On both samples
//! every `InteriorMaximum` passes the screen at 60 digits, and Newton's method
//! from its point reaches a maximum inside the box.
//!
//! # Forecasts at a model limit
//!
//! Every checked forecast of a [`Fit`] ([`Fit::survival`], [`Fit::retention`],
//! [`Fit::expected_lifetime`], [`Fit::duration_probability`],
//! [`Fit::discounted_lifetime`], [`Fit::discounted_remaining_lifetime`] and
//! [`Fit::discounted_series`]) that answers returns a [`FitForecast`]: the value, and a
//! warning. Under [`FitStatus::InteriorMaximum`] the value is that of the free
//! function of the same name at [`Fit::parameters`], and the
//! warning is `None`. Under [`FitStatus::AtModelLimit`] the value is that of the
//! kept [`Fit::limit_model`], from that model's own parameter, never from
//! [`Fit::parameters`], and the warning names the limit. Under every other
//! status the forecast refuses.
//!
//! What a limit means for a retention forecast. The warning says that the
//! cohort's likelihood is highest at a simpler law of the churn probability
//! than any beta law, and the forecast assumes that this law holds:
//!
//! - [`ModelLimit::CommonDropout`] ([`LimitModel::Common`]): every customer has
//!   the same churn probability `p`, so retention does not rise with tenure and
//!   the survivors fall geometrically. The cohort shows no sign of customers
//!   who differ in their churn; nothing in the forecast allows for it.
//! - [`ModelLimit::NoDropout`] ([`LimitModel::Never`]): nobody left, and the
//!   forecast is that nobody ever leaves. Retention is 1 and the expected
//!   lifetime is unbounded.
//! - [`ModelLimit::PolarizedDropout`] ([`LimitModel::Polarized`]): everyone who
//!   left did so at the first renewal, and the forecast is that the share who
//!   left then leaves at the first renewal and the rest never leave.
//! - [`ModelLimit::ImmediateDropout`] ([`LimitModel::Immediate`]): everyone left
//!   at the first renewal, and the forecast is that every customer does.
//!
//! The forecasts (derived here). For a law of the churn probability `theta`,
//! `S(t) = E[(1 - theta)^t]`, `P(T = t) = E[theta (1 - theta)^(t - 1)]`, the
//! discounted lifetime of timing case (i) is `E[(1 + d) / (d + theta)]` and the
//! residual value of case (iii) before renewal `n` is
//! `E[(1 - theta)^n (1 + d) / (d + theta)] / S(n - 1)`, from the geometric sum
//! for a known `theta` (equation (B1) of the technical appendix to Fader and
//! Hardie (2010) named at [`discounted_lifetime`] states case (i), equation
//! (B6) on page 3 states case (iii) for a known `theta`, and equation (6) on page
//! 88 of the 2010 article states the mixture form). With `d = 0` they are the expected lifetime and the
//! expected remaining renewals.
//!
//! | Limit model | `S(t)`, `t >= 1` | `r(t)` | Expected lifetime | `P(T = t)` | Case (i) | Case (iii), renewal `n` |
//! |---|---|---|---|---|---|---|
//! | common, `p` | `(1 - p)^t` | `1 - p` | `1 / p` | `p (1 - p)^(t - 1)` | `(1 + d) / (d + p)` | `(1 - p)(1 + d) / (d + p)` |
//! | no churn | `1` | `1` | unbounded, `None` | `0` | `(1 + d) / d` | `(1 + d) / d` |
//! | polarized, share `m` | `1 - m` | `1 - m` at `t = 1`, `1` after | unbounded, `None` | `m` at `t = 1`, `0` after | `1 + (1 - m) / d` | `(1 - m)(1 + d) / d` at `n = 1`, `(1 + d) / d` after |
//! | churn at once | `0` | `0` at `t = 1`; refused after | refused | `1` at `t = 1`, `0` after | `1` for `d > 0`; refused at `d = 0` | `0` at `n = 1` for `d > 0`; refused at `d = 0` and for `n >= 2` |
//!
//! `S(0) = 1` under every model. Each entry that answers is the limit of the
//! full model's forecast along every path of beta laws into the limit model
//! (derived here): `S(t)`, `P(T = t)` and the discounted values for `d > 0` are
//! means of bounded continuous functions of `theta`, so they converge with the
//! law; `r(t)` and case (iii) divide by `S(t - 1)` or `S(n - 1)`, whose limit is
//! positive except under churn at once; the expected lifetime `E[1 / theta]`
//! tends to `1 / p` toward common churn, where both shapes grow without bound,
//! and grows without bound toward no churn and toward polarized churn: toward
//! no churn `E[theta]` tends to 0, and `E[1 / theta] >= 1 / E[theta]` because
//! `1 / theta` is convex; toward polarized churn with share `m` the mass below
//! any `eps > 0` tends to at least `1 - m` (the law converges weakly, and the
//! interval `[0, eps)` is open in `[0, 1]`), so that `E[1 / theta]` is at least
//! about `(1 - m) / eps` for every `eps`. A beta law close to one of these
//! limits can still have a finite expected lifetime: `Beta(2, 10^40)` is close
//! to no churn and has an expected lifetime of about `10^40`. Under churn at once the
//! refused forecasts have no such limit: after the first renewal nobody is at
//! risk, and along `beta -> 0` the full model's `r(t)` for `t >= 2` tends to
//! `(t - 1) / (alpha + t - 1)`, which depends on `alpha`, as does case (iii)
//! for `n >= 2`; and the expected lifetime `(alpha + beta - 1) / (alpha - 1)`
//! takes every value from 1 to infinity along paths into churn at once (it is
//! infinite for `alpha <= 1` at every `beta`), as does the undiscounted case
//! (iii) at `n = 1`, `beta / (alpha - 1)`, from 0. A cohort in which everyone
//! leaves at the first renewal does not fix `alpha`. The undiscounted values
//! under no churn and polarized churn are unbounded and refuse, as
//! [`discounted_series`] refuses a zero discount for `alpha <= 1`.
//!
//! Refusals and resolution. The zeros and ones of the table and the share `m`
//! are returned as they are, without rounding. A value formed in floating point
//! is refused as by [`survival`] when it is zero or a subnormal number that
//! cannot be resolved within a relative error of `2e-12`: at a limit this
//! applies to `(1 - p)^t` of [`Fit::survival`] and `p (1 - p)^(t - 1)` of
//! [`Fit::duration_probability`], with their messages, for example at
//! `p = 1/2` from period 1,037 on. A model whose probability or share is
//! not strictly between 0 and 1 refuses with "The sBG limit model has a
//! parameter outside its range; ..."; [`fit`] returns such a model only for a
//! cohort of at least `2^53` customers, where the counts, converted to binary64
//! before the division, give a ratio that rounds to 1: common churn with
//! `p = 1` for `[2^53, 1, 0]` (`X = 2^53 + 1` rounds to `2^53`) and
//! `[u64::MAX, 1, 0]` (`D / X = 1 - 2^-64`), and polarized churn with the share
//! 1 for `[2^60, 1, 1]` (`d_1 / s_0 = 1 - 2^-60`). Every checked forecast of
//! such a fit refuses. The argument checks of the free functions keep their
//! order and their messages. [`Fit::discounted_series`] answers at a limit with
//! the closed form, [`DiscountedLifetime::series_terms`] and
//! [`DiscountedLifetime::remaining_upper_bound`] zero, and refuses a relative
//! tolerance below `2^-50`, the bound below. Each method's documentation lists
//! its messages.
//!
//! Accuracy (derived here, with `u = 2^-53`, binary64 arithmetic rounded to
//! nearest, and the platform's `ln_1p` and `exp` assumed within four machine
//! epsilons). `(1 - p)^t` is formed as `exp(t ln_1p(-p))`, within
//! `16 u (1 + |t ln(1 - p)|)` relative of its exact value at the binary64 `p`;
//! `p (1 - p)^(t - 1)` within `17 u (1 + |(t - 1) ln(1 - p)|)`; `1 - p`, `1 - m`
//! and `1 / p` within `2 u`; the discounted closed forms within `6 u`. Below
//! `2^-1022` add a few units of `2^-1074` absolutely. The answer key
//! `tests/fixtures/sbg_limit_forecasts` in the crate's repository checks every
//! formula against these bars at monthly horizons up to 120 periods, yearly up
//! to 30, and periods up to `u32::MAX`, with a second route that evaluates the
//! full model at a beta law on the path into each limit model; a test checks
//! that the free functions close in on each limit forecast along those paths.
//!
//! What a forecast at a limit does not show. The fit's status rests on the
//! tests of "The status of a fit", which do not test everything: on the cohorts
//! that the exact rules leave open (three or more periods at risk, where
//! nothing here proves a single maximum) a search that stopped on the way to
//! common churn would report [`ModelLimit::CommonDropout`] below a higher
//! interior maximum, and its forecast is then that of the lower model; the
//! shared screen's condition limit leaves some interior maxima with large
//! shapes [`FitStatus::Stalled`], and a fit whose maximum lies just beyond a
//! wall of the box ends [`FitStatus::BoxLimited`] or [`FitStatus::Stalled`] (with
//! [`StallReason::Nonstationary`] or [`StallReason::UnstableScore`]), depending
//! on where within its tolerance the search stops; each of these refuses,
//! although the model has a forecast at its maximum. This crate has no measurement of how well a forecast at a
//! limit predicts later renewals, and states none.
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

mod closed_survival;
mod likelihood_precision;
mod limit_forecast;
mod limits;
mod mean_polarization;
mod precision;
use crate::optimizer;
use crate::{FitStatus, ModelLimit, StallReason};
pub use limits::LimitModel;
pub use mean_polarization::{
    HeterogeneityTest, MeanPolarization, MeanPolarizationFit, boundary_lrt_p_value,
    fit_mean_polarization, mean_polarization_duration_probability,
    mean_polarization_expected_lifetime, mean_polarization_log_likelihood,
    mean_polarization_retention, mean_polarization_survival,
};
#[derive(Debug, Clone, Copy, PartialEq)]
/// Positive model parameters; functions validate them before calculation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Parameters {
    /// First beta shape for individual churn probability.
    pub alpha: f64,
    /// Second beta shape for individual churn probability.
    pub beta: f64,
}
impl Parameters {
    /// Check that both shapes and their sum are positive and finite. [`survival`], [`retention`],
    /// [`expected_lifetime`], [`log_likelihood`], and this method run this check first; [`mean_churn`],
    /// [`duration_probability`], [`discounted_lifetime`], [`discounted_remaining_lifetime`],
    /// [`discounted_series`], and [`mean_churn_discounted_lifetime`] run an equivalent shape-and-sum check
    /// that returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) with
    /// `"Insufficient precision for the sum of sBG parameters."` if `alpha + beta` overflows.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `alpha` or `beta` is not
    /// positive and finite or if `alpha + beta` is not finite.
    pub fn validate(self) -> Result<(), crate::Error> {
        if !self.alpha.is_finite()
            || !self.beta.is_finite()
            || self.alpha <= 0.
            || self.beta <= 0.
            || !(self.alpha + self.beta).is_finite()
        {
            Err(crate::Error::invalid(
                "sBG parameters must be positive and finite, with a finite sum",
            ))
        } else {
            Ok(())
        }
    }
    fn from_log(z: [f64; 2]) -> Self {
        Self {
            alpha: z[0].exp(),
            beta: z[1].exp(),
        }
    }
}
#[derive(Debug, Clone)]
/// A bounded maximum-likelihood attempt. Its fields are private, so that a fit cannot be edited into one
/// that qualifies; read them with the methods, and use the checked forecast methods, which answer only at an interior
/// maximum and, with a warning, at a model limit ("Forecasts at a model limit" in the module documentation).
///
/// ```compile_fail
/// let mut fit = marketing::sbg::fit(&[100, 60, 40])?;
/// fit.status = marketing::FitStatus::InteriorMaximum;
/// # Ok::<(), marketing::Error>(())
/// ```
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Fit {
    parameters: Parameters,
    log_likelihood: f64,
    status: FitStatus,
    log_covariance: Option<[[f64; 2]; 2]>,
    limit_model: Option<LimitModel>,
    search_log_likelihood: f64,
    diagnostics: Diagnostics,
}

/// The search diagnostics of an sBG fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Diagnostics {
    /// The side of the search box of `ln alpha` and `ln beta`, from -12 to 12; a coordinate within 1e-4 of a
    /// bound counts as at it.
    pub bounds: [crate::Bound; 2],
    /// The number of likelihood evaluations of the search.
    pub evaluations: usize,
}
fn finite(value: f64) -> Result<f64, crate::Error> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(crate::Error::out_of_range(
            "The sBG calculation exceeds the finite numerical range.",
        ))
    }
}
// Preserve the established arithmetic when its extra subtraction has not
// lost meaningful precision. The stable alternatives only add positive values.
fn preserve_or_stable(legacy: f64, stable: f64) -> f64 {
    if stable.is_finite()
        && stable > 0.
        && (!legacy.is_finite()
            || legacy <= 0.
            || (legacy - stable).abs() > 8. * f64::EPSILON * stable)
    {
        stable
    } else {
        legacy
    }
}
fn shifted_shape(base: f64, period: f64) -> f64 {
    preserve_or_stable(base + period - 1., base + (period - 1.))
}
fn log_ratio(numerator: f64, denominator: f64) -> f64 {
    let ratio = numerator / denominator;
    let legacy = ratio.ln();
    if ratio < f64::MIN_POSITIVE {
        let stable = numerator.ln() - denominator.ln();
        if !legacy.is_finite() || (legacy - stable).abs() > 8. * f64::EPSILON * stable.abs() {
            return stable;
        }
    }
    legacy
}
fn lifetime_numerator(p: Parameters) -> f64 {
    preserve_or_stable(p.alpha + p.beta - 1., (p.alpha - 1.) + p.beta)
}
/// Probability of remaining in the original cohort after the supplied renewal period.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::survival`], which refuses a fit that did not qualify.
///
/// From Fader and Hardie (2007, equation (6) on page 80) and Fader and Hardie (2010, equations (1) and (2) on page 87),
/// `S(t) = prod_{k=1..t} (beta + k - 1) / (alpha + beta + k - 1) = B(alpha, beta + t) / B(alpha, beta)`.
///
/// For `period <= 128` the calculation sums one logarithm per period directly. For `period > 128`
/// it evaluates the exact Beta-function closed form in constant time (`O(1)`) using a
/// cancellation-free Euler-Maclaurin and Stirling expansion (derived here), so horizons up to
/// `u32::MAX` run in constant time without per-period rounding accumulation; verified against
/// 80-digit reference keys in `tests/fixtures/sbg_04_keys.json` in the crate's repository.
///
/// Error kinds: [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for invalid parameters,
/// including shapes whose sum is not finite;
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) for a value that is not finite;
/// [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) for a probability too small to resolve
/// to the stated tolerance, with the computed value in [`Error::value`](crate::Error::value).
/// [`retention`] has the same kinds.
pub fn survival(p: Parameters, period: u32) -> Result<f64, crate::Error> {
    p.validate()?;
    let value = if period == 0 {
        1.0
    } else if period <= closed_survival::LOOP_LIMIT {
        let ab = p.alpha + p.beta;
        if ab + f64::from(period) <= 1e150 {
            let mut sum = (shifted_shape(p.beta, 1.) / shifted_shape(ab, 1.)).ln();
            for t in 2..=period {
                let tf = f64::from(t);
                sum += ((p.beta + tf - 1.) / (ab + tf - 1.)).ln();
            }
            sum.exp()
        } else {
            (1..=period)
                .map(|t| {
                    (shifted_shape(p.beta, f64::from(t)) / shifted_shape(ab, f64::from(t))).ln()
                })
                .sum::<f64>()
                .exp()
        }
    } else {
        closed_survival::ln_survival_closed(p.alpha, p.beta, period).exp()
    };
    let value = finite(value)?;
    if !precision::supports_positive(value, precision::PROBABILITY_TOLERANCE) {
        return Err(crate::Error::below_normal(
            "Insufficient precision for the sBG probability.",
            value,
        ));
    }
    Ok(value)
}
/// Conditional retention at a renewal opportunity (period starts at one).
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::retention`], which refuses a fit that did not qualify.
///
/// One division at every period, so the cost does not depend on `period`.
pub fn retention(p: Parameters, period: u32) -> Result<f64, crate::Error> {
    p.validate()?;
    if period == 0 {
        return Err(crate::Error::invalid("renewal period starts at one"));
    }
    let t = f64::from(period);
    let value = finite(shifted_shape(p.beta, t) / shifted_shape(p.alpha + p.beta, t))?;
    if !precision::supports_positive(value, precision::PROBABILITY_TOLERANCE) {
        return Err(crate::Error::below_normal(
            "Insufficient precision for the sBG probability.",
            value,
        ));
    }
    Ok(value)
}
/// Expected total duration including the initial period, or None when the mean diverges.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::expected_lifetime`], which refuses a fit that did not qualify.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `p` fails
/// [`Parameters::validate`], [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `alpha > 1`
/// and `(alpha + beta - 1) / (alpha - 1)` overflows `f64`, and
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if `alpha > 1` and the
/// quotient rounds to `0` or less.
pub fn expected_lifetime(p: Parameters) -> Result<Option<f64>, crate::Error> {
    p.validate()?;
    if p.alpha <= 1. {
        return Ok(None);
    }
    let value = finite(lifetime_numerator(p) / (p.alpha - 1.))?;
    if value <= 0. {
        return Err(crate::Error::precision(
            "Insufficient precision for undiscounted sBG value.",
        ));
    }
    Ok(Some(value))
}
fn validate(s: &[u64]) -> Result<(), crate::Error> {
    if s.len() < 3 || s[0] == 0 || s.windows(2).any(|w| w[1] > w[0]) {
        Err(crate::Error::invalid(
            "sBG needs periods 0..2, positive initial size and non-increasing survivors",
        ))
    } else {
        Ok(())
    }
}
/// Log likelihood of the supplied survivor cohort, including final-period censoring.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `p` fails
/// [`Parameters::validate`] or `s` has fewer than 3 counts, starts with 0 survivors, or increases;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `s.len() > 10_001` (more than 10,000 observed
/// periods); and [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if the
/// stabilized log likelihood overflows or cannot be resolved within `2e-14` relative.
pub fn log_likelihood(p: Parameters, s: &[u64]) -> Result<f64, crate::Error> {
    p.validate()?;
    validate(s)?;
    if s.len() > likelihood_precision::MAX_PERIODS + 1 {
        return Err(crate::Error::work_limit(
            "sBG likelihood exceeds 10000 observed periods.",
        ));
    }
    let n = s.len() - 1;
    let ab = p.alpha + p.beta;
    if ab + (n as f64) <= 1e150 && p.alpha >= 1e-50 * (ab + n as f64) && p.beta >= 1e-50 * ab {
        let (mut total, mut correction) = (0., 0.);
        let d1 = shifted_shape(ab, 1.);
        let b1 = shifted_shape(p.beta, 1.);
        let ch1 = s[0] - s[1];
        let mut log_survival = 0.;
        let mut ll = 0.;
        if ch1 != 0 {
            ll += ch1 as f64 * (p.alpha / d1).ln();
            let term = ch1 as f64 * (p.beta / p.alpha).ln_1p();
            if !term.is_finite() || term < 0. {
                return Err(crate::Error::precision(
                    "Insufficient precision for the sBG likelihood.",
                ));
            }
            let adjusted = term - correction;
            let updated = total + adjusted;
            correction = (updated - total) - adjusted;
            total = updated;
        }
        log_survival += (b1 / d1).ln();
        if s[1] != 0 {
            let term = s[1] as f64 * (p.alpha / p.beta).ln_1p();
            if !term.is_finite() || term < 0. {
                return Err(crate::Error::precision(
                    "Insufficient precision for the sBG likelihood.",
                ));
            }
            let adjusted = term - correction;
            let updated = total + adjusted;
            correction = (updated - total) - adjusted;
            total = updated;
        }
        for t in 2..s.len() {
            let churned = s[t - 1] - s[t];
            if churned == 0 && s[t] == 0 {
                break;
            }
            let tf = t as f64;
            let other = p.beta + (t - 1) as f64;
            let denominator = ab + tf - 1.;
            if churned != 0 {
                let failure = log_survival + (p.alpha / denominator).ln();
                ll += churned as f64 * failure;
                let term = churned as f64 * (other / p.alpha).ln_1p();
                if !term.is_finite() || term < 0. {
                    return Err(crate::Error::precision(
                        "Insufficient precision for the sBG likelihood.",
                    ));
                }
                let adjusted = term - correction;
                let updated = total + adjusted;
                correction = (updated - total) - adjusted;
                total = updated;
            }
            log_survival += ((p.beta + tf - 1.) / denominator).ln();
            if s[t] != 0 {
                let term = s[t] as f64 * (p.alpha / other).ln_1p();
                if !term.is_finite() || term < 0. {
                    return Err(crate::Error::precision(
                        "Insufficient precision for the sBG likelihood.",
                    ));
                }
                let adjusted = term - correction;
                let updated = total + adjusted;
                correction = (updated - total) - adjusted;
                total = updated;
            }
        }
        if !total.is_finite() || total <= 0. {
            return Err(crate::Error::precision(
                "Insufficient precision for the sBG likelihood.",
            ));
        }
        let stable = -total;
        let value = ll + s[n] as f64 * log_survival;
        // Retain established bits only when both calculations agree at this scale.
        if value.is_finite()
            && value < 0.
            && (value - stable).abs() <= 8. * f64::EPSILON * stable.abs()
        {
            return Ok(value);
        }
        return Ok(stable);
    }

    let stable = likelihood_precision::stable(p.alpha, p.beta, s).ok_or(
        crate::Error::precision("Insufficient precision for the sBG likelihood."),
    )?;
    let (mut log_survival, mut ll) = (0., 0.);
    for t in 1..s.len() {
        let denominator = shifted_shape(ab, t as f64);
        let failure = log_survival + log_ratio(p.alpha, denominator);
        ll += (s[t - 1] - s[t]) as f64 * failure;
        log_survival += log_ratio(shifted_shape(p.beta, t as f64), denominator);
    }
    let value = ll + s[n] as f64 * log_survival;
    // Retain established bits only when both calculations agree at this scale.
    if value.is_finite() && value < 0. && (value - stable).abs() <= 8. * f64::EPSILON * stable.abs()
    {
        Ok(value)
    } else {
        Ok(stable)
    }
}
/// Fit with bounded multistart likelihood optimization. Read [`Fit::status`] before using the parameters, and use
/// the checked forecast methods.
///
/// The search and its point are those of version 0.2.2; "The status of a fit" in the module documentation gives the
/// rules that decide the status after it. The fit returns an error for counts that [`log_likelihood`] refuses (fewer
/// than three, a first count of zero, an increase, more than 10,000 observed periods, checked before any search), and
/// when the likelihood could not be calculated: the search found no finite value, or its total is not finite or lies
/// at the overflow edge of the numbers after the search met a value it could not calculate.
///
/// When [`Fit::status`] reports [`FitStatus::AtModelLimit`] with [`ModelLimit::CommonDropout`] or
/// [`FitStatus::BoxLimited`] with one log-shape of [`alpha`](Parameters::alpha) or [`beta`](Parameters::beta) at the
/// upper bound and none at the lower bound, the fitted differences in churn between customers are small. Large shapes
/// make the churn probability nearly the same for every customer: its variance is `m (1 - m) / (alpha + beta + 1)`,
/// with mean churn `m = alpha / (alpha + beta)` (derived here from the moments of the beta distribution). Such a fit
/// does not show that churn is the same for every customer: the
/// [`heterogeneity_test`](MeanPolarizationFit::heterogeneity_test) of [`fit_mean_polarization`] weighs the evidence.
/// [`geometric_baseline`] fits the constant-churn model to the same cohort. A log-shape at the lower bound means the
/// opposite: churn probabilities piled up near zero and one.
pub fn fit(s: &[u64]) -> Result<Fit, crate::Error> {
    validate(s)?;
    if s.len() > likelihood_precision::MAX_PERIODS + 1 {
        return Err(crate::Error::work_limit(
            "sBG likelihood exceeds 10000 observed periods.",
        ));
    }
    let n = s[0] as f64;
    let starts = [[1f64, 1.], [0.5, 2.], [2., 5.], [0.2, 0.8]].map(|p| p.map(f64::ln));
    let objective =
        |z| -log_likelihood(Parameters::from_log(z), s).unwrap_or(f64::NEG_INFINITY) / n;
    let mut evaluations = 0;
    let (solution, penalised) = optimizer::minimize_counted(&starts, limits::SEARCH_BOX, |z| {
        evaluations += 1;
        objective(z)
    });
    let search_log_likelihood = -solution.cost * n;
    if !search_log_likelihood.is_finite()
        || optimizer::at_overflow_edge(penalised, search_log_likelihood)
    {
        return Err(crate::Error::likelihood(
            "The model likelihood could not be calculated. Check for cohort counts or values too large to calculate with.",
        ));
    }
    let (status, kept) = decide(s, solution, search_log_likelihood, || {
        screen::screen(solution.x, s, solution.cost)
    });
    let converged = status == FitStatus::InteriorMaximum;
    // For two observed hazards the exact interior maximum is known from integer
    // counts. A nearly flat likelihood can hide a search point on the wrong side
    // of alpha = 1. Keep the exact ratio itself, avoiding a log/exp round trip.
    let (parameters, point, search_log_likelihood) =
        if converged && let Some(exact) = limits::two_period_interior(s).filter(|p| p.inside_box) {
            let p = exact.parameters;
            evaluations += 1;
            (p, [p.alpha.ln(), p.beta.ln()], log_likelihood(p, s)?)
        } else if converged && let Some(near) = near_one(solution.x, s) {
            evaluations += 1;
            near
        } else {
            (
                Parameters::from_log(solution.x),
                solution.x,
                search_log_likelihood,
            )
        };
    let bounds = crate::Bound::of(point, limits::SEARCH_BOX, 1e-4, true);
    let log_covariance = if converged {
        screen::covariance(parameters, s)
    } else {
        None
    };
    Ok(Fit {
        parameters,
        log_likelihood: kept.map_or(search_log_likelihood, |l| l.log_likelihood),
        status,
        log_covariance,
        limit_model: kept.map(|l| l.model),
        search_log_likelihood,
        diagnostics: Diagnostics {
            bounds,
            evaluations,
        },
    })
}

/// The maximum by two Newton steps from the point `z` of the search, its logarithms and its log likelihood, when its
/// `alpha` lies within `1e-3` of 1. The lifetime divides by `alpha - 1`, and the search compares only likelihoods, which
/// near their maximum differ by less than their rounding. An `alpha` within `1e-6` of 1 is 1.
fn near_one(z: [f64; 2], s: &[u64]) -> Option<(Parameters, [f64; 2], f64)> {
    let mut z = screen::after_two_steps(z, s)?;
    let away = (z[0].exp() - 1.).abs();
    if away > 1e-3 {
        return None;
    }
    if away <= ONE {
        z[0] = 0.;
    }
    let p = Parameters::from_log(z);
    Some((p, z, log_likelihood(p, s).ok()?))
}

/// How close to 1 a fitted `alpha` counts as 1. Then the lifetime has no bound.
const ONE: f64 = 1e-6;

/// The search's stopping tolerance on a total log likelihood `total` of a cohort of `initial` customers:
/// `1e-10 (1 + |c|)` on the mean cost `c = -total / initial`, times `initial`.
fn stopping_margin(initial: f64, total: f64) -> f64 {
    1e-10 * (initial + total.abs())
}

/// Whether the search's total `search_total` lies within the search's stopping tolerance of the total `exact` of an
/// exact maximum, on a cohort of `initial` customers.
fn reaches(search_total: f64, exact: f64, initial: f64) -> bool {
    (search_total - exact).abs() <= stopping_margin(initial, exact)
}

/// The status of a fit and the limit model it keeps, by the rules of "The status of a fit" in the module
/// documentation: the exact rules of the limit models first, then the comparison with the fitted limit models where
/// those rules do not decide, then the Newton screen and the wall test, which `screened` evaluates at the search's
/// point only when it is needed.
fn decide(
    s: &[u64],
    solution: optimizer::Solution<2>,
    search_total: f64,
    screened: impl FnOnce() -> (screen::Screen, bool),
) -> (FitStatus, Option<limits::LimitFit>) {
    use limits::Supremum;
    let initial = s[0] as f64;
    match limits::supremum(s) {
        Some(Supremum::Limit(kept)) => {
            return (FitStatus::AtModelLimit(kept.model.limit()), Some(kept));
        }
        Some(Supremum::NotIdentified { .. }) => return (FitStatus::NotIdentified, None),
        Some(Supremum::Interior(exact)) if !exact.inside_box => {
            return (FitStatus::BoxLimited, None);
        }
        Some(Supremum::Interior(exact))
            if solution.converged && reaches(search_total, exact.log_likelihood, initial) =>
        {
            return (FitStatus::InteriorMaximum, None);
        }
        Some(Supremum::Interior(_) | Supremum::InteriorExists) => {}
        None => {
            let fitted = limits::fit_all(s);
            if let Some(kept) = compared_limit(limits::best(s), &fitted, search_total, initial) {
                return (FitStatus::AtModelLimit(kept.model.limit()), Some(kept));
            }
        }
    }
    let (newton, wall) = screened();
    (screen_status(solution.converged, newton, wall), None)
}

/// The limit model kept where the exact rules do not decide: `best`, the limit model with the highest total ([`limits::best`]:
/// fewer parameters and then the earlier in the order no churn, common, polarized, churn at once on equal totals),
/// when its total is strictly higher than the total `search_total` of the search's point; in its place, one of the
/// `fitted` limit models nested in it whose total lies at most the search's stopping tolerance below that of `best`
/// and strictly above `search_total`, the one with fewer parameters and then the earlier in that order. `None` when
/// `best` is not strictly higher than the search's point.
fn compared_limit(
    best: limits::LimitFit,
    fitted: &[Option<limits::LimitFit>],
    search_total: f64,
    initial: f64,
) -> Option<limits::LimitFit> {
    // A search total that is not a number loses to every finite limit total.
    let wins = |t: f64| search_total.is_nan() || search_total < t;
    if !wins(best.log_likelihood) {
        return None;
    }
    let margin = stopping_margin(initial, best.log_likelihood);
    let rank = |f: &&limits::LimitFit| {
        let order = limits::TIE_ORDER.iter().position(|&l| l == f.model.limit());
        (f.model.dimension(), order)
    };
    fitted
        .iter()
        .flatten()
        .filter(|f| {
            f.model.nested_in(best.model)
                && f.log_likelihood >= best.log_likelihood - margin
                && wins(f.log_likelihood)
        })
        .min_by_key(rank)
        .copied()
        .or(Some(best))
}

/// The status that the Newton screen `newton` and the wall test `wall` at the search's point give, for a search that
/// met its stopping rule (`stopped`) or not.
fn screen_status(stopped: bool, newton: screen::Screen, wall: bool) -> FitStatus {
    use screen::Screen;
    if stopped && newton == Screen::Pass {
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

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/sbg_status_checks.rs"]
mod status_checks;

/// The refusal of the checked forecasts of a fit whose status is not qualified or whose total is not finite,
/// unchanged since version 0.2.2.
const FAILED: &str = "The model fit failed or reached a parameter bound; no forecast is available.";

/// The refusal of the checked forecasts of a fit whose status names a model limit that [`Fit::limit_model`] does not
/// hold. A fit that [`fit`] returns never has such a pair; only a fit built inside the crate can.
const NO_LIMIT_MODEL: &str = "The sBG fit names a model limit but does not hold a limit model of that limit; no \
     forecast is available.";

/// What a checked forecast of a [`Fit`] returns: the value, and the warning that names a model limit when the value
/// is that of a limit model.
///
/// The struct is `#[non_exhaustive]`: it cannot be built outside this crate, and later versions may add fields.
///
/// ```
/// use marketing::{FitStatus, ModelLimit, sbg};
/// // Half of the cohort leaves in each period: every customer has the churn probability 1/2.
/// let fit = sbg::fit(&[64, 32, 16, 8, 4, 2, 1])?;
/// assert_eq!(fit.status(), FitStatus::AtModelLimit(ModelLimit::CommonDropout));
/// assert_eq!(fit.limit_model(), Some(sbg::LimitModel::Common { p: 0.5 }));
/// let retention = fit.retention(12)?;
/// assert_eq!(retention.value, 0.5);
/// assert_eq!(retention.warning, Some(ModelLimit::CommonDropout));
/// assert_eq!(fit.expected_lifetime()?.value, Some(2.));
/// # Ok::<(), marketing::Error>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FitForecast<T> {
    /// The forecast. Under [`FitStatus::InteriorMaximum`] it is that of the free function of the same name at
    /// [`Fit::parameters`]. Under [`FitStatus::AtModelLimit`] it is that of [`Fit::limit_model`], from
    /// that model's own parameter ("Forecasts at a model limit" in the module documentation).
    pub value: T,
    /// `None` for a forecast at an interior maximum. Under [`FitStatus::AtModelLimit`], the limit that the status
    /// names: the cohort's likelihood is highest at that simpler model, the forecast assumes that the simpler model
    /// holds (for example that every customer has the same churn probability, or that nobody leaves), and its
    /// parameter, not [`Fit::parameters`], gives the forecast. The fit compares only the end of its search with the
    /// limit models where its exact rules do not decide, so on such a cohort a model limit can be reported below a
    /// higher interior maximum that the search did not reach ("The status of a fit" in the module documentation).
    pub warning: Option<ModelLimit>,
}

/// Where the checked forecasts of a fit come from.
enum Source {
    /// The fit's parameters, at an interior maximum.
    Interior(Parameters),
    /// The kept limit model and the limit that the status names.
    Limit(LimitModel, ModelLimit),
}

impl Fit {
    /// The final search point. Read [`Fit::status`] before using it. It is an estimate under
    /// [`FitStatus::InteriorMaximum`] only. With two renewals an interior fit returns the exact solution
    /// from the counts, rounded to floating point. Under [`FitStatus::AtModelLimit`] the
    /// estimate is [`Fit::limit_model`], and the parameters are where the search stopped, often on the way to that
    /// limit.
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }
    /// Total cohort log likelihood of what the fit keeps: that of [`Fit::limit_model`] when the fit keeps one, and
    /// otherwise that of [`Fit::parameters`], equal to [`Fit::search_log_likelihood`].
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }
    /// How the fit's search ended, and what the fit returns.
    ///
    /// An sBG fit reports [`FitStatus::AtModelLimit`] with [`ModelLimit::NoDropout`], [`ModelLimit::CommonDropout`],
    /// [`ModelLimit::PolarizedDropout`] or [`ModelLimit::ImmediateDropout`], [`FitStatus::InteriorMaximum`],
    /// [`FitStatus::BoxLimited`] or [`FitStatus::Stalled`] with [`StallReason::SolverExhausted`],
    /// [`StallReason::UnstableScore`] or [`StallReason::Nonstationary`]. It never reports
    /// [`FitStatus::NotIdentified`], which needs a cohort of two counts that the fit refuses. "The status of a fit"
    /// in the module documentation gives the rules, in their order, and what they do not test.
    pub fn status(&self) -> FitStatus {
        self.status
    }
    /// Whether [`Fit::status`] is [`FitStatus::InteriorMaximum`].
    ///
    /// The flag is stricter than in version 0.2.2, where it meant that the search met its stopping rule at a point
    /// more than `1e-4` from the walls of its box: a fit whose likelihood is highest at a limit model, or whose point
    /// the Newton screen does not accept, could be `true` there and is `false` now, and a fit whose point lies within
    /// `1e-4` of a wall can now be `true` when the status says that it is an interior maximum. It is `false` under
    /// [`FitStatus::AtModelLimit`].
    pub fn converged(&self) -> bool {
        self.status == FitStatus::InteriorMaximum
    }
    /// Whether the checked forecast methods can answer: [`Fit::status`] is [`FitStatus::InteriorMaximum`] or
    /// [`FitStatus::AtModelLimit`] with its matching [`Fit::limit_model`], and [`Fit::log_likelihood`] is finite.
    pub fn is_qualified(&self) -> bool {
        self.source().is_ok()
    }
    /// Covariance matrix of `(ln alpha, ln beta)` at the returned parameters,
    /// rows and columns in that order: the inverse of the Hessian of the
    /// negative total log likelihood in the log parameters, the observed
    /// information.
    ///
    /// It comes from the exact second derivatives, in a form that keeps its
    /// digits when the two parameters are almost impossible to tell apart. On
    /// the answer key `tests/fixtures/sbg_exact_covariance` in the crate's
    /// repository every entry agrees with the exact value at the returned
    /// parameters to 1 part in 10 billion.
    ///
    /// Very large entries mean that the customers hardly differ in their churn:
    /// many pairs of `alpha` and `beta` then fit the cohort almost equally well,
    /// and the cohort cannot tell the two parameters apart. The mean churn
    /// `alpha / (alpha + beta)` can still be well determined.
    ///
    /// `Some` when [`Fit::status`] is [`FitStatus::InteriorMaximum`] and `None`
    /// under every other status. One exception remains: `None` when rounding
    /// leaves the curvature of the likelihood at zero or below in some
    /// direction.
    ///
    /// With three or more renewals the search stops close to the maximum, not
    /// exactly on it, and the covariance is the one at that point.
    ///
    /// Abraham Wald (1943), "Tests of Statistical Hypotheses Concerning Several
    /// Parameters When the Number of Observations is Large", *Transactions of
    /// the American Mathematical Society* 54(3), 426–482,
    /// <https://doi.org/10.1090/S0002-9947-1943-0012401-3> (not opened).
    /// This covariance is a large-sample approximation that treats the estimate
    /// as normal. The parameters are the logarithms, the
    /// covariance uses the observed information of the cohort, and nothing
    /// checks whether the conditions of a large-sample approximation hold for a
    /// given cohort.
    ///
    /// An interval built from this covariance at a nominal level can cover the
    /// true parameters much less often than that level on a small cohort observed
    /// over few renewals, where the large-sample approximation can be inaccurate.
    pub fn log_covariance(&self) -> Option<[[f64; 2]; 2]> {
        self.log_covariance
    }
    /// The limit model that the fit keeps, with its own fitted parameter, under [`FitStatus::AtModelLimit`]; `None`
    /// under every other status. When it is present, [`Fit::log_likelihood`] is its total. "The status of a fit" in
    /// the module documentation says how it is chosen.
    pub fn limit_model(&self) -> Option<LimitModel> {
        self.limit_model
    }
    /// The total log likelihood at [`Fit::parameters`], including the final two-renewal refinement when applicable.
    /// It equals [`Fit::log_likelihood`] when [`Fit::limit_model`] is `None`.
    /// With a kept limit model it is at most that model's total, up to rounding.
    pub fn search_log_likelihood(&self) -> f64 {
        self.search_log_likelihood
    }
    /// The bound side of each log shape and the number of evaluations.
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
    /// The check of every checked forecast, and the source of its value. It passes with [`Fit::parameters`] when
    /// [`Fit::status`] is [`FitStatus::InteriorMaximum`] and with [`Fit::limit_model`] when the status is
    /// [`FitStatus::AtModelLimit`] and the model is one of the limit that the status names; in both cases
    /// [`Fit::log_likelihood`] must be finite.
    fn source(&self) -> Result<Source, crate::Error> {
        if !self.log_likelihood.is_finite() {
            return Err(crate::Error::not_qualified_with(FAILED, self.status));
        }
        match self.status {
            FitStatus::InteriorMaximum => Ok(Source::Interior(self.parameters)),
            FitStatus::AtModelLimit(limit) => self
                .limit_model
                .filter(|m| m.limit() == limit)
                .map(|m| Source::Limit(m, limit))
                .ok_or(crate::Error::not_qualified_with(
                    NO_LIMIT_MODEL,
                    self.status,
                )),
            _ => Err(crate::Error::not_qualified_with(FAILED, self.status)),
        }
    }

    /// The checked forecast: `interior` at the fitted parameters with no warning, or `limit` of the kept limit model
    /// with the limit as the warning.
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

    /// [`survival`] after the renewal `period`, from the fit.
    ///
    /// Under [`FitStatus::InteriorMaximum`], with [`Fit::converged`] `true`, [`survival`] at [`Fit::parameters`],
    /// with its errors and [`FitForecast::warning`] `None`. Under [`FitStatus::AtModelLimit`], with `converged`
    /// `false`, the survivor function of the kept [`Fit::limit_model`] with the warning `Some(limit)`: `1` at period
    /// 0; `(1 - p)^t` under common churn, `1` under no churn, `1 - share` under polarized churn and `0` under churn
    /// at once. "Forecasts at a model limit" in the module documentation derives the forecasts at a limit, their
    /// accuracy and their refusals.
    ///
    /// # Errors
    ///
    /// All checked forecasts give `FitNotQualified` for another status, a nonfinite
    /// likelihood or a missing or inconsistent limit model. An interior maximum
    /// propagates the corresponding fixed-parameter errors. At a limit, invalid
    /// parameters give `InvalidInput`. As in [`survival`], `BelowNormal` means
    /// the common-churn probability is too small to resolve within `2e-12`.
    pub fn survival(&self, period: u32) -> Result<FitForecast<f64>, crate::Error> {
        self.forecast(
            |p| survival(p, period),
            |m| limit_forecast::survival(m, period),
        )
    }
    /// [`retention`] at the renewal `period`, from the fit, after the check of [`Fit::survival`].
    ///
    /// At a limit: `1 - p` under common churn, `1` under no churn, `1 - share` at period 1 and `1` after under
    /// polarized churn, `0` at period 1 under churn at once. Errors at a limit, besides those of the check: "renewal
    /// period starts at one" at period 0, the parameter refusal of [`Fit::survival`], and, under churn at once after
    /// period 1, "Under the sBG limit model of churn at once nobody is at risk after the first renewal, ...".
    pub fn retention(&self, period: u32) -> Result<FitForecast<f64>, crate::Error> {
        self.forecast(
            |p| retention(p, period),
            |m| limit_forecast::retention(m, period),
        )
    }
    /// [`expected_lifetime`], from the fit, after the check of [`Fit::survival`]; `None` when the expected lifetime is
    /// unbounded. With three or more renewals a search finds `alpha`, and one within `1e-6` of 1 counts as 1, which is
    /// unbounded. Two renewals are solved exactly from the counts.
    ///
    /// At a limit: `1 / p` under common churn, `None` under no churn and polarized churn. Under churn at once it
    /// refuses with "The sBG limit model of churn at once does not determine an undiscounted lifetime: ...". A
    /// parameter outside its range refuses as in [`Fit::survival`], and a `1 / p` that is not finite, which only a
    /// model built by hand can give, with "The sBG calculation exceeds the finite numerical range.".
    pub fn expected_lifetime(&self) -> Result<FitForecast<Option<f64>>, crate::Error> {
        self.forecast(expected_lifetime, limit_forecast::expected_lifetime)
    }
}

mod baseline;
pub use baseline::{
    Geometric, geometric_baseline, geometric_log_likelihood, mean_churn,
    mean_churn_discounted_lifetime,
};

mod duration;
mod extended_series_precision;
mod fast_series;
mod screen;
mod series_precision;
pub use duration::{
    DiscountedLifetime, discounted_lifetime, discounted_remaining_lifetime, discounted_series,
    duration_probability,
};

impl Fit {
    /// [`duration_probability`] at the duration `period`, from the fit, after the check of [`Fit::survival`]. No
    /// timing case applies; this is the probability of a duration of `period` periods.
    ///
    /// At a limit: `p (1 - p)^(t - 1)` under common churn, refused with "Insufficient precision for the sBG duration
    /// probability." when it is zero or a subnormal number that cannot be resolved within `2e-12`; `0` under no churn;
    /// `share` at period 1 and `0` after under polarized churn; `1` at period 1 and `0` after under churn at once.
    /// Period 0 refuses with "Duration period starts at one.", and a parameter outside its range as in
    /// [`Fit::survival`].
    ///
    /// For the fit check see [`Fit::survival`]. An interior fit propagates the errors of
    /// [`duration_probability`]. At a limit, period zero gives `InvalidInput` and an
    /// unresolved common-churn probability gives `BelowNormal`.
    pub fn duration_probability(&self, period: u32) -> Result<FitForecast<f64>, crate::Error> {
        self.forecast(
            |p| duration_probability(p, period),
            |m| limit_forecast::duration_probability(m, period),
        )
    }
    /// [`discounted_lifetime`], from the fit, after the check of [`Fit::survival`]: timing case (i), just before the
    /// first payment, which counts in full. At a limit it is [`Fit::discounted_series`] with `None`, relative
    /// tolerance `2e-14` and at most 1,000,000 terms.
    pub fn discounted_lifetime(
        &self,
        rate_per_period: f64,
    ) -> Result<FitForecast<DiscountedLifetime>, crate::Error> {
        self.forecast(
            |p| discounted_lifetime(p, rate_per_period),
            |m| limit_forecast::discounted_series(m, rate_per_period, None, 2e-14, 1_000_000),
        )
    }
    /// [`discounted_remaining_lifetime`], from the fit, after the check of [`Fit::survival`]: timing case (iii), just
    /// before the renewal decision of `renewal_period`, whose payment is not discounted. At a limit it is
    /// [`Fit::discounted_series`] with `Some(renewal_period)`, relative tolerance `2e-14` and at most 1,000,000 terms.
    pub fn discounted_remaining_lifetime(
        &self,
        rate_per_period: f64,
        renewal_period: u32,
    ) -> Result<FitForecast<DiscountedLifetime>, crate::Error> {
        self.forecast(
            |p| discounted_remaining_lifetime(p, rate_per_period, renewal_period),
            |m| {
                limit_forecast::discounted_series(
                    m,
                    rate_per_period,
                    Some(renewal_period),
                    2e-14,
                    1_000_000,
                )
            },
        )
    }
    /// [`discounted_series`], from the fit, after the check of [`Fit::survival`]: timing case (i) with `None` and case
    /// (iii) with `Some(n)`.
    ///
    /// At a limit the value is a closed form, with [`DiscountedLifetime::series_terms`] and
    /// [`DiscountedLifetime::remaining_upper_bound`] zero. Case (i): `(1 + d) / (d + p)` under common churn,
    /// `(1 + d) / d` under no churn, `1 + (1 - share) / d` under polarized churn and `1` under churn at once. Case
    /// (iii) before renewal `n`: `(1 - p)(1 + d) / (d + p)` under common churn, `(1 + d) / d` under no churn and under
    /// polarized churn for `n >= 2`, `(1 - share)(1 + d) / d` under polarized churn at `n = 1`, and `0` under churn
    /// at once at `n = 1`.
    ///
    /// Errors at a limit, after those of the check: the argument checks of [`discounted_series`] with its messages
    /// (a negative or nonfinite discount, a tolerance or term cap outside its range, a renewal period of zero), in
    /// its order; "The sBG limit forecast cannot be certified within a relative tolerance below 2^-50." for a
    /// smaller tolerance; under churn at once, "Under the sBG limit model of churn at once nobody is at risk after
    /// the first renewal, ..." for `n >= 2`, and "The sBG limit model of churn at once does not determine an
    /// undiscounted lifetime: ..." at a zero discount; under no churn and polarized churn, "The undiscounted sBG
    /// lifetime of this limit model is unbounded; use a positive discount." at a zero discount; "The sBG calculation
    /// exceeds the finite numerical range." when the value is not finite (under no churn, and under polarized churn
    /// before a renewal `n >= 2`, a discount below about `5.6e-309`; under polarized churn with share `m` in case (i)
    /// and before renewal 1, a discount below about `(1 - m)` times that); and the
    /// parameter refusal of [`Fit::survival`].
    ///
    /// For the fit check see [`Fit::survival`]. An interior fit propagates the errors of
    /// [`discounted_series`]. At a limit, invalid arguments give `InvalidInput` and too
    /// tight a tolerance gives `InsufficientPrecision`. Immediate churn can leave the
    /// quantity undefined (`NotIdentified`). Other divergent sums give `NotConvergent`.
    /// A nonfinite result gives `OutOfRange`.
    pub fn discounted_series(
        &self,
        rate_per_period: f64,
        renewal_period: Option<u32>,
        relative_tolerance: f64,
        max_terms: u32,
    ) -> Result<FitForecast<DiscountedLifetime>, crate::Error> {
        self.forecast(
            |p| {
                discounted_series(
                    p,
                    rate_per_period,
                    renewal_period,
                    relative_tolerance,
                    max_terms,
                )
            },
            |m| {
                limit_forecast::discounted_series(
                    m,
                    rate_per_period,
                    renewal_period,
                    relative_tolerance,
                    max_terms,
                )
            },
        )
    }
}

#[cfg(test)]
mod checked_tests {
    use super::*;
    use crate::{Bound, ErrorKind, FitStatus, StallReason};
    const P: Parameters = Parameters {
        alpha: 2.,
        beta: 3.,
    };
    fn fit_with(status: FitStatus, log_likelihood: f64) -> Fit {
        Fit {
            parameters: P,
            log_likelihood,
            status,
            diagnostics: Diagnostics {
                bounds: [Bound::Interior; 2],
                evaluations: 0,
            },
            log_covariance: None,
            limit_model: None,
            search_log_likelihood: log_likelihood,
        }
    }
    fn refusals(fit: &Fit) -> Vec<crate::Error> {
        vec![
            fit.survival(1).unwrap_err(),
            fit.retention(1).unwrap_err(),
            fit.expected_lifetime().unwrap_err(),
            fit.duration_probability(1).unwrap_err(),
            fit.discounted_lifetime(0.25).unwrap_err(),
            fit.discounted_remaining_lifetime(0.25, 1).unwrap_err(),
            fit.discounted_series(0.25, None, 2e-14, 4096).unwrap_err(),
        ]
    }
    #[test]
    fn every_unqualified_status_refuses_the_checked_methods() {
        for status in [
            FitStatus::BoxLimited,
            FitStatus::NotIdentified,
            FitStatus::Stalled(StallReason::SolverExhausted),
            FitStatus::Stalled(StallReason::Nonstationary),
            FitStatus::Stalled(StallReason::UnstableScore),
        ] {
            for e in refusals(&fit_with(status, -1.)) {
                assert_eq!(e.kind(), ErrorKind::FitNotQualified);
                assert_eq!(e.fit_status(), Some(status));
            }
        }
        for ll in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(refusals(&fit_with(FitStatus::InteriorMaximum, ll)).len(), 7);
        }
        let fit = fit_with(FitStatus::InteriorMaximum, -1.);
        assert_eq!(
            fit.duration_probability(1).unwrap().value.to_bits(),
            duration_probability(P, 1).unwrap().to_bits()
        );
        let a = fit
            .discounted_series(0.25, Some(1), 2e-14, 4096)
            .unwrap()
            .value;
        let b = discounted_series(P, 0.25, Some(1), 2e-14, 4096).unwrap();
        assert_eq!(
            (a.value.to_bits(), a.series_terms),
            (b.value.to_bits(), b.series_terms)
        );
        assert_eq!(
            fit.discounted_lifetime(0.25).unwrap().value.value.to_bits(),
            discounted_lifetime(P, 0.25).unwrap().value.to_bits()
        );
        assert_eq!(
            fit.discounted_remaining_lifetime(0.25, 1)
                .unwrap()
                .value
                .value
                .to_bits(),
            b.value.to_bits()
        );
        assert_eq!(
            fit.survival(2).unwrap().value.to_bits(),
            survival(P, 2).unwrap().to_bits()
        );
    }
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/sbg_limit_forecast_checks.rs"]
mod limit_forecast_checks;
