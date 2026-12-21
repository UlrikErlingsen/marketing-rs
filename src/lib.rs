//! Marketing analytics, customer lifetime value, and econometric models in Rust, tested against
//! independent answer keys.
//!
//! # Modules
//!
//! ## Data preparation and descriptive segmentation
//! - [`clv_prep`]: Prepare raw transaction logs, subscription histories, and Gregorian civil dates
//!   into CBS, BG/BB, sBG cohort survivor, and RFM inputs.
//! - [`rfm`]: Descriptive Recency, Frequency, and Monetary bands (independent or nested; `1` = best).
//! - [`clustering`]: Feature standardization, K-means++ clustering, Ward's hierarchical linkage,
//!   silhouette validation, and cluster profiling.
//! - [`positioning`]: PCA perceptual maps (Gabriel biplots) and external preference vectors
//!   (PREFMAP).
//!
//! ## Customer lifetime value and retention models
//! - [`clv`]: Constant-margin infinite, finite, and window CLV multiples, annual-to-period
//!   retention and discount conversion, and `DET × spend × margin`.
//! - [`clv_extended`]: Time-varying schedule CLV, growing-margin CLV with analytical elasticities, and
//!   unified discounted residual CLV across BG/NBD, Pareto/NBD, BG/CNBD-k, BG/BB, and sBG.
//! - [`bgnbd`]: Continuous-time noncontractual purchasing (BG/NBD) with multi-start fits, nine
//!   limit models, a large-sample log-parameter covariance from the analytical Hessian, and enclosed forecasts.
//! - [`bgnbd_complaints`]: BG/NBD extended with same-day and lagged customer complaints (Van Oest
//!   and Knox 2011) and the Modified BG/NBD (Batislam, Denizel, and Filiztekin 2007, not opened; Wagner and
//!   Hoppe 2008, not opened), with closed-form likelihoods, deterministic quadrature forecasts, discounted
//!   expected residual purchases, and multi-start MLE fits.
//! - [`pareto_nbd`]: Continuous-time noncontractual purchasing with purchase-independent dropout
//!   (Pareto/NBD) and discounted expected transactions.
//! - [`bgcnbdk`]: Continuous-time noncontractual purchasing with Erlang-`k` inter-purchase
//!   regularity (BG/CNBD-k) and AIC/BIC `k` selection.
//! - [`bgbb`]: Discrete-opportunity binary noncontractual purchasing (BG/BB) with fifteen limit
//!   models, multi-start Newton search, and discounted expected residual transactions.
//! - [`sbg`]: Discrete-time contractual retention (shifted beta-geometric) with `O(1)`
//!   long-horizon survival, certified discounted series, and mean-polarization boundary fits.
//! - [`exponential_gamma`]: Continuous-time contractual cancellation durations with survival,
//!   retention, median, and discounted remaining lifetime.
//! - [`gamma_gamma`]: Repeat-purchase spending (gamma-gamma) with population/conditional means and
//!   limit models.
//! - [`markov`]: Markov-chain customer migration CLV, state and stationary distributions,
//!   transition estimation, and multi-cohort customer equity.
//!
//! ## Financial valuation and campaign efficiency
//! - [`customer_equity`]: Exponential-ceiling acquisition and retention response curves,
//!   unconstrained and budget-constrained customer equity optimization, Pfeifer cost ratios,
//!   Return on Marketing Investment (ROMI), and allocation imbalance diagnostics.
//! - [`projections`]: Capital budgeting (NPV, IRR, payback, profitability index), multi-cohort
//!   accounting and P&L cash-flow projections with customer equity and enterprise valuation, and
//!   cohort unit economics.
//! - [`cost_metrics`]: Descriptive campaign cost ratios (CPM, CPC, cost per redemption, ROAS) with
//!   explicit numerical range checks.
//!
//! ## Pricing, product design, diffusion, and spatial competition
//! - [`pricing`]: Constant-elasticity, linear, and cross-price demand estimation, Lerner optimal
//!   pricing, Van Westendorp Price Sensitivity Meter, and Gabor-Granger price-demand ladders.
//! - [`bundling`]: Two-good commodity bundling (Pure Components, Pure Bundling, Mixed Bundling by
//!   vertex search) with monopoly welfare and deadweight-loss diagnostics, plus reference-dependent
//!   transaction utility, loss aversion, and bundle perceived-savings decomposition.
//! - [`conjoint`]: Ratings-based full-profile conjoint part-worths, choice simulation,
//!   source-of-volume cannibalization, and optimal product design search.
//! - [`bass`]: Bass new-product diffusion curves, nonlinear least-squares estimation with
//!   asymptotic standard errors, peak timing, and purchase-intent adjustment.
//! - [`reach`]: Huff spatial trade areas and new-store cannibalization, Multiplicative Competitive
//!   Interaction (MCI) market-share competition and elasticities, and Duplication of Purchase brand
//!   switching.
//!
//! ## Attribution, media response, and budget allocation
//! - [`adstock`]: Geometric advertising carryover and half-life.
//! - [`allocation`]: Parametric market response curves (ADBUDG, exponential, logistic, Hill),
//!   anchor and least-squares calibration, and multi-channel profit or fixed-budget optimization.
//! - [`attribution`]: Rule-based (first-touch, last-touch, linear, position-based, time-decay),
//!   Markov-chain removal-effect, and Shapley multi-touch marketing attribution.
//!
//! ## Experimentation, decision analysis, funnels, and targeting
//! - [`experiment`]: A/B testing with Wilson and Newcombe intervals, z/chi-square/G-tests, sample
//!   ratio mismatch (SRM), Welch t-test, CUPED and Lin (2013) HC2/HC3 ANCOVA variance reduction,
//!   classical and Welch one-way ANOVA, canonical 2x2 difference-in-differences (HC2, HC3, and
//!   one-way CR1 cluster-robust standard errors), Bonferroni/Holm/Benjamini-Hochberg multiplicity
//!   adjustments, and power/MDE sizing.
//! - [`decision`]: Finite-state Bayesian decision analysis and Value of Information (Raiffa &
//!   Schlaifer 1961; Howard 1966): prior EMV/EOL analysis, EVPI, discrete Bayes updating, EVSI,
//!   ENGS, binomial test-market EVSI, and optimal test-market sample sizing.
//! - [`funnel`]: Multi-step conversion funnels with Wilson score intervals, right-censored
//!   Kaplan-Meier survival curves (Greenwood SE, Nelson-Aalen cumulative hazard, median survival,
//!   and restricted mean survival time), and the Mantel-Haenszel log-rank test.
//! - [`targeting`]: Lift and gains tables, tie-aware AUROC, Gini, and KS separation,
//!   profit-driven cutoff curves, Qini uplift curves, and Brier/Murphy calibration diagnostics.
//! - [`beta_binomial`]: Conjugate Beta-Binomial posterior rate intervals and predictive
//!   response-count distributions.
//!
//! ## Survey research, recommendations, and econometrics
//! - [`tracking`]: Weighted survey inference, Kish effective sample size and design effect,
//!   two-wave proportion and mean change tests with optional panel overlap, Cochran-Armitage
//!   multi-wave linear trend test, and Net Promoter Score (NPS) inference.
//! - [`measure`]: Psychometric scale reliability (Cronbach's alpha, McDonald's omega total),
//!   factorability tests (KMO, Bartlett's test of sphericity), exploratory factor analysis with
//!   Varimax rotation, and Thomson regression factor scores.
//! - [`driver`]: Standardized OLS key driver regression with VIF multicollinearity diagnostics,
//!   Johnson relative weights, full-subset LMG/Shapley `R^2` decomposition, and Importance-Performance
//!   Analysis.
//! - [`recommend`]: Pairwise market basket association rules (exact Fisher and Pearson chi-square
//!   tests) and item-item collaborative filtering similarities and top-K recommendations.
//! - [`logistic`]: Binary logistic regression with separation screening and exact verification of
//!   candidate directions (`check_separation`), hardened standardization, event-count diagnostics, Firth
//!   (1993, not opened) Jeffreys-prior penalized MLE, and profile penalized likelihood-ratio tests.
//! - [`panel`]: One-way panel regressions (pooled OLS, entity fixed effects, Swamy-Arora random
//!   effects) with entity-clustered standard errors and the Hausman specification test.
//! - [`networks`]: Term co-occurrence networks, weighted modularity, and greedy/Louvain community
//!   detection.
//!
//! ## Time-series demand forecasting
//! - [`ets`]: Additive-error exponential smoothing (optional trend, damping, additive seasons) and
//!   coefficient fits.
//! - [`tsb`]: Teunter-Syntetos-Babai intermittent demand filtering and constant-rate forecasting.
//!
//! # Fitted models and qualification
//!
//! The six core lifetime and spending models ([`bgnbd`], [`bgbb`], [`pareto_nbd`], [`sbg`],
//! [`exponential_gamma`], and [`gamma_gamma`]) have free functions that evaluate explicitly supplied
//! parameters, and a `Fit` whose methods of the same names check the fit's [`FitStatus`], answering
//! from the fit or its kept limit model when qualified and refusing otherwise. Free functions check
//! parameter validity rather than fit quality: given parameters from an unqualified fit, they still
//! evaluate the formula. Newer extensions in [`bgcnbdk`] and [`bgnbd_complaints`] return fit structs
//! with a `converged: bool` diagnostic instead of [`FitStatus`].
//!
//! # Optional feature `serde`
//!
//! The feature `serde`, off by default, derives `serde::Serialize` and `serde::Deserialize` on the
//! parameters and histories of the lifetime and spending models ([`bgnbd`], [`bgbb`],
//! [`pareto_nbd`], [`sbg`], [`exponential_gamma`], and [`gamma_gamma`]), on their predictions, on
//! `bgbb::DiscountedTransactions`, `sbg::DiscountedLifetime`, `sbg::MeanPolarization`,
//! `sbg::HeterogeneityTest`, `sbg::MeanPolarizationFit`, `rfm::RfmScore`, `logistic::Coefficient`,
//! `logistic::Definition`, `logistic::BinaryPredictorCounts`, `logistic::EventCountDiagnostic`,
//! `logistic::SeparationDiagnostic`, `logistic::FirthFit`, `logistic::ProfileLrTest`, the data
//! types of [`allocation`] (`allocation::ResponseCurve`, `allocation::ChannelSpec`,
//! `allocation::AllocationResult`), the [`bass`] data types (`bass::BassParams`,
//! `bass::BassStdErrors`, `bass::BassFit`, and `bass::IntentAdjustment`), and the public
//! configuration and result types of [`attribution`],
//! [`bgcnbdk`], [`bgnbd_complaints`], [`bundling`], [`clustering`], [`clv_extended`], [`clv_prep`], [`conjoint`],
//! [`customer_equity`], [`decision`], [`driver`], [`experiment`], [`funnel`], [`markov`],
//! [`measure`], [`panel`], [`positioning`], [`pricing`], [`projections`], [`reach`],
//! [`recommend`], [`targeting`], and [`tracking`]. A history read without a `weight`
//! gets weight 1. The BG/NBD, BG/BB, Pareto/NBD, sBG, exponential-gamma, and gamma-gamma fits
//! derive `Serialize` only, so that a fit read from a file cannot pass the checks of the methods
//! that require a qualified fit. The types that describe those six fits, such as their limit
//! models, diagnostics and fit statuses, also derive `Serialize` only. The other public types, such
//! as `ets::Parameters`, `tsb::Estimate`, `beta_binomial::Posterior` and `bgbb::FitOptions`,
//! derive neither trait. Errors are not serialized. Field names match the documentation; a
//! change to the format comes only in a minor release, with a changelog entry.
//!
//! A finite `f64` comes back unchanged if the writer prints its shortest round-trip decimal
//! and the reader rounds correctly to the nearest `f64`. Longer decimals can also round to
//! the same value. `serde_json` writes the short form. Enable its `float_roundtrip` feature
//! for correctly rounded reads. Without it a value can come back as a different `f64`, usually
//! the neighbouring one, and that can change a comparison or a decision.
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

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
pub mod adstock;
pub mod allocation;
pub mod attribution;
pub mod bass;
pub mod beta_binomial;
pub mod bgbb;
pub mod bgcnbdk;
pub mod bgnbd;
pub mod bgnbd_complaints;
pub mod bundling;
mod cholesky;
pub mod clustering;
pub mod clv;
pub mod clv_extended;
pub mod clv_prep;
pub mod conjoint;
pub mod cost_metrics;
pub mod customer_equity;
pub mod decision;
pub mod driver;
pub mod ets;
pub mod experiment;
pub mod exponential_gamma;
mod exponential_integral;
mod fit_screen;
mod fit_status;
pub use fit_status::{FitStatus, ModelLimit, StallReason};
pub mod funnel;
pub mod gamma_gamma;
pub mod logistic;
pub mod markov;
pub mod measure;
pub mod networks;
mod optimizer;
pub mod panel;
pub mod pareto_nbd;
pub mod positioning;
pub mod pricing;
pub mod projections;
// The fixed proptest configuration of the repository's property tests.
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/property_config.rs"]
mod property_config;
pub mod reach;
pub mod recommend;
pub mod rfm;
pub mod sbg;
mod separation;
pub mod targeting;
pub mod tracking;
pub mod tsb;

/// Why a call refused. Read it with [`Error::kind`].
///
/// The kind is the stable part of an [`Error`]: a refusal keeps its kind between releases, and a
/// change of kind is named in the changelog. The message text may change in any release. New kinds
/// may be added in a minor release, so a `match` on a kind needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// An argument is outside the domain the function admits: not finite, negative where it must
    /// not be, of the wrong length, inconsistent with another argument, or empty where a value is
    /// needed.
    InvalidInput,
    /// A result or a step on the way to it lies outside the range of finite binary64 numbers the
    /// method supports, for example an overflow.
    OutOfRange,
    /// The exact result is not zero, but its magnitude lies below the range where the crate vouches
    /// for its accuracy: below `f64::MIN_POSITIVE`, or a subnormal number with too few bits for the
    /// stated tolerance. Where the function's documentation says so, [`Error::value`] gives the
    /// computed value, which can be a subnormal number or zero.
    BelowNormal,
    /// The crate cannot compute the value to the accuracy it states for these inputs.
    InsufficientPrecision,
    /// The model quantity is infinite for these inputs, for example a series that diverges.
    NotConvergent,
    /// The input exceeds a work, memory, term or size limit of the function. The limits that have a
    /// public constant may rise in any release and fall only in a minor release.
    WorkLimit,
    /// A fit could not calculate the likelihood of the supplied histories at a point it needed.
    LikelihoodNotComputable,
    /// A checked method was called on a fit that did not qualify for it.
    FitNotQualified,
    /// The data do not determine the estimate: the likelihood has no maximum at finite
    /// coefficients, or the maximum lies too far out for the method to report it.
    NotIdentified,
    /// An iterative search stopped without meeting its stopping rule, and the function refuses
    /// instead of returning the point it reached.
    SearchFailed,
}

/// Where a fitted parameter lies in the search box, as a fit's `diagnostics()` reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum Bound {
    /// More than the model's margin inside both bounds.
    Interior,
    /// Within the margin of the lower bound.
    Lower,
    /// Within the margin of the upper bound.
    Upper,
}
impl Bound {
    /// The side of each coordinate of `x` in the box `bounds`, with `margin` the distance that counts as
    /// at a bound; `inclusive` says whether a coordinate exactly at the margin counts.
    pub(crate) fn of<const N: usize>(
        x: [f64; N],
        bounds: (f64, f64),
        margin: f64,
        inclusive: bool,
    ) -> [Self; N] {
        x.map(|v| {
            let (low, high) = if inclusive {
                (v <= bounds.0 + margin, v >= bounds.1 - margin)
            } else {
                (v < bounds.0 + margin, v > bounds.1 - margin)
            };
            if low {
                Self::Lower
            } else if high {
                Self::Upper
            } else {
                Self::Interior
            }
        })
    }
}

/// A refusal: its [`ErrorKind`], a readable message and, for some kinds, the computed value.
///
/// `Display` gives the message. The message text may change in any release; match on
/// [`Error::kind`] instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Error {
    kind: ErrorKind,
    message: &'static str,
    value: Option<f64>,
    status: Option<FitStatus>,
}
impl Error {
    /// Why the call refused.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }
    /// The computed value that the function did not return, where its documentation names one.
    /// In this version, only [`ErrorKind::BelowNormal`] refusals carry a value.
    pub fn value(&self) -> Option<f64> {
        self.value
    }
    /// The status of the fit, for an [`ErrorKind::FitNotQualified`] refusal of a checked method.
    pub fn fit_status(&self) -> Option<FitStatus> {
        self.status
    }
    pub(crate) const fn new(kind: ErrorKind, message: &'static str) -> Self {
        Self {
            kind,
            message,
            value: None,
            status: None,
        }
    }
    pub(crate) const fn not_qualified_with(message: &'static str, status: FitStatus) -> Self {
        Self {
            kind: ErrorKind::FitNotQualified,
            message,
            value: None,
            status: Some(status),
        }
    }
    pub(crate) const fn invalid(message: &'static str) -> Self {
        Self::new(ErrorKind::InvalidInput, message)
    }
    pub(crate) const fn out_of_range(message: &'static str) -> Self {
        Self::new(ErrorKind::OutOfRange, message)
    }
    pub(crate) const fn below_normal(message: &'static str, value: f64) -> Self {
        Self {
            kind: ErrorKind::BelowNormal,
            message,
            value: Some(value),
            status: None,
        }
    }
    pub(crate) const fn below_normal_unvalued(message: &'static str) -> Self {
        Self::new(ErrorKind::BelowNormal, message)
    }
    pub(crate) const fn precision(message: &'static str) -> Self {
        Self::new(ErrorKind::InsufficientPrecision, message)
    }
    pub(crate) const fn not_convergent(message: &'static str) -> Self {
        Self::new(ErrorKind::NotConvergent, message)
    }
    pub(crate) const fn work_limit(message: &'static str) -> Self {
        Self::new(ErrorKind::WorkLimit, message)
    }
    pub(crate) const fn likelihood(message: &'static str) -> Self {
        Self::new(ErrorKind::LikelihoodNotComputable, message)
    }
    pub(crate) const fn not_identified(message: &'static str) -> Self {
        Self::new(ErrorKind::NotIdentified, message)
    }
    pub(crate) const fn search_failed(message: &'static str) -> Self {
        Self::new(ErrorKind::SearchFailed, message)
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message)
    }
}
impl std::error::Error for Error {}

// The weight of a history read without one: a single customer.
#[cfg(feature = "serde")]
fn unit_weight() -> f64 {
    1.
}

// Compare a result with the refusal message a unit test expects.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct Refused(pub(crate) &'static str);
#[cfg(test)]
impl<T> PartialEq<Refused> for Result<T, Error> {
    fn eq(&self, other: &Refused) -> bool {
        matches!(self, Err(e) if e.message == other.0)
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
