//! How the search of a fitted model ended: the shared status type.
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

/// How the search of a fit ended, and what the point it returned is.
///
/// A fit that returns a point returns it, with its likelihood, whatever its
/// status. The status says what that point is, whether the checked forecasts of
/// the fit answer, and whether a covariance can come with it:
///
/// | Status | The returned parameters | Checked forecasts | Covariance |
/// |---|---|---|---|
/// | [`InteriorMaximum`](Self::InteriorMaximum) | Estimates | Answer | Only with this status, and not always |
/// | [`AtModelLimit`](Self::AtModelLimit) | Only what the named limit model has | Answer, unless the fit's documentation says otherwise | None |
/// | [`BoxLimited`](Self::BoxLimited) | Not estimates | Refuse | None |
/// | [`NotIdentified`](Self::NotIdentified) | Only the part the data fix | Refuse | None |
/// | [`Stalled`](Self::Stalled) | Not estimates | Refuse | None |
///
/// [`is_qualified`](Self::is_qualified) says whether the checked forecasts
/// can answer; a fit's documentation names a qualified status at which its
/// checked forecasts still refuse. At [`AtModelLimit`](Self::AtModelLimit) a
/// BG/NBD fit answers from its limit model, with a warning that names the
/// limit ([`bgnbd::Fit::predict`](crate::bgnbd::Fit::predict)).
/// An sBG fit does the same in each of its checked forecasts, which return
/// the value with the warning ([`sbg::FitForecast`](crate::sbg::FitForecast)),
/// an exponential-gamma fit does the same
/// ([`exponential_gamma::FitForecast`](crate::exponential_gamma::FitForecast)),
/// a BG/BB fit does the same
/// ([`bgbb::FitForecast`](crate::bgbb::FitForecast)),
/// a Pareto/NBD fit does the same
/// ([`pareto_nbd::FitForecast`](crate::pareto_nbd::FitForecast)),
/// and a gamma-gamma fit answers from its limit model as a
/// [`gamma_gamma::FitMean`](crate::gamma_gamma::FitMean)
/// ([`gamma_gamma::Fit::population_mean`](crate::gamma_gamma::Fit::population_mean),
/// [`gamma_gamma::Fit::conditional_mean`](crate::gamma_gamma::Fit::conditional_mean)).
/// A fit that has no point to return is not a status: it is an
/// [`Error`](crate::Error).
///
/// A fit decides its status by the tests that its documentation names, and the
/// status says no more than those tests show. In particular, a fit whose tests
/// do not look for a rise of the likelihood toward a model limit can report
/// [`InteriorMaximum`](Self::InteriorMaximum) at a point on the way to such a
/// limit, where its parameters are not estimates.
///
/// [`bgnbd::Fit::status`](crate::bgnbd::Fit::status) reports this status; its
/// documentation says which values a BG/NBD fit reports, by which tests, and
/// what those tests do not test.
/// [`sbg::Fit::status`](crate::sbg::Fit::status) reports it as well; its
/// documentation says the same for an sBG fit.
/// [`exponential_gamma::Fit::status`](crate::exponential_gamma::Fit::status)
/// reports it too, and "The status of a fit" in the documentation of
/// [`exponential_gamma::fit`](crate::exponential_gamma::fit) gives its rules;
/// at [`AtModelLimit`](Self::AtModelLimit) its checked forecasts answer from
/// its limit model, with a warning that names the limit
/// ([`exponential_gamma::FitForecast`](crate::exponential_gamma::FitForecast)).
/// [`gamma_gamma::Fit::status`](crate::gamma_gamma::Fit::status) reports it
/// for a gamma-gamma fit; "The status of a fit" in the module documentation of
/// [`gamma_gamma`](crate::gamma_gamma) gives its rules, and its checked means
/// return [`gamma_gamma::FitMean`](crate::gamma_gamma::FitMean), answering at
/// [`InteriorMaximum`](Self::InteriorMaximum) and, with a warning that names
/// the limit, at [`AtModelLimit`](Self::AtModelLimit).
/// [`bgbb::Fit::status`](crate::bgbb::Fit::status) reports it for a BG/BB
/// fit; "The status of a fit" in the module documentation of
/// [`bgbb`](crate::bgbb) gives its rules, and its checked forecasts
/// ([`bgbb::Fit::predict`](crate::bgbb::Fit::predict),
/// [`bgbb::Fit::discounted_expected_purchases`](crate::bgbb::Fit::discounted_expected_purchases))
/// return [`bgbb::FitForecast`](crate::bgbb::FitForecast), answering at
/// [`InteriorMaximum`](Self::InteriorMaximum) and, with a warning that names
/// the limit, at [`AtModelLimit`](Self::AtModelLimit).
/// [`pareto_nbd::Fit::status`](crate::pareto_nbd::Fit::status) reports it for
/// a Pareto/NBD fit; "Status of the fit" in the module documentation of
/// [`pareto_nbd`](crate::pareto_nbd) gives its rules, and its checked
/// forecasts ([`pareto_nbd::Fit::predict`](crate::pareto_nbd::Fit::predict),
/// [`pareto_nbd::Fit::discounted_expected_purchases`](crate::pareto_nbd::Fit::discounted_expected_purchases))
/// return [`pareto_nbd::FitForecast`](crate::pareto_nbd::FitForecast),
/// answering at [`InteriorMaximum`](Self::InteriorMaximum) and, with a warning
/// that names the limit, at [`AtModelLimit`](Self::AtModelLimit).
/// Every fitted lifetime and spending model and the ETS fit report this status:
/// [`bgnbd::Fit::status`](crate::bgnbd::Fit::status),
/// [`bgbb::Fit::status`](crate::bgbb::Fit::status),
/// [`pareto_nbd::Fit::status`](crate::pareto_nbd::Fit::status),
/// [`sbg::Fit::status`](crate::sbg::Fit::status),
/// [`exponential_gamma::Fit::status`](crate::exponential_gamma::Fit::status),
/// [`gamma_gamma::Fit::status`](crate::gamma_gamma::Fit::status), and
/// [`ets::Fit::status`](crate::ets::Fit::status).
///
/// The enum is `#[non_exhaustive]`: a `match` on it needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum FitStatus {
    /// The tests that the fit's documentation names find the returned point to
    /// be, to the search's own tolerance, a maximum of the likelihood strictly
    /// inside the search box.
    ///
    /// The status is only as strong as those tests: where they do not look for
    /// a rise toward a model limit, a point on the way to that limit at which
    /// the search stopped just inside a wall can have this status, and its
    /// parameters are then not estimates. Where the point is such a maximum, it
    /// is a local one: nothing proves that it is the highest, and the
    /// parameters are estimates. The checked forecasts answer. A covariance
    /// comes only with this status, and a fit with this status can still lack
    /// one; each fit's documentation says when.
    InteriorMaximum,
    /// The likelihood is higher at a simpler form of the model, which the
    /// [`ModelLimit`] names, than at the returned point.
    ///
    /// The returned point often lies on the way to that limit; where the search
    /// stopped depends on the search box and on rounding. The quantities that
    /// the limit model has are estimates; each fit's documentation says where
    /// it reports them. A parameter that runs toward the limit is not an
    /// estimate: it reads only as "at least this large" or "at most this
    /// small". The checked forecasts answer unless the fit's documentation says
    /// otherwise; BG/NBD, BG/BB, Pareto/NBD, sBG, exponential-gamma and
    /// gamma-gamma fits answer from the limit model, not from the returned
    /// point, with a warning that names the limit. No covariance: the maximum
    /// lies at the edge of the parameter range, where the score is not zero.
    AtModelLimit(ModelLimit),
    /// The search ended on a wall of its search box, at a point that the fit
    /// does not report as a model limit.
    ///
    /// A higher likelihood can lie beyond the wall, at a finite point that the
    /// box leaves out or toward a limit of the model; each fit's documentation
    /// says how far it tells these apart. The parameters are an effect of where
    /// the box ends, not estimates. The checked forecasts refuse. No
    /// covariance.
    BoxLimited,
    /// The data leave a combination of the parameters free: every value along
    /// some direction has the same likelihood, so no point is an isolated
    /// maximum.
    ///
    /// Only the part that the data fix is an estimate, for example the ratio
    /// `a / b` of a BG/NBD fit on data in which no customer has three or more
    /// repeat purchases, or two with the last before the end of observation.
    /// The checked forecasts refuse, because equally
    /// supported parameters give different forecasts. No covariance: the
    /// information has a zero direction. Each fit's documentation names the
    /// data that give this status.
    NotIdentified,
    /// The search ended at a point that is none of the above; the
    /// [`StallReason`] says why.
    ///
    /// The parameters are not estimates. The checked forecasts refuse. No
    /// covariance.
    Stalled(StallReason),
}

impl FitStatus {
    /// Whether the status is [`InteriorMaximum`](Self::InteriorMaximum), the
    /// only status that can come with a covariance.
    pub fn is_interior(self) -> bool {
        self == Self::InteriorMaximum
    }
    /// Whether the checked forecasts of a fit with this status can answer:
    /// [`InteriorMaximum`](Self::InteriorMaximum) and every
    /// [`AtModelLimit`](Self::AtModelLimit). The other statuses refuse. A
    /// fit's documentation names a qualified status at which its checked
    /// forecasts still refuse.
    pub fn is_qualified(self) -> bool {
        matches!(self, Self::InteriorMaximum | Self::AtModelLimit(_))
    }
}

impl std::fmt::Display for FitStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InteriorMaximum => f.write_str("interior maximum inside the search box"),
            Self::AtModelLimit(limit) => write!(f, "at model limit: {limit}"),
            Self::BoxLimited => f.write_str("a parameter reached a bound of the search box"),
            Self::NotIdentified => f.write_str("not identified from the supplied data"),
            Self::Stalled(reason) => write!(f, "stalled: {reason}"),
        }
    }
}

/// A simpler form of a model toward which its likelihood can rise, named by
/// [`FitStatus::AtModelLimit`].
///
/// "Dropout" stands for leaving the customer base in a transaction model and
/// for churn or cancellation in a contract model. Each value describes the
/// limit in the models where it is defined. A BG/NBD fit reports
/// [`NoDropout`](Self::NoDropout), [`CommonDropout`](Self::CommonDropout),
/// [`PolarizedDropout`](Self::PolarizedDropout) and
/// [`CommonPurchaseRate`](Self::CommonPurchaseRate)
/// ([`bgnbd::Fit::status`](crate::bgnbd::Fit::status)); it fits the model of
/// [`ImmediateDropout`](Self::ImmediateDropout) only on data that it reports
/// as [`FitStatus::NotIdentified`], so it never names that limit.
/// An sBG fit reports [`NoDropout`](Self::NoDropout),
/// [`CommonDropout`](Self::CommonDropout),
/// [`PolarizedDropout`](Self::PolarizedDropout) and
/// [`ImmediateDropout`](Self::ImmediateDropout)
/// ([`sbg::Fit::status`](crate::sbg::Fit::status)), and its checked
/// forecasts answer at each from the kept limit model, with a warning that
/// names the limit. An exponential-gamma fit reports
/// [`NoDropout`](Self::NoDropout) and [`CommonDropout`](Self::CommonDropout)
/// ([`exponential_gamma::Fit::status`](crate::exponential_gamma::Fit::status)).
/// A gamma-gamma fit reports [`CommonSpendRate`](Self::CommonSpendRate) and
/// [`NoSpendVariation`](Self::NoSpendVariation)
/// ([`gamma_gamma::Fit::status`](crate::gamma_gamma::Fit::status)).
/// A BG/BB fit reports [`NoDropout`](Self::NoDropout),
/// [`CommonDropout`](Self::CommonDropout),
/// [`PolarizedDropout`](Self::PolarizedDropout),
/// [`CommonPurchaseRate`](Self::CommonPurchaseRate),
/// [`PolarizedPurchase`](Self::PolarizedPurchase) and
/// [`CertainPurchase`](Self::CertainPurchase)
/// ([`bgbb::Fit::status()`](crate::bgbb::Fit::status)); both
/// [`ImmediateDropout`](Self::ImmediateDropout) and zero purchase probability
/// require every counted history to have zero purchases, which the fit reports
/// as [`FitStatus::NotIdentified`]. A Pareto/NBD fit reports
/// [`NoDropout`](Self::NoDropout), [`CommonDropout`](Self::CommonDropout) and
/// [`CommonPurchaseRate`](Self::CommonPurchaseRate)
/// ([`pareto_nbd::Fit::status`](crate::pareto_nbd::Fit::status), with the
/// exact fitted limit carried in
/// [`pareto_nbd::Fit::limit_model`](crate::pareto_nbd::Fit::limit_model)).
/// The other fitted models of this crate report none.
///
/// The enum is `#[non_exhaustive]`: a `match` on it needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum ModelLimit {
    /// No customer leaves: the dropout probability or rate of every customer
    /// goes to zero.
    NoDropout,
    /// Every customer has the same dropout probability or rate: the spread of
    /// dropout across customers goes to zero.
    CommonDropout,
    /// Customers either never leave or leave at the first chance.
    PolarizedDropout,
    /// Every customer leaves at the first chance.
    ImmediateDropout,
    /// Every customer buys at the same rate, or with the same probability at
    /// each opportunity.
    CommonPurchaseRate,
    /// In a model of purchase opportunities, such as BG/BB: customers either
    /// buy at every opportunity or at none.
    PolarizedPurchase,
    /// In a model of purchase opportunities, such as BG/BB: every customer buys
    /// at every opportunity.
    CertainPurchase,
    /// In a spending model, such as gamma-gamma: every customer has the same
    /// spending rate.
    ///
    /// A gamma-gamma fit reports it with its limit model
    /// [`gamma_gamma::LimitModel::CommonSpendRate`](crate::gamma_gamma::LimitModel::CommonSpendRate).
    CommonSpendRate,
    /// In a spending model, such as gamma-gamma: all of a customer's purchases
    /// have the same value.
    ///
    /// A gamma-gamma fit reports it with its limit model
    /// [`gamma_gamma::LimitModel::NoSpendVariation`](crate::gamma_gamma::LimitModel::NoSpendVariation).
    NoSpendVariation,
}

impl std::fmt::Display for ModelLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NoDropout => "no dropout",
            Self::CommonDropout => "common dropout",
            Self::PolarizedDropout => "polarized dropout",
            Self::ImmediateDropout => "immediate dropout",
            Self::CommonPurchaseRate => "common purchase rate",
            Self::PolarizedPurchase => "polarized purchase",
            Self::CertainPurchase => "certain purchase",
            Self::CommonSpendRate => "common spend rate",
            Self::NoSpendVariation => "no spend variation",
        })
    }
}

/// Why a search counts as [`FitStatus::Stalled`].
///
/// The enum is `#[non_exhaustive]`: a `match` on it needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum StallReason {
    /// The search did not meet its stopping rule.
    SolverExhausted,
    /// The search stopped, and the derivatives at the returned point say that
    /// it is not a maximum.
    Nonstationary,
    /// The derivatives at the returned point could not be estimated reliably.
    UnstableScore,
    /// The likelihood could not be calculated at a point that the search
    /// needed.
    NonfiniteObjective,
}

impl std::fmt::Display for StallReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::SolverExhausted => "the search stopped without meeting its stopping rule",
            Self::Nonstationary => "the likelihood is not stationary at the point reached",
            Self::UnstableScore => {
                "the derivatives of the likelihood could not be estimated reliably"
            }
            Self::NonfiniteObjective => {
                "the likelihood could not be calculated at a point the search needed"
            }
        })
    }
}
