//! Targeting evaluation, lift and gains tables, uplift (Qini) curves, and probability calibration
//! diagnostics.
//!
//! This module implements pure mathematical and statistical diagnostics for binary response and
//! uplift scoring models:
//!
//! - **Ranking, lift, gains, and discrimination** ([`lift_table`], [`auroc_and_gini`]):
//!   order-invariant decile or quantile lift and cumulative gains tables, tie-aware
//!   Wilcoxon-Mann-Whitney AUROC, Gini coefficient (`2 * AUROC - 1`), and two-sample
//!   Kolmogorov-Smirnov separation across distinct score thresholds.
//! - **Profit-driven targeting** ([`minimum_profitable_probability`], [`targeting_profit_curve`]):
//!   rounded break-even probability `p* = contact_cost / positive_margin`, threshold-level expected
//!   and realized profit curves, the theoretical `p*` targeting slice, the empirical
//!   maximum-profit depth, realized ROI, and incremental profit over blanket targeting and
//!   no-contact baselines.
//! - **Uplift evaluation** ([`qini_curve`]):
//!   randomized A/B experiment Qini curves (gains charts for uplift) with one point per distinct
//!   score, per-bin treatment and control response rates and observed uplift, the area above
//!   random targeting, and its ratio to the same area of the perfect curve.
//! - **Probability calibration** ([`calibration_diagnostics`]):
//!   unbinned Brier score, Brier Skill Score, Murphy's binned decomposition into
//!   reliability, resolution, and uncertainty alongside within-bin variance and covariance,
//!   Expected Calibration Error (ECE), and Maximum Calibration Error (MCE).
//! - **Segment-level RFM response analysis** ([`rfm_cell_response`]):
//!   order-invariant per-segment response rates, Wilson score confidence intervals,
//!   segment lift, expected profit per contact, and break-even targeting flags.
//! - **CART binary classification trees** ([`fit_classification_tree`], [`CartTree`]):
//!   deterministic pure-`std` recursive binary partitioning with Gini or binary cross-entropy
//!   impurity producing empirical leaf probabilities
//!   ready for [`auroc_and_gini`], [`lift_table`], and [`targeting_profit_curve`].
//! - **Resource-constrained uplift targeting & off-policy evaluation**
//!   ([`budgeted_uplift_knapsack`], [`fractional_uplift_allocation`], [`evaluate_policy_ope`]):
//!   0-1 budgeted uplift selection over integer costs, stochastic fractional allocation with
//!   variable per-unit resource costs, and holdout Inverse Propensity Scoring (IPS), Direct
//!   Method (DM), and Doubly Robust (DR) policy value estimation.
//!
//! # Sources and conventions
//!
//! - G. W. Brier (1950), "Verification of Forecasts Expressed in Terms of Probability",
//!   *Monthly Weather Review* 78(1), 1-3,
//!   <https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2>.
//!   Defines the quadratic probability score `BS = (1 / n) * sum_i (p_i - y_i)^2` for binary
//!   events (for two mutually exclusive classes, half the two-class form in Brier 1950; this
//!   crate uses the standard binary form in `[0, 1]`).
//! - A. H. Murphy (1973), "A New Vector Partition of the Probability Score",
//!   *Journal of Applied Meteorology* 12(4), 595-600,
//!   <https://doi.org/10.1175/1520-0450(1973)012%3C0595:ANVPOT%3E2.0.CO;2>.
//!   For continuous probabilities grouped into bins, [`calibration_diagnostics`] reports both
//!   the binned decomposition (`binned_brier_score = reliability - resolution + uncertainty`)
//!   and the unbinned Brier score, linked by
//!   `brier_score = binned_brier_score + within_bin_variance - 2 * within_bin_covariance`.
//! - J. A. Hanley and B. J. McNeil (1982, not opened), "The Meaning and Use of the Area under a Receiver
//!   Operating Characteristic (ROC) Curve", *Radiology* 143(1), 29-36,
//!   <https://doi.org/10.1148/radiology.143.1.7063747>.
//!   [`auroc_and_gini`] counts concordances in `O(n log n)` using `u128` tie-grouped
//!   concordance counts with `0.5` credit for exact score ties.
//! - N. J. Radcliffe (2007), "Using Control Groups to Target on Predicted Lift: Building and
//!   Assessing Uplift Models", *Direct Marketing Analytics Journal* 1, 14-21.
//!   [`qini_curve`] follows its Section 4.2: equation (6) estimates the incremental conversions
//!   of a segment as `R_t - R_c * N_t / N_c` with the treated and control sizes of that segment,
//!   and the section's footnote recommends estimating the cumulative uplift at each point
//!   directly on the prefix up to that point. So each point is
//!   `Q(phi) = Y_T(phi) - Y_C(phi) * N_T(phi) / N_C(phi)`. Section 4.2 also defines Q as the area
//!   above the diagonal divided by that of an optimum curve;
//!   `area_ratio_to_perfect_curve` divides by the perfect curve as scikit-uplift draws it
//!   instead, and is not that Q.
//! - E. B. Wilson (1927), "Probable Inference, the Law of Succession, and Statistical Inference",
//!   *Journal of the American Statistical Association* 22(158), 209-212,
//!   <https://doi.org/10.1080/01621459.1927.10502953>, for per-segment Wilson score intervals in
//!   [`rfm_cell_response`].
//! - L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone (1984, not opened), *Classification and
//!   Regression Trees*, Wadsworth.
//! - A. R. Luedtke and M. J. van der Laan (2016), "Optimal Individualized Treatments in
//!   Resource-Limited Settings," *International Journal of Biostatistics* 12(1), 283-303,
//!   <https://doi.org/10.1515/ijb-2015-0007> (author manuscript PMC6052884: Sec. 2 eqs. 1-4,
//!   Theorems 1-2; Sec. 8 variable resource costs).
//! - M. Dudík, J. Langford, and L. Li (2011), "Doubly Robust Policy Evaluation and Learning,"
//!   *Proceedings of the 28th International Conference on Machine Learning (ICML)*, 1097-1104
//!   (author manuscript `https://arxiv.org/pdf/1103.4601`: Sec. 2.1 p. 2 IPS, Sec. 2.2 eq. 1 p. 3
//!   DR, Theorems 1-2 pp. 3-4).
//!
//! # Conventions and numerical formulation
//!
//! - **Signed zero and tie invariance:** All score and probability comparisons treat `-0.0` and
//!   `+0.0` as equal. The ranking functions group tied scores before computing counts:
//!   - [`auroc_and_gini`] awards `0.5` credit to exact score ties and evaluates the KS statistic
//!     only at distinct score boundaries, using `u128` counts and binary64 ratios.
//!   - [`lift_table`] and [`qini_curve`] partition `n` ranked observations into `n_bins` bins with
//!     the first `n % n_bins` bins receiving `n / n_bins + 1` observations and the rest receiving
//!     `n / n_bins`. Whenever a tie group straddles a bin boundary, each tied observation
//!     contributes its tie-group mean outcome (and tie-group treatment/control composition in
//!     [`qini_curve`]), so the bin table does not depend on arbitrary input row order. The points
//!     and areas of [`qini_curve`] use whole tie groups and do not depend on the bins.
//!   - [`targeting_profit_curve`] evaluates one curve point per distinct predicted probability
//!     threshold `t_g` (selecting all observations with `p_i >= t_g`). The theoretical cutoff
//!     selects observations with nonnegative exact expected net profit
//!     `p_i * positive_margin - contact_cost >= 0`, evaluated with fused multiply-add so rounded
//!     inputs just below `contact_cost / positive_margin` are not targeted at a loss. When
//!     multiple thresholds tie for the maximum realized profit, `empirical_optimal` chooses the
//!     smallest contacted count (including zero contacted when all thresholds yield nonpositive
//!     realized profit).
//! - **Calibration bins:** [`calibration_diagnostics`] uses `n_bins` equal-width intervals
//!   `[(k - 1) / n_bins, k / n_bins)` on `[0, 1]`, with the final bin closed at `1.0`. Bin
//!   assignment starts from `((p * n_bins as f64).floor() as usize).min(n_bins - 1)` and adjusts
//!   against the exact `f64` bin edges `(k as f64) / (n_bins as f64)` so every observation
//!   satisfies `lower <= p < upper` (or `lower <= p <= 1.0` in the final bin).
//! - **Compensated summation:** The profit curve uses Neumaier summation for cumulative probabilities.
//! - **Units:** Costs and margins in [`minimum_profitable_probability`] and
//!   [`targeting_profit_curve`] are plain real numbers in the caller's chosen unit; this module
//!   holds no currency types or accounting rules.
//!
//! ```
//! use marketing::targeting::{
//!     auroc_and_gini, calibration_diagnostics, lift_table, minimum_profitable_probability,
//!     qini_curve, targeting_profit_curve,
//! };
//!
//! let probs = [0.9, 0.7, 0.4, 0.2, 0.1];
//! let outcomes = [true, true, false, false, false];
//!
//! let disc = auroc_and_gini(&probs, &outcomes)?;
//! assert!((disc.auroc - 1.0).abs() < 1e-12);
//! assert!((disc.gini - 1.0).abs() < 1e-12);
//! assert!((disc.ks_statistic - 1.0).abs() < 1e-12);
//!
//! let lift = lift_table(&probs, &outcomes, 5)?;
//! assert!((lift.bins[0].lift - 2.5).abs() < 1e-12);
//!
//! let p_star = minimum_profitable_probability(10.0, 40.0)?;
//! assert!((p_star - 0.25).abs() < 1e-12);
//!
//! let profit = targeting_profit_curve(&probs, &outcomes, 10.0, 40.0)?;
//! assert_eq!(profit.theoretical_cutoff.contacted, 3);
//! assert_eq!(profit.empirical_optimal.contacted, 2);
//!
//! let cal = calibration_diagnostics(&probs, &outcomes, 5)?;
//! let murphy = cal.reliability - cal.resolution + cal.uncertainty;
//! assert!((cal.binned_brier_score - murphy).abs() < 1e-12);
//!
//! let uplift_scores = [0.4, 0.3, 0.1, -0.1];
//! let treated = [true, false, true, false];
//! let ab_outcomes = [true, false, false, true];
//! let qini = qini_curve(&uplift_scores, &treated, &ab_outcomes, 2)?;
//! // The first prefix holds no control observation, so it has no estimate.
//! assert_eq!(qini.points[0].incremental_conversions, None);
//! assert_eq!(qini.points[1].incremental_conversions, Some(1.0));
//! assert!((qini.area_above_random - 0.625).abs() < 1e-12);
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

mod policy;

pub use policy::{
    FractionalUpliftInput, FractionalUpliftResult, MAX_KNAPSACK_CELLS, MAX_TARGETING_CANDIDATES,
    OpeObservation, OpeResult, PolicyOpeInput, UpliftKnapsackInput, UpliftKnapsackResult,
    budgeted_uplift_knapsack, evaluate_policy_ope, fractional_uplift_allocation,
};

use crate::Error;
use crate::close_fit::on_paper;
use crate::exact_sum::ExactSum;

/// Largest admitted number of equal-width bins in [`calibration_diagnostics`].
pub const MAX_CALIBRATION_BINS: usize = 1_000_000;

const EMPTY_INPUT: Error = Error::invalid("targeting: input slices must not be empty");
const LENGTH_MISMATCH: Error = Error::invalid("targeting: input slices must have equal lengths");
const NONFINITE_SCORE: Error = Error::invalid("targeting: scores must be finite");
const INVALID_PROBABILITY: Error =
    Error::invalid("targeting: probabilities must be finite and in [0, 1]");
const INVALID_BINS: Error = Error::invalid("targeting: n_bins must satisfy 1 <= n_bins <= n_obs");
const ZERO_CALIBRATION_BINS: Error = Error::invalid("targeting: n_bins must be at least 1");
const TOO_MANY_CALIBRATION_BINS: Error =
    Error::work_limit("targeting: n_bins exceeds MAX_CALIBRATION_BINS");
const SINGLE_CLASS_OUTCOMES: Error = Error::not_identified(
    "targeting: outcomes must contain both positive and negative observations",
);
const NO_POSITIVE_OUTCOMES: Error =
    Error::not_identified("targeting: lift table requires at least one positive outcome");
const INVALID_CONTACT_COST: Error =
    Error::invalid("targeting: contact_cost must be finite and nonnegative");
const INVALID_POSITIVE_MARGIN: Error =
    Error::invalid("targeting: positive_margin must be finite and positive");
const UNPROFITABLE_ECONOMICS: Error = Error::invalid(
    "targeting: contact_cost exceeds positive_margin; break-even probability is outside [0, 1]",
);
const MISSING_EXPERIMENT_GROUP: Error = Error::not_identified(
    "targeting: uplift evaluation requires both treated and control observations",
);
const ARITHMETIC_OVERFLOW: Error =
    Error::out_of_range("targeting: intermediate or output value overflowed the supported range");

/// One bin (for example a decile) of a descending score [`LiftTable`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LiftBin {
    /// One-based bin index (`1` is the highest-scoring bin).
    pub bin: usize,
    /// Number of observations assigned to this bin.
    pub count: usize,
    /// Positive outcome count in this bin. This is a count converted to binary64 when no tied score
    /// straddles a bin boundary, and the order-invariant expected positive count otherwise.
    pub positives: f64,
    /// Positive response rate within this bin (`positives / count`).
    pub response_rate: f64,
    /// Bin lift relative to the overall base rate (`response_rate / base_rate`).
    pub lift: f64,
    /// Cumulative share of observations through this bin (`cum_count / n_obs`).
    pub cumulative_population_share: f64,
    /// Cumulative share of all positive outcomes captured through this bin (cumulative gains).
    pub cumulative_capture_rate: f64,
    /// Cumulative lift through this bin (`cumulative_capture_rate / cumulative_population_share`).
    pub cumulative_lift: f64,
    /// Lowest score assigned to this bin.
    pub min_score: f64,
    /// Highest score assigned to this bin.
    pub max_score: f64,
}

/// Decile or quantile lift and cumulative gains table.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LiftTable {
    /// Total number of observations.
    pub n_obs: usize,
    /// Total number of positive outcomes.
    pub total_positives: usize,
    /// Overall positive rate (`total_positives / n_obs`).
    pub base_rate: f64,
    /// Per-bin lift and cumulative gains metrics, ordered from highest-scoring bin (`bin = 1`)
    /// to lowest-scoring bin (`bin = n_bins`).
    pub bins: Vec<LiftBin>,
}

/// Ranking discrimination metrics for a binary outcome.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiscriminationMetrics {
    /// Tie-aware area under the ROC curve (Wilcoxon-Mann-Whitney statistic), in `[0, 1]`.
    pub auroc: f64,
    /// Gini coefficient (`2 * auroc - 1`), in `[-1, 1]`.
    pub gini: f64,
    /// Two-sample Kolmogorov-Smirnov maximum separation between cumulative positive and
    /// negative capture rates across distinct score thresholds, in `[0, 1]`.
    pub ks_statistic: f64,
    /// Total number of observations.
    pub n_obs: usize,
    /// Number of positive (`true`) outcomes.
    pub n_positives: usize,
    /// Number of negative (`false`) outcomes.
    pub n_negatives: usize,
}

/// One distinct probability threshold on a [`TargetingProfitCurve`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProfitCurvePoint {
    /// Predicted probability cutoff `t`: this point targets all observations with `p_i >= t`.
    pub threshold: f64,
    /// Cumulative number of observations targeted at this cutoff.
    pub cumulative_contacted: usize,
    /// Share of the population targeted (`cumulative_contacted / n_obs`).
    pub population_share: f64,
    /// Cumulative realized positive outcomes among targeted observations.
    pub cumulative_positives: usize,
    /// Expected net profit `positive_margin * sum(p_i) - contact_cost * cumulative_contacted`.
    pub expected_profit: f64,
    /// Realized net profit `positive_margin * cumulative_positives - contact_cost * cumulative_contacted`.
    pub realized_profit: f64,
    /// Total contact cost `contact_cost * cumulative_contacted`.
    pub total_cost: f64,
    /// Realized return on investment `realized_profit / total_cost`, or `None` when
    /// `total_cost == 0`.
    pub realized_roi: Option<f64>,
}

/// Summary of a targeting decision slice on a [`TargetingProfitCurve`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TargetingSlice {
    /// Lowest predicted probability included in the slice, or `None` when zero observations are
    /// targeted.
    pub threshold: Option<f64>,
    /// Number of observations targeted.
    pub contacted: usize,
    /// Share of the population targeted (`contacted / n_obs`).
    pub population_share: f64,
    /// Realized positive outcomes among targeted observations.
    pub positives: usize,
    /// Expected net profit of this slice.
    pub expected_profit: f64,
    /// Realized net profit of this slice.
    pub realized_profit: f64,
    /// Total contact cost of this slice (`contact_cost * contacted`).
    pub total_cost: f64,
    /// Realized ROI (`realized_profit / total_cost`), or `None` when `total_cost == 0`.
    pub realized_roi: Option<f64>,
    /// Realized profit minus blanket-targeting (`target all`) profit.
    pub incremental_profit_over_blanket: f64,
    /// Realized profit minus the no-contact (`0.0`) baseline.
    pub incremental_profit_over_none: f64,
}

/// Profit-driven targeting evaluation across predicted probability cutoffs.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TargetingProfitCurve {
    /// Total number of observations.
    pub n_obs: usize,
    /// Total realized positive outcomes across all observations.
    pub total_positives: usize,
    /// Contact cost per targeted observation.
    pub contact_cost: f64,
    /// Gross margin per positive outcome.
    pub positive_margin: f64,
    /// Break-even ratio `contact_cost / positive_margin`. Above one, no contact pays.
    pub break_even_probability: f64,
    /// Realized profit from contacting every observation (`target all`).
    pub blanket_profit: f64,
    /// Realized profit from contacting zero observations (`0.0`).
    pub target_none_profit: f64,
    /// Theoretical targeting slice based on the sign of net profit, before rounding the cutoff ratio.
    /// Its reported `expected_profit` is a rounded sum and can be slightly negative although
    /// every contacted observation has nonnegative expected net profit.
    pub theoretical_cutoff: TargetingSlice,
    /// Empirical maximum-realized-profit targeting slice across all distinct probability cutoffs
    /// and the zero-contact baseline (ties broken by smallest `contacted` count).
    pub empirical_optimal: TargetingSlice,
    /// Profit curve evaluated at every distinct predicted probability threshold in descending
    /// order.
    pub points: Vec<ProfitCurvePoint>,
}

/// One bin of a descending uplift [`QiniCurve`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QiniBin {
    /// One-based bin index (`1` is the highest predicted-uplift bin).
    pub bin: usize,
    /// Total number of observations (treated plus control) assigned to this bin.
    pub count: usize,
    /// Treated count, possibly fractional where a tie straddles bins.
    pub treated_count: f64,
    /// Control count, possibly fractional where a tie straddles bins.
    pub control_count: f64,
    /// Positive outcomes in the treatment group within this bin.
    pub treated_positives: f64,
    /// Positive outcomes in the control group within this bin.
    pub control_positives: f64,
    /// Treatment response rate (`treated_positives / treated_count`), or `None` when
    /// `treated_count == 0`.
    pub treated_response_rate: Option<f64>,
    /// Control response rate (`control_positives / control_count`), or `None` when
    /// `control_count == 0`.
    pub control_response_rate: Option<f64>,
    /// Observed bin uplift (`treated_response_rate - control_response_rate`), or `None` when
    /// either group is absent from the bin.
    pub observed_uplift: Option<f64>,
    /// Incremental conversions in this bin by Radcliffe (2007), equation (6), with the bin as the
    /// segment: `treated_positives - control_positives * treated_count / control_count`.
    /// `None` when the bin holds no control observation.
    pub incremental_conversions: Option<f64>,
    /// Cumulative share of the population through this bin (`cum_count / n_obs`).
    pub cumulative_population_share: f64,
    /// Incremental conversions of all bins through this one, by equation (6) on their combined
    /// counts: `Y_T - Y_C * N_T / N_C` with the treated and control counts of those bins. Where
    /// the bin ends on a tie-group end this is the [`QiniPoint`] of that tie group, bit for bit.
    /// `None` when those bins hold no control observation.
    pub cumulative_incremental_conversions: Option<f64>,
    /// Lowest uplift score assigned to this bin.
    pub min_score: f64,
    /// Highest uplift score assigned to this bin.
    pub max_score: f64,
}

/// One point of a [`QiniCurve`]: the prefix of every observation whose uplift score is at or
/// above one distinct score value.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QiniPoint {
    /// The distinct score that ends this prefix (`-0.0` is reported as `0.0`).
    pub score: f64,
    /// Number of observations in the prefix.
    pub targeted: usize,
    /// Share of the population in the prefix (`targeted / n_obs`).
    pub population_share: f64,
    /// Treated observations in the prefix (`N_T(phi)`).
    pub treated: usize,
    /// Control observations in the prefix (`N_C(phi)`).
    pub control: usize,
    /// Positive outcomes among the treated observations of the prefix (`Y_T(phi)`).
    pub treated_positives: usize,
    /// Positive outcomes among the control observations of the prefix (`Y_C(phi)`).
    pub control_positives: usize,
    /// Incremental conversions of the prefix by Radcliffe (2007), equation (6):
    /// `Y_T(phi) - Y_C(phi) * N_T(phi) / N_C(phi)`, with an integer numerator and binary64 division.
    /// `None` when the prefix holds no control observation, because the equation has no
    /// estimate there.
    pub incremental_conversions: Option<f64>,
}

/// Qini curve (gains chart for uplift) and its areas for a randomized A/B uplift experiment.
///
/// Areas take the population share `phi` in `[0, 1]` as the horizontal axis and incremental
/// conversions as the vertical axis, so they are in conversions. Multiply by `n_obs` for the
/// same area with the number targeted on the horizontal axis.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QiniCurve {
    /// Total number of observations.
    pub n_obs: usize,
    /// Total number of treated observations (`N_T`).
    pub n_treated: usize,
    /// Total number of control observations (`N_C`).
    pub n_control: usize,
    /// Total positive outcomes in the treatment group (`Y_T`).
    pub treated_positives: usize,
    /// Total positive outcomes in the control group (`Y_C`).
    pub control_positives: usize,
    /// Overall treatment response rate (`Y_T / N_T`).
    pub overall_treated_rate: f64,
    /// Overall control response rate (`Y_C / N_C`).
    pub overall_control_rate: f64,
    /// Overall average treatment effect (`Y_T / N_T - Y_C / N_C`).
    pub overall_uplift: f64,
    /// Incremental conversions among the treated customers of the experiment (`Y_T - Y_C * N_T / N_C`), the last
    /// point of the curve. For all customers targeted, multiply by `n_obs / n_treated`.
    pub total_incremental_conversions: f64,
    /// Area under the curve: the trapezoidal area under the polyline through the origin and every
    /// point whose `incremental_conversions` is defined. Points without controls are left out,
    /// so the line runs from the origin straight to the first defined point. That rule is this
    /// crate's convention: scikit-uplift's `qini_curve` instead takes the control term of such a
    /// point as zero, which counts every treated conversion there as incremental. The two conventions agree
    /// whenever the highest-scored tie group holds a control observation.
    pub area_under_curve: f64,
    /// Area between the curve and the random-targeting line from the origin to
    /// `(1, total_incremental_conversions)`:
    /// `area_under_curve - total_incremental_conversions / 2`.
    ///
    /// The areas carry no information about the ranking within `share_without_estimate`, the
    /// leading share whose prefixes hold no control: there the polyline is a straight line from
    /// the origin, whatever the ranking does. When only the last point is defined,
    /// `area_above_random` is exactly zero, which then means "not measured", not "as good as
    /// random". Read `share_without_estimate` before reading the areas.
    pub area_above_random: f64,
    /// Share of the population, counted from the highest score, that lies in prefixes holding no
    /// control observation: the `population_share` of the last point whose
    /// `incremental_conversions` is `None`, or `0.0` when every point is defined.
    pub share_without_estimate: f64,
    /// Area above the random line of the perfect curve as scikit-uplift's `perfect_qini_curve`
    /// draws it: treated converters ranked first, then every non-converter, then control
    /// converters, with each treated converter of the first segment counted as one incremental
    /// conversion. That is the polyline through `(0, 0)`, `(Y_T / n, Y_T)`,
    /// `((n - Y_C) / n, Y_T)` and `(1, total_incremental_conversions)`, and its area above random
    /// is `(Y_T * (n - Y_T) + Y_C * (n - Y_C) * N_T / N_C) / (2 * n)`, zero only when no
    /// observation converted.
    ///
    /// This is not what [`qini_curve`] returns for that ordering. Its first segment holds no
    /// control, so `qini_curve` gives it no value and draws a straight line past it, which
    /// yields a smaller `area_above_random` whenever a treated observation converted.
    pub perfect_curve_area_above_random: f64,
    /// `area_above_random / perfect_curve_area_above_random`; `None` when no observation
    /// converted.
    ///
    /// The numerator follows this crate's convention for prefixes without controls and the
    /// denominator follows scikit-uplift's (see `perfect_curve_area_above_random`). The ratio
    /// uses the same prefix convention as scikit-uplift's `qini_auc_score` (default
    /// `negative_effect = true`) when the first group contains controls. Otherwise the
    /// scores can differ, even for a perfect ranking.
    ///
    /// The ratio is not bounded by 1. In small or very unbalanced samples the estimated curve can
    /// rise far above the perfect curve: eight observations with one control give 7.0, and
    /// `qini_auc_score` agrees.
    ///
    /// It is built like the Q of Radcliffe (2007), Section 4.2, a ratio of areas above the random
    /// line, but Radcliffe's Q divides by the theoretical optimum curve of his Figure 2, drawn on
    /// a treated-group scale, so the two numbers can differ.
    pub area_ratio_to_perfect_curve: Option<f64>,
    /// The curve: one point per distinct uplift score, from the highest score to the lowest.
    pub points: Vec<QiniPoint>,
    /// Per-bin uplift and cumulative incremental conversions, ordered from highest-uplift bin
    /// (`bin = 1`) to lowest-uplift bin (`bin = n_bins`).
    pub bins: Vec<QiniBin>,
}

/// One equal-width probability bin in [`CalibrationDiagnostics`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CalibrationBin {
    /// One-based bin index (`1..=n_bins`).
    pub bin: usize,
    /// Inclusive lower probability edge `(bin - 1) / n_bins`.
    pub lower: f64,
    /// Upper probability edge `bin / n_bins` (exclusive except for the last bin, which includes
    /// `1.0`).
    pub upper: f64,
    /// Number of observations falling in this bin.
    pub count: usize,
    /// Number of positive outcomes in this bin.
    pub positives: usize,
    /// Mean predicted probability `f_k` in this bin, or `None` when `count == 0`.
    pub mean_predicted: Option<f64>,
    /// Empirical positive rate `o_k` in this bin, or `None` when `count == 0`.
    pub empirical_rate: Option<f64>,
    /// Absolute calibration error `|o_k - f_k|` in this bin, or `None` when `count == 0`.
    pub calibration_error: Option<f64>,
}

/// Brier score, Murphy (1973, equation (6)) decomposition, and calibration error diagnostics.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CalibrationDiagnostics {
    /// Total number of observations.
    pub n_obs: usize,
    /// Total number of positive outcomes.
    pub total_positives: usize,
    /// Empirical base rate (`total_positives / n_obs`).
    pub base_rate: f64,
    /// Unbinned Brier score `(1 / n) * sum_i (p_i - y_i)^2`.
    pub brier_score: f64,
    /// Binned Brier score `(1 / n) * sum_k sum_{i in k} (f_k - y_i)^2`. In real arithmetic
    /// `binned_brier_score = reliability - resolution + uncertainty`.
    pub binned_brier_score: f64,
    /// Brier Skill Score `1 - brier_score / uncertainty`, or `None` when `uncertainty == 0`
    /// (all outcomes identical).
    pub brier_skill_score: Option<f64>,
    /// Murphy reliability (calibration) component `(1 / n) * sum_k n_k * (f_k - o_k)^2`.
    pub reliability: f64,
    /// Murphy resolution component `(1 / n) * sum_k n_k * (o_k - base_rate)^2`.
    pub resolution: f64,
    /// Murphy uncertainty component `base_rate * (1 - base_rate)`.
    pub uncertainty: f64,
    /// Within-bin forecast variance `(1 / n) * sum_k sum_{i in k} (p_i - f_k)^2`.
    pub within_bin_variance: f64,
    /// Within-bin forecast-outcome covariance `(1 / n) * sum_k sum_{i in k} (p_i - f_k) * (y_i - o_k)`.
    /// In real arithmetic
    /// `brier_score = binned_brier_score + within_bin_variance - 2 * within_bin_covariance`.
    pub within_bin_covariance: f64,
    /// Expected Calibration Error `(1 / n) * sum_k n_k * |o_k - f_k|`.
    pub ece: f64,
    /// Maximum Calibration Error `max_{k: n_k > 0} |o_k - f_k|`.
    pub mce: f64,
    /// Equal-width calibration bins spanning `[0, 1]`.
    pub bins: Vec<CalibrationBin>,
}

/// Canonicalize `-0.0` to `+0.0` so signed zeros always tie identically.
#[inline]
fn canonical_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Neumaier compensated accumulator for floating-point sums.
#[derive(Default, Clone, Copy)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    fn finish(self) -> f64 {
        self.sum + self.comp
    }
}

/// Validated sorted descending index order with canonicalized finite scores.
fn validate_and_sort_desc(scores: &[f64]) -> Result<Vec<(f64, usize)>, Error> {
    if scores.is_empty() {
        return Err(EMPTY_INPUT);
    }
    let mut pairs = Vec::with_capacity(scores.len());
    for (idx, &s) in scores.iter().enumerate() {
        if !s.is_finite() {
            return Err(NONFINITE_SCORE);
        }
        pairs.push((canonical_f64(s), idx));
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Ok(pairs)
}

/// Validated sorted descending index order for probabilities in `[0, 1]`.
fn validate_probabilities_and_sort_desc(probabilities: &[f64]) -> Result<Vec<(f64, usize)>, Error> {
    if probabilities.is_empty() {
        return Err(EMPTY_INPUT);
    }
    let mut pairs = Vec::with_capacity(probabilities.len());
    for (idx, &p) in probabilities.iter().enumerate() {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(INVALID_PROBABILITY);
        }
        pairs.push((canonical_f64(p), idx));
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Ok(pairs)
}

/// Compute a descending quantile lift and cumulative gains table.
///
/// Observations are ranked descending by `scores` and partitioned into `n_bins` bins where the
/// first `n_obs % n_bins` bins contain `n_obs / n_bins + 1` observations and the remaining bins
/// contain `n_obs / n_bins`. Exact score ties (including `-0.0` and `+0.0`) are handled in a
/// permutation-invariant way: when a tie group straddles a bin boundary, every tied observation
/// contributes its tie-group positive rate so the table does not depend on input row order.
///
/// Scores are ranked [as stored](crate#numbers-as-stored), so two that are equal on paper can be parted when
/// one of them was calculated. Round scores to a number of decimals first if they are to tie.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `scores` and `outcomes` have
///   different lengths, are empty, contain a nonfinite score, or `n_bins` is outside `1..=n_obs`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if `outcomes` contains zero
///   positive observations (so `base_rate == 0` and lift and capture rate are undefined).
pub fn lift_table(scores: &[f64], outcomes: &[bool], n_bins: usize) -> Result<LiftTable, Error> {
    if scores.len() != outcomes.len() {
        return Err(LENGTH_MISMATCH);
    }
    let n = scores.len();
    if n == 0 {
        return Err(EMPTY_INPUT);
    }
    if n_bins == 0 || n_bins > n {
        return Err(INVALID_BINS);
    }
    let sorted = validate_and_sort_desc(scores)?;

    struct TieGroup {
        start: usize,
        end: usize,
        score: f64,
        positives: usize,
    }

    let mut groups: Vec<TieGroup> = Vec::new();
    let mut total_positives: usize = 0;
    let mut i = 0;
    while i < n {
        let score = sorted[i].0;
        let start = i;
        let mut pos = 0usize;
        while i < n && sorted[i].0 == score {
            if outcomes[sorted[i].1] {
                pos += 1;
            }
            i += 1;
        }
        total_positives += pos;
        groups.push(TieGroup {
            start,
            end: i,
            score,
            positives: pos,
        });
    }

    if total_positives == 0 {
        return Err(NO_POSITIVE_OUTCOMES);
    }

    let n_f = n as f64;
    let total_pos_f = total_positives as f64;
    let base_rate = total_pos_f / n_f;

    let base_size = n / n_bins;
    let rem = n % n_bins;

    let mut bins = Vec::with_capacity(n_bins);
    let mut g_idx = 0usize;
    let mut full_pos_before_g = 0usize;

    for b in 0..n_bins {
        let b_start = b * base_size + b.min(rem);
        let count = base_size + usize::from(b < rem);
        let b_end = b_start + count;

        while g_idx < groups.len() && groups[g_idx].end <= b_start {
            full_pos_before_g += groups[g_idx].positives;
            g_idx += 1;
        }

        let mut bin_full_pos = 0usize;
        let mut bin_frac_pos = NeumaierSum::default();
        let max_score = groups[g_idx].score;
        let mut min_score = max_score;

        let mut k = g_idx;
        let mut cum_full_pos = full_pos_before_g;
        let mut cum_frac_pos = 0.0_f64;

        while k < groups.len() && groups[k].start < b_end {
            let grp = &groups[k];
            let grp_len = grp.end - grp.start;
            let ov_start = b_start.max(grp.start);
            let ov_end = b_end.min(grp.end);
            let overlap = ov_end - ov_start;
            min_score = grp.score;

            if overlap == grp_len {
                bin_full_pos += grp.positives;
            } else {
                bin_frac_pos.add((overlap as f64) * (grp.positives as f64) / (grp_len as f64));
            }

            if grp.end <= b_end {
                cum_full_pos += grp.positives;
            } else {
                let cum_overlap = b_end - grp.start;
                cum_frac_pos = (cum_overlap as f64) * (grp.positives as f64) / (grp_len as f64);
            }
            k += 1;
        }

        let positives = (bin_full_pos as f64) + bin_frac_pos.finish();
        let cum_positives = (cum_full_pos as f64) + cum_frac_pos;
        let response_rate = positives / (count as f64);
        let lift = response_rate / base_rate;
        let cumulative_population_share = (b_end as f64) / n_f;
        let cumulative_capture_rate = cum_positives / total_pos_f;
        let cumulative_lift = cumulative_capture_rate / cumulative_population_share;

        bins.push(LiftBin {
            bin: b + 1,
            count,
            positives,
            response_rate,
            lift,
            cumulative_population_share,
            cumulative_capture_rate,
            cumulative_lift,
            min_score,
            max_score,
        });
    }

    Ok(LiftTable {
        n_obs: n,
        total_positives,
        base_rate,
        bins,
    })
}

/// Compute tie-aware AUROC, Gini coefficient, and two-sample Kolmogorov-Smirnov statistic.
///
/// Uses the Wilcoxon-Mann-Whitney form of the area under the ROC curve (background reference:
/// Hanley and McNeil 1982, not opened) in `O(n log n)` time with
/// `u128` concordance counts, awarding `0.5` credit to exact score ties (including `-0.0` and
/// `+0.0`). The Kolmogorov-Smirnov statistic is evaluated across all distinct score thresholds.
///
/// Scores are ranked [as stored](crate#numbers-as-stored), so two that are equal on paper can be parted when
/// one of them was calculated. Round scores to a number of decimals first if they are to tie.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `scores` and `outcomes` have
///   different lengths, are empty, or contain a nonfinite score.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if all outcomes are `true` or
///   all outcomes are `false`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if exact integer concordance
///   accumulation overflows `u128`.
pub fn auroc_and_gini(scores: &[f64], outcomes: &[bool]) -> Result<DiscriminationMetrics, Error> {
    if scores.len() != outcomes.len() {
        return Err(LENGTH_MISMATCH);
    }
    let n = scores.len();
    if n == 0 {
        return Err(EMPTY_INPUT);
    }

    let mut pairs = Vec::with_capacity(n);
    let mut n_pos: usize = 0;
    for (idx, (&s, &y)) in scores.iter().zip(outcomes.iter()).enumerate() {
        if !s.is_finite() {
            return Err(NONFINITE_SCORE);
        }
        if y {
            n_pos += 1;
        }
        pairs.push((canonical_f64(s), idx));
    }
    let n_neg = n - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return Err(SINGLE_CLASS_OUTCOMES);
    }

    // Sort ascending by score so ties form contiguous runs.
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let n_pos_128 = n_pos as u128;
    let n_neg_128 = n_neg as u128;
    let total_pairs = n_pos_128
        .checked_mul(n_neg_128)
        .ok_or(ARITHMETIC_OVERFLOW)?;
    let twice_pairs = total_pairs.checked_mul(2).ok_or(ARITHMETIC_OVERFLOW)?;

    let mut cum_pos: u128 = 0;
    let mut cum_neg: u128 = 0;
    let mut twice_concordant: u128 = 0;
    let mut max_ks_num: u128 = 0;

    let mut i = 0;
    while i < n {
        let score = pairs[i].0;
        let mut g_pos: u128 = 0;
        let mut g_neg: u128 = 0;
        while i < n && pairs[i].0 == score {
            if outcomes[pairs[i].1] {
                g_pos += 1;
            } else {
                g_neg += 1;
            }
            i += 1;
        }

        // Positives in this tie group strictly beat all prior negatives (credit 1 -> 2 half-units)
        // and tie with negatives in this group (credit 0.5 -> 1 half-unit).
        let strict_term = g_pos
            .checked_mul(cum_neg)
            .and_then(|v| v.checked_mul(2))
            .ok_or(ARITHMETIC_OVERFLOW)?;
        let tie_term = g_pos.checked_mul(g_neg).ok_or(ARITHMETIC_OVERFLOW)?;
        twice_concordant = twice_concordant
            .checked_add(strict_term)
            .and_then(|v| v.checked_add(tie_term))
            .ok_or(ARITHMETIC_OVERFLOW)?;

        cum_pos += g_pos;
        cum_neg += g_neg;

        // Exact |cum_pos / n_pos - cum_neg / n_neg| = |cum_pos * n_neg - cum_neg * n_pos| / (n_pos * n_neg)
        let lhs = cum_pos.checked_mul(n_neg_128).ok_or(ARITHMETIC_OVERFLOW)?;
        let rhs = cum_neg.checked_mul(n_pos_128).ok_or(ARITHMETIC_OVERFLOW)?;
        let diff = lhs.abs_diff(rhs);
        if diff > max_ks_num {
            max_ks_num = diff;
        }
    }

    let auroc = (twice_concordant as f64) / (twice_pairs as f64);
    // Exact Gini = 2 * auroc - 1 = (twice_concordant - total_pairs) / total_pairs, avoiding
    // cancellation near auroc = 0.5.
    let gini_num = (twice_concordant as i128) - (total_pairs as i128);
    let gini = (gini_num as f64) / (total_pairs as f64);
    let ks_statistic = (max_ks_num as f64) / (total_pairs as f64);

    Ok(DiscriminationMetrics {
        auroc,
        gini,
        ks_statistic,
        n_obs: n,
        n_positives: n_pos,
        n_negatives: n_neg,
    })
}

/// Rounded break-even response probability `p* = contact_cost / positive_margin`.
///
/// For decisions near the threshold use [`targeting_profit_curve`]. A probability equal
/// to the rounded ratio can still give a small loss.
///
/// The probability must be that of a sale which would not have happened without the contact. Sales that would have
/// come anyway can make a losing campaign look profitable: use the difference to a group without contact.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `contact_cost` is nonfinite or
///   negative, `positive_margin` is nonfinite or nonpositive, or `contact_cost > positive_margin`
///   (in which case no probability in `[0, 1]` can break even).
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if `contact_cost > 0` and
///   `contact_cost / positive_margin` underflows below `f64::MIN_POSITIVE` (subnormal or zero);
///   [`Error::value`] carries the computed value.
pub fn minimum_profitable_probability(
    contact_cost: f64,
    positive_margin: f64,
) -> Result<f64, Error> {
    if contact_cost.is_finite()
        && positive_margin.is_finite()
        && positive_margin > 0.0
        && contact_cost > positive_margin
    {
        return Err(UNPROFITABLE_ECONOMICS);
    }
    break_even_ratio(contact_cost, positive_margin)
}

// A ratio above one is useful on a profit curve even when no
// probability can break even.
fn break_even_ratio(contact_cost: f64, positive_margin: f64) -> Result<f64, Error> {
    if !contact_cost.is_finite() || contact_cost < 0.0 {
        return Err(INVALID_CONTACT_COST);
    }
    if !positive_margin.is_finite() || positive_margin <= 0.0 {
        return Err(INVALID_POSITIVE_MARGIN);
    }
    let cost = canonical_f64(contact_cost);
    let p_star = canonical_f64(cost / positive_margin);
    if cost > 0.0 && p_star < f64::MIN_POSITIVE {
        return Err(Error::below_normal(
            "targeting: break-even probability is below f64::MIN_POSITIVE",
            p_star,
        ));
    }
    if !p_star.is_finite() {
        return Err(Error::out_of_range("break-even ratio overflowed"));
    }
    Ok(p_star)
}

// The cost and the margin in whole steps of their last decimal when both are typed, so that products with counts
// are exact on paper too, and as they are stored otherwise.
fn amounts_on_paper(contact_cost: f64, positive_margin: f64) -> [f64; 2] {
    let amounts = [contact_cost, positive_margin];
    let on_paper = on_paper(&amounts);
    [on_paper[0], on_paper[1]]
}

// An amount times a count needs at most 53 + 64 significant bits. Compare the
// leading bit positions first, then the left-aligned products, without rounding.
fn amount_key(amount: f64, count: usize) -> (i32, u128) {
    let bits = amount.abs().to_bits();
    let exponent = (bits >> 52) as i32;
    let implicit = if exponent == 0 { 0 } else { 1_u64 << 52 };
    let significand = implicit | (bits & ((1_u64 << 52) - 1));
    let product = u128::from(significand) * count as u128;
    if product == 0 {
        return (i32::MIN, 0);
    }
    let shift = product.leading_zeros();
    (exponent.max(1) - shift as i32, product << shift)
}

/// Evaluate expected and realized targeting profit across descending predicted probability cutoffs.
///
/// Probabilities and outcomes must be about sales that would not have happened without the contact. Sales that would
/// have come anyway can make a losing campaign look profitable: use the difference to a group without contact.
///
/// Observations are grouped by distinct predicted probability in descending order so that every
/// threshold rule `p_i >= t` is invariant to the input ordering of tied probabilities. The
/// function returns:
///
/// - `points`: cumulative contacted count, positives, expected profit, realized profit, cost, and
///   realized ROI at every distinct probability cutoff;
/// - `theoretical_cutoff`: the slice `{i : p_i * positive_margin - contact_cost >= 0}`, worked out
///   exactly, so that probabilities strictly below `contact_cost / positive_margin` are excluded;
/// - `empirical_optimal`: the slice maximizing realized profit across all distinct cutoffs and the
///   zero-contact baseline (`0.0`), breaking ties by smallest contacted count. Each comparison
///   is exact. Reported profit and ROI are rounded and need not resolve the difference between cutoffs.
/// - incremental profit over blanket targeting (`target all`) and no-contact (`0.0`) baselines.
///
/// Each probability is ranked and held against break-even [as stored](crate#numbers-as-stored). Round
/// probabilities to a number of decimals first if they are to tie. A typed cost and margin count as they are
/// typed.
///
/// `empirical_optimal` is the best cutoff for these observations, picked with their outcomes. Its realized profit
/// is mostly too high for the next campaign: with scores of pure chance it was above zero in 79 of 100 simulated
/// samples in which no cutoff paid. Pick the cutoff on one sample and measure its profit on another.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `probabilities` and `outcomes`
///   have different lengths, are empty, contain a value outside `[0, 1]` or nonfinite, or if
///   the cost is negative, the margin is nonpositive or either is nonfinite.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if `contact_cost > 0` and
///   `contact_cost / positive_margin` underflows below `f64::MIN_POSITIVE`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the break-even ratio, cumulative profit, cost, or ROI
///   overflows finite `f64`.
pub fn targeting_profit_curve(
    probabilities: &[f64],
    outcomes: &[bool],
    contact_cost: f64,
    positive_margin: f64,
) -> Result<TargetingProfitCurve, Error> {
    if probabilities.len() != outcomes.len() {
        return Err(LENGTH_MISMATCH);
    }
    let n = probabilities.len();
    if n == 0 {
        return Err(EMPTY_INPUT);
    }
    let break_even_probability = break_even_ratio(contact_cost, positive_margin)?;
    let contact_cost = canonical_f64(contact_cost);
    let [cost, margin] = amounts_on_paper(contact_cost, positive_margin);
    let sorted = validate_probabilities_and_sort_desc(probabilities)?;

    let n_f = n as f64;
    let mut points: Vec<ProfitCurvePoint> = Vec::new();
    let mut cum_contacted: usize = 0;
    let mut cum_positives: usize = 0;
    let mut cum_prob = NeumaierSum::default();

    let mut theoretical_idx: Option<usize> = None;
    let (mut best_positives, mut best_contacted) = (0, 0);
    let mut empirical_idx: Option<usize> = None;

    let mut i = 0;
    while i < n {
        let prob = sorted[i].0;
        let mut g_count: usize = 0;
        let mut g_pos: usize = 0;
        while i < n && sorted[i].0 == prob {
            g_count += 1;
            if outcomes[sorted[i].1] {
                g_pos += 1;
            }
            i += 1;
        }
        cum_contacted += g_count;
        cum_positives += g_pos;
        cum_prob.add(prob * (g_count as f64));

        let total_cost = contact_cost * (cum_contacted as f64);
        let gross_realized = positive_margin * (cum_positives as f64);
        let gross_expected = positive_margin * cum_prob.finish();
        let revenue_error = positive_margin.mul_add(cum_positives as f64, -gross_realized);
        let cost_error = contact_cost.mul_add(cum_contacted as f64, -total_cost);
        let realized_profit = (gross_realized - total_cost) + (revenue_error - cost_error);
        let expected_profit = gross_expected - total_cost;
        if !total_cost.is_finite() || !realized_profit.is_finite() || !expected_profit.is_finite() {
            return Err(ARITHMETIC_OVERFLOW);
        }

        let realized_roi = if total_cost > 0.0 {
            let roi = realized_profit / total_cost;
            if !roi.is_finite() {
                return Err(ARITHMETIC_OVERFLOW);
            }
            Some(roi)
        } else {
            None
        };

        let pt_idx = points.len();
        points.push(ProfitCurvePoint {
            threshold: prob,
            cumulative_contacted: cum_contacted,
            population_share: (cum_contacted as f64) / n_f,
            cumulative_positives: cum_positives,
            expected_profit,
            realized_profit,
            total_cost,
            realized_roi,
        });

        // An exact cancellation gives +0. A tiny loss can round to -0.
        if prob.mul_add(margin, -cost).is_sign_positive() {
            theoretical_idx = Some(pt_idx);
        }
        // A deeper cutoff wins only when the extra positives pay for the extra contacts.
        if amount_key(margin, cum_positives - best_positives)
            > amount_key(cost, cum_contacted - best_contacted)
        {
            best_positives = cum_positives;
            best_contacted = cum_contacted;
            empirical_idx = Some(pt_idx);
        }
    }

    let blanket_profit = points
        .last()
        .expect("non-empty input produces at least one curve point")
        .realized_profit;
    let target_none_profit = 0.0;

    let build_slice = |idx: Option<usize>| -> TargetingSlice {
        match idx {
            Some(k) => {
                let pt = points[k];
                TargetingSlice {
                    threshold: Some(pt.threshold),
                    contacted: pt.cumulative_contacted,
                    population_share: pt.population_share,
                    positives: pt.cumulative_positives,
                    expected_profit: pt.expected_profit,
                    realized_profit: pt.realized_profit,
                    total_cost: pt.total_cost,
                    realized_roi: pt.realized_roi,
                    incremental_profit_over_blanket: pt.realized_profit - blanket_profit,
                    incremental_profit_over_none: pt.realized_profit,
                }
            }
            None => TargetingSlice {
                threshold: None,
                contacted: 0,
                population_share: 0.0,
                positives: 0,
                expected_profit: 0.0,
                realized_profit: 0.0,
                total_cost: 0.0,
                realized_roi: None,
                incremental_profit_over_blanket: -blanket_profit,
                incremental_profit_over_none: 0.0,
            },
        }
    };

    let theoretical_cutoff = build_slice(theoretical_idx);
    let empirical_optimal = build_slice(empirical_idx);

    Ok(TargetingProfitCurve {
        n_obs: n,
        total_positives: cum_positives,
        contact_cost,
        positive_margin,
        break_even_probability,
        blanket_profit,
        target_none_profit,
        theoretical_cutoff,
        empirical_optimal,
        points,
    })
}

/// Evaluate the Qini curve (gains chart for uplift) of a randomized A/B experiment.
///
/// Observations are ranked descending by `uplift_scores` and grouped by exact score ties
/// (treating `-0.0` and `+0.0` as equal). The curve has one point per tie group: the prefix
/// `phi` of every observation scored at or above that group's score. Each point estimates the
/// incremental conversions of its prefix by Radcliffe (2007), equation (6), with the treated and
/// control sizes of the prefix itself:
///
/// `Q(phi) = Y_T(phi) - Y_C(phi) * N_T(phi) / N_C(phi)`.
///
/// A prefix that holds no control observation has no estimate, and its point reports `None`.
/// Such prefixes can only come first, since `N_C(phi)` never falls as `phi` grows, and the last
/// point is always defined. The areas use the polyline through the origin and the defined
/// points (see [`QiniCurve::area_under_curve`]), and [`QiniCurve::share_without_estimate`] says
/// how much of the ranking that leaves unmeasured.
///
/// Every customer must have had the same chance of treatment. If groups had different chances, the curve mixes their
/// ordinary sales with the effect: draw it for each group.
///
/// Scores are ranked [as stored](crate#numbers-as-stored), so two that are equal on paper can be parted when
/// one of them was calculated. Round scores to a number of decimals first if they are to tie.
///
/// # Accuracy
///
/// Each point is the exact integer numerator `Y_T(phi) * N_C(phi) - Y_C(phi) * N_T(phi)` divided
/// by `N_C(phi)`. The numerator and denominator are converted to binary64 before division.
/// Areas use compensated sums of trapezoids. Cancellation can make the relative error
/// large near zero. The perfect curve uses an integer numerator. Points and areas are
/// independent of `n_bins` and the input order of tied scores.
///
/// # Bins
///
/// Per-bin counts and rates partition the `n` observations into `n_bins` equal-size bins
/// (remainder-front), using order-invariant tie-group proportions whenever a tie group straddles
/// a bin boundary. The bins do not enter the curve or its areas.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the three slices have
///   different lengths, are empty, contain a nonfinite uplift score, or `n_bins` is outside
///   `1..=n_obs`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if the experiment has zero
///   treated observations or zero control observations.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if an exact integer numerator
///   overflows `i128`.
pub fn qini_curve(
    uplift_scores: &[f64],
    treated: &[bool],
    outcomes: &[bool],
    n_bins: usize,
) -> Result<QiniCurve, Error> {
    let n = uplift_scores.len();
    if treated.len() != n || outcomes.len() != n {
        return Err(LENGTH_MISMATCH);
    }
    if n == 0 {
        return Err(EMPTY_INPUT);
    }
    if n_bins == 0 || n_bins > n {
        return Err(INVALID_BINS);
    }
    let sorted = validate_and_sort_desc(uplift_scores)?;

    struct UpliftTieGroup {
        start: usize,
        end: usize,
        score: f64,
        n_t: usize,
        n_c: usize,
        y_t: usize,
        y_c: usize,
    }

    let mut groups: Vec<UpliftTieGroup> = Vec::new();
    let mut points: Vec<QiniPoint> = Vec::new();
    let mut n_treated: usize = 0;
    let mut n_control: usize = 0;
    let mut treated_positives: usize = 0;
    let mut control_positives: usize = 0;
    let n_f = n as f64;

    let mut i = 0;
    while i < n {
        let score = sorted[i].0;
        let start = i;
        let mut g_nt = 0usize;
        let mut g_nc = 0usize;
        let mut g_yt = 0usize;
        let mut g_yc = 0usize;
        while i < n && sorted[i].0 == score {
            let row = sorted[i].1;
            if treated[row] {
                g_nt += 1;
                if outcomes[row] {
                    g_yt += 1;
                }
            } else {
                g_nc += 1;
                if outcomes[row] {
                    g_yc += 1;
                }
            }
            i += 1;
        }
        n_treated += g_nt;
        n_control += g_nc;
        treated_positives += g_yt;
        control_positives += g_yc;
        groups.push(UpliftTieGroup {
            start,
            end: i,
            score,
            n_t: g_nt,
            n_c: g_nc,
            y_t: g_yt,
            y_c: g_yc,
        });
        points.push(QiniPoint {
            score,
            targeted: i,
            population_share: (i as f64) / n_f,
            treated: n_treated,
            control: n_control,
            treated_positives,
            control_positives,
            incremental_conversions: segment_incremental_exact(
                treated_positives,
                control_positives,
                n_treated,
                n_control,
            )?,
        });
    }

    if n_treated == 0 || n_control == 0 {
        return Err(MISSING_EXPERIMENT_GROUP);
    }
    let total_incremental_conversions =
        segment_incremental_exact(treated_positives, control_positives, n_treated, n_control)?
            .ok_or(MISSING_EXPERIMENT_GROUP)?;

    // Twice the areas with the number targeted on the horizontal axis, over the polyline through
    // the origin and the defined points; the random line adds `-n * Q(1)`.
    //
    // Counts above 2^53 can already round when converted to binary64.
    let mut under = NeumaierSum::default();
    let mut above = NeumaierSum::default();
    let mut prev_targeted = 0usize;
    let mut prev_value = 0.0_f64;
    for point in &points {
        if let Some(value) = point.incremental_conversions {
            let term = ((point.targeted - prev_targeted) as f64) * (prev_value + value);
            under.add(term);
            above.add(term);
            prev_targeted = point.targeted;
            prev_value = value;
        }
    }
    above.add(-(n_f * total_incremental_conversions));
    let area_under_curve = under.finish() / (2.0 * n_f);
    let area_above_random = above.finish() / (2.0 * n_f);

    // Perfect ordering: 2 * n * N_C * area = Y_T (n - Y_T) N_C + Y_C (n - Y_C) N_T.
    let n_128 = n as i128;
    let nt_128 = n_treated as i128;
    let nc_128 = n_control as i128;
    let yt_128 = treated_positives as i128;
    let yc_128 = control_positives as i128;
    let perfect_num = yt_128
        .checked_mul(n_128 - yt_128)
        .and_then(|v| v.checked_mul(nc_128))
        .and_then(|v| {
            yc_128
                .checked_mul(n_128 - yc_128)
                .and_then(|w| w.checked_mul(nt_128))
                .and_then(|w| v.checked_add(w))
        })
        .ok_or(ARITHMETIC_OVERFLOW)?;
    let perfect_den = 2i128
        .checked_mul(n_128)
        .and_then(|v| v.checked_mul(nc_128))
        .ok_or(ARITHMETIC_OVERFLOW)?;
    let perfect_curve_area_above_random = (perfect_num as f64) / (perfect_den as f64);
    let area_ratio_to_perfect_curve =
        (perfect_num > 0).then_some(area_above_random / perfect_curve_area_above_random);
    let share_without_estimate = points
        .iter()
        .take_while(|p| p.incremental_conversions.is_none())
        .last()
        .map_or(0.0, |p| p.population_share);

    let overall_num = nc_128
        .checked_mul(yt_128)
        .and_then(|v| v.checked_sub(nt_128.checked_mul(yc_128)?))
        .ok_or(ARITHMETIC_OVERFLOW)?;
    let nt_f = n_treated as f64;
    let nc_f = n_control as f64;
    let overall_treated_rate = (treated_positives as f64) / nt_f;
    let overall_control_rate = (control_positives as f64) / nc_f;
    let overall_uplift = (overall_num as f64) / ((nt_128 * nc_128) as f64);

    // Partition into n_bins bins with order-invariant tie-group averaging on boundary splits.
    let base_size = n / n_bins;
    let rem = n % n_bins;

    let mut bins = Vec::with_capacity(n_bins);
    let mut g_idx = 0usize;

    for b in 0..n_bins {
        let b_start = b * base_size + b.min(rem);
        let count = base_size + usize::from(b < rem);
        let b_end = b_start + count;

        while g_idx < groups.len() && groups[g_idx].end <= b_start {
            g_idx += 1;
        }

        let mut bin_full_nt = 0usize;
        let mut bin_full_nc = 0usize;
        let mut bin_full_yt = 0usize;
        let mut bin_full_yc = 0usize;
        let mut bin_frac_nt = NeumaierSum::default();
        let mut bin_frac_nc = NeumaierSum::default();
        let mut bin_frac_yt = NeumaierSum::default();
        let mut bin_frac_yc = NeumaierSum::default();

        let max_score = groups[g_idx].score;
        let mut min_score = max_score;

        let mut k = g_idx;
        while k < groups.len() && groups[k].start < b_end {
            let grp = &groups[k];
            let grp_len = grp.end - grp.start;
            let ov_start = b_start.max(grp.start);
            let ov_end = b_end.min(grp.end);
            let overlap = ov_end - ov_start;
            min_score = grp.score;

            if overlap == grp_len {
                bin_full_nt += grp.n_t;
                bin_full_nc += grp.n_c;
                bin_full_yt += grp.y_t;
                bin_full_yc += grp.y_c;
            } else {
                let overlap_f = overlap as f64;
                let grp_len_f = grp_len as f64;
                bin_frac_nt.add(overlap_f * (grp.n_t as f64) / grp_len_f);
                bin_frac_nc.add(overlap_f * (grp.n_c as f64) / grp_len_f);
                bin_frac_yt.add(overlap_f * (grp.y_t as f64) / grp_len_f);
                bin_frac_yc.add(overlap_f * (grp.y_c as f64) / grp_len_f);
            }
            k += 1;
        }

        let treated_count = (bin_full_nt as f64) + bin_frac_nt.finish();
        let control_count = (bin_full_nc as f64) + bin_frac_nc.finish();
        let bin_yt = (bin_full_yt as f64) + bin_frac_yt.finish();
        let bin_yc = (bin_full_yc as f64) + bin_frac_yc.finish();

        let treated_response_rate = (treated_count > 0.0).then_some(bin_yt / treated_count);
        let control_response_rate = (control_count > 0.0).then_some(bin_yc / control_count);
        let observed_uplift = match (treated_response_rate, control_response_rate) {
            (Some(rt), Some(rc)) => Some(rt - rc),
            _ => None,
        };
        let incremental_conversions =
            segment_incremental_fractional(bin_yt, bin_yc, treated_count, control_count);

        // The tie group that holds the bin's last observation.
        let last = k - 1;
        let grp = &groups[last];
        let cumulative_incremental_conversions = if grp.end == b_end {
            points[last].incremental_conversions
        } else {
            let (nt0, nc0, yt0, yc0) = match last.checked_sub(1) {
                Some(prev) => {
                    let p = &points[prev];
                    (
                        p.treated,
                        p.control,
                        p.treated_positives,
                        p.control_positives,
                    )
                }
                None => (0, 0, 0, 0),
            };
            let part = (b_end - grp.start) as f64;
            let grp_len_f = (grp.end - grp.start) as f64;
            segment_incremental_fractional(
                (yt0 as f64) + part * (grp.y_t as f64) / grp_len_f,
                (yc0 as f64) + part * (grp.y_c as f64) / grp_len_f,
                (nt0 as f64) + part * (grp.n_t as f64) / grp_len_f,
                (nc0 as f64) + part * (grp.n_c as f64) / grp_len_f,
            )
        };

        bins.push(QiniBin {
            bin: b + 1,
            count,
            treated_count,
            control_count,
            treated_positives: bin_yt,
            control_positives: bin_yc,
            treated_response_rate,
            control_response_rate,
            observed_uplift,
            incremental_conversions,
            cumulative_population_share: (b_end as f64) / n_f,
            cumulative_incremental_conversions,
            min_score,
            max_score,
        });
    }

    Ok(QiniCurve {
        n_obs: n,
        n_treated,
        n_control,
        treated_positives,
        control_positives,
        overall_treated_rate,
        overall_control_rate,
        overall_uplift,
        total_incremental_conversions,
        area_under_curve,
        area_above_random,
        share_without_estimate,
        perfect_curve_area_above_random,
        area_ratio_to_perfect_curve,
        points,
        bins,
    })
}

/// Radcliffe (2007), equation (6), on exact counts: `(y_t * n_c - y_c * n_t) / n_c`, rounded
/// once when the integer numerator becomes `f64` (exact below `2^53`) and once by the division.
/// `None` when the segment holds no control observation.
fn segment_incremental_exact(
    y_t: usize,
    y_c: usize,
    n_t: usize,
    n_c: usize,
) -> Result<Option<f64>, Error> {
    if n_c == 0 {
        return Ok(None);
    }
    let num = (y_t as i128)
        .checked_mul(n_c as i128)
        .and_then(|v| v.checked_sub((y_c as i128).checked_mul(n_t as i128)?))
        .ok_or(ARITHMETIC_OVERFLOW)?;
    Ok(Some((num as f64) / (n_c as f64)))
}

/// Radcliffe (2007), equation (6), on counts that may hold a proportional share of a tie group.
/// `None` when the segment holds no control observation.
fn segment_incremental_fractional(y_t: f64, y_c: f64, n_t: f64, n_c: f64) -> Option<f64> {
    (n_c > 0.0).then_some((y_t * n_c - y_c * n_t) / n_c)
}

/// Compute probability calibration diagnostics: Brier score, Brier Skill Score, Murphy (1973)
/// decomposition, Expected Calibration Error (ECE), and Maximum Calibration Error (MCE).
///
/// Predicted probabilities in `[0, 1]` are assigned to `n_bins` equal-width intervals on `[0, 1]`,
/// starting from `((p * n_bins as f64).floor() as usize).min(n_bins - 1)` and adjusting against
/// the exact `f64` bin edges `(k as f64) / (n_bins as f64)` so every observation falls in the bin
/// whose reported `[lower, upper)` contains it (with the final bin closed at `1.0`).
///
/// These are model identities. Rounding can leave a residual in either one.
///
/// - `binned_brier_score == reliability - resolution + uncertainty` (Murphy 1973, equation (6));
/// - `brier_score == binned_brier_score + within_bin_variance - 2 * within_bin_covariance`.
///
/// When all outcomes are identical (`base_rate == 0` or `base_rate == 1`), `uncertainty == 0` and
/// `brier_skill_score` is `None`.
///
/// A probability is in the bin that its value [as stored](crate#numbers-as-stored) lies in. Round probabilities
/// to a number of decimals first if they are to meet the edge of a bin.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `probabilities` and `outcomes`
///   have different lengths, are empty, contain a probability outside `[0, 1]` or nonfinite, or
///   `n_bins == 0`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `n_bins > MAX_CALIBRATION_BINS`.
pub fn calibration_diagnostics(
    probabilities: &[f64],
    outcomes: &[bool],
    n_bins: usize,
) -> Result<CalibrationDiagnostics, Error> {
    if probabilities.len() != outcomes.len() {
        return Err(LENGTH_MISMATCH);
    }
    let n = probabilities.len();
    if n == 0 {
        return Err(EMPTY_INPUT);
    }
    if n_bins == 0 {
        return Err(ZERO_CALIBRATION_BINS);
    }
    if n_bins > MAX_CALIBRATION_BINS {
        return Err(TOO_MANY_CALIBRATION_BINS);
    }

    let n_bins_f = n_bins as f64;
    let mut bin_counts = vec![0usize; n_bins];
    let mut bin_pos = vec![0usize; n_bins];
    let mut bin_prob_sum = vec![NeumaierSum::default(); n_bins];
    let mut bin_indices = Vec::with_capacity(n);

    let mut brier_sum = NeumaierSum::default();
    let mut total_positives: usize = 0;

    for (&raw_p, &y) in probabilities.iter().zip(outcomes.iter()) {
        if !raw_p.is_finite() || !(0.0..=1.0).contains(&raw_p) {
            return Err(INVALID_PROBABILITY);
        }
        let p = canonical_f64(raw_p);
        let y_f = if y {
            total_positives += 1;
            1.0
        } else {
            0.0
        };
        let diff = p - y_f;
        brier_sum.add(diff * diff);

        let mut b_idx = ((p * n_bins_f).floor() as usize).min(n_bins - 1);
        while b_idx > 0 && p < (b_idx as f64) / n_bins_f {
            b_idx -= 1;
        }
        while b_idx + 1 < n_bins && p >= ((b_idx + 1) as f64) / n_bins_f {
            b_idx += 1;
        }
        bin_indices.push(b_idx);
        bin_counts[b_idx] += 1;
        if y {
            bin_pos[b_idx] += 1;
        }
        bin_prob_sum[b_idx].add(p);
    }

    let n_f = n as f64;
    let base_rate = (total_positives as f64) / n_f;
    let brier_score = brier_sum.finish() / n_f;
    let uncertainty = base_rate * (1.0 - base_rate);
    let brier_skill_score = if total_positives > 0 && total_positives < n {
        Some(1.0 - brier_score / uncertainty)
    } else {
        None
    };

    let mut bin_means = vec![0.0_f64; n_bins];
    let mut bin_rates = vec![0.0_f64; n_bins];
    let mut rel_sum = NeumaierSum::default();
    let mut res_sum = NeumaierSum::default();
    let mut ece_sum = NeumaierSum::default();
    let mut mce = 0.0_f64;
    let mut bins = Vec::with_capacity(n_bins);

    for k in 0..n_bins {
        let lower = (k as f64) / n_bins_f;
        let upper = ((k + 1) as f64) / n_bins_f;
        let count = bin_counts[k];
        let positives = bin_pos[k];
        if count == 0 {
            bins.push(CalibrationBin {
                bin: k + 1,
                lower,
                upper,
                count: 0,
                positives: 0,
                mean_predicted: None,
                empirical_rate: None,
                calibration_error: None,
            });
            continue;
        }

        let count_f = count as f64;
        let f_k = bin_prob_sum[k].finish() / count_f;
        let o_k = (positives as f64) / count_f;
        bin_means[k] = f_k;
        bin_rates[k] = o_k;

        let gap = (o_k - f_k).abs();
        let rel_d = f_k - o_k;
        let res_d = o_k - base_rate;

        rel_sum.add(count_f * rel_d * rel_d);
        res_sum.add(count_f * res_d * res_d);
        ece_sum.add(count_f * gap);
        if gap > mce {
            mce = gap;
        }

        bins.push(CalibrationBin {
            bin: k + 1,
            lower,
            upper,
            count,
            positives,
            mean_predicted: Some(f_k),
            empirical_rate: Some(o_k),
            calibration_error: Some(gap),
        });
    }

    // Second pass for exact binned Brier score, within-bin variance, and within-bin covariance.
    let mut binned_brier_sum = NeumaierSum::default();
    let mut within_var_sum = NeumaierSum::default();
    let mut within_cov_sum = NeumaierSum::default();
    for ((&raw_p, &y), &b_idx) in probabilities
        .iter()
        .zip(outcomes.iter())
        .zip(bin_indices.iter())
    {
        let p = canonical_f64(raw_p);
        let y_f = if y { 1.0 } else { 0.0 };
        let f_k = bin_means[b_idx];
        let o_k = bin_rates[b_idx];

        let bf_diff = f_k - y_f;
        binned_brier_sum.add(bf_diff * bf_diff);

        let dp = p - f_k;
        within_var_sum.add(dp * dp);
        within_cov_sum.add(dp * (y_f - o_k));
    }

    let reliability = rel_sum.finish() / n_f;
    let resolution = res_sum.finish() / n_f;
    let binned_brier_score = binned_brier_sum.finish() / n_f;
    let within_bin_variance = within_var_sum.finish() / n_f;
    let within_bin_covariance = within_cov_sum.finish() / n_f;
    let ece = ece_sum.finish() / n_f;

    Ok(CalibrationDiagnostics {
        n_obs: n,
        total_positives,
        base_rate,
        brier_score,
        binned_brier_score,
        brier_skill_score,
        reliability,
        resolution,
        uncertainty,
        within_bin_variance,
        within_bin_covariance,
        ece,
        mce,
        bins,
    })
}

// ============================================================================
// Segment / RFM Cell Response Analysis
// ============================================================================

/// Per-segment response and profitability summary returned inside [`RfmCellResponseTable`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RfmCellResponse {
    /// Segment or RFM cell identifier (for example `"1-1-1"`).
    pub segment: String,
    /// Number of observations in this segment.
    pub n_obs: usize,
    /// Number of positive outcomes in this segment.
    pub n_positive: usize,
    /// Empirical response rate `n_positive / n_obs`.
    pub response_rate: f64,
    /// Lower endpoint of the Wilson (1927) score confidence interval for `response_rate`.
    pub ci_lower: f64,
    /// Upper endpoint of the Wilson (1927) score confidence interval for `response_rate`.
    pub ci_upper: f64,
    /// Lift relative to the overall response rate (`response_rate / overall_response_rate`, or
    /// `0.0` when `overall_response_rate == 0.0`).
    pub lift: f64,
    /// Net profit per contact at the rounded rate, floored at zero for selected cells.
    pub expected_profit_per_contact: f64,
    /// Total expected net profit from targeting the entire segment.
    pub total_expected_profit: f64,
    /// `true` when `n_positive * positive_margin >= n_obs * contact_cost` before rounding. It compares the observed
    /// rate, however few customers it comes from.
    pub should_target: bool,
}

/// Complete per-segment response table from [`rfm_cell_response`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RfmCellResponseTable {
    /// Total number of observations across all segments.
    pub n_obs: usize,
    /// Total positive outcomes across all segments.
    pub total_positives: usize,
    /// Overall empirical response rate `total_positives / n_obs`.
    pub overall_response_rate: f64,
    /// Break-even ratio `contact_cost / positive_margin`. Above one, no contact pays.
    pub break_even_rate: f64,
    /// Total customers in segments with `should_target == true`.
    pub recommended_contacted: usize,
    /// Sum of the stored `total_expected_profit` values for segments with
    /// `should_target == true`, rounded once.
    pub recommended_total_profit: f64,
    /// Nominal confidence level used for each cell's Wilson score interval.
    pub confidence_level: f64,
    /// Segment summaries sorted descending by `response_rate`, breaking ties lexicographically
    /// by `segment`.
    pub cells: Vec<RfmCellResponse>,
}

/// Evaluates empirical response rates, Wilson (1927) score confidence intervals, lift, and
/// expected targeting profitability for each discrete segment or RFM cell.
///
/// A positive outcome must be a sale that would not have happened without the contact. Sales that would have come
/// anyway can make a losing campaign look profitable: use the difference to a group without contact.
///
/// Grouping is order-invariant (backed by a deterministic sorted map) and break-even decisions
/// compare `n_positive * positive_margin >= n_obs * contact_cost` exactly. Typed decimals count as they are
/// typed, so one buyer in three at a margin of 0.30 pays a contact cost of 0.10. A calculated amount counts
/// [as stored](crate#numbers-as-stored).
///
/// `should_target` compares the observed rate with break-even. It does not say that the segment is
/// known to pay. For one segment chosen beforehand, `ci_lower` above `break_even_rate` is evidence that it does, and
/// it can still be chance, as often as the confidence level allows. The sums over the flagged segments are mostly
/// too high, because segments with good luck are flagged. Of 20 simulated segments of 30 customers that all lose
/// money, about 7 were flagged.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if slices are empty or of
/// unequal length, `contact_cost < 0`, `positive_margin <= 0`, either is nonfinite,
/// or `confidence_level` is outside `(0, 1)`, or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the break-even ratio, expected profits or extreme
/// confidence quantiles overflow finite binary64. A positive break-even ratio below the normal
/// range returns [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal).
pub fn rfm_cell_response(
    segments: &[&str],
    outcomes: &[bool],
    contact_cost: f64,
    positive_margin: f64,
    confidence_level: f64,
) -> Result<RfmCellResponseTable, Error> {
    if segments.is_empty() || outcomes.is_empty() {
        return Err(EMPTY_INPUT);
    }
    if segments.len() != outcomes.len() {
        return Err(LENGTH_MISMATCH);
    }
    let break_even_rate = break_even_ratio(contact_cost, positive_margin)?;
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(Error::invalid(
            "targeting: confidence_level must be finite and in (0, 1)",
        ));
    }
    use statrs::distribution::{ContinuousCDF, Normal};
    let z = Normal::new(0.0, 1.0)
        .map_err(|_| Error::precision("targeting: normal init failed"))?
        .inverse_cdf(0.5 + 0.5 * confidence_level);
    if !z.is_finite() || z <= 0.0 {
        return Err(Error::out_of_range(
            "targeting: confidence_level is too close to 1 for binary64 quantiles",
        ));
    }
    let z2 = z * z;

    let mut groups: std::collections::BTreeMap<&str, (usize, usize)> =
        std::collections::BTreeMap::new();
    let mut total_positives = 0usize;
    for (&seg, &y) in segments.iter().zip(outcomes.iter()) {
        let entry = groups.entry(seg).or_insert((0, 0));
        entry.0 += 1;
        if y {
            entry.1 += 1;
            total_positives += 1;
        }
    }
    let n_obs = segments.len();
    let [cost, margin] = amounts_on_paper(contact_cost, positive_margin);
    let overall_response_rate = (total_positives as f64) / (n_obs as f64);

    let mut cells = Vec::with_capacity(groups.len());
    let mut recommended_contacted = 0usize;
    let mut profit_sum = ExactSum::new();

    for (seg, (n_cell, pos_cell)) in groups {
        let nf = n_cell as f64;
        let rate = (pos_cell as f64) / nf;
        let denom = 1.0 + z2 / nf;
        let center = (rate + z2 / (2.0 * nf)) / denom;
        let half = (z / denom) * ((rate * (1.0 - rate) + z2 / (4.0 * nf)) / nf).sqrt();
        let ci_lower = if pos_cell == 0 {
            0.0
        } else {
            (center - half).clamp(0.0, 1.0)
        };
        let ci_upper = if pos_cell == n_cell {
            1.0
        } else {
            (center + half).clamp(0.0, 1.0)
        };
        let lift = if overall_response_rate > 0.0 {
            rate / overall_response_rate
        } else {
            0.0
        };
        let should_target = amount_key(margin, pos_cell) >= amount_key(cost, n_cell);
        let mut expected_profit_per_contact = rate.mul_add(positive_margin, -contact_cost);
        if should_target && expected_profit_per_contact < 0.0 {
            expected_profit_per_contact = 0.0;
        }
        let total_expected_profit = expected_profit_per_contact * nf;
        if !expected_profit_per_contact.is_finite() || !total_expected_profit.is_finite() {
            return Err(Error::out_of_range(
                "targeting: expected RFM cell profit overflowed finite binary64 range",
            ));
        }
        if should_target {
            recommended_contacted += n_cell;
            profit_sum.add(total_expected_profit);
        }
        cells.push(RfmCellResponse {
            segment: seg.to_string(),
            n_obs: n_cell,
            n_positive: pos_cell,
            response_rate: rate,
            ci_lower,
            ci_upper,
            lift,
            expected_profit_per_contact,
            total_expected_profit,
            should_target,
        });
    }

    let recommended_total_profit =
        profit_sum.sum("targeting: recommended total profit overflowed finite binary64 range")?;
    cells.sort_by(|a, b| {
        b.response_rate
            .total_cmp(&a.response_rate)
            .then_with(|| a.segment.cmp(&b.segment))
    });

    Ok(RfmCellResponseTable {
        n_obs,
        total_positives,
        overall_response_rate,
        break_even_rate,
        recommended_contacted,
        recommended_total_profit,
        confidence_level,
        cells,
    })
}

// ============================================================================
// Pure-std CART Binary Classification Tree (Breiman, Friedman, Olshen, Stone 1984, not opened)
// ============================================================================

/// Impurity criterion for [`fit_classification_tree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SplitCriterion {
    /// Gini impurity, computed as `2 * p * (1 - p)` (background reference: Breiman, Friedman,
    /// Olshen, and Stone 1984, not opened).
    Gini,
    /// Binary cross-entropy `-p ln(p) - (1 - p) ln(1 - p)` in natural log units (nats).
    Entropy,
}

/// Configuration for [`fit_classification_tree`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CartConfig {
    /// Maximum tree depth (`0` produces a single root leaf; must be `<= 32`).
    pub max_depth: usize,
    /// Minimum number of observations required to consider splitting a node (`>= 2`).
    pub min_samples_split: usize,
    /// Minimum number of observations required in each child leaf (`>= 1`).
    pub min_samples_leaf: usize,
    /// Minimum weighted impurity decrease `(n_node / n_total) * (I_parent - w_L I_L - w_R I_R)`
    /// required to accept a split (`>= 0.0`). A decrease that equals it up to the last digits is enough.
    pub min_impurity_decrease: f64,
    /// Impurity criterion used to score candidate binary splits.
    pub criterion: SplitCriterion,
}

impl Default for CartConfig {
    fn default() -> Self {
        Self {
            max_depth: 5,
            min_samples_split: 20,
            min_samples_leaf: 5,
            min_impurity_decrease: 0.0,
            criterion: SplitCriterion::Gini,
        }
    }
}

/// One node in a flat-arena [`CartTree`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CartNode {
    /// Terminal leaf node returning empirical positive probability `n_positive / n_obs`.
    Leaf {
        /// Number of training observations reaching this leaf.
        n_obs: usize,
        /// Number of positive training observations reaching this leaf.
        n_positive: usize,
        /// Empirical positive-class probability `n_positive / n_obs`.
        probability: f64,
        /// Node impurity under the tree's [`SplitCriterion`].
        impurity: f64,
    },
    /// Internal binary decision node routing `row[feature_index] <= threshold` to `left` and
    /// `row[feature_index] > threshold` to `right`.
    Split {
        /// Zero-based predictor column index tested at this split.
        feature_index: usize,
        /// Midpoint split threshold (`<= threshold` goes to `left`).
        threshold: f64,
        /// Number of training observations reaching this node.
        n_obs: usize,
        /// Number of positive training observations reaching this node.
        n_positive: usize,
        /// Node-level empirical positive-class probability.
        probability: f64,
        /// Node impurity before splitting.
        impurity: f64,
        /// Weighted impurity decrease achieved by this split (`(n_obs / n_total) * delta_I`).
        impurity_decrease: f64,
        /// Arena index of the left child (`x <= threshold`).
        left: usize,
        /// Arena index of the right child (`x > threshold`).
        right: usize,
    },
}

/// Fitted binary CART classification tree from [`fit_classification_tree`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CartTree {
    /// Number of numeric predictor columns expected during prediction.
    pub n_features: usize,
    /// Impurity criterion used to build this tree.
    pub criterion: SplitCriterion,
    /// Flat arena of tree nodes; index `0` is always the root.
    pub nodes: Vec<CartNode>,
    /// Impurity decreases by feature (length `n_features`), divided by their sum when
    /// positive. The shares can sum to slightly more or less than one. A root-only tree
    /// has all zero importances.
    pub feature_importances: Vec<f64>,
}

impl CartTree {
    /// Predicts the leaf positive-class probability for a single feature vector.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `row.len() != self.n_features`, any entry in `row` is nonfinite, or the tree has no nodes. It
    /// also does if the way of this row to its leaf meets a node or a `feature_index` out of range, or
    /// goes round in a circle. The other nodes are not checked.
    pub fn predict_probability(&self, row: &[f64]) -> Result<f64, Error> {
        if row.len() != self.n_features {
            return Err(Error::invalid(
                "targeting: feature row length does not match CartTree::n_features",
            ));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "targeting: prediction feature values must be finite",
            ));
        }
        if self.nodes.is_empty() {
            return Err(Error::invalid("targeting: CartTree has no nodes"));
        }
        let mut idx = 0usize;
        for _ in 0..=self.nodes.len() {
            match self.nodes.get(idx) {
                Some(&CartNode::Leaf { probability, .. }) => return Ok(probability),
                Some(&CartNode::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                    ..
                }) => {
                    let Some(&raw) = row.get(feature_index) else {
                        return Err(Error::invalid(
                            "targeting: CartNode split feature_index exceeds row length",
                        ));
                    };
                    let v = canonical_f64(raw);
                    idx = if v <= threshold { left } else { right };
                }
                None => {
                    return Err(Error::invalid(
                        "targeting: malformed CartTree child node index",
                    ));
                }
            }
        }
        Err(Error::invalid("targeting: cycle detected in CartTree"))
    }

    /// Predicts leaf positive-class probabilities for a batch of feature rows.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any row fails
    /// [`Self::predict_probability`].
    pub fn predict_probabilities(&self, rows: &[&[f64]]) -> Result<Vec<f64>, Error> {
        rows.iter()
            .map(|row| self.predict_probability(row))
            .collect()
    }
}

#[inline]
fn binary_impurity(criterion: SplitCriterion, pos: usize, total: usize) -> f64 {
    if pos == 0 || pos == total || total == 0 {
        return 0.0;
    }
    let p = (pos as f64) / (total as f64);
    let q = 1.0 - p;
    match criterion {
        SplitCriterion::Gini => 2.0 * p * q,
        SplitCriterion::Entropy => -(p * p.ln() + q * q.ln()),
    }
}

/// Fits a deterministic binary CART classification tree (Breiman, Friedman, Olshen, and Stone
/// 1984, not opened) on numeric features and binary outcomes.
///
/// Split search uses midpoints rounded into `[lower, upper)` at every node
/// (`O(n log n)` per feature per node). It visits features and thresholds in ascending order
/// and keeps a later candidate only when its computed weighted impurity decrease exceeds the
/// current best by more than `1e-15` (absolute), so a split that is better by at most `1e-15`
/// can lose. Leaf predictions are empirical positive-class proportions ready
/// to feed into [`auroc_and_gini`], [`lift_table`], [`targeting_profit_curve`], and
/// [`calibration_diagnostics`].
///
/// Feature values are ranked [as stored](crate#numbers-as-stored), so a split can part two that are equal on
/// paper when one of them was calculated. Round calculated features to the unit you mean first.
///
/// A split needs no evidence beyond the settings in `config`, so a tree also splits on features of pure
/// chance. With five such features and a `max_depth` of 3 its average AUROC on the rows it was fitted to was
/// 0.79 for 100 rows and 0.58 for 1,000, where 0.5 would be right. A deeper tree shows more.
/// Judge a tree on rows that did not build it.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if inputs are empty,
/// row/outcome lengths disagree, feature row widths are inconsistent or zero, any feature is
/// nonfinite, or `config` parameters are out of range (`max_depth > 32`, `min_samples_split < 2`,
/// `min_samples_leaf < 1`, or `min_impurity_decrease < 0` / nonfinite).
pub fn fit_classification_tree(
    features: &[&[f64]],
    outcomes: &[bool],
    config: &CartConfig,
) -> Result<CartTree, Error> {
    if features.is_empty() || outcomes.is_empty() {
        return Err(EMPTY_INPUT);
    }
    if features.len() != outcomes.len() {
        return Err(LENGTH_MISMATCH);
    }
    let n_features = features[0].len();
    if n_features == 0 {
        return Err(Error::invalid(
            "targeting: CART features must have at least 1 column",
        ));
    }
    for row in features {
        if row.len() != n_features {
            return Err(Error::invalid(
                "targeting: all CART feature rows must have equal length",
            ));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "targeting: CART feature values must be finite",
            ));
        }
    }
    if config.max_depth > 32 {
        return Err(Error::invalid(
            "targeting: CartConfig::max_depth must be <= 32",
        ));
    }
    if config.min_samples_split < 2 {
        return Err(Error::invalid(
            "targeting: CartConfig::min_samples_split must be >= 2",
        ));
    }
    if config.min_samples_leaf < 1 {
        return Err(Error::invalid(
            "targeting: CartConfig::min_samples_leaf must be >= 1",
        ));
    }
    if !config.min_impurity_decrease.is_finite() || config.min_impurity_decrease < 0.0 {
        return Err(Error::invalid(
            "targeting: CartConfig::min_impurity_decrease must be finite and nonnegative",
        ));
    }

    let n_total = features.len() as f64;
    let mut nodes: Vec<CartNode> = Vec::new();
    let mut raw_importances = vec![0.0_f64; n_features];

    struct Frame {
        node_idx: usize,
        depth: usize,
        indices: Vec<usize>,
    }

    // Reserve root node slot at index 0.
    nodes.push(CartNode::Leaf {
        n_obs: 0,
        n_positive: 0,
        probability: 0.0,
        impurity: 0.0,
    });

    let mut stack = vec![Frame {
        node_idx: 0,
        depth: 0,
        indices: (0..features.len()).collect(),
    }];

    let mut pairs: Vec<(f64, bool)> = Vec::with_capacity(features.len());

    while let Some(frame) = stack.pop() {
        let n_node = frame.indices.len();
        let n_pos = frame.indices.iter().filter(|&&i| outcomes[i]).count();
        let prob = (n_pos as f64) / (n_node as f64);
        let parent_imp = binary_impurity(config.criterion, n_pos, n_node);

        let can_split = frame.depth < config.max_depth
            && n_node >= config.min_samples_split
            && n_node >= config.min_samples_leaf.saturating_mul(2)
            && n_pos > 0
            && n_pos < n_node;

        let mut best: Option<(usize, f64, f64)> = None; // (feature, threshold, weighted_decrease)
        if can_split {
            let n_node_f = n_node as f64;
            #[allow(clippy::needless_range_loop)]
            for f_idx in 0..n_features {
                pairs.clear();
                for &row_i in &frame.indices {
                    pairs.push((canonical_f64(features[row_i][f_idx]), outcomes[row_i]));
                }
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

                let mut left_n = 0usize;
                let mut left_pos = 0usize;
                let mut i = 0usize;
                while i < n_node {
                    let val = pairs[i].0;
                    while i < n_node && pairs[i].0 == val {
                        left_n += 1;
                        if pairs[i].1 {
                            left_pos += 1;
                        }
                        i += 1;
                    }
                    if i >= n_node {
                        break;
                    }
                    let right_n = n_node - left_n;
                    if left_n < config.min_samples_leaf || right_n < config.min_samples_leaf {
                        continue;
                    }
                    let right_pos = n_pos - left_pos;
                    // The same share on both sides explains nothing.
                    if left_pos as u128 * n_node as u128 == n_pos as u128 * left_n as u128 {
                        continue;
                    }
                    let imp_l = binary_impurity(config.criterion, left_pos, left_n);
                    let imp_r = binary_impurity(config.criterion, right_pos, right_n);
                    let child_imp = ((left_n as f64) * imp_l + (right_n as f64) * imp_r) / n_node_f;
                    let weighted_dec = (n_node_f / n_total) * (parent_imp - child_imp);
                    // The impurities are rounded, and so is the least decrease that is asked for.
                    let rounding =
                        4.0 * f64::EPSILON * (n_node_f / n_total) * (parent_imp + child_imp);
                    let least = config.min_impurity_decrease * (1.0 - f64::EPSILON) - rounding;
                    if weighted_dec > 0.0 && weighted_dec >= least {
                        let next_val = pairs[i].0;
                        let threshold = val.midpoint(next_val).min(next_val.next_down());
                        let is_better = match best {
                            None => true,
                            Some((_, _, best_dec)) => weighted_dec > best_dec + 1e-15,
                        };
                        if is_better {
                            best = Some((f_idx, threshold, weighted_dec));
                        }
                    }
                }
            }
        }

        if let Some((f_idx, threshold, decrease)) = best {
            let mut left_indices = Vec::new();
            let mut right_indices = Vec::new();
            for &row_i in &frame.indices {
                if canonical_f64(features[row_i][f_idx]) <= threshold {
                    left_indices.push(row_i);
                } else {
                    right_indices.push(row_i);
                }
            }
            if left_indices.len() < config.min_samples_leaf
                || right_indices.len() < config.min_samples_leaf
            {
                nodes[frame.node_idx] = CartNode::Leaf {
                    n_obs: n_node,
                    n_positive: n_pos,
                    probability: prob,
                    impurity: parent_imp,
                };
                continue;
            }
            let left_idx = nodes.len();
            nodes.push(CartNode::Leaf {
                n_obs: 0,
                n_positive: 0,
                probability: 0.0,
                impurity: 0.0,
            });
            let right_idx = nodes.len();
            nodes.push(CartNode::Leaf {
                n_obs: 0,
                n_positive: 0,
                probability: 0.0,
                impurity: 0.0,
            });
            nodes[frame.node_idx] = CartNode::Split {
                feature_index: f_idx,
                threshold,
                n_obs: n_node,
                n_positive: n_pos,
                probability: prob,
                impurity: parent_imp,
                impurity_decrease: decrease,
                left: left_idx,
                right: right_idx,
            };
            raw_importances[f_idx] += decrease;
            stack.push(Frame {
                node_idx: right_idx,
                depth: frame.depth + 1,
                indices: right_indices,
            });
            stack.push(Frame {
                node_idx: left_idx,
                depth: frame.depth + 1,
                indices: left_indices,
            });
        } else {
            nodes[frame.node_idx] = CartNode::Leaf {
                n_obs: n_node,
                n_positive: n_pos,
                probability: prob,
                impurity: parent_imp,
            };
        }
    }

    let imp_sum: f64 = raw_importances.iter().sum();
    let feature_importances = if imp_sum > 0.0 {
        raw_importances.into_iter().map(|v| v / imp_sum).collect()
    } else {
        raw_importances
    };

    Ok(CartTree {
        n_features,
        criterion: config.criterion,
        nodes,
        feature_importances,
    })
}
