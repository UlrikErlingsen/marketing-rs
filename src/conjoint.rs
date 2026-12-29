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

//! Ratings-based full-profile conjoint analysis, preference-share simulation,
//! cannibalization analysis, and exhaustive product design optimization.
//!
//! Full-profile conjoint analysis decomposes each respondent's overall preference
//! ratings of multi-attribute product profiles into additive part-worth utilities
//! for every attribute level, then simulates how market share shifts when
//! competing products enter or change.
//!
//! # Sources and conventions
//!
//! Primary published sources:
//!
//! - P. E. Green and V. R. Rao (1971), "Conjoint Measurement for Quantifying
//!   Judgmental Data", *Journal of Marketing Research* 8(3), 355-363.
//!   <https://doi.org/10.1177/002224377100800312>.
//!   Brings additive conjoint measurement to marketing: an overall preference decomposed
//!   into additive part-worths, estimated from rank-order input by MONANOVA rather than by
//!   least squares (pp. 355-358). It suggests rating scales and fractional factorial designs
//!   for larger tasks (pp. 359-360). It prints no importance measure and no share rule.
//! - P. E. Green and V. Srinivasan (1978), "Conjoint Analysis in Consumer
//!   Research: Issues and Outlook", *Journal of Consumer Research* 5(2),
//!   103-123. <https://doi.org/10.1086/208721>.
//!   The part-worth function model (eq. 4, p. 105), coded with `k - 1` dummy variables per
//!   attribute, each attribute's part-worths fixed only up to a constant (p. 106); full-profile
//!   data and OLS among the estimation methods (table, p. 105; p. 113); range-based relative
//!   importance (p. 116); and the max utility choice simulator (p. 117). It names
//!   probability-of-choice rules without a formula (p. 117) and gives the logit IIA example
//!   (p. 113).
//! - P. E. Green and V. Srinivasan (1990), "Conjoint Analysis in Marketing:
//!   New Developments with Implications for Research and Practice", *Journal of
//!   Marketing* 54(4), 3-19. <https://doi.org/10.1177/002224299005400402>.
//!   A review without formulas for the methods below. It describes full-profile ratings with
//!   part-worths estimated by least-squares regression (p. 4; Table 1, p. 5), main-effects
//!   designs and their degrees of freedom (pp. 5-6 and 16), and choice simulators with the max
//!   utility, BTL and logit rules (p. 14 and its note 8), extended to cannibalization and
//!   optimal product search (p. 15).
//! - P. E. Green and A. M. Krieger (1988), "Choice Rules and Sensitivity Analysis in Conjoint
//!   Simulators", *Journal of the Academy of Marketing Science* 16(1), 114-127.
//!   Prints the three choice rules (p. 116): all probability on the highest utility, the BTL ratio
//!   `s_j / sum_k s_k`, and the logit `exp(s_j) / sum_k exp(s_k)` without a scale factor. Its
//!   part-worths are scaled so that the worst level of each attribute is zero (p. 116), so its
//!   utilities are never negative. Adding a constant to every utility can change the BTL shares and
//!   does not change the logit shares. Multiplying by a positive constant does the reverse (Table
//!   2, p. 117).
//! - R. A. Bradley and M. E. Terry (1952), "Rank Analysis of Incomplete Block Designs: I. The
//!   Method of Paired Comparisons", *Biometrika* 39(3-4), 324-345.
//!   <https://doi.org/10.1093/biomet/39.3-4.324>.
//!   The ratio for two items, `pi_i / (pi_i + pi_j)`, with ratings that are not negative and sum to
//!   one (Section 2, p. 325). The paper estimates the ratings from ranked pairs by maximum
//!   likelihood (Section 3, p. 325; Section 4, p. 326). This crate takes utilities from the
//!   ratings conjoint and does not use that likelihood.
//! - R. D. Luce (1959), *Individual Choice Behavior: A Theoretical Analysis*, Wiley, New York (read
//!   in the Dover reprint of 2005).
//!   The ratio for any finite choice set, `v(x) / sum_y v(y)`, follows from his choice axiom when no
//!   choice between two items is certain. The scale `v` is positive and fixed up to a positive factor
//!   (Chapter 1, Section E, Theorem 3).
//!
//! Conventions of this crate:
//!
//! - **Effects coding (zero-sum part-worths).** For attributes with level counts
//!   `L_0, ..., L_{A-1}` (`L_a >= 2`), the design matrix `X` has an intercept
//!   column of `1.0` followed by `L_a - 1` columns per attribute, for
//!   `p = 1 + sum_a (L_a - 1)` parameters. Level `l < L_a - 1` sets column
//!   `l` of its attribute block to `+1.0` and the other columns in the block to
//!   `0.0`; the last level `L_a - 1` sets every column in its attribute block to
//!   `-1.0`. The reconstructed part-worth for the last level is
//!   `u_{a, L_a - 1} = -sum_{l=0}^{L_a - 2} u_{a, l}`, so the part-worths within
//!   every attribute sum to zero in the model, the normalization Green and Srinivasan (1990,
//!   p. 12, note 7) call typical. With `ridge = 0.0` the theoretical part-worths equal those of
//!   reference-level dummy coding with each attribute's part-worths then centred; the
//!   per-attribute constant this moves into the intercept leaves the model of Green and
//!   Srinivasan (1978, eq. 4, p. 105; p. 106) unchanged.
//! - **Estimation (OLS and L2 ridge).** Each respondent's parameter vector solves
//!   `(X^T X + ridge * D) beta = X^T y`, where `D = diag(0, 1, ..., 1)` leaves
//!   the intercept unpenalized and applies `ridge >= 0.0` to the `p - 1`
//!   effects-coded columns. In real arithmetic a constant shift of a respondent's ratings moves only
//!   the intercept. Rounding can also change part-worths and importances. The normal equations are factored once via the
//!   crate's Cholesky solver (maximum [`MAX_PARAMETERS`] = 64 parameters).
//!   Pooled mean part-worths are the respondent averages (in real arithmetic, equivalent to fitting the
//!   same normal equations to the mean ratings across respondents), and
//!   `pooled_r_squared` is `1 - SSE / SST` of the pooled mean predictions across
//!   all respondent-by-profile ratings. When a respondent's ratings are constant
//!   (`SST == 0`), `r_squared` is `0.0`. With `ridge = 0.0` and fitted ratings that vary, `r_squared` is the square of
//!   the Pearson correlation between input and fitted ratings, the internal validity measure of Green and Srinivasan
//!   (1978, p. 115); it is not adjusted for degrees of freedom.
//! - **Relative attribute importance.** For respondent `r`, attribute `a` has
//!   part-worth range `range_a = max_l u_{r,a,l} - min_l u_{r,a,l}`, and
//!   importance `range_a / sum_b range_b`, the ranges normalized to sum to one as in
//!   Green and Srinivasan (1978, p. 116). For a flat respondent whose total
//!   range is `0.0`, all attribute importances are reported as `0.0` rather than
//!   `NaN`. `mean_importances` is the arithmetic mean of individual importances
//!   across respondents (the 1978 paper, p. 116, summarizes them by their means
//!   and standard deviations). Green and Srinivasan (1990, p. 7) report that an
//!   attribute's relative importance rises with its number of levels.
//! - **Choice rules in [`simulate_shares`].**
//!   - [`ShareRule::FirstChoice`]: the max utility rule (Green and Srinivasan 1978,
//!     p. 117; 1990, p. 14; Green and Krieger 1988, p. 116). Each of the `k` products attaining the
//!     respondent's maximum utility gets probability `1 / k`; this tie split is a convention of this crate.
//!   - [`ShareRule::Btl`]: BTL share-of-preference ratio `v_j / sum_k v_k` (Bradley and Terry
//!     1952, p. 325, for two items; Luce 1959, Theorem 3, for larger sets; Green and Krieger
//!     1988, p. 116, in conjoint simulators). Green and Srinivasan (1990, note 8) warn that BTL and logit shares
//!     change under linear transformations of the utilities. **The shift of negative
//!     utilities is a convention of this crate.** It is in none of these papers. The
//!     zero-sum part-worths used here can give a negative utility, which the ratio cannot
//!     take, so this crate uses `v_j = u_j - min_k u_k` whenever `min_j u_j < 0`, and
//!     `v_j = u_j` without shifting when `min_j u_j >= 0`. After a shift the product with the lowest utility has
//!     probability zero, unless all utilities are equal, and the shares can differ from those of part-worths
//!     scaled to a worst level of zero. If `sum_k v_k == 0`, probability `1 / J` is assigned to each product,
//!     also a convention of this crate.
//!   - [`ShareRule::Logit`]: `exp(scale * (u_j - u_max)) / sum_k exp(scale * (u_k - u_max))`
//!     for `scale > 0`, using max-shifted exponents for numerical stability. With
//!     `scale = 1` it is the logit rule of Green and Krieger (1988, p. 116). The scale factor
//!     is an addition of this crate. It reproduces the IIA example of
//!     Green and Srinivasan (1978, p. 113), which prints no formula.
//! - **Awareness and availability adjustment.** When `awareness` and/or
//!   `availability` (each in `[0.0, 1.0]`) are supplied, effective shares are
//!   `effective_shares[j] = raw_shares[j] * awareness[j] * availability[j]` and
//!   final `shares` normalize `effective_shares` to unit sum up to rounding whenever the
//!   total effective share is positive (and `0.0` for all products if the total
//!   effective share is `0.0`).
//!
//! ```
//! use marketing::conjoint::{
//!     fit_conjoint, optimize_product, simulate_shares, source_of_volume, OptimizeOptions,
//!     ProductObjective, ShareRule,
//! };
//!
//! // Full 2x2 factorial design: attribute 0 (2 levels), attribute 1 (2 levels).
//! let levels = [2, 2];
//! let profiles = [[0, 0], [0, 1], [1, 0], [1, 1]];
//! let ratings = [[9.0, 5.0, 5.0, 1.0], [8.0, 6.0, 4.0, 2.0]];
//! let fit = fit_conjoint(&levels, &profiles, &ratings, 0.0)?;
//! assert!((fit.pooled_intercept - 5.0).abs() < 1e-12);
//!
//! // Simulate shares for two incumbents, then enter a third product.
//! let baseline = simulate_shares(&fit, &[[0, 1], [1, 0]], ShareRule::Logit { scale: 1.0 }, None, None, None)?;
//! let post = simulate_shares(&fit, &[[0, 1], [1, 0], [0, 0]], ShareRule::Logit { scale: 1.0 }, None, None, None)?;
//! let sov = source_of_volume(&baseline.shares, &post.shares)?;
//! assert!((sov.draw_fraction.iter().sum::<f64>() - 1.0).abs() < 1e-12);
//!
//! // Exhaustively search for the highest-share candidate against incumbents.
//! let opt = optimize_product(
//!     &fit,
//!     &[[0, 1], [1, 0]],
//!     ShareRule::Logit { scale: 1.0 },
//!     &ProductObjective::MarketShare,
//!     None,
//!     &OptimizeOptions::default(),
//! )?;
//! assert_eq!(opt.top_designs[0].profile, vec![0, 0]);
//! # Ok::<(), marketing::Error>(())
//! ```

use std::cmp::Ordering;

use crate::close_fit::add_up_to_at_most_one;
use crate::exact_sum::ExactSum as Total;
use crate::whole::{self, shares_out};
use crate::{Error, cholesky};

/// Maximum number of design-matrix parameters (`1 + sum_a (L_a - 1)`) accepted
/// by [`fit_conjoint`], matching the crate's Cholesky solver order limit.
pub const MAX_PARAMETERS: usize = cholesky::MAX_ORDER;

/// Default maximum number of feasible product combinations evaluated by
/// [`optimize_product`] before refusing with [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit).
pub const DEFAULT_MAX_COMBINATIONS: usize = 200_000;

/// Estimated part-worths and fit diagnostics for a single respondent.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RespondentPartWorths {
    /// Estimated intercept (the grand mean rating on a balanced design).
    pub intercept: f64,
    /// Zero-sum part-worths per attribute: `part_worths[a][l]` is the part-worth
    /// for level `l` of attribute `a`, with `sum_l part_worths[a][l] == 0`.
    pub part_worths: Vec<Vec<f64>>,
    /// Relative importance of each attribute (`range_a / sum_b range_b`; Green and
    /// Srinivasan 1978, p. 116), or
    /// `0.0` for all attributes when every attribute has zero range.
    pub importances: Vec<f64>,
    /// Coefficient of determination `R^2 = 1 - SSE / SST` on this respondent's
    /// profile ratings, or `0.0` when all ratings are identical (`SST == 0`).
    pub r_squared: f64,
}

impl RespondentPartWorths {
    /// Evaluates this respondent's total additive utility for `profile`.
    ///
    /// Returns `intercept + sum_a part_worths[a][profile[a]]`.
    ///
    /// Error kinds: [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `profile` has the wrong number of attributes, an out-of-range level index,
    /// or if any stored part-worth, of `profile` or not, is non-finite;
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the summed
    /// utility overflows.
    pub fn utility(&self, profile: &[usize]) -> Result<f64, Error> {
        if !self.intercept.is_finite() {
            return Err(Error::invalid("Respondent intercept must be finite."));
        }
        if self.part_worths.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::invalid("Respondent part-worths must be finite."));
        }
        if profile.len() != self.part_worths.len() {
            return Err(Error::invalid(
                "Profile attribute count does not match respondent part-worths.",
            ));
        }
        let mut acc = ExactSum::zero();
        acc.add_f64(self.intercept, false);
        for (a, &level) in profile.iter().enumerate() {
            let levels = &self.part_worths[a];
            let Some(&pw) = levels.get(level) else {
                return Err(Error::invalid("Profile level index is out of range."));
            };
            acc.add_f64(pw, false);
        }
        acc.into_f64("Computed product utility overflowed.")
    }
}

/// Fitted ratings-based full-profile conjoint model across respondents.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConjointFit {
    /// Number of levels (`>= 2`) for each attribute.
    pub attribute_levels: Vec<usize>,
    /// Non-negative L2 ridge penalty applied to non-intercept effects parameters. The last level of each attribute has no
    /// parameter of its own, so the answer depends on which level stands last: keep one order, and a small ridge
    /// or none.
    pub ridge: f64,
    /// Individual-level part-worth estimates, one per respondent in input order.
    pub respondents: Vec<RespondentPartWorths>,
    /// Pooled mean intercept across respondents.
    pub pooled_intercept: f64,
    /// Pooled mean zero-sum part-worths across respondents.
    pub pooled_part_worths: Vec<Vec<f64>>,
    /// Arithmetic mean of relative attribute importances across respondents.
    pub mean_importances: Vec<f64>,
    /// Coefficient of determination `R^2` of the pooled mean model evaluated on
    /// all respondent-by-profile ratings, or `0.0` when all ratings are identical.
    pub pooled_r_squared: f64,
}

impl ConjointFit {
    /// Evaluates the pooled mean additive utility for `profile`.
    ///
    /// Error kinds: [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `profile` or the pooled part-worths are invalid, also when an attribute does not have one
    /// finite part-worth for each of its levels;
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the sum overflows.
    pub fn pooled_utility(&self, profile: &[usize]) -> Result<f64, Error> {
        validate_profile(&self.attribute_levels, profile)?;
        let levels = self.pooled_part_worths.iter().map(Vec::len);
        if !self.pooled_intercept.is_finite() || !levels.eq(self.attribute_levels.iter().copied()) {
            return Err(Error::invalid(
                "Conjoint fit pooled parameters are invalid.",
            ));
        }
        if (self.pooled_part_worths.iter().flatten()).any(|v| !v.is_finite()) {
            return Err(Error::invalid("Pooled part-worths must be finite."));
        }
        let mut acc = ExactSum::zero();
        acc.add_f64(self.pooled_intercept, false);
        for (a, &level) in profile.iter().enumerate() {
            let levels = &self.pooled_part_worths[a];
            let Some(&pw) = levels.get(level) else {
                return Err(Error::invalid(
                    "Conjoint fit pooled part-worths are invalid.",
                ));
            };
            acc.add_f64(pw, false);
        }
        acc.into_f64("Computed pooled utility overflowed.")
    }

    /// Evaluates every respondent's additive utility for `profile`.
    ///
    /// Error kinds: [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `fit` or `profile` is invalid;
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any utility overflows.
    pub fn respondent_utilities(&self, profile: &[usize]) -> Result<Vec<f64>, Error> {
        validate_fit(self)?;
        validate_profile(&self.attribute_levels, profile)?;
        let mut out = Vec::with_capacity(self.respondents.len());
        for respondent in &self.respondents {
            out.push(respondent.utility(profile)?);
        }
        Ok(out)
    }
}

/// Choice rule mapping a respondent's product utilities to individual choice probabilities.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ShareRule {
    /// Maximum-utility (first-choice) rule (Green and Srinivasan 1978, p. 117;
    /// 1990, p. 14; Green and Krieger 1988, p. 116): assigns `1 / k` to each of the `k`
    /// products attaining the respondent's highest utility and `0` to all others.
    /// This compares exact sums of the stored binary part-worths, even when
    /// the displayed utilities round to the same value. See [`fit_conjoint`]
    /// for the scope of tie preservation during estimation.
    FirstChoice,
    /// BTL share-of-preference rule (Bradley and Terry 1952, p. 325; Luce 1959, Theorem 3; Green
    /// and Krieger 1988, p. 116).
    ///
    /// The shift of negative utilities and the equal shares for a zero total are conventions
    /// of this crate. They are in none of these works, whose scales are never negative. If a respondent's
    /// minimum product utility is negative (`min_j u_j < 0`), utilities are
    /// shifted non-negative via `v_j = u_j - min_k u_k`; otherwise `v_j = u_j`.
    /// Probabilities are `v_j / sum_k v_k`, or `1 / J` uniformly when
    /// `sum_k v_k == 0`.
    Btl,
    /// Logit choice rule:
    /// `exp(scale * (u_j - u_max)) / sum_k exp(scale * (u_k - u_max))`.
    ///
    /// With `scale = 1` it is the rule of Green and Krieger (1988, p. 116), which has no scale.
    /// `scale` must be finite and strictly positive (`scale > 0.0`).
    Logit {
        /// Positive scale factor multiplying utility differences.
        scale: f64,
    },
}

/// Market-share simulation output from [`simulate_shares`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShareSimulation {
    /// Final market shares for each offered product. Equal to `raw_shares` when
    /// neither `awareness` nor `availability` is supplied; otherwise normalized
    /// from `effective_shares` to unit sum up to rounding when total effective share is
    /// positive, or all `0.0` when total effective share is zero. They are then shares among the
    /// customers reached, not demand.
    pub shares: Vec<f64>,
    /// Unadjusted preference shares aggregated across respondents before
    /// awareness and availability scaling.
    pub raw_shares: Vec<f64>,
    /// Unnormalized effective shares `raw_shares[j] * awareness[j] * availability[j]`.
    pub effective_shares: Vec<f64>,
    /// Respondent-by-product utility matrix (`n_respondents x n_products`).
    pub utilities: Vec<Vec<f64>>,
    /// Respondent-by-product choice probability matrix (`n_respondents x n_products`)
    /// under the chosen [`ShareRule`] prior to market reach adjustment.
    pub respondent_probabilities: Vec<Vec<f64>>,
}

/// Cannibalization and source-of-volume breakdown from [`source_of_volume`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SourceOfVolume {
    /// Post-entry market share achieved by the new product.
    pub new_product_share: f64,
    /// Share loss `baseline_shares[k] - post_entry_shares[k]` for each incumbent `k`.
    pub incumbent_share_loss: Vec<f64>,
    /// Sum of `incumbent_share_loss` across all incumbents (equals, in real arithmetic,
    /// `new_product_share` when both baseline and post-entry shares sum to `1.0`).
    pub total_cannibalized_share: f64,
    /// Fraction of the new product's share drawn from each incumbent:
    /// `incumbent_share_loss[k] / new_product_share`, or `0.0` when
    /// `new_product_share == 0.0`. It is a net change, not the customers who switched, so it can be negative
    /// or above 1.
    pub draw_fraction: Vec<f64>,
    /// Percentage (`100.0 * draw_fraction[k]`) of the new product's share drawn
    /// from each incumbent.
    pub draw_percentage: Vec<f64>,
}

/// Objective maximized by [`optimize_product`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ProductObjective {
    /// Maximize the candidate product's simulated market share.
    MarketShare,
    /// Maximize expected per-customer contribution:
    /// `market_share * (base_margin + sum_a level_margins[a][profile[a]])`.
    ExpectedContribution {
        /// Base unit contribution margin independent of attribute levels.
        base_margin: f64,
        /// Incremental unit margin per attribute level (`level_margins[a][l]`).
        level_margins: Vec<Vec<f64>>,
    },
}

/// Configuration for exhaustive candidate search in [`optimize_product`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OptimizeOptions {
    /// Number of top-ranked candidate designs to return (`>= 1`). Default: `5`.
    pub top_k: usize,
    /// Maximum number of feasible attribute combinations allowed (`>= 1`).
    /// If the feasible design space exceeds this limit, [`optimize_product`]
    /// returns [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit).
    /// Default: [`DEFAULT_MAX_COMBINATIONS`].
    pub max_combinations: usize,
    /// Optional per-attribute lists of allowed level indices. When `None`, all
    /// levels `0..L_a` of every attribute are feasible.
    pub allowed_levels: Option<Vec<Vec<usize>>>,
    /// Awareness in `[0.0, 1.0]` for the candidate new product. Default: `1.0`.
    pub new_product_awareness: f64,
    /// Availability in `[0.0, 1.0]` for the candidate new product. Default: `1.0`.
    pub new_product_availability: f64,
    /// Optional awareness values in `[0.0, 1.0]` for each incumbent competitor.
    pub incumbent_awareness: Option<Vec<f64>>,
    /// Optional availability values in `[0.0, 1.0]` for each incumbent competitor.
    pub incumbent_availability: Option<Vec<f64>>,
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        Self {
            top_k: 5,
            max_combinations: DEFAULT_MAX_COMBINATIONS,
            allowed_levels: None,
            new_product_awareness: 1.0,
            new_product_availability: 1.0,
            incumbent_awareness: None,
            incumbent_availability: None,
        }
    }
}

/// A candidate product design ranked by [`optimize_product`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CandidateDesign {
    /// Attribute level indices defining the candidate product profile.
    pub profile: Vec<usize>,
    /// Simulated market share of the candidate product against the incumbents. With awareness or availability
    /// it is a share among the customers reached, not demand.
    pub market_share: f64,
    /// Unit contribution margin of the candidate profile (`None` under
    /// [`ProductObjective::MarketShare`]).
    pub unit_margin: Option<f64>,
    /// Objective value maximized during ranking. With awareness or availability it counts only the customers
    /// reached: it is not the profit per customer of the market.
    pub objective_value: f64,
    /// Pooled mean utility of the candidate profile across respondents.
    pub pooled_utility: f64,
}

/// Result of exhaustive product design search from [`optimize_product`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProductOptimization {
    /// Total number of feasible attribute combinations evaluated.
    pub evaluated_combinations: usize,
    /// Top-ranked candidate designs ordered from best to worst.
    pub top_designs: Vec<CandidateDesign>,
}

/// Builds the effects-coded conjoint design matrix `X` (`n_profiles x p`).
///
/// Column `0` is the intercept (`1.0`). Each attribute `a` with `L_a` levels
/// contributes `L_a - 1` columns: level `l < L_a - 1` sets its column to `+1.0`
/// and the rest of its block to `0.0`; level `L_a - 1` sets every column in its
/// block to `-1.0`.
///
/// Error kinds: [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for
/// empty attributes, any level count `< 2`, empty profiles, or out-of-range
/// profile level indices; [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit)
/// if total parameters `1 + sum_a (L_a - 1)` exceeds [`MAX_PARAMETERS`].
pub fn effects_design_matrix<P: AsRef<[usize]>>(
    attribute_levels: &[usize],
    profiles: &[P],
) -> Result<Vec<Vec<f64>>, Error> {
    let p = validate_attribute_levels(attribute_levels)?;
    if profiles.is_empty() {
        return Err(Error::invalid("At least one profile is required."));
    }
    let mut design = Vec::with_capacity(profiles.len());
    for profile in profiles {
        let row_levels = profile.as_ref();
        validate_profile(attribute_levels, row_levels)?;
        let mut row = vec![0.0_f64; p];
        row[0] = 1.0;
        let mut col = 1;
        for (&n_levels, &level) in attribute_levels.iter().zip(row_levels) {
            let block_len = n_levels - 1;
            if level < block_len {
                row[col + level] = 1.0;
            } else {
                for slot in &mut row[col..col + block_len] {
                    *slot = -1.0;
                }
            }
            col += block_len;
        }
        design.push(row);
    }
    Ok(design)
}

/// Fits a ratings-based full-profile conjoint model using effects coding and
/// OLS (`ridge == 0.0`) or L2 ridge regression (`ridge > 0.0`).
///
/// The design matrix has `p = 1 + sum_a (L_a - 1)` columns (intercept plus
/// `L_a - 1` effects-coded columns per attribute). Ridge regularization
/// penalizes only the `p - 1` effects-coded columns, leaving the intercept
/// unpenalized. Full zero-sum part-worths are reconstructed for every attribute
/// and respondent, together with relative attribute importances, individual
/// `R^2`, pooled mean part-worths, mean importances, and pooled `R^2`.
///
/// If every observed level of every attribute has the same mean rating,
/// the respondent gets zero part-worths, zero importances and zero `R^2`.
/// So does a respondent whose ratings differ [only by rounding](crate::panel#predictor-precision).
/// The fit compares sums times counts exactly on the supplied binary ratings,
/// even for unequal group sizes, nonconstant ratings and positive ridge. Means that differ only
/// [because decimals are stored rounded](crate::panel#effects-of-zero) are the same too.
/// Round calculated ratings, such as a difference of two scores, to their intended decimals first: a
/// calculation leaves more rounding than that, and it can still get importances.
///
/// For small rational fits, each respondent's part-worths preserve the
/// ordering and ties of the exact normal-equation solution in any observation
/// order. This includes unpenalized 3 by 3 grids with integer ratings 1 to 10.
/// The check scales the penalty and ratings separately to integers by powers
/// of two. It requires a penalty denominator at most 2^52, scaled penalty
/// below 2^53, scaled rating magnitudes below 2^62, and fraction-free
/// elimination within signed 128-bit arithmetic. Each nonzero effect vector
/// must reduce to integer multiples of a common unit with absolute multipliers
/// at most 1024, including the omitted levels. The unit before and after
/// reduction must be normal and the final products finite.
///
/// Where separate rounding could break a tie, the fit rounds one shared
/// unit, retaining at least 43 significant bits. Outside these limits,
/// the refined floating-point solution can lose mathematical ties.
/// [`simulate_shares`] and [`optimize_product`] always use exact sums of
/// the stored respondent coefficients for [`ShareRule::FirstChoice`].
/// The guarantee excludes pooled averages and rounded utility displays.
///
/// Error kinds:
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for empty
///   inputs, level counts `< 2`, mismatched shapes, out-of-range level indices,
///   non-finite ratings, or a negative/non-finite `ridge`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if the parameter
///   count `p` exceeds [`MAX_PARAMETERS`].
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if
///   `ridge == 0.0` and the design has fewer profiles than parameters or is
///   rank-deficient / collinear.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision)
///   if the regularized normal equations are too ill-conditioned for the solver.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate
///   sums or solutions overflow.
pub fn fit_conjoint<P, R>(
    attribute_levels: &[usize],
    profiles: &[P],
    ratings: &[R],
    ridge: f64,
) -> Result<ConjointFit, Error>
where
    P: AsRef<[usize]>,
    R: AsRef<[f64]>,
{
    let p = validate_attribute_levels(attribute_levels)?;
    if !ridge.is_finite() || ridge < 0.0 {
        return Err(Error::invalid(
            "Ridge penalty must be finite and non-negative.",
        ));
    }
    if profiles.is_empty() {
        return Err(Error::invalid("At least one profile is required."));
    }
    if ratings.is_empty() {
        return Err(Error::invalid("At least one respondent is required."));
    }
    let n_profiles = profiles.len();
    let n_respondents = ratings.len();
    let n_attributes = attribute_levels.len();

    for rating_row in ratings {
        let row = rating_row.as_ref();
        if row.len() != n_profiles {
            return Err(Error::invalid(
                "Each respondent rating row must match the number of profiles.",
            ));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("All respondent ratings must be finite."));
        }
    }

    if ridge == 0.0 && n_profiles < p {
        return Err(Error::not_identified(
            "Underdetermined conjoint design: need at least as many profiles as parameters when ridge is zero.",
        ));
    }

    let design = effects_design_matrix(attribute_levels, profiles)?;

    // Form lower triangle of Gram matrix A = X^T X + ridge * diag(0, 1, ..., 1).
    let mut gram = vec![0.0_f64; p * p];
    for row in &design {
        for i in 0..p {
            let xi = row[i];
            if xi == 0.0 {
                continue;
            }
            for j in 0..=i {
                gram[i * p + j] += xi * row[j];
            }
        }
    }
    if gram.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "Normal-equation Gram matrix overflowed.",
        ));
    }
    let integer_design = IntegerDesign::new(&gram, p, ridge);
    let mut gram_dd: Vec<Dd> = gram.iter().map(|&v| Dd::from_f64(v)).collect();
    if ridge > 0.0 {
        for i in 1..p {
            let idx = i * p + i;
            gram_dd[idx] = Dd::two_sum(gram[idx], ridge);
            gram[idx] += ridge;
        }
    }
    if gram.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "Normal-equation Gram matrix overflowed.",
        ));
    }

    let solver = cholesky::solver(p, &gram).map_err(|err| {
        if ridge == 0.0 {
            Error::not_identified(
                "The conjoint design matrix is rank-deficient or too ill-conditioned for unpenalized OLS.",
            )
        } else {
            err
        }
    })?;

    let mut respondents = Vec::with_capacity(n_respondents);
    let mut intercept_total = Total::new();
    let mut beta_totals = vec![Total::new(); p];

    let mut rhs_dd = vec![Dd::from_f64(0.0); p];
    let mut rhs_hi = vec![0.0_f64; p];
    let mut res_hi = vec![0.0_f64; p];
    let mut fitted_row = vec![0.0_f64; n_profiles];

    // Which profiles show each level of each attribute.
    let level_columns = || {
        (attribute_levels.iter().enumerate()).flat_map(|(a, &n)| {
            (0..n).map(move |level| {
                (profiles.iter()).map(move |p| if p.as_ref()[a] == level { 1.0 } else { 0.0 })
            })
        })
    };
    let mut all_flat = true;
    for rating_row in ratings {
        let y = rating_row.as_ref();
        let level = crate::close_fit::level(y);
        let y_mean_dd = if let Some(level) = level {
            Dd::from_f64(level)
        } else {
            let mean = Total::from_finite(y.iter().copied())
                .mean_parts(n_profiles, "Rating mean overflowed.")?;
            Dd {
                hi: mean.hi,
                lo: mean.lo,
            }
        };
        let (intercept, part_worths, importances, r_squared) = if level.is_some()
            || no_main_effects(attribute_levels, profiles, y)
            || crate::close_fit::no_effect(level_columns(), y, crate::exact_sum::storage_rounding)
        {
            let zero_pws = attribute_levels
                .iter()
                .map(|&n_levels| vec![0.0_f64; n_levels])
                .collect();
            intercept_total.add(y_mean_dd.hi);
            intercept_total.add(y_mean_dd.lo);
            (
                y_mean_dd.to_f64(),
                zero_pws,
                vec![0.0_f64; n_attributes],
                0.0_f64,
            )
        } else {
            all_flat = false;
            rhs_dd.fill(Dd::from_f64(0.0));
            for (row, &ym) in design.iter().zip(y) {
                let yc_dd = Dd::from_f64(ym).sub(y_mean_dd);
                for j in 0..p {
                    let x = row[j];
                    if x == 1.0 {
                        rhs_dd[j] = rhs_dd[j].add(yc_dd);
                    } else if x == -1.0 {
                        rhs_dd[j] = rhs_dd[j].sub(yc_dd);
                    } else if x != 0.0 {
                        let Some(term) = yc_dd.mul(Dd::from_f64(x)) else {
                            return Err(Error::out_of_range(
                                "Normal-equation right-hand side overflowed.",
                            ));
                        };
                        rhs_dd[j] = rhs_dd[j].add(term);
                    }
                }
            }
            for j in 0..p {
                rhs_hi[j] = rhs_dd[j].to_f64();
            }
            if rhs_hi.iter().any(|v| !v.is_finite()) {
                return Err(Error::out_of_range(
                    "Normal-equation right-hand side overflowed.",
                ));
            }
            let beta_c = solver.solve(&rhs_hi)?;
            let mut beta_dd: Vec<Dd> = beta_c.iter().map(|&v| Dd::from_f64(v)).collect();
            for _ in 0..4 {
                let mut res_ok = true;
                for j in 0..p {
                    let mut r = rhs_dd[j];
                    for k in 0..p {
                        let a_jk = if j >= k {
                            gram_dd[j * p + k]
                        } else {
                            gram_dd[k * p + j]
                        };
                        let Some(prod) = a_jk.mul(beta_dd[k]) else {
                            res_ok = false;
                            break;
                        };
                        r = r.sub(prod);
                        if !r.hi.is_finite() {
                            res_ok = false;
                            break;
                        }
                    }
                    if !res_ok {
                        break;
                    }
                    let r_f64 = r.to_f64();
                    if !r_f64.is_finite() {
                        res_ok = false;
                        break;
                    }
                    res_hi[j] = r_f64;
                }
                if !res_ok {
                    break;
                }
                let Ok(delta) = solver.solve(&res_hi) else {
                    break;
                };
                let mut max_delta = 0.0_f64;
                let mut max_beta = 0.0_f64;
                for j in 0..p {
                    let d = delta[j];
                    if d.abs() > max_delta {
                        max_delta = d.abs();
                    }
                    let updated = beta_dd[j].add(Dd::from_f64(d));
                    if !updated.hi.is_finite() {
                        res_ok = false;
                        break;
                    }
                    beta_dd[j] = updated;
                    if updated.hi.abs() > max_beta {
                        max_beta = updated.hi.abs();
                    }
                }
                if !res_ok || max_delta == 0.0 || max_delta <= 1e-31 * max_beta {
                    break;
                }
            }
            let intercept_dd = y_mean_dd.add(beta_dd[0]);
            let intercept = intercept_dd.to_f64();
            if !intercept.is_finite() {
                return Err(Error::out_of_range("Estimated intercept overflowed."));
            }
            let mut part_worths = reconstruct_part_worths(attribute_levels, &beta_dd)?;
            if let Some((nums, unit)) = integer_design.as_ref().and_then(|d| d.effects(&design, y))
                && common_unit_effects(&part_worths, &nums, unit, &mut beta_dd).is_some()
            {
                part_worths = reconstruct_part_worths(attribute_levels, &beta_dd)?;
            }
            let importances = compute_importances(&part_worths)?;

            intercept_total.add(intercept_dd.hi);
            intercept_total.add(intercept_dd.lo);
            for k in 1..p {
                beta_totals[k].add(beta_dd[k].hi);
                beta_totals[k].add(beta_dd[k].lo);
            }

            for (m, profile) in profiles.iter().enumerate() {
                let mut pred = intercept;
                for (a, &level) in profile.as_ref().iter().enumerate() {
                    pred += part_worths[a][level];
                }
                if !pred.is_finite() {
                    return Err(Error::out_of_range("Fitted rating prediction overflowed."));
                }
                fitted_row[m] = pred;
            }
            let r_squared = compute_r_squared(y, &fitted_row)?;
            (intercept, part_worths, importances, r_squared)
        };

        respondents.push(RespondentPartWorths {
            intercept,
            part_worths,
            importances,
            r_squared,
        });
    }

    // Pool both components before rounding. Even when the sum overflows
    // a double, the mean can be finite.
    let pooled = |sum: &Total| -> Result<Dd, Error> {
        let mean = sum.mean_parts(n_respondents, "Pooled coefficient overflowed.")?;
        Ok(Dd {
            hi: mean.hi,
            lo: mean.lo,
        })
    };
    let pooled_intercept_sum = pooled(&intercept_total)?.to_f64();
    let pb_mean_dd = beta_totals
        .iter()
        .map(pooled)
        .collect::<Result<Vec<_>, _>>()?;
    let pooled_pw_sums = reconstruct_part_worths(attribute_levels, &pb_mean_dd)?;

    let pooled_predictions: Vec<f64> = profiles
        .iter()
        .map(|profile| {
            let mut pred = pooled_intercept_sum;
            for (a, &level) in profile.as_ref().iter().enumerate() {
                pred += pooled_pw_sums[a][level];
            }
            if !pred.is_finite() {
                return Err(Error::out_of_range("Pooled prediction overflowed."));
            }
            Ok(pred)
        })
        .collect::<Result<Vec<f64>, Error>>()?;

    let pooled_r_squared = if all_flat {
        0.0
    } else {
        compute_pooled_r_squared(ratings, &pooled_predictions)?
    };

    let mean_importances = (0..n_attributes)
        .map(|a| {
            let own: Vec<f64> = respondents.iter().map(|r| r.importances[a]).collect();
            whole::total(&own) / (n_respondents as f64)
        })
        .collect();

    Ok(ConjointFit {
        attribute_levels: attribute_levels.to_vec(),
        ridge,
        respondents,
        pooled_intercept: pooled_intercept_sum,
        pooled_part_worths: pooled_pw_sums,
        mean_importances,
        pooled_r_squared,
    })
}

/// Simulates preference shares across `products` for a fitted conjoint model.
///
/// Evaluates each respondent's utility for every product profile, converts
/// utilities to respondent-level choice probabilities using `rule`, aggregates
/// across respondents with optional non-negative `weights` (equal weights when
/// `None`), and optionally applies multiplicative `awareness` and `availability`
/// reach adjustments (`[0.0, 1.0]`).
///
/// [`ShareRule::FirstChoice`] compares exact sums of respondent part-worths [as stored](crate#numbers-as-stored).
/// Two utilities that round to the same value can have different sums. See [`fit_conjoint`] for fitted ties.
///
/// Error kinds:
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `fit` is
///   invalid, `products` is empty, any product profile is invalid, `rule` has
///   non-positive or non-finite logit scale, `weights` has wrong length /
///   negative / non-finite / zero total, or `awareness` / `availability` has
///   wrong length or values outside `[0.0, 1.0]`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if utilities or
///   weight sums overflow.
///
/// Awareness and availability are [compared as stored](crate#numbers-as-stored) with 1.
pub fn simulate_shares<P: AsRef<[usize]>>(
    fit: &ConjointFit,
    products: &[P],
    rule: ShareRule,
    weights: Option<&[f64]>,
    awareness: Option<&[f64]>,
    availability: Option<&[f64]>,
) -> Result<ShareSimulation, Error> {
    validate_fit(fit)?;
    validate_share_rule(rule)?;
    if products.is_empty() {
        return Err(Error::invalid(
            "At least one product profile is required for share simulation.",
        ));
    }
    for product in products {
        validate_profile(&fit.attribute_levels, product.as_ref())?;
    }

    let n_respondents = fit.respondents.len();
    let n_products = products.len();
    let total_weight = validate_weights(weights, n_respondents)?;
    validate_unit_slice(awareness, n_products, "Awareness")?;
    validate_unit_slice(availability, n_products, "Availability")?;

    let mut utilities = Vec::with_capacity(n_respondents);
    let mut respondent_probabilities = Vec::with_capacity(n_respondents);
    let mut totals = vec![Total::new(); n_products];

    for (r, respondent) in fit.respondents.iter().enumerate() {
        let mut u_row = Vec::with_capacity(n_products);
        for product in products {
            u_row.push(respondent.utility(product.as_ref())?);
        }
        let mut p_row = vec![0.0_f64; n_products];
        match rule {
            ShareRule::FirstChoice => {
                first_choice_probabilities(&respondent.part_worths, products, &u_row, &mut p_row);
            }
            _ => choice_probabilities(&u_row, rule, &mut p_row)?,
        }

        let w = match weights {
            Some(ws) => ws[r] / total_weight,
            None => 1.0 / (n_respondents as f64),
        };
        for j in 0..n_products {
            totals[j].add(w * p_row[j]);
        }

        utilities.push(u_row);
        respondent_probabilities.push(p_row);
    }
    let mut raw_shares = vec![0.0; n_products];
    collect_shares(&totals, &mut raw_shares)?;
    // Rounding in the weights and the products can take the total past 1.
    shares_out(&mut raw_shares);

    let (effective_shares, shares) = apply_market_adjustments(&raw_shares, awareness, availability);

    Ok(ShareSimulation {
        shares,
        raw_shares,
        effective_shares,
        utilities,
        respondent_probabilities,
    })
}

/// Computes incumbent cannibalization and source-of-volume shares when a new
/// product enters an existing market.
///
/// `baseline_shares` holds the pre-entry shares of the `K` incumbents (`K >= 1`),
/// and `post_entry_shares` holds the `K + 1` post-entry shares with the `K`
/// incumbents in the same order followed by the new product at index `K`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
///   `baseline_shares` is empty, `post_entry_shares.len() != baseline_shares.len() + 1`,
///   any share is non-finite or outside `[0.0, 1.0]`, or either vector sums above
///   `1.0 + 1e-9`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any draw
///   fraction or draw percentage (`100.0 * draw_fraction`) overflows finite
///   `f64`.
pub fn source_of_volume(
    baseline_shares: &[f64],
    post_entry_shares: &[f64],
) -> Result<SourceOfVolume, Error> {
    if baseline_shares.is_empty() {
        return Err(Error::invalid(
            "At least one incumbent baseline share is required.",
        ));
    }
    let k = baseline_shares.len();
    if post_entry_shares.len() != k + 1 {
        return Err(Error::invalid(
            "post_entry_shares must have length baseline_shares.len() + 1.",
        ));
    }
    for &s in baseline_shares {
        if !s.is_finite() || !(0.0..=1.0).contains(&s) {
            return Err(Error::invalid(
                "All baseline shares must be finite and in [0, 1].",
            ));
        }
    }
    for &s in post_entry_shares {
        if !s.is_finite() || !(0.0..=1.0).contains(&s) {
            return Err(Error::invalid(
                "All post-entry shares must be finite and in [0, 1].",
            ));
        }
    }
    if [baseline_shares, post_entry_shares]
        .iter()
        .any(|shares| !add_up_to_at_most_one(shares, 1e-9))
    {
        return Err(Error::invalid("Market shares cannot sum above 1."));
    }

    let new_product_share = post_entry_shares[k];
    let mut incumbent_share_loss = Vec::with_capacity(k);
    for i in 0..k {
        let loss = baseline_shares[i] - post_entry_shares[i];
        incumbent_share_loss.push(loss);
    }
    let total_cannibalized_share = Total::from_finite(incumbent_share_loss.iter().copied())
        .sum("Total incumbent share loss overflowed.")?;

    let mut draw_fraction = Vec::with_capacity(k);
    let mut draw_percentage = Vec::with_capacity(k);
    if new_product_share == 0.0 {
        draw_fraction.resize(k, 0.0);
        draw_percentage.resize(k, 0.0);
    } else {
        for &loss in &incumbent_share_loss {
            let frac = loss / new_product_share;
            let pct = 100.0 * frac;
            if !frac.is_finite() || !pct.is_finite() {
                return Err(Error::out_of_range("Source-of-volume ratio overflowed."));
            }
            draw_fraction.push(frac);
            draw_percentage.push(pct);
        }
    }

    Ok(SourceOfVolume {
        new_product_share,
        incumbent_share_loss,
        total_cannibalized_share,
        draw_fraction,
        draw_percentage,
    })
}

/// Exhaustively evaluates all feasible attribute combinations against
/// `incumbents` and returns the top-ranked candidate designs.
///
/// Each feasible candidate is appended to `incumbents` and simulated under
/// `rule`, optional respondent `weights`, and optional awareness/availability
/// reach settings in `options`. Candidates are ranked descending by
/// `objective_value` (then `market_share`, then `pooled_utility`, then
/// lexicographically ascending `profile`).
///
/// Candidate shares under [`ShareRule::FirstChoice`] use the same exact
/// comparison of stored part-worths as [`simulate_shares`]. The pooled
/// utility used to rank equal objectives and shares is rounded to `f64`.
///
/// Error kinds:
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for invalid
///   fit, incumbents, share rule, objective margins, weights, or options.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if the total number
///   of feasible attribute combinations exceeds `options.max_combinations` or
///   overflows `usize`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any utility,
///   margin, or objective calculation overflows.
///
/// Each product's weighted probabilities and each design's margin components
/// are summed exactly before rounding. Rankings still use the computed shares
/// and contributions [as stored](crate#numbers-as-stored). A last digit can break a tie.
///
/// With few respondents, the best design can look better than it is: see [A method that picks
/// always picks something](crate#a-method-that-picks-always-picks-something).
pub fn optimize_product<P: AsRef<[usize]>>(
    fit: &ConjointFit,
    incumbents: &[P],
    rule: ShareRule,
    objective: &ProductObjective,
    weights: Option<&[f64]>,
    options: &OptimizeOptions,
) -> Result<ProductOptimization, Error> {
    validate_fit(fit)?;
    validate_share_rule(rule)?;
    if options.top_k == 0 {
        return Err(Error::invalid("top_k must be at least 1."));
    }
    if options.max_combinations == 0 {
        return Err(Error::invalid("max_combinations must be at least 1."));
    }
    if !options.new_product_awareness.is_finite()
        || !(0.0..=1.0).contains(&options.new_product_awareness)
    {
        return Err(Error::invalid(
            "new_product_awareness must be finite and in [0, 1].",
        ));
    }
    if !options.new_product_availability.is_finite()
        || !(0.0..=1.0).contains(&options.new_product_availability)
    {
        return Err(Error::invalid(
            "new_product_availability must be finite and in [0, 1].",
        ));
    }
    let n_incumbents = incumbents.len();
    for incumbent in incumbents {
        validate_profile(&fit.attribute_levels, incumbent.as_ref())?;
    }
    validate_unit_slice(
        options.incumbent_awareness.as_deref(),
        n_incumbents,
        "Incumbent awareness",
    )?;
    validate_unit_slice(
        options.incumbent_availability.as_deref(),
        n_incumbents,
        "Incumbent availability",
    )?;
    validate_objective(&fit.attribute_levels, objective)?;

    let n_respondents = fit.respondents.len();
    let total_weight = validate_weights(weights, n_respondents)?;
    let norm_weights: Vec<f64> = match weights {
        Some(ws) => ws.iter().map(|&w| w / total_weight).collect(),
        None => vec![1.0 / (n_respondents as f64); n_respondents],
    };

    let feasible_levels =
        resolve_allowed_levels(&fit.attribute_levels, options.allowed_levels.as_deref())?;
    let mut total_combinations: usize = 1;
    for levels in &feasible_levels {
        total_combinations = total_combinations
            .checked_mul(levels.len())
            .ok_or_else(|| {
                Error::work_limit(
                    "Candidate product combination count exceeds max_combinations limit.",
                )
            })?;
        if total_combinations > options.max_combinations {
            return Err(Error::work_limit(
                "Candidate product combination count exceeds max_combinations limit.",
            ));
        }
    }

    // Determine whether reach adjustments are active.
    let has_adjustments = options.incumbent_awareness.is_some()
        || options.incumbent_availability.is_some()
        || options.new_product_awareness != 1.0
        || options.new_product_availability != 1.0;

    let n_products = n_incumbents + 1;
    let mut product_awareness = vec![1.0_f64; n_products];
    let mut product_availability = vec![1.0_f64; n_products];
    if has_adjustments {
        for j in 0..n_incumbents {
            product_awareness[j] = options.incumbent_awareness.as_ref().map_or(1.0, |v| v[j]);
            product_availability[j] = options
                .incumbent_availability
                .as_ref()
                .map_or(1.0, |v| v[j]);
        }
        product_awareness[n_incumbents] = options.new_product_awareness;
        product_availability[n_incumbents] = options.new_product_availability;
    }

    // Precompute exact incumbent utilities for each respondent once, and exact incumbent
    // FirstChoice winners when needed.
    let mut incumbent_utilities: Vec<Vec<f64>> = Vec::with_capacity(n_respondents);
    let mut inc_winner_indices: Vec<Vec<usize>> = Vec::with_capacity(n_respondents);
    for respondent in &fit.respondents {
        let mut row = Vec::with_capacity(n_incumbents);
        for incumbent in incumbents {
            row.push(respondent.utility(incumbent.as_ref())?);
        }
        let mut winners: Vec<usize> = Vec::new();
        if matches!(rule, ShareRule::FirstChoice) && !incumbents.is_empty() {
            let max_u = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for (j, &u) in row.iter().enumerate() {
                if u == max_u {
                    if let Some(&rep) = winners.first() {
                        match compare_profiles_exact(
                            &respondent.part_worths,
                            incumbents[j].as_ref(),
                            incumbents[rep].as_ref(),
                        ) {
                            Ordering::Greater => {
                                winners.clear();
                                winners.push(j);
                            }
                            Ordering::Equal => winners.push(j),
                            Ordering::Less => {}
                        }
                    } else {
                        winners.push(j);
                    }
                }
            }
        }
        incumbent_utilities.push(row);
        inc_winner_indices.push(winners);
    }

    let n_attributes = fit.attribute_levels.len();
    let mut indices = vec![0usize; n_attributes];
    let mut profile = vec![0usize; n_attributes];
    let mut u_buf = vec![0.0_f64; n_products];
    let mut p_buf = vec![0.0_f64; n_products];
    let mut raw_shares = vec![0.0_f64; n_products];
    let mut totals = vec![Total::new(); n_products];
    let err_cand_factor = 2.0 * ((n_attributes + 2) as f64) * f64::EPSILON;

    let keep = options.top_k.min(total_combinations);
    let mut top: Vec<CandidateDesign> = Vec::with_capacity(keep + 1);

    for _ in 0..total_combinations {
        for a in 0..n_attributes {
            profile[a] = feasible_levels[a][indices[a]];
        }

        // Compute candidate raw shares across respondents.
        totals.iter_mut().for_each(Total::clear);
        if matches!(rule, ShareRule::FirstChoice) {
            for (r, respondent) in fit.respondents.iter().enumerate() {
                let mut u_cand = respondent.intercept;
                let mut cand_abs_sum = respondent.intercept.abs();
                for (a, &level) in profile.iter().enumerate() {
                    let pw = respondent.part_worths[a][level];
                    u_cand += pw;
                    cand_abs_sum += pw.abs();
                }
                if !u_cand.is_finite() || cand_abs_sum >= 1e295 {
                    let _ = respondent.utility(&profile)?;
                }
                let w = norm_weights[r];
                if n_incumbents == 0 {
                    totals[0].add(w);
                    continue;
                }
                let rep = inc_winner_indices[r][0];
                let max_inc = incumbent_utilities[r][rep];
                let fast_strictly_below = if cand_abs_sum < 1e295 && u_cand.is_finite() {
                    let err_cand = err_cand_factor * cand_abs_sum;
                    let err_inc = f64::EPSILON * max_inc.abs() + f64::MIN_POSITIVE;
                    (max_inc - u_cand) > 2.0 * (err_cand + err_inc) + f64::MIN_POSITIVE
                } else {
                    false
                };
                let ord = if fast_strictly_below {
                    Ordering::Less
                } else {
                    compare_profiles_exact(
                        &respondent.part_worths,
                        &profile,
                        incumbents[rep].as_ref(),
                    )
                };
                match ord {
                    Ordering::Greater => {
                        totals[n_incumbents].add(w);
                    }
                    Ordering::Equal => {
                        let k_inc = inc_winner_indices[r].len();
                        let p = 1.0 / ((k_inc + 1) as f64);
                        totals[n_incumbents].add(w * p);
                        for &inc_idx in &inc_winner_indices[r] {
                            totals[inc_idx].add(w * p);
                        }
                    }
                    Ordering::Less => {
                        let k_inc = inc_winner_indices[r].len();
                        let p = 1.0 / (k_inc as f64);
                        for &inc_idx in &inc_winner_indices[r] {
                            totals[inc_idx].add(w * p);
                        }
                    }
                }
            }
        } else {
            for (r, respondent) in fit.respondents.iter().enumerate() {
                u_buf[..n_incumbents].copy_from_slice(&incumbent_utilities[r]);
                u_buf[n_incumbents] = respondent.utility(&profile)?;

                choice_probabilities(&u_buf, rule, &mut p_buf)?;
                let w = norm_weights[r];
                for j in 0..n_products {
                    totals[j].add(w * p_buf[j]);
                }
            }
        }

        // The same steps as in `simulate_shares`.
        collect_shares(&totals, &mut raw_shares)?;
        shares_out(&mut raw_shares);
        if has_adjustments {
            for j in 0..n_products {
                raw_shares[j] = raw_shares[j] * product_awareness[j] * product_availability[j];
            }
            shares_out(&mut raw_shares);
        }
        let market_share = raw_shares[n_incumbents];

        let pooled_utility = fit.pooled_utility(&profile)?;
        let (unit_margin, objective_value) = match objective {
            ProductObjective::MarketShare => (None, market_share),
            ProductObjective::ExpectedContribution {
                base_margin,
                level_margins,
            } => {
                let mut total = Total::from_finite([*base_margin]);
                for (a, &level) in profile.iter().enumerate() {
                    total.add(level_margins[a][level]);
                }
                let margin = total.sum("Candidate unit margin overflowed.")?;
                let raw_contrib = market_share * margin;
                if !raw_contrib.is_finite() {
                    return Err(Error::out_of_range(
                        "Candidate expected contribution overflowed.",
                    ));
                }
                let contrib = canonical_zero(raw_contrib);
                (Some(margin), contrib)
            }
        };

        // Insert into bounded sorted top list (best-first).
        let qualifies = top.len() < keep
            || compare_candidate_values(
                objective_value,
                market_share,
                pooled_utility,
                &profile,
                top.last().expect("top is non-empty when len >= keep"),
            ) == Ordering::Less;

        if qualifies {
            let candidate = CandidateDesign {
                profile: profile.clone(),
                market_share,
                unit_margin,
                objective_value,
                pooled_utility,
            };
            let pos = top
                .binary_search_by(|existing| compare_candidates(existing, &candidate))
                .unwrap_or_else(|e| e);
            top.insert(pos, candidate);
            if top.len() > keep {
                top.pop();
            }
        }

        // Advance odometer in lexicographic order.
        for a in (0..n_attributes).rev() {
            indices[a] += 1;
            if indices[a] < feasible_levels[a].len() {
                break;
            }
            indices[a] = 0;
        }
    }

    Ok(ProductOptimization {
        evaluated_combinations: total_combinations,
        top_designs: top,
    })
}

fn validate_attribute_levels(attribute_levels: &[usize]) -> Result<usize, Error> {
    if attribute_levels.is_empty() {
        return Err(Error::invalid("At least one attribute is required."));
    }
    let mut p: usize = 1;
    for &n_levels in attribute_levels {
        if n_levels < 2 {
            return Err(Error::invalid(
                "Every attribute must have at least 2 levels.",
            ));
        }
        p = p
            .checked_add(n_levels - 1)
            .ok_or_else(|| Error::work_limit("Conjoint parameter count exceeds MAX_PARAMETERS."))?;
        if p > MAX_PARAMETERS {
            return Err(Error::work_limit(
                "Conjoint parameter count exceeds MAX_PARAMETERS.",
            ));
        }
    }
    Ok(p)
}

fn validate_profile(attribute_levels: &[usize], profile: &[usize]) -> Result<(), Error> {
    if profile.len() != attribute_levels.len() {
        return Err(Error::invalid(
            "Profile length must match the number of attributes.",
        ));
    }
    for (&n_levels, &level) in attribute_levels.iter().zip(profile) {
        if level >= n_levels {
            return Err(Error::invalid("Profile level index is out of range."));
        }
    }
    Ok(())
}

fn validate_fit(fit: &ConjointFit) -> Result<(), Error> {
    if fit.attribute_levels.is_empty() {
        return Err(Error::invalid(
            "Conjoint fit must have at least one attribute.",
        ));
    }
    if fit.attribute_levels.iter().any(|&l| l < 2) {
        return Err(Error::invalid(
            "Every attribute in conjoint fit must have at least 2 levels.",
        ));
    }
    if fit.respondents.is_empty() {
        return Err(Error::invalid(
            "Conjoint fit must have at least one respondent.",
        ));
    }
    for respondent in &fit.respondents {
        if !respondent.intercept.is_finite() {
            return Err(Error::invalid("Respondent intercept must be finite."));
        }
        if respondent.part_worths.len() != fit.attribute_levels.len() {
            return Err(Error::invalid(
                "Respondent part-worths attribute count does not match attribute_levels.",
            ));
        }
        for (a, &n_levels) in fit.attribute_levels.iter().enumerate() {
            if respondent.part_worths[a].len() != n_levels {
                return Err(Error::invalid(
                    "Respondent part-worths level count does not match attribute_levels.",
                ));
            }
            if respondent.part_worths[a].iter().any(|v| !v.is_finite()) {
                return Err(Error::invalid("Respondent part-worths must be finite."));
            }
        }
    }
    Ok(())
}

fn validate_share_rule(rule: ShareRule) -> Result<(), Error> {
    match rule {
        ShareRule::FirstChoice | ShareRule::Btl => Ok(()),
        ShareRule::Logit { scale } => {
            if !scale.is_finite() || scale <= 0.0 {
                Err(Error::invalid(
                    "Logit scale parameter must be finite and strictly positive.",
                ))
            } else {
                Ok(())
            }
        }
    }
}

fn collect_shares(totals: &[Total], shares: &mut [f64]) -> Result<(), Error> {
    for (out, sum) in shares.iter_mut().zip(totals) {
        *out = sum.sum("Weighted share overflowed.")?;
    }
    Ok(())
}

fn validate_weights(weights: Option<&[f64]>, n_respondents: usize) -> Result<f64, Error> {
    let Some(ws) = weights else {
        return Ok(n_respondents as f64);
    };
    if ws.len() != n_respondents {
        return Err(Error::invalid(
            "Respondent weights length must match the number of respondents.",
        ));
    }
    let mut total = Total::new();
    for &w in ws {
        if !w.is_finite() || w < 0.0 {
            return Err(Error::invalid(
                "All respondent weights must be finite and non-negative.",
            ));
        }
        total.add(w);
    }
    let sum = total.sum("Sum of respondent weights overflowed.")?;
    if sum <= 0.0 {
        return Err(Error::invalid(
            "Respondent weights must have a strictly positive sum.",
        ));
    }
    Ok(sum)
}

fn validate_unit_slice(
    values: Option<&[f64]>,
    expected_len: usize,
    label: &'static str,
) -> Result<(), Error> {
    let Some(slice) = values else {
        return Ok(());
    };
    if slice.len() != expected_len {
        return Err(match label {
            "Awareness" => Error::invalid("Awareness length must match the number of products."),
            "Availability" => {
                Error::invalid("Availability length must match the number of products.")
            }
            "Incumbent awareness" => {
                Error::invalid("Incumbent awareness length must match the number of incumbents.")
            }
            _ => {
                Error::invalid("Incumbent availability length must match the number of incumbents.")
            }
        });
    }
    for &v in slice {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(Error::invalid(
                "Awareness and availability values must be finite and in [0, 1].",
            ));
        }
    }
    Ok(())
}

fn validate_objective(
    attribute_levels: &[usize],
    objective: &ProductObjective,
) -> Result<(), Error> {
    match objective {
        ProductObjective::MarketShare => Ok(()),
        ProductObjective::ExpectedContribution {
            base_margin,
            level_margins,
        } => {
            if !base_margin.is_finite() {
                return Err(Error::invalid("base_margin must be finite."));
            }
            if level_margins.len() != attribute_levels.len() {
                return Err(Error::invalid(
                    "level_margins must have one entry per attribute.",
                ));
            }
            for (a, &n_levels) in attribute_levels.iter().enumerate() {
                if level_margins[a].len() != n_levels {
                    return Err(Error::invalid(
                        "Each attribute's level_margins must match its level count.",
                    ));
                }
                if level_margins[a].iter().any(|v| !v.is_finite()) {
                    return Err(Error::invalid("All level_margins values must be finite."));
                }
            }
            Ok(())
        }
    }
}

fn resolve_allowed_levels(
    attribute_levels: &[usize],
    allowed: Option<&[Vec<usize>]>,
) -> Result<Vec<Vec<usize>>, Error> {
    let Some(al) = allowed else {
        return Ok(attribute_levels.iter().map(|&l| (0..l).collect()).collect());
    };
    if al.len() != attribute_levels.len() {
        return Err(Error::invalid(
            "allowed_levels must have one list per attribute.",
        ));
    }
    let mut resolved = Vec::with_capacity(attribute_levels.len());
    for (a, &n_levels) in attribute_levels.iter().enumerate() {
        if al[a].is_empty() {
            return Err(Error::invalid(
                "Each attribute in allowed_levels must contain at least one level.",
            ));
        }
        let mut levels = al[a].clone();
        levels.sort_unstable();
        for (idx, &level) in levels.iter().enumerate() {
            if level >= n_levels {
                return Err(Error::invalid(
                    "allowed_levels contains an out-of-range level index.",
                ));
            }
            if idx > 0 && levels[idx - 1] == level {
                return Err(Error::invalid(
                    "allowed_levels must not contain duplicate level indices.",
                ));
            }
        }
        resolved.push(levels);
    }
    Ok(resolved)
}

// An intercept alone solves every normal equation (also with a ridge)
// exactly when residuals sum to zero at each observed level. Compare the
// two cross products before rounding the mean. Unobserved levels give 0 = 0.
fn no_main_effects<P: AsRef<[usize]>>(levels: &[usize], profiles: &[P], y: &[f64]) -> bool {
    let mut total = ExactSum::zero();
    for &v in y {
        total.add_f64(v, false);
    }
    for (a, &n) in levels.iter().enumerate() {
        let mut groups = vec![(ExactSum::zero(), 0); n];
        for (profile, &v) in profiles.iter().zip(y) {
            let (sum, count) = &mut groups[profile.as_ref()[a]];
            sum.add_f64(v, false);
            *count += 1;
        }
        for (sum, count) in groups {
            if sum.times_count(y.len()) != total.times_count(count) {
                return false;
            }
        }
    }
    true
}

// An exact sum of separately rounded part-worths can reverse a tie. Recover
// small integer ratios from the normal equations so we can round one common
// unit instead. The ordinary refined solve remains the fallback for other data.
struct IntegerDesign {
    matrix: Vec<i128>,
    determinant: i128,
    scale: f64,
}

impl IntegerDesign {
    // Fraction-free elimination. Keep the lower triangle for applying the same
    // eliminations to every respondent. The leading minors are positive after
    // successful factorization. The pivot at step k is the leading minor
    // of order k+1. The updated entry is the bordered minor of order k+2
    // by the two-by-two determinant identity, so each division is exact.
    fn new(gram: &[f64], p: usize, ridge: f64) -> Option<Self> {
        let scale = binary_scale(&[ridge]).max(1.0);
        if scale > (1_u64 << 52) as f64 || ridge * scale >= (1_u64 << 53) as f64 {
            return None;
        }
        let mut matrix = vec![0_i128; p * p];
        for i in 0..p {
            for j in 0..=i {
                let mut scaled = (gram[i * p + j] * scale) as i128;
                if i == j && i != 0 {
                    scaled += (ridge * scale) as i128;
                }
                matrix[i * p + j] = scaled;
                matrix[j * p + i] = scaled;
            }
        }
        let mut prev = 1;
        for k in 0..p {
            let pivot = matrix[k * p + k];
            if pivot <= 0 {
                return None;
            }
            for i in k + 1..p {
                for j in k + 1..p {
                    matrix[i * p + j] = pivot
                        .checked_mul(matrix[i * p + j])?
                        .checked_sub(matrix[i * p + k].checked_mul(matrix[k * p + j])?)?
                        / prev;
                }
            }
            prev = pivot;
        }
        Some(Self {
            matrix,
            determinant: prev,
            scale,
        })
    }

    // The integer system is (scale * Gram) b = X' (rating_scale * y).
    // Back substitution after multiplying by det gives integer numerators
    // by Cramer's rule. The last numerator is already the last RHS.
    fn effects(&self, design: &[Vec<f64>], y: &[f64]) -> Option<(Vec<i128>, f64)> {
        let scale = binary_scale(y);
        let p = design[0].len();
        let mut rhs = vec![0_i128; p];
        // At most usize::MAX rows of 0, 1 and -1 times fewer than 62 bits.
        for (row, &v) in design.iter().zip(y) {
            let ticks = v * scale;
            if !ticks.is_finite() || ticks.abs() >= (1_u64 << 62) as f64 {
                return None;
            }
            for (s, &x) in rhs.iter_mut().zip(row) {
                *s += (ticks as i128) * (x as i128);
            }
        }
        let a = &self.matrix;
        let mut prev = 1;
        for k in 0..p {
            let pivot = a[k * p + k];
            for i in k + 1..p {
                rhs[i] = pivot
                    .checked_mul(rhs[i])?
                    .checked_sub(a[i * p + k].checked_mul(rhs[k])?)?
                    / prev;
            }
            prev = pivot;
        }
        for i in (1..p - 1).rev() {
            let mut v = rhs[i].checked_mul(self.determinant)?;
            for j in i + 1..p {
                v = v.checked_sub(a[i * p + j].checked_mul(rhs[j])?)?;
            }
            rhs[i] = v / a[i * p + i];
        }
        Some((rhs, (self.scale / self.determinant as f64) / scale))
    }
}

// Reciprocal of the finest binary digit present. Multiplying by this
// power of two converts every input to an integer, unless it overflows.
fn binary_scale(values: &[f64]) -> f64 {
    values
        .iter()
        .copied()
        .filter(|&v| v != 0.)
        .map(|v| {
            let bits = v.abs().to_bits();
            let exp = (bits >> 52) as i32;
            let significand = bits & ((1_u64 << 52) - 1) | (1_u64 << 52);
            let shift = 1075 - exp - significand.trailing_zeros() as i32;
            if exp == 0 || shift > 1023 {
                f64::INFINITY
            } else {
                f64::from_bits(((shift.max(-1022) + 1023) as u64) << 52)
            }
        })
        .fold(0., f64::max)
}

// Reduce to primitive integer coefficients, including the omitted levels.
// A common positive factor preserves every comparison, for any profile.
// Keep at least 43 significant bits in a normal unit by reserving at most
// ten bits for the integer multipliers.
fn common_unit_effects(
    parts: &[Vec<f64>],
    nums: &[i128],
    unit: f64,
    beta: &mut [Dd],
) -> Option<()> {
    let mut gcd = 0;
    for &num in &nums[1..] {
        let mut b = num.checked_abs()?;
        while b != 0 {
            (gcd, b) = (b, gcd % b);
        }
    }
    if gcd == 0 {
        return None;
    }
    let mut offset = 1;
    let mut blocks = Vec::new();
    let mut bound = 0_u64;
    for pw in parts {
        let mut block = Vec::with_capacity(pw.len());
        let mut sum = 0;
        for &num in &nums[offset..offset + pw.len() - 1] {
            let k = num / gcd;
            if k.abs() > 1024 {
                return None;
            }
            block.push(k);
            sum += k;
            bound = bound.max(k.unsigned_abs() as u64);
        }
        block.push(-sum);
        bound = bound.max(sum.unsigned_abs() as u64);
        blocks.push(block);
        offset += pw.len() - 1;
    }
    if bound > 1024 {
        return None;
    }
    // With at most two attributes, check at most p² profiles. Keep
    // individual rounding if equal totals already have equal binary sums.
    if parts.len() <= 2 {
        let mut sums = std::collections::BTreeMap::new();
        let other = parts.get(1).map_or(&[0.][..], Vec::as_slice);
        let other_k = blocks.get(1).map_or(&[0][..], Vec::as_slice);
        let broken = parts[0].iter().zip(&blocks[0]).any(|(&a, &i)| {
            other.iter().zip(other_k).any(|(&b, &j)| {
                let v = Dd::two_sum(a, b);
                let key = (v.hi, v.lo);
                sums.insert(i + j, key).is_some_and(|prev| prev != key)
            })
        });
        let lost_zero = parts
            .iter()
            .zip(&blocks)
            .any(|(pw, ks)| pw.iter().zip(ks).any(|(&v, &k)| k == 0 && v != 0.));
        if !broken && !lost_zero && sums.values().zip(sums.values().skip(1)).all(|(a, b)| a < b) {
            return None;
        }
    }
    if !unit.is_normal() {
        return None;
    }
    let unit = unit * gcd as f64;
    if !unit.is_normal() {
        return None;
    }
    // Clear ceil(log2(bound)) low bits. Each integer multiple then
    // needs at most 53 bits, including the reference level.
    let bits = bound.next_power_of_two().trailing_zeros();
    let mask = (1_u64 << bits) - 1;
    let unit = f64::from_bits((unit.to_bits() + mask.div_ceil(2)) & !mask);
    if !(unit * bound as f64).is_finite() {
        return None;
    }
    for (b, &num) in beta[1..].iter_mut().zip(&nums[1..]) {
        *b = Dd::from_f64(unit * (num / gcd) as f64);
    }
    Some(())
}

fn reconstruct_part_worths(
    attribute_levels: &[usize],
    beta: &[Dd],
) -> Result<Vec<Vec<f64>>, Error> {
    let mut part_worths = Vec::with_capacity(attribute_levels.len());
    let mut col = 1;
    for &n_levels in attribute_levels {
        let block_len = n_levels - 1;
        let mut pw = Vec::with_capacity(n_levels);
        let mut sum = Dd::from_f64(0.0);
        for j in 0..block_len {
            let val = beta[col + j].to_f64();
            if !val.is_finite() {
                return Err(Error::out_of_range("Estimated part-worth is not finite."));
            }
            pw.push(val);
            sum = sum.add(beta[col + j]);
        }
        let last = sum.neg().to_f64();
        if !last.is_finite() {
            return Err(Error::out_of_range(
                "Reconstructed reference-level part-worth overflowed.",
            ));
        }
        pw.push(last);
        part_worths.push(pw);
        col += block_len;
    }
    Ok(part_worths)
}

fn compute_importances(part_worths: &[Vec<f64>]) -> Result<Vec<f64>, Error> {
    let mut ranges = Vec::with_capacity(part_worths.len());
    for pw in part_worths {
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &v in pw {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let range = max_v - min_v;
        if !range.is_finite() {
            return Err(Error::out_of_range(
                "Attribute part-worth range overflowed.",
            ));
        }
        ranges.push(range);
    }
    // Without any range the importances are zero.
    if !shares_out(&mut ranges).is_finite() {
        return Err(Error::out_of_range(
            "Total attribute part-worth range overflowed.",
        ));
    }
    Ok(ranges)
}

fn compute_r_squared(y: &[f64], y_hat: &[f64]) -> Result<f64, Error> {
    compute_pooled_r_squared(&[y], y_hat)
}

fn compute_pooled_r_squared<R: AsRef<[f64]>>(
    ratings: &[R],
    pooled_predictions: &[f64],
) -> Result<f64, Error> {
    let n_respondents = ratings.len();
    let n_profiles = pooled_predictions.len();
    let total_obs = (n_respondents as f64) * (n_profiles as f64);
    // A single scale keeps the relative weights of respondents intact.
    // Subtract a reference rating first to preserve variation near a large mean.
    let largest = ratings
        .iter()
        .flat_map(|row| row.as_ref())
        .chain(pooled_predictions)
        .fold(0.0_f64, |v, x| v.max(x.abs()));
    if largest == 0.0 {
        return Ok(0.0);
    }
    let reference = ratings
        .iter()
        .flat_map(|r| r.as_ref())
        .copied()
        .fold(f64::INFINITY, f64::min);
    let difference = |x: f64, y: f64| {
        let d = x - y;
        if d.is_finite() {
            d / largest
        } else {
            x / largest - y / largest
        }
    };
    let mean_offset = Total::from_finite(
        ratings
            .iter()
            .flat_map(|row| row.as_ref())
            .map(|&y| difference(y, reference)),
    )
    .sum("Pooled mean overflowed.")?
        / total_obs;
    let mut sst = Total::new();
    let mut sse = Total::new();
    for row in ratings {
        for (&y, &yh) in row.as_ref().iter().zip(pooled_predictions) {
            let dy = difference(y, reference) - mean_offset;
            let er = difference(y, yh);
            sst.add(dy * dy);
            sse.add(er * er);
        }
    }
    let sst = sst.sum("Pooled sum of squares overflowed.")?;
    let sse = sse.sum("Pooled sum of squares overflowed.")?;
    if sst == 0.0 {
        Ok(0.0)
    } else {
        Ok(1.0 - sse / sst)
    }
}

fn choice_probabilities(utilities: &[f64], rule: ShareRule, out: &mut [f64]) -> Result<(), Error> {
    let n = utilities.len();
    match rule {
        ShareRule::FirstChoice => {
            let max_u = utilities.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut ties = 0usize;
            for &u in utilities {
                if u == max_u {
                    ties += 1;
                }
            }
            let p = 1.0 / (ties as f64);
            for (slot, &u) in out.iter_mut().zip(utilities) {
                *slot = if u == max_u { p } else { 0.0 };
            }
        }
        ShareRule::Btl => {
            let min_u = utilities.iter().copied().fold(f64::INFINITY, f64::min);
            let shift = if min_u < 0.0 { min_u } else { 0.0 };
            let mut max_v = 0.0_f64;
            for (slot, &u) in out.iter_mut().zip(utilities) {
                let v = u - shift;
                if !v.is_finite() {
                    return Err(Error::out_of_range("BTL utility shift overflowed."));
                }
                *slot = v;
                if v > max_v {
                    max_v = v;
                }
            }
            if max_v == 0.0 {
                let uniform = 1.0 / (n as f64);
                out.fill(uniform);
            } else {
                // Scale by max_v to prevent sum overflow on extreme utilities.
                for slot in out.iter_mut() {
                    *slot /= max_v;
                }
                shares_out(out);
            }
        }
        ShareRule::Logit { scale } => {
            let max_u = utilities.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for (slot, &u) in out.iter_mut().zip(utilities) {
                *slot = (scale * (u - max_u)).exp();
            }
            shares_out(out);
        }
    }
    Ok(())
}

/// Exact fixed-point accumulator covering all finite IEEE 754 `f64` magnitudes
/// (`2^-1074` through `> 2^1200`), zero-allocation on stack.
#[derive(Clone, Copy)]
struct ExactSum {
    words: [u64; 36],
}

impl ExactSum {
    #[inline]
    fn zero() -> Self {
        Self { words: [0u64; 36] }
    }

    #[inline]
    fn add_f64(&mut self, x: f64, negate: bool) {
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as usize;
        let frac = bits & ((1u64 << 52) - 1);
        if exp_bits == 0 && frac == 0 {
            return;
        }
        let (mant, shift) = if exp_bits == 0 {
            (frac, 0usize)
        } else {
            ((1u64 << 52) | frac, exp_bits - 1)
        };
        let word_idx = shift / 64;
        let bit_off = shift % 64;
        let lo = mant << bit_off;
        let hi = if bit_off == 0 {
            0
        } else {
            mant >> (64 - bit_off)
        };
        let is_neg = ((bits >> 63) != 0) ^ negate;
        if !is_neg {
            let (s0, c0) = self.words[word_idx].overflowing_add(lo);
            self.words[word_idx] = s0;
            let mut carry = hi + u64::from(c0);
            let mut idx = word_idx + 1;
            while carry != 0 && idx < 36 {
                let (s, c) = self.words[idx].overflowing_add(carry);
                self.words[idx] = s;
                carry = u64::from(c);
                idx += 1;
            }
        } else {
            let (s0, b0) = self.words[word_idx].overflowing_sub(lo);
            self.words[word_idx] = s0;
            let mut borrow = hi + u64::from(b0);
            let mut idx = word_idx + 1;
            while borrow != 0 && idx < 36 {
                let (s, b) = self.words[idx].overflowing_sub(borrow);
                self.words[idx] = s;
                borrow = u64::from(b);
                idx += 1;
            }
        }
    }

    // Even two factors of usize::MAX on a finite rating fit in the
    // accumulator. Unsigned multiplication gives the same low words for a
    // negative two's-complement input.
    fn times_count(mut self, count: usize) -> [u64; 36] {
        let mut carry = 0;
        for w in &mut self.words {
            let t = u128::from(*w) * count as u128 + carry;
            *w = t as u64;
            carry = t >> 64;
        }
        self.words
    }

    #[inline]
    fn cmp_zero(&self) -> Ordering {
        if (self.words[35] >> 63) != 0 {
            Ordering::Less
        } else if self.words.iter().any(|&w| w != 0) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }

    fn into_f64(self, err_msg: &'static str) -> Result<f64, Error> {
        let neg = (self.words[35] >> 63) != 0;
        let mag = if neg {
            let mut out = [0u64; 36];
            let mut carry = 1u64;
            for (dst, &w) in out.iter_mut().zip(&self.words) {
                let (s, c) = (!w).overflowing_add(carry);
                *dst = s;
                carry = u64::from(c);
            }
            out
        } else {
            self.words
        };
        let Some(top_w) = (0..36).rev().find(|&w| mag[w] != 0) else {
            return Ok(0.0);
        };
        let top_bit = top_w * 64 + (63 - mag[top_w].leading_zeros() as usize);
        if top_bit <= 51 {
            let bits = ((neg as u64) << 63) | mag[0];
            return Ok(f64::from_bits(bits));
        }
        let lo_bit = top_bit - 52;
        let lo_w = lo_bit / 64;
        let lo_off = lo_bit % 64;
        let mut sig53 = if lo_w == top_w {
            (mag[lo_w] >> lo_off) & ((1u64 << 53) - 1)
        } else {
            let low_part = mag[lo_w] >> lo_off;
            let high_part = mag[top_w] << (64 - lo_off);
            (high_part | low_part) & ((1u64 << 53) - 1)
        };
        if lo_bit >= 1 {
            let rb_pos = lo_bit - 1;
            let rb_w = rb_pos / 64;
            let rb_off = rb_pos % 64;
            let round_bit = ((mag[rb_w] >> rb_off) & 1) != 0;
            let mut sticky = (mag[rb_w] & ((1u64 << rb_off) - 1)) != 0;
            if !sticky {
                for &w in &mag[..rb_w] {
                    if w != 0 {
                        sticky = true;
                        break;
                    }
                }
            }
            if round_bit && (sticky || (sig53 & 1) != 0) {
                sig53 += 1;
            }
        }
        let mut exp_unbiased = top_bit;
        if sig53 >= (1u64 << 53) {
            sig53 >>= 1;
            exp_unbiased += 1;
        }
        let exp_bits = exp_unbiased - 51;
        if exp_bits >= 2047 {
            return Err(Error::out_of_range(err_msg));
        }
        let bits = ((neg as u64) << 63) | ((exp_bits as u64) << 52) | (sig53 & ((1u64 << 52) - 1));
        Ok(f64::from_bits(bits))
    }
}

#[inline]
fn compare_profiles_exact(
    part_worths: &[Vec<f64>],
    prof_a: &[usize],
    prof_b: &[usize],
) -> Ordering {
    let mut acc = ExactSum::zero();
    for (a, (&la, &lb)) in prof_a.iter().zip(prof_b).enumerate() {
        if la != lb {
            acc.add_f64(part_worths[a][la], false);
            acc.add_f64(part_worths[a][lb], true);
        }
    }
    acc.cmp_zero()
}

fn first_choice_probabilities<P: AsRef<[usize]>>(
    part_worths: &[Vec<f64>],
    products: &[P],
    utilities: &[f64],
    out: &mut [f64],
) {
    out.fill(0.0);
    let max_u = utilities.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut winners: Vec<usize> = Vec::new();
    for (j, &u) in utilities.iter().enumerate() {
        if u == max_u {
            if let Some(&rep) = winners.first() {
                match compare_profiles_exact(
                    part_worths,
                    products[j].as_ref(),
                    products[rep].as_ref(),
                ) {
                    Ordering::Greater => {
                        winners.clear();
                        winners.push(j);
                    }
                    Ordering::Equal => winners.push(j),
                    Ordering::Less => {}
                }
            } else {
                winners.push(j);
            }
        }
    }
    let p = 1.0 / (winners.len() as f64);
    for j in winners {
        out[j] = p;
    }
}

#[derive(Clone, Copy)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self { hi: v, lo: 0.0 }
    }

    #[inline]
    fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let bb = s - a;
        let e = (a - (s - bb)) + (b - bb);
        Self { hi: s, lo: e }
    }

    #[inline]
    fn two_prod(a: f64, b: f64) -> Option<Self> {
        let p = a * b;
        if !p.is_finite() {
            return None;
        }
        if a.abs() > 1e270 || b.abs() > 1e270 {
            return Some(Self { hi: p, lo: 0.0 });
        }
        const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1
        let ca = SPLITTER * a;
        let a_hi = ca - (ca - a);
        let a_lo = a - a_hi;
        let cb = SPLITTER * b;
        let b_hi = cb - (cb - b);
        let b_lo = b - b_hi;
        let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
        Some(Self { hi: p, lo: err })
    }

    #[inline]
    fn add(self, other: Self) -> Self {
        let s = Self::two_sum(self.hi, other.hi);
        let t = Self::two_sum(self.lo, other.lo);
        let v = Self::two_sum(s.hi, s.lo + t.hi);
        Self::two_sum(v.hi, t.lo + v.lo)
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    #[inline]
    fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }

    #[inline]
    fn mul(self, other: Self) -> Option<Self> {
        let p = Self::two_prod(self.hi, other.hi)?;
        let cross = self.hi * other.lo + self.lo * other.hi;
        Some(Self::two_sum(p.hi, p.lo + cross))
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self.hi + self.lo
    }
}

fn apply_market_adjustments(
    raw_shares: &[f64],
    awareness: Option<&[f64]>,
    availability: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    if awareness.is_none() && availability.is_none() {
        return (raw_shares.to_vec(), raw_shares.to_vec());
    }
    let n = raw_shares.len();
    let mut effective = Vec::with_capacity(n);
    for j in 0..n {
        let a = awareness.map_or(1.0, |s| s[j]);
        let v = availability.map_or(1.0, |s| s[j]);
        effective.push(raw_shares[j] * a * v);
    }
    let mut shares = effective.clone();
    shares_out(&mut shares);
    (effective, shares)
}

fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn compare_candidates(a: &CandidateDesign, b: &CandidateDesign) -> Ordering {
    compare_candidate_values(
        a.objective_value,
        a.market_share,
        a.pooled_utility,
        &a.profile,
        b,
    )
}

fn compare_candidate_values(
    objective_value: f64,
    market_share: f64,
    pooled_utility: f64,
    profile: &[usize],
    other: &CandidateDesign,
) -> Ordering {
    canonical_zero(other.objective_value)
        .total_cmp(&canonical_zero(objective_value))
        .then_with(|| canonical_zero(other.market_share).total_cmp(&canonical_zero(market_share)))
        .then_with(|| {
            canonical_zero(other.pooled_utility).total_cmp(&canonical_zero(pooled_utility))
        })
        .then_with(|| profile.cmp(&other.profile))
}
