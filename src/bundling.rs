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

//! Commodity bundling optimization, monopoly welfare diagnostics, and reference-price behavioral
//! utility models.
//!
//! This module implements two closely related pricing frameworks:
//!
//! - **Two-good commodity bundling and welfare analysis** (Adams & Yellen 1976):
//!   - [`evaluate_bundling`]: evaluates consumer choice, producer profit, consumer surplus, total
//!     social welfare, first-best benchmark welfare, deadweight loss, and two counts of buyers who are
//!     served wastefully for any price menu `(p1, p2, p_bundle)`.
//!   - [`optimize_pure_components`] searches for standalone prices with two single-good
//!     sweeps when values and costs use the additive defaults, or a vertex search otherwise.
//!   - [`optimize_pure_bundling`] sweeps bundle values in `O(n log n)` time.
//!   - [`optimize_mixed_bundling`] searches for a profitable combination of standalone and
//!     bundle prices by fixing two prices at a time and sweeping the third.
//!   - [`compare_bundling_strategies`]: evaluates and compares Pure Components, Pure Bundling,
//!     and Mixed Bundling side by side.
//! - **Reference-dependent transaction utility and bundle savings perception**, in this crate's
//!   linear forms (background references, all not opened: Thaler 1985, 2008; Tversky & Kahneman
//!   1991; Yadav & Monroe 1993; Kalyanaram & Winer 1995):
//!   - [`reference_price_utility`]: decomposes buyer utility into acquisition utility `v - p` and
//!     asymmetric gain/loss transaction utility relative to a reference price `p_ref`.
//!   - [`bundle_perceived_savings`]: decomposes perceived bundle savings into individual-item
//!     savings `sum(p_ref_j - p_j)` and additional bundle savings `sum(p_j) - p_bundle`, scored
//!     under asymmetric gain/loss valuation.
//!
//! All prices, costs, and reservation values are dimensionless floating-point scalars in a single
//! caller-chosen currency unit.
//!
//! # Sources and conventions
//!
//! - W. J. Adams and J. L. Yellen (1976), "Commodity Bundling and the Burden of Monopoly",
//!   *Quarterly Journal of Economics* 90(3), 475-498. <https://doi.org/10.2307/1886045>.
//!   Introduces the two-good reservation-price model of Pure Components, Pure Bundling, and Mixed
//!   Bundling, and analyzes monopoly profit, consumer surplus and deadweight loss. Two of its conditions
//!   (p. 481) are Exclusion, that nobody consumes a good that costs more than they value it at, and
//!   Inclusion, that everybody who values a good above its cost consumes it.
//! - R. H. Thaler (1985, not opened), "Mental Accounting and Consumer Choice", *Marketing Science* 4(3),
//!   199-214. <https://doi.org/10.1287/mksc.4.3.199>.
//! - R. H. Thaler (2008, not opened), "Mental Accounting and Consumer Choice", *Marketing Science* 27(1),
//!   15-25. <https://doi.org/10.1287/mksc.1070.0330>.
//! - A. Tversky and D. Kahneman (1991, not opened), "Loss Aversion in Riskless Choice: A Reference-Dependent
//!   Model", *Quarterly Journal of Economics* 106(4), 1039-1061.
//!   <https://doi.org/10.2307/2937956>.
//! - M. S. Yadav and K. B. Monroe (1993, not opened), "How Buyers Perceive Savings in a Bundle Price",
//!   *Journal of Marketing Research* 30(3), 350-358. <https://doi.org/10.2307/3172886>.
//! - G. Kalyanaram and R. S. Winer (1995, not opened), "Empirical Generalizations from Reference Price
//!   Research", *Marketing Science* 14(3_supplement), G161-G169.
//!   <https://doi.org/10.1287/mksc.14.3.G161>.
//!
//! Conventions and extensions derived in this crate:
//!
//! - **Consumer choice.** Starting with no purchase, the buyer considers Good 1, Good 2,
//!   both bought separately, then the explicit bundle. An option qualifies only when its price
//!   (`p1 + p2` for separate purchases) is at most its reservation value.
//!   The buyer compares each option with the current choice. Higher surplus wins, and at equal
//!   surplus higher seller profit wins. Remaining ties favor `Bundle > Good1 > Good2 > None`,
//!   keeping the earlier option at equal rank. When the amounts in a comparison are all typed
//!   decimals, prices and surpluses are compared exactly, with one exception at very large whole
//!   amounts. Beside a value from `2^52` a surplus of 1 over buying nothing counts as zero, and
//!   beside one of `2^53`, about 9 quadrillion, a surplus of up to 3. Above `2^53` the sum of two
//!   goods is rounded too. With a calculated amount in it, surpluses are equal
//!   within `64 * f64::EPSILON` times the larger reservation value. Profits are equal within
//!   `1e-12` times the larger absolute profit, or when typed amounts make them equal on paper.
//! - **Search limits.** The optimizers return the score [`evaluate_bundling`] gives the chosen
//!   menu. The mixed search starts from the higher pure profit and scores later menus with
//!   pooled weights, which can change rounding. Within a sweep or vertex search a candidate
//!   replaces the incumbent when the computed improvement exceeds `1e-12` times the
//!   absolute incumbent score. This is a comparison rule.
//!   It gives no bound on the gap to the best possible menu. For example, a small price change
//!   away from a vertex can break a surplus tie and change profit by more than the surplus
//!   tolerance. [`compare_bundling_strategies`] uses a separate threshold of `1e-11` times the
//!   largest absolute profit when comparing the three strategies.
//! - **Mixed prices.** For each pair of fixed prices, a sweep estimates profit at distinct
//!   switching prices. When nearby prices could represent the same switch after rounding,
//!   another estimate groups them at the lowest price in the group. Before scoring each
//!   nomination, the search removes the explicit bundle if its price exceeds the rounded
//!   sum of standalone prices by more than `1e-12` times the larger amount. This can change
//!   a buyer's choice in a surplus tie. A better menu can also be missed because the
//!   estimates simplify ties and the option of buying both goods separately. The repository
//!   tests compare selected markets with exhaustive price grids and constraint vertices.
//! - **Non-additive bundle values and cost savings:** [`ReservationProfile::bundle_value`] and
//!   [`UnitCosts::bundle_cost`] optionally allow sub-additive (substitutes) or super-additive
//!   (complements) bundle valuations and bundle cost savings; when `None`, they default to the
//!   additive Adams & Yellen (1976) specification `v1 + v2` and `c1 + c2`.
//! - **Mixed-bundling vertex search and its work limit:** [`optimize_mixed_bundling`] aggregates
//!   duplicate profiles and enforces a work limit of [`MAX_EXACT_MIXED_BUNDLING_PROFILES`] (`200`)
//!   unique profiles so the three-family vertex sweep runs in deterministic polynomial time.
//!
//! ```
//! use marketing::bundling::{
//!     ReferencePriceParams, ReservationProfile, UnitCosts, compare_bundling_strategies,
//!     reference_price_utility,
//! };
//!
//! // Negatively correlated valuations can favor bundling (Adams & Yellen 1976).
//! // Here the middle buyer has the highest value for the pair.
//! let profiles = [
//!     ReservationProfile::additive(14.375, 1.125),
//!     ReservationProfile::additive(8.625, 9.25),
//!     ReservationProfile::additive(1.875, 13.375),
//! ];
//! let costs = UnitCosts::additive(2.875, 3.125);
//! let cmp = compare_bundling_strategies(&profiles, costs)?;
//! assert!(cmp.mixed_bundling.profit >= cmp.pure_components.profit);
//! assert!(cmp.mixed_bundling.profit >= cmp.pure_bundling.profit);
//!
//! // Reference-dependent acquisition + transaction utility, this crate's linear form.
//! let params = ReferencePriceParams::new(1.0, 0.5, 1.25)?;
//! let u_gain = reference_price_utility(50.0, 40.0, 45.0, params)?;
//! let u_loss = reference_price_utility(50.0, 50.0, 45.0, params)?;
//! assert!(u_gain.transaction_utility > 0.0);
//! assert!(u_loss.transaction_utility < 0.0);
//! assert!(u_loss.transaction_utility.abs() > u_gain.transaction_utility.abs());
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::Error;
use crate::exact_sum::ExactSum;
use crate::experiment::typed::{step_scale, whole_steps};
use std::cmp::Ordering;

/// Maximum number of unique consumer reservation profiles admitted by the vertex search
/// [`optimize_mixed_bundling`].
pub const MAX_EXACT_MIXED_BUNDLING_PROFILES: usize = 200;

const TIE_TOL: f64 = 1e-12;

/// Multiply by the larger reservation value. The product can round to zero.
const SURPLUS_TIE: f64 = 64.0 * f64::EPSILON;

/// Reservation-price profile for one consumer or weighted segment in a two-good market.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReservationProfile {
    /// Maximum willingness to pay for Good 1 alone (`>= 0`).
    pub v1: f64,
    /// Maximum willingness to pay for Good 2 alone (`>= 0`).
    pub v2: f64,
    /// Optional explicit willingness to pay for the bundle `{Good 1, Good 2}` (`>= 0`).
    /// When `None`, uses the additive Adams & Yellen (1976) valuation `v1 + v2`.
    pub bundle_value: Option<f64>,
    /// Positive segment size or consumer count weight (`> 0`).
    pub weight: f64,
}

impl ReservationProfile {
    /// Construct a unit-weight additive profile (`v_bundle = v1 + v2`, `weight = 1.0`).
    pub const fn additive(v1: f64, v2: f64) -> Self {
        Self {
            v1,
            v2,
            bundle_value: None,
            weight: 1.0,
        }
    }

    /// Construct a weighted additive profile (`v_bundle = v1 + v2`).
    pub const fn weighted(v1: f64, v2: f64, weight: f64) -> Self {
        Self {
            v1,
            v2,
            bundle_value: None,
            weight,
        }
    }

    /// Construct a weighted profile with an explicit (possibly non-additive) bundle valuation.
    pub const fn with_bundle_value(v1: f64, v2: f64, bundle_value: f64, weight: f64) -> Self {
        Self {
            v1,
            v2,
            bundle_value: Some(bundle_value),
            weight,
        }
    }

    /// Effective bundle willingness to pay (`bundle_value.unwrap_or(v1 + v2)`).
    #[inline]
    pub fn effective_bundle_value(&self) -> f64 {
        self.bundle_value.unwrap_or(self.v1 + self.v2)
    }

    fn validate(&self) -> Result<(), Error> {
        if !self.v1.is_finite() || self.v1 < 0.0 {
            return Err(Error::invalid(
                "reservation price v1 must be finite and nonnegative",
            ));
        }
        if !self.v2.is_finite() || self.v2 < 0.0 {
            return Err(Error::invalid(
                "reservation price v2 must be finite and nonnegative",
            ));
        }
        let vb = self.effective_bundle_value();
        if !vb.is_finite() || vb < 0.0 {
            return Err(Error::invalid(
                "bundle reservation value must be finite and nonnegative",
            ));
        }
        if !self.weight.is_finite() || self.weight <= 0.0 {
            return Err(Error::invalid("profile weight must be finite and positive"));
        }
        Ok(())
    }
}

/// Marginal unit costs for Good 1, Good 2, and optionally the bundle.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UnitCosts {
    /// Marginal cost of Good 1 (`>= 0`).
    pub c1: f64,
    /// Marginal cost of Good 2 (`>= 0`).
    pub c2: f64,
    /// Optional explicit marginal cost of the bundle (`>= 0`). When `None`, defaults to `c1 + c2`.
    pub bundle_cost: Option<f64>,
}

impl UnitCosts {
    /// Construct additive unit costs (`bundle_cost = c1 + c2`).
    pub const fn additive(c1: f64, c2: f64) -> Self {
        Self {
            c1,
            c2,
            bundle_cost: None,
        }
    }

    /// Construct unit costs with an explicit bundle cost (for example, packaging/shipping savings).
    pub const fn with_bundle_cost(c1: f64, c2: f64, bundle_cost: f64) -> Self {
        Self {
            c1,
            c2,
            bundle_cost: Some(bundle_cost),
        }
    }

    /// Effective marginal cost of the bundle (`bundle_cost.unwrap_or(c1 + c2)`).
    #[inline]
    pub fn effective_bundle_cost(&self) -> f64 {
        self.bundle_cost.unwrap_or(self.c1 + self.c2)
    }

    fn validate(&self) -> Result<(), Error> {
        if !self.c1.is_finite() || self.c1 < 0.0 {
            return Err(Error::invalid(
                "unit cost c1 must be finite and nonnegative",
            ));
        }
        if !self.c2.is_finite() || self.c2 < 0.0 {
            return Err(Error::invalid(
                "unit cost c2 must be finite and nonnegative",
            ));
        }
        let cb = self.effective_bundle_cost();
        if !cb.is_finite() || cb < 0.0 {
            return Err(Error::invalid(
                "bundle unit cost must be finite and nonnegative",
            ));
        }
        Ok(())
    }
}

/// Price menu specifying optional prices for Good 1, Good 2, and the bundle.
///
/// Setting a field to `None` means that option is not offered.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PriceMenu {
    /// Standalone price of Good 1 (`None` if not offered separately).
    pub p1: Option<f64>,
    /// Standalone price of Good 2 (`None` if not offered separately).
    pub p2: Option<f64>,
    /// Price of the bundle `{Good 1, Good 2}` (`None` if not offered as a bundle).
    pub p_bundle: Option<f64>,
}

impl PriceMenu {
    /// Pure components menu offering Good 1 and Good 2 separately with no bundle.
    pub const fn pure_components(p1: f64, p2: f64) -> Self {
        Self {
            p1: Some(p1),
            p2: Some(p2),
            p_bundle: None,
        }
    }

    /// Pure bundling menu offering only the bundle at `p_bundle`.
    pub const fn pure_bundling(p_bundle: f64) -> Self {
        Self {
            p1: None,
            p2: None,
            p_bundle: Some(p_bundle),
        }
    }

    /// Mixed bundling menu offering both standalone goods and the bundle.
    pub const fn mixed(p1: f64, p2: f64, p_bundle: f64) -> Self {
        Self {
            p1: Some(p1),
            p2: Some(p2),
            p_bundle: Some(p_bundle),
        }
    }

    fn validate(&self) -> Result<(), Error> {
        for p in [self.p1, self.p2, self.p_bundle].into_iter().flatten() {
            if !p.is_finite() || p < 0.0 {
                return Err(Error::invalid("menu prices must be finite and nonnegative"));
            }
        }
        Ok(())
    }
}

/// Option selected by a consumer facing a [`PriceMenu`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConsumerChoice {
    /// Purchases neither good.
    None,
    /// Purchases Good 1 only.
    Good1,
    /// Purchases Good 2 only.
    Good2,
    /// Purchases both goods: the bundle at its price, or the two goods separately at `p1 + p2`
    /// when the menu prices both.
    Bundle,
}

/// Bundling strategy selected by [`compare_bundling_strategies`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BundlingStrategy {
    /// Sell components separately.
    PureComponents,
    /// Sell only the bundle.
    PureBundling,
    /// Offer a mixed menu.
    MixedBundling,
}

/// Complete profit, welfare, and choice-region evaluation of a [`PriceMenu`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BundlingEvaluation {
    /// Evaluated price menu.
    pub menu: PriceMenu,
    /// Total seller profit (producer surplus).
    pub profit: f64,
    /// Total seller revenue.
    pub revenue: f64,
    /// Total seller variable cost.
    pub total_cost: f64,
    /// Total consumer surplus across all buyers.
    pub consumer_surplus: f64,
    /// Total value of the goods bought less their cost, summed over buyers.
    /// The separately rounded profit and consumer surplus can add to a different last digit.
    pub total_welfare: f64,
    /// Sum of each buyer's weighted maximum value less cost across no purchase, either
    /// good, and both goods supplied at the lower of the bundle and combined component costs.
    pub first_best_welfare: f64,
    /// Sum of the losses of individual buyers. The two welfare totals can round
    /// to the same number even when a buyer loses a small amount.
    pub deadweight_loss: f64,
    /// Total weight of consumers buying Good 1 only.
    pub weight_good1: f64,
    /// Total weight of consumers buying Good 2 only.
    pub weight_good2: f64,
    /// Total weight of consumers buying both goods, as the bundle or separately at `p1 + p2`.
    pub weight_bundle: f64,
    /// Total weight of consumers buying neither good.
    pub weight_none: f64,
    /// Total weight of consumers who buy neither good despite having a strictly positive social surplus
    /// (`max(v1-c1, v2-c2, vB-min(cB, c1+c2)) > 0`). With additive values and costs they break the Inclusion
    /// condition of Adams & Yellen (1976, p. 481), but they are only a part of those who do: a buyer of one good
    /// who values the other above its cost breaks it too and is not counted. [`Self::deadweight_loss`] has them all.
    /// The differences are compared in binary64 without a tolerance, so amounts typed as decimals
    /// can count a buyer whose decimal surplus is zero (`0.1 + 0.2` is above `0.3`).
    pub excluded_positive_surplus_weight: f64,
    /// Total weight of buyers of both goods for whom at least one component is valued strictly below its
    /// standalone marginal cost (`v1 < c1` or `v2 < c2`) when the effective bundle value and cost equal their
    /// component sums. They break the Exclusion condition of Adams & Yellen (1976, p. 481). A buyer of a single
    /// good priced below its cost can break it too and is not counted. The sums
    /// are compared in binary64 without a tolerance, so an explicit bundle value typed as a
    /// decimal can differ from the rounded sum and leave its buyer out (`0.3` is not `0.1 + 0.2`).
    pub inefficient_inclusion_weight: f64,
    /// Individual choice for each input profile in original input order.
    pub choices: Vec<ConsumerChoice>,
}

/// Side-by-side comparison of Pure Components, Pure Bundling, and Mixed Bundling.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BundlingComparison {
    /// Pure Components evaluation returned by the search.
    pub pure_components: BundlingEvaluation,
    /// Pure Bundling evaluation returned by the search.
    pub pure_bundling: BundlingEvaluation,
    /// Mixed Bundling evaluation returned by the search.
    pub mixed_bundling: BundlingEvaluation,
    /// Mixed wins if its profit exceeds both pure profits by more than the tolerance.
    /// Otherwise Pure Bundling wins if it beats Pure Components by more than that tolerance.
    /// All other cases select Pure Components. The tolerance is `1e-11` times the largest
    /// absolute profit and is compared with each computed difference.
    pub optimal_strategy: BundlingStrategy,
    /// Mixed profit minus Pure Components profit, floored at zero.
    pub mixed_over_components_gain: f64,
    /// Mixed profit minus Pure Bundling profit, floored at zero.
    pub mixed_over_pure_bundle_gain: f64,
}

/// Parameters for this crate's linear reference-dependent utility (background references:
/// Thaler 1985, 2008, not opened; Tversky & Kahneman 1991, not opened).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReferencePriceParams {
    /// Weight on acquisition utility `v - p` (`>= 0`). Typically `1.0`.
    pub acquisition_weight: f64,
    /// Slope on price gains `p_ref - p >= 0` (`>= 0`).
    pub gain_weight: f64,
    /// Slope on price losses `p - p_ref > 0` (`>= 0`). Loss aversion corresponds to
    /// `loss_weight > gain_weight`.
    pub loss_weight: f64,
}

impl ReferencePriceParams {
    /// Construct validated reference-price utility parameters.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any weight is
    /// negative or nonfinite.
    pub fn new(acquisition_weight: f64, gain_weight: f64, loss_weight: f64) -> Result<Self, Error> {
        let p = Self {
            acquisition_weight,
            gain_weight,
            loss_weight,
        };
        p.validate()?;
        Ok(p)
    }

    /// Validate parameters.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` if any weight is negative or nonfinite.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.acquisition_weight.is_finite() || self.acquisition_weight < 0.0 {
            return Err(Error::invalid(
                "acquisition_weight must be finite and nonnegative",
            ));
        }
        if !self.gain_weight.is_finite() || self.gain_weight < 0.0 {
            return Err(Error::invalid("gain_weight must be finite and nonnegative"));
        }
        if !self.loss_weight.is_finite() || self.loss_weight < 0.0 {
            return Err(Error::invalid("loss_weight must be finite and nonnegative"));
        }
        Ok(())
    }

    /// Ratio `loss_weight / gain_weight`, or `None` for nonpositive gain weight or a nonfinite quotient.
    /// Background reference for loss aversion: Tversky & Kahneman (1991, not opened).
    pub fn loss_aversion_ratio(&self) -> Option<f64> {
        if self.gain_weight > 0.0 {
            let r = self.loss_weight / self.gain_weight;
            r.is_finite().then_some(r)
        } else {
            None
        }
    }

    #[inline]
    fn value_gap(&self, gap: f64) -> f64 {
        if gap >= 0.0 {
            self.gain_weight * gap
        } else {
            self.loss_weight * gap
        }
    }
}

/// Acquisition and transaction utility decomposition for a single offer, as this crate computes it
/// (background reference: Thaler 1985, 2008, not opened).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransactionUtilityResult {
    /// Acquisition surplus `reservation_price - offer_price`.
    pub acquisition_utility: f64,
    /// Reference gap `reference_price - offer_price` (positive = perceived gain, negative = loss).
    pub reference_gap: f64,
    /// Reference-dependent transaction utility (`gain_weight * gap` if `gap >= 0`, else
    /// `loss_weight * gap`).
    pub transaction_utility: f64,
    /// Total perceived utility `acquisition_weight * acquisition_utility + transaction_utility`.
    pub total_utility: f64,
    /// `true` when `offer_price <= reference_price` (perceived gain or neutral).
    pub is_gain: bool,
}

/// Perceived savings decomposition for a multi-item bundle, as this crate computes it (background
/// reference: Yadav & Monroe 1993, not opened).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BundleSavingsDecomposition {
    /// Sum of standalone component reference prices `sum_j p_ref_j`.
    pub component_reference_sum: f64,
    /// Sum of standalone component offer prices `sum_j p_j`.
    pub component_price_sum: f64,
    /// Perceived savings on individual components `sum_j (p_ref_j - p_j)`.
    pub individual_item_savings: f64,
    /// Additional savings offered specifically for buying the bundle `sum_j p_j - bundle_price`.
    pub additional_bundle_savings: f64,
    /// Total nominal bundle savings relative to reference prices `sum_j p_ref_j - bundle_price`.
    pub total_savings: f64,
    /// Acquisition utility `bundle_reservation_value - bundle_price`.
    pub acquisition_utility: f64,
    /// Transaction utility contributed by individual-item savings (`sum_j psi(p_ref_j - p_j)`).
    pub individual_transaction_utility: f64,
    /// Transaction utility contributed by additional bundle savings (`psi(sum_j p_j - bundle_price)`).
    pub bundle_transaction_utility: f64,
    /// Total perceived value combining weighted acquisition utility and both transaction-value
    /// components.
    pub total_perceived_value: f64,
}

/// Internal deduplicated profile with explicit `vb`.
#[derive(Debug, Clone, Copy)]
struct CompactProfile {
    v1: f64,
    v2: f64,
    vb: f64,
    values: Values,
    weight: f64,
}

use crate::products::RowSum as Sum;

fn validate_profiles_and_costs(
    profiles: &[ReservationProfile],
    costs: UnitCosts,
) -> Result<(), Error> {
    if profiles.is_empty() {
        return Err(Error::invalid("profiles must not be empty"));
    }
    costs.validate()?;
    let mut total_w = Sum::default();
    for p in profiles {
        p.validate()?;
        total_w.add(p.weight);
    }
    let total_w = total_w.total();
    if !total_w.is_finite() || total_w <= 0.0 {
        return Err(Error::out_of_range("total profile weight overflowed"));
    }
    Ok(())
}

/// `true` when `a` exceeds `b` by more than the relative tolerance `TIE_TOL`. Both are
/// nonnegative amounts in the caller's currency unit. The test has no absolute part.
#[inline]
fn clearly_exceeds(a: f64, b: f64) -> bool {
    a - b > TIE_TOL * a.max(b)
}

/// A value, a price or a cost: one amount, or the sum of two.
#[derive(Debug, Clone, Copy)]
struct Amount {
    /// The amounts it is the sum of. A zero fills the other place.
    parts: [f64; 2],
    /// Their sum, rounded once.
    total: f64,
    /// False rules out typed decimals. True leaves the check to the comparison.
    may_be_typed: bool,
}

impl Amount {
    const ZERO: Self = Self {
        parts: [0.0; 2],
        total: 0.0,
        may_be_typed: true,
    };

    fn one(value: f64) -> Self {
        Self {
            parts: [value, 0.0],
            total: value,
            may_be_typed: step_scale([&[value]]).is_some(),
        }
    }

    fn sum(a: Self, b: Self) -> Self {
        Self {
            parts: [a.total, b.total],
            total: a.total + b.total,
            may_be_typed: a.may_be_typed && b.may_be_typed,
        }
    }
}

/// What each option is worth to a buyer.
#[derive(Debug, Clone, Copy)]
struct Values {
    good1: Amount,
    good2: Amount,
    bundle: Amount,
}

impl Values {
    fn of(p: &ReservationProfile, repeated: bool) -> Self {
        // In a search, rule out calculated amounts once for many menus.
        // For one menu defer the check to the comparisons that need it.
        let amount = |v: f64| {
            if repeated {
                Amount::one(v.abs())
            } else {
                Amount {
                    parts: [v.abs(), 0.],
                    total: v.abs(),
                    may_be_typed: true,
                }
            }
        };
        let [good1, good2] = [p.v1, p.v2].map(amount);
        Self {
            good1,
            good2,
            bundle: match p.bundle_value {
                Some(v) => amount(v),
                None => Amount::sum(good1, good2),
            },
        }
    }
}

/// The price and the cost of each option that a menu offers, `None` for the others.
#[derive(Clone, Copy)]
struct Offers {
    good1: Option<[Amount; 2]>,
    good2: Option<[Amount; 2]>,
    separate: Option<[Amount; 2]>,
    bundle: Option<[Amount; 2]>,
}

impl Offers {
    fn new(costs: &UnitCosts, menu: PriceMenu) -> Self {
        let [c1, c2] = [costs.c1, costs.c2].map(Amount::one);
        let both = Amount::sum(c1, c2);
        let good1 = menu.p1.map(|p| [Amount::one(p), c1]);
        let good2 = menu.p2.map(|p| [Amount::one(p), c2]);
        Self {
            good1,
            good2,
            separate: (good1.zip(good2)).map(|(a, b)| [Amount::sum(a[0], b[0]), both]),
            bundle: menu
                .p_bundle
                .map(|p| [Amount::one(p), costs.bundle_cost.map_or(both, Amount::one)]),
        }
    }
}

/// Whether two amounts add up to more than, the same as or less than two others, for amounts that are all typed:
/// exactly, in whole steps of their last decimal. `None` when one of them is calculated.
#[inline]
fn compare_on_paper(plus: [&Amount; 2], minus: [&Amount; 2]) -> Option<Ordering> {
    #[cold]
    #[inline(never)]
    fn in_steps(lists: [[&Amount; 2]; 2]) -> Option<Ordering> {
        let [plus, minus] = lists.map(|[a, b]| [a.parts, b.parts]);
        let steps = whole_steps([plus.as_flattened(), minus.as_flattened()])?;
        let [plus, minus] = (steps.lists).map(|list| list.iter().map(|&k| k as i64).sum::<i64>());
        Some(plus.cmp(&minus))
    }
    let typed = [plus, minus].as_flattened().iter().all(|a| a.may_be_typed);
    typed.then(|| in_steps([plus, minus])).flatten()
}

/// Decide one consumer's choice `(choice, surplus, profit, revenue, cost)`.
///
/// This is the one place that compares amounts for a buyer, and it makes three comparisons: whether the value of an
/// option reaches its price, which of two options leaves the larger surplus, and, on equal surplus, which one earns
/// the seller more. When the amounts in a comparison are all typed, whole steps decide it. Otherwise the numbers decide
/// as they are stored, with the allowances below. A clear difference needs no steps, because a sum of a few amounts is
/// rounded by less than the allowance, and neither does a stored difference of zero, because one step is at least four
/// last digits of the largest amount. Whole amounts from `2^51` have less room.
#[inline]
fn decide_consumer<'a>(
    values: &'a Values,
    offers: &'a Offers,
) -> (ConsumerChoice, f64, f64, f64, &'a Amount) {
    let zero: &'a Amount = &Amount::ZERO;
    // Value, price and cost of the best option. On equal surplus and profit the higher rank wins.
    let mut best = [zero; 3];
    let (mut choice, mut best_rank) = (ConsumerChoice::None, 0_u8);
    let (mut best_surplus, mut best_profit) = (0.0_f64, 0.0_f64);

    let mut consider = |option: ConsumerChoice,
                        rank: u8,
                        value: &'a Amount,
                        offer: &'a [Amount; 2]| {
        let [price, cost] = offer;
        let mut surplus = value.total - price.total;
        let near = SURPLUS_TIE * value.total.max(price.total);
        // An unaffordable option must neither win nor set the tolerance for other options.
        if surplus < -near {
            return;
        }
        // One stored value against one stored price needs no steps: the same decimal is the same number.
        if surplus != 0.0 && surplus <= near && (value.parts[1] != 0.0 || price.parts[1] != 0.0) {
            surplus = match compare_on_paper([value, zero], [price, zero]) {
                Some(Ordering::Less) => return,
                Some(Ordering::Equal) => 0.0,
                Some(Ordering::Greater) => surplus.max(0.0),
                None => surplus,
            };
        }
        if surplus < 0.0 {
            return;
        }
        let [best_value, best_price, best_cost] = best;
        // Two surpluses tie when they differ by no more than `SURPLUS_TIE` times the larger of
        // the two reservation values. A surplus `value - price` is known only to the rounding of
        // the value and the price, so a tolerance tied to the surplus itself would let a
        // difference in the last place of a price decide the choice. An affordable price is at
        // most its value, so a prohibitive price of an unused option never widens the tolerance.
        let more = surplus - best_surplus;
        // Typed decimals that differ do so by at least four last digits of the largest, two of a sum of two.
        // Whole amounts from `2^52` can differ by less, and then count as equal here: by 1, and beside
        // `2^53` by up to 3.
        let is_rounding = best_rank == 0 && more < 2.0 * (value.total.next_up() - value.total);
        let order = if more == 0.0 || is_rounding {
            Ordering::Equal
        } else if more.abs() <= SURPLUS_TIE * value.total.max(best_value.total) {
            compare_on_paper([value, best_price], [best_value, price]).unwrap_or(Ordering::Equal)
        } else if more > 0.0 {
            Ordering::Greater
        } else {
            return;
        };
        let profit = price.total - cost.total;
        let order = order.then_with(|| {
            let more = profit - best_profit;
            let amounts = [price, cost, best_price, best_cost];
            let largest = amounts.iter().fold(0.0_f64, |m, a| m.max(a.total));
            let tie = more.abs() <= TIE_TOL * profit.abs().max(best_profit.abs())
                || more.abs() <= SURPLUS_TIE * largest
                    && compare_on_paper([price, best_cost], [best_price, cost])
                        == Some(Ordering::Equal);
            if tie {
                Ordering::Equal
            } else if more > 0.0 {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        });
        if order.then(rank.cmp(&best_rank)) == Ordering::Greater {
            (choice, best_rank) = (option, rank);
            best = [value, price, cost];
            (best_surplus, best_profit) = (surplus, profit);
        }
    };

    if let Some(offer) = &offers.good1 {
        consider(ConsumerChoice::Good1, 2, &values.good1, offer);
    }
    if let Some(offer) = &offers.good2 {
        consider(ConsumerChoice::Good2, 1, &values.good2, offer);
    }
    if let Some(offer) = &offers.separate {
        consider(ConsumerChoice::Bundle, 3, &values.bundle, offer);
    }
    if let Some(offer) = &offers.bundle {
        consider(ConsumerChoice::Bundle, 3, &values.bundle, offer);
    }

    (choice, best_surplus, best_profit, best[1].total, best[2])
}

/// Best welfare, actual welfare and their difference for one buyer.
/// The price only transfers value between buyer and seller. Keep the two
/// costs separate even when their sum rounds to the explicit bundle cost.
fn welfare(
    p: &ReservationProfile,
    costs: UnitCosts,
    choice: ConsumerChoice,
    paid: &Amount,
) -> Result<[f64; 3], Error> {
    let amounts = [
        p.v1,
        p.v2,
        p.bundle_value.unwrap_or(0.),
        costs.c1,
        costs.c2,
        costs.bundle_cost.unwrap_or(0.),
    ];
    if let Some(scale) = step_scale([&amounts]) {
        // At most eight 53-bit terms enter a difference.
        let steps = |x: f64| (x * scale).round() as i64;
        let [v1, v2, vb, c1, c2, cb] = amounts.map(steps);
        let both = if p.bundle_value.is_some() {
            vb
        } else {
            v1 + v2
        };
        let cost = if costs.bundle_cost.is_some() {
            cb.min(c1 + c2)
        } else {
            c1 + c2
        };
        let best = 0.max(v1 - c1).max(v2 - c2).max(both - cost);
        let actual = match choice {
            ConsumerChoice::None => 0,
            ConsumerChoice::Good1 => v1 - c1,
            ConsumerChoice::Good2 => v2 - c2,
            ConsumerChoice::Bundle => both - steps(paid.parts[0]) - steps(paid.parts[1]),
        };
        return Ok([best, actual, best - actual].map(|n| n as f64 / scale));
    }
    stored_welfare(p, costs, choice, paid)
}

fn stored_welfare(
    p: &ReservationProfile,
    costs: UnitCosts,
    choice: ConsumerChoice,
    paid: &Amount,
) -> Result<[f64; 3], Error> {
    let msg = "bundling welfare overflowed";
    if p.bundle_value.is_none() && costs.bundle_cost.is_none() {
        // Each good contributes independently. Only a good given to
        // the wrong side of its cost contributes to the loss.
        let take = match choice {
            ConsumerChoice::None => [false, false],
            ConsumerChoice::Good1 => [true, false],
            ConsumerChoice::Good2 => [false, true],
            ConsumerChoice::Bundle => [true, true],
        };
        let mut best = ExactSum::new();
        let mut actual = ExactSum::new();
        let mut loss = ExactSum::new();
        for ((v, c), got) in [(p.v1, costs.c1), (p.v2, costs.c2)].into_iter().zip(take) {
            if v > c {
                best.add(v);
                best.add(-c);
            }
            if got {
                actual.add(v);
                actual.add(-c);
            }
            if (v > c) != got {
                loss.add(v.max(c));
                loss.add(-v.min(c));
            }
        }
        return Ok([best.sum(msg)?, actual.sum(msg)?, loss.sum(msg)?]);
    }
    let separate = [costs.c1, costs.c2];
    let mut both = [p.v1, p.v2];
    if let Some(v) = p.bundle_value {
        both = [v, 0.];
    }
    let net = |[a, b]: [f64; 2], [c, d]: [f64; 2]| ExactSum::from_finite([a, -c, b, -d]);
    let first = net([p.v1, 0.], [costs.c1, 0.]);
    let second = net([p.v2, 0.], [costs.c2, 0.]);
    let together = net(both, separate);
    let bundle = costs.bundle_cost.map(|c| net(both, [c, 0.]));
    let zero = ExactSum::new();
    let mut best = &zero;
    for option in [&first, &second, &together]
        .into_iter()
        .chain(bundle.as_ref())
    {
        if option.is_above(best) {
            best = option;
        }
    }
    let bought;
    let actual = match choice {
        ConsumerChoice::None => &zero,
        ConsumerChoice::Good1 => &first,
        ConsumerChoice::Good2 => &second,
        ConsumerChoice::Bundle => {
            bought = net(both, paid.parts);
            &bought
        }
    };
    let mut loss = best.clone();
    loss.sub_assign(actual);
    Ok([best.sum(msg)?, actual.sum(msg)?, loss.sum(msg)?])
}

/// Evaluate profit, consumer surplus, deadweight loss, and choice regions for a two-good
/// [`PriceMenu`] (Adams & Yellen 1976).
///
/// For each buyer the calculation compares value less cost with the best
/// available combination, including buying nothing. When all the buyer's values
/// and costs have a common decimal step it uses whole steps. Otherwise it sums
/// the stored amounts exactly. Equally good combinations give exactly zero loss.
/// The amount for each buyer rounds before weighting and adding it to the total.
///
/// Values, prices and costs that are typed decimals are compared as on paper, also where a buyer adds two of them:
/// values of 0.70 and 0.10 reach a price of 0.80, and prices of 0.10 and 0.20 are within a value of 0.30. Calculated
/// amounts are [compared as stored](crate#numbers-as-stored). Whole amounts near 9 quadrillion can lose a surplus of up
/// to 3 over buying nothing ("Consumer choice" in the documentation of this module).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `profiles` is empty or
/// any reservation price, cost, or menu price is negative or nonfinite, a weight is not positive and finite, or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn evaluate_bundling(
    profiles: &[ReservationProfile],
    costs: UnitCosts,
    menu: PriceMenu,
) -> Result<BundlingEvaluation, Error> {
    validate_profiles_and_costs(profiles, costs)?;
    menu.validate()?;

    let c1 = costs.c1;
    let c2 = costs.c2;
    let cb = costs.effective_bundle_cost();

    let mut profit = Sum::default();
    let mut revenue = Sum::default();
    let mut total_cost = Sum::default();
    let mut consumer_surplus = Sum::default();
    let mut first_best_welfare = Sum::default();
    let mut total_welfare = Sum::default();
    let mut loss = Sum::default();
    let mut weight_good1 = Sum::default();
    let mut weight_good2 = Sum::default();
    let mut weight_bundle = Sum::default();
    let mut weight_none = Sum::default();
    let mut excluded_positive_surplus_weight = Sum::default();
    let mut inefficient_inclusion_weight = Sum::default();
    let mut choices = Vec::with_capacity(profiles.len());
    let offers = Offers::new(&costs, menu);

    for p in profiles {
        let vb = p.effective_bundle_value();
        let w = p.weight;
        let values = Values::of(p, false);
        let (choice, surplus, prof, rev, cost) = decide_consumer(&values, &offers);
        choices.push(choice);
        profit.add(w * prof);
        revenue.add(w * rev);
        total_cost.add(w * cost.total);
        consumer_surplus.add(w * surplus);
        let [best, actual, gap] = welfare(p, costs, choice, cost)?;
        first_best_welfare.add(w * best);
        total_welfare.add(w * actual);
        loss.add(w * gap);

        match choice {
            ConsumerChoice::Good1 => weight_good1.add(w),
            ConsumerChoice::Good2 => weight_good2.add(w),
            ConsumerChoice::Bundle => {
                weight_bundle.add(w);
                // Under additive valuation & cost, count buyers who break the Exclusion condition of Adams & Yellen.
                if vb == p.v1 + p.v2 && cb == c1 + c2 && (p.v1 < c1 || p.v2 < c2) {
                    inefficient_inclusion_weight.add(w);
                }
            }
            ConsumerChoice::None => {
                weight_none.add(w);
                // This count uses the documented comparisons of rounded amounts.
                if p.v1 > c1 || p.v2 > c2 || vb > cb.min(c1 + c2) {
                    excluded_positive_surplus_weight.add(w);
                }
            }
        }
    }

    let profit = profit.total();
    let revenue = revenue.total();
    let total_cost = total_cost.total();
    let consumer_surplus = consumer_surplus.total();
    let first_best_welfare = first_best_welfare.total();
    let weight_good1 = weight_good1.total();
    let weight_good2 = weight_good2.total();
    let weight_bundle = weight_bundle.total();
    let weight_none = weight_none.total();
    let excluded_positive_surplus_weight = excluded_positive_surplus_weight.total();
    let inefficient_inclusion_weight = inefficient_inclusion_weight.total();
    let total_welfare = total_welfare.total();
    let deadweight_loss = loss.total();
    if !profit.is_finite()
        || !revenue.is_finite()
        || !total_cost.is_finite()
        || !consumer_surplus.is_finite()
        || !total_welfare.is_finite()
        || !first_best_welfare.is_finite()
        || !deadweight_loss.is_finite()
    {
        return Err(Error::out_of_range("bundling evaluation overflowed"));
    }

    Ok(BundlingEvaluation {
        menu,
        profit,
        revenue,
        total_cost,
        consumer_surplus,
        total_welfare,
        first_best_welfare,
        deadweight_loss,
        weight_good1,
        weight_good2,
        weight_bundle,
        weight_none,
        excluded_positive_surplus_weight,
        inefficient_inclusion_weight,
        choices,
    })
}

/// Sweep reservation prices in `O(n log n)` time. Return `None` if no price earns positive profit.
fn optimize_single_good(mut items: Vec<(f64, f64)>, cost: f64) -> Option<f64> {
    items.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best_profit = 0.0_f64;
    let mut best_price: Option<f64> = None;
    let mut cum_weight = Sum::default();
    let mut i = 0;
    while i < items.len() {
        let p = items[i].0;
        let mut j = i;
        while j < items.len() && items[j].0 == p {
            cum_weight.add(items[j].1);
            j += 1;
        }
        let prof = cum_weight.total() * (p - cost);
        if prof - best_profit > TIE_TOL * best_profit.abs() {
            best_profit = prof;
            best_price = Some(p);
        }
        i = j;
    }
    best_price
}

/// Search for profitable Pure Components prices (Adams & Yellen 1976). With the additive
/// defaults the two sweeps take `O(n log n)` time. Explicit bundle values or costs trigger a
/// vertex search. See the module notes for search limits.
///
/// Under pure components, a consumer may buy Good 1 alone at `p1`, Good 2 alone at `p2`, both
/// goods separately at combined price `p1 + p2` (incurring standalone cost `c1 + c2`), or
/// neither. [`PriceMenu::p_bundle`] is `None`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `profiles` is empty or
/// inputs are invalid, [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) for explicit bundle
/// inputs exceeding [`MAX_EXACT_MIXED_BUNDLING_PROFILES`], or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn optimize_pure_components(
    profiles: &[ReservationProfile],
    costs: UnitCosts,
) -> Result<BundlingEvaluation, Error> {
    validate_profiles_and_costs(profiles, costs)?;
    // With additive defaults, nominate prices independently. Rounding and the
    // surplus tie rule can couple the two choices when the menu is evaluated.
    let all_additive =
        profiles.iter().all(|p| p.bundle_value.is_none()) && costs.bundle_cost.is_none();

    if all_additive {
        let g1: Vec<(f64, f64)> = profiles.iter().map(|p| (p.v1, p.weight)).collect();
        let g2: Vec<(f64, f64)> = profiles.iter().map(|p| (p.v2, p.weight)).collect();
        let p1 = optimize_single_good(g1, costs.c1);
        let p2 = optimize_single_good(g2, costs.c2);
        return evaluate_bundling(
            profiles,
            costs,
            PriceMenu {
                p1,
                p2,
                p_bundle: None,
            },
        );
    }

    // Non-additive valuations or bundle costs: buying both goods separately has price p1 + p2
    // and incurs standalone seller cost c1 + c2 (no bundle is offered).
    // With exact comparisons every profit-maximizing vertex of the piecewise-affine 2D profit
    // surface lies either on a single-good menu or at the intersection of two indifference lines
    // from:
    //   - Vertical:   p1 = a   (a in {0, v1_k, max(0, vb_k - v2_k)})
    //   - Horizontal: p2 = b   (b in {0, v2_k, max(0, vb_k - v1_k)})
    //   - Sum:        p1 + p2 = s   (s in {vb_k})
    //   - Difference: p1 - p2 = d   (d in {v1_k - v2_k})
    let compact = aggregate_profiles(profiles);
    if compact.len() > MAX_EXACT_MIXED_BUNDLING_PROFILES {
        return Err(Error::work_limit(
            "non-additive pure-components optimization exceeds unique profile limit",
        ));
    }
    let mut verticals: Vec<f64> = vec![0.0];
    let mut horizontals: Vec<f64> = vec![0.0];
    let mut sums: Vec<f64> = Vec::with_capacity(compact.len());
    let mut diffs: Vec<f64> = Vec::with_capacity(compact.len());
    for p in &compact {
        verticals.push(p.v1);
        if p.vb >= p.v2 {
            verticals.push(p.vb - p.v2);
        }
        horizontals.push(p.v2);
        if p.vb >= p.v1 {
            horizontals.push(p.vb - p.v1);
        }
        sums.push(p.vb);
        diffs.push(p.v1 - p.v2);
    }
    dedup_sorted(&mut verticals);
    dedup_sorted(&mut horizontals);
    dedup_sorted(&mut sums);
    dedup_sorted(&mut diffs);

    let mut best_menu = PriceMenu {
        p1: None,
        p2: None,
        p_bundle: None,
    };
    let mut best_profit = 0.0_f64;

    let mut try_menu = |p1: Option<f64>, p2: Option<f64>| {
        if let Some(v) = p1
            && (!v.is_finite() || v < 0.0)
        {
            return;
        }
        if let Some(v) = p2
            && (!v.is_finite() || v < 0.0)
        {
            return;
        }
        let mut evaluate = |menu: PriceMenu| {
            let prof = fast_profit(&compact, &costs, menu);
            if prof - best_profit > TIE_TOL * best_profit.abs() {
                best_profit = prof;
                best_menu = menu;
            }
        };
        evaluate(PriceMenu {
            p1,
            p2,
            p_bundle: None,
        });
        // A buyer takes both goods only while `p1 + p2 <= vb`, with calculated prices as stored. A vertex on
        // such a line is computed as a difference (`vb - v1`, `s - a`), so with inputs like `0.6`
        // and `1.8` the rounded prices can add up to one unit in the last place above `vb` and
        // lose that buyer. Where the sum lands just above a bundle value, also try the largest
        // price of each good that keeps the sum at or below it.
        if let (Some(a), Some(b)) = (p1, p2) {
            let total = a + b;
            let below = sums.partition_point(|&s| s < total);
            if below > 0 {
                let s = sums[below - 1];
                if total - s <= 8.0 * f64::EPSILON * total {
                    if let Some(b_fit) = largest_addend(a, s) {
                        evaluate(PriceMenu {
                            p1,
                            p2: Some(b_fit),
                            p_bundle: None,
                        });
                    }
                    if let Some(a_fit) = largest_addend(b, s) {
                        evaluate(PriceMenu {
                            p1: Some(a_fit),
                            p2,
                            p_bundle: None,
                        });
                    }
                }
            }
        }
    };

    // Single-good menus: (Some(a), None) and (None, Some(b)).
    for &a in &verticals {
        try_menu(Some(a), None);
    }
    for &b in &horizontals {
        try_menu(None, Some(b));
    }
    // Two-good vertices from all 6 pairwise line-family intersections.
    for &a in &verticals {
        for &b in &horizontals {
            try_menu(Some(a), Some(b));
        }
        for &s in &sums {
            if s >= a {
                try_menu(Some(a), Some(s - a));
            }
        }
        for &d in &diffs {
            if a >= d {
                try_menu(Some(a), Some(a - d));
            }
        }
    }
    for &b in &horizontals {
        for &s in &sums {
            if s >= b {
                try_menu(Some(s - b), Some(b));
            }
        }
        for &d in &diffs {
            if b + d >= 0.0 {
                try_menu(Some(b + d), Some(b));
            }
        }
    }
    for &s in &sums {
        for &d in &diffs {
            let p1 = 0.5 * (s + d);
            let p2 = 0.5 * (s - d);
            if p1 >= 0.0 && p2 >= 0.0 {
                try_menu(Some(p1), Some(p2));
            }
        }
    }

    evaluate_bundling(profiles, costs, best_menu)
}

/// Search for a profitable bundle-only price by sweeping the
/// bundle values in `O(n log n)` time (Adams & Yellen 1976).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `profiles` is empty or
/// inputs are invalid, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn optimize_pure_bundling(
    profiles: &[ReservationProfile],
    costs: UnitCosts,
) -> Result<BundlingEvaluation, Error> {
    validate_profiles_and_costs(profiles, costs)?;
    let items: Vec<(f64, f64)> = profiles
        .iter()
        .map(|p| (p.effective_bundle_value(), p.weight))
        .collect();
    let p_bundle = optimize_single_good(items, costs.effective_bundle_cost());
    evaluate_bundling(
        profiles,
        costs,
        PriceMenu {
            p1: None,
            p2: None,
            p_bundle,
        },
    )
}

/// Merge numerically equal prices, including signed zeros. Keep distinct nearby prices.
fn dedup_sorted(v: &mut Vec<f64>) {
    v.sort_by(f64::total_cmp);
    v.dedup();
}

/// The largest nonnegative `x` whose rounded sum `fixed + x` does not exceed `total`, or `None`
/// when `fixed` alone exceeds `total`. Used where the rounded difference `total - fixed` can sum
/// back to just above `total`.
fn largest_addend(fixed: f64, total: f64) -> Option<f64> {
    if fixed > total {
        return None;
    }
    let mut x = total - fixed;
    while x > 0.0 && fixed + x > total {
        x = x.next_down();
    }
    if fixed + x.next_up() <= total {
        // When fixed is close to total, even the interval starting at zero may contain
        // many fitting floats. Nonnegative floats are ordered by their bit patterns.
        let mut low = x.abs().to_bits();
        let mut high = total.abs().to_bits();
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            if fixed + f64::from_bits(mid) <= total {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        x = f64::from_bits(low);
    }
    Some(x)
}

fn aggregate_profiles(profiles: &[ReservationProfile]) -> Vec<CompactProfile> {
    let mut raw: Vec<CompactProfile> = profiles
        .iter()
        .map(|p| CompactProfile {
            // The sort and the grouping both treat the two signs of zero as equal.
            v1: p.v1.abs(),
            v2: p.v2.abs(),
            vb: p.effective_bundle_value().abs(),
            values: Values::of(p, true),
            weight: p.weight,
        })
        .collect();
    raw.sort_by(|a, b| {
        a.v1.total_cmp(&b.v1)
            .then_with(|| a.v2.total_cmp(&b.v2))
            .then_with(|| a.vb.total_cmp(&b.vb))
            .then_with(|| a.values.bundle.parts[1].total_cmp(&b.values.bundle.parts[1]))
    });
    let mut out: Vec<CompactProfile> = Vec::with_capacity(raw.len());
    for group in raw.chunk_by(|a, b| {
        a.v1 == b.v1
            && a.v2 == b.v2
            && a.vb == b.vb
            && a.values.bundle.parts == b.values.bundle.parts
    }) {
        let mut weight = Sum::default();
        for p in group {
            weight.add(p.weight);
        }
        out.push(CompactProfile {
            weight: weight.total(),
            ..group[0]
        });
    }
    out
}

#[inline]
fn fast_profit(compact: &[CompactProfile], costs: &UnitCosts, menu: PriceMenu) -> f64 {
    let offers = Offers::new(costs, menu);
    let mut prof = Sum::default();
    for p in compact {
        let (_, _, pr, _, _) = decide_consumer(&p.values, &offers);
        prof.add(p.weight * pr);
    }
    prof.total()
}

#[derive(Clone, Copy)]
enum SweepAxis {
    Bundle,
    Good2,
    Good1,
}

// Sweep the third price twice if nearby but distinct switches would be grouped.
// The exact sweep preserves affordability limits. The grouped sweep also tries the
// price at which buyers split by decimal rounding can switch together.
fn third_price_candidates(
    compact: &[CompactProfile],
    costs: UnitCosts,
    axis: SweepAxis,
    base_menu: PriceMenu,
    events_buf: &mut Vec<(f64, f64, f64, f64)>,
) -> impl Iterator<Item = Option<f64>> + use<> {
    let (c1, c2, cb) = (costs.c1, costs.c2, costs.effective_bundle_cost());
    events_buf.clear();
    let offers = Offers::new(&costs, base_menu);
    let mut base_prof = Sum::default();
    let c3 = match axis {
        SweepAxis::Bundle => cb,
        SweepAxis::Good2 => c2,
        SweepAxis::Good1 => c1,
    };

    for p in compact {
        let (_, alt_surplus, alt_prof, _, _) = decide_consumer(&p.values, &offers);
        base_prof.add(p.weight * alt_prof);

        let v3 = match axis {
            SweepAxis::Bundle => p.vb,
            SweepAxis::Good2 => p.v2,
            SweepAxis::Good1 => p.v1,
        };
        let theta = v3 - alt_surplus;
        if theta >= 0.0 {
            events_buf.push((theta, p.weight, alt_prof, p.v1.max(p.v2).max(p.vb)));
        }
    }

    events_buf.sort_by(|x, y| y.0.total_cmp(&x.0));
    let (grouped, merged) = sweep(events_buf, base_prof, c3, true);
    let distinct = merged.then(|| sweep(events_buf, base_prof, c3, false).0);
    std::iter::once(grouped).chain(distinct.filter(|&p| p != grouped))
}

fn sweep(
    events_buf: &[(f64, f64, f64, f64)],
    base_prof: Sum,
    c3: f64,
    group_nearby: bool,
) -> (Option<f64>, bool) {
    let mut best_prof = base_prof.total();
    let mut best_p = None;
    let mut merged = false;
    let mut strict_weight = Sum::default();
    let mut strict_alt_prof = Sum::default();
    let mut i = 0;
    while i < events_buf.len() {
        let (top, _, _, top_scale) = events_buf[i];
        let mut end = i + 1;
        while end < events_buf.len()
            && (top == events_buf[end].0
                || (group_nearby
                    && top - events_buf[end].0 <= SURPLUS_TIE * top_scale.max(events_buf[end].3)))
        {
            end += 1;
        }
        let price = events_buf[end - 1].0;
        merged |= price != top;

        let mut j = i;
        let mut estimate = base_prof;
        estimate.add(strict_weight.total() * (price - c3));
        estimate.add(-strict_alt_prof.total());
        while j < end {
            let w = events_buf[j].1;
            let alt_p = events_buf[j].2;
            let m3 = price - c3;
            // Seller-favorable tie-breaking at theta == price.
            if m3 > alt_p {
                estimate.add(w * (m3 - alt_p));
            }
            strict_weight.add(w);
            strict_alt_prof.add(w * alt_p);
            j += 1;
        }
        let prof = estimate.total();
        if prof - best_prof > TIE_TOL * best_prof.abs() {
            best_prof = prof;
            best_p = Some(price);
        }
        i = j;
    }

    (best_p, merged)
}

/// Search for a profitable Mixed Bundling menu (Adams & Yellen 1976).
///
/// The search starts with the better of the two pure strategies. It then fixes pairs
/// `(p1, p2)`, `(p1, p_bundle)` or `(p2, p_bundle)` using reservation prices and indifference
/// constraints, and sweeps the remaining price in `O(n log n)` time per pair. See the module
/// notes for how candidates are scored and why the search can miss a better menu.
///
/// Duplicate `(v1, v2, effective bundle value)` profiles are aggregated automatically before checking the
/// work limit [`MAX_EXACT_MIXED_BUNDLING_PROFILES`] (`200`).
///
/// When a bundle earns exactly as much as the goods alone, the last digit of the two sums can decide between
/// the menus.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `profiles` is empty or
/// inputs are invalid, [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if the number of
/// distinct reservation profiles exceeds [`MAX_EXACT_MIXED_BUNDLING_PROFILES`], or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn optimize_mixed_bundling(
    profiles: &[ReservationProfile],
    costs: UnitCosts,
) -> Result<BundlingEvaluation, Error> {
    validate_profiles_and_costs(profiles, costs)?;
    let compact = aggregate_profiles(profiles);
    if compact.len() > MAX_EXACT_MIXED_BUNDLING_PROFILES {
        return Err(Error::work_limit(
            "number of unique reservation profiles exceeds MAX_EXACT_MIXED_BUNDLING_PROFILES",
        ));
    }

    // Start with the higher profit returned by the two pure searches.
    let pc = optimize_pure_components(profiles, costs)?;
    let pb = optimize_pure_bundling(profiles, costs)?;

    let mut best_menu = if pb.profit > pc.profit {
        pb.menu
    } else {
        pc.menu
    };
    let mut best_profit = pc.profit.max(pb.profit);

    let mut v1s: Vec<f64> = compact.iter().map(|p| p.v1).collect();
    let mut v2s: Vec<f64> = compact.iter().map(|p| p.v2).collect();
    let mut vbs: Vec<f64> = compact.iter().map(|p| p.vb).collect();
    let mut d12s: Vec<f64> = compact.iter().map(|p| p.v1 - p.v2).collect();
    let mut db1s: Vec<f64> = compact.iter().map(|p| p.vb - p.v1).collect();
    let mut db2s: Vec<f64> = compact.iter().map(|p| p.vb - p.v2).collect();

    dedup_sorted(&mut v1s);
    dedup_sorted(&mut v2s);
    dedup_sorted(&mut vbs);
    dedup_sorted(&mut d12s);
    dedup_sorted(&mut db1s);
    dedup_sorted(&mut db2s);

    let mut events_buf: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(compact.len());
    let mut sweep_axis = |axis: SweepAxis, a: Option<f64>, b: Option<f64>| {
        let menu_at = |price| match axis {
            SweepAxis::Bundle => PriceMenu {
                p1: a,
                p2: b,
                p_bundle: price,
            },
            SweepAxis::Good2 => PriceMenu {
                p1: a,
                p2: price,
                p_bundle: b,
            },
            SweepAxis::Good1 => PriceMenu {
                p1: price,
                p2: a,
                p_bundle: b,
            },
        };
        for price in third_price_candidates(&compact, costs, axis, menu_at(None), &mut events_buf) {
            let mut menu = menu_at(price);
            if let (Some(p1), Some(p2), Some(pb)) = (menu.p1, menu.p2, menu.p_bundle)
                && clearly_exceeds(pb, p1 + p2)
            {
                menu.p_bundle = None;
            }
            // Estimates rank switches within a sweep. Only actual choices rank menus.
            let profit = fast_profit(&compact, &costs, menu);
            if profit - best_profit > TIE_TOL * best_profit.abs() {
                best_profit = profit;
                best_menu = menu;
            }
        }
    };

    // Family 1: anchor (p1, p2) and sweep p_bundle.
    let mut p2_cands: Vec<f64> = Vec::with_capacity(v2s.len() + d12s.len());
    for p1 in v1s.iter().copied().map(Some).chain(std::iter::once(None)) {
        p2_cands.clear();
        p2_cands.extend_from_slice(&v2s);
        if let Some(p1_val) = p1 {
            for &d in &d12s {
                let cand = p1_val - d;
                if cand >= 0.0 {
                    p2_cands.push(cand);
                }
            }
        }
        dedup_sorted(&mut p2_cands);
        for p2 in p2_cands
            .iter()
            .copied()
            .map(Some)
            .chain(std::iter::once(None))
        {
            sweep_axis(SweepAxis::Bundle, p1, p2);
        }
    }

    // Family 1, the other direction: anchor p2 at a reservation price, put p1 on a
    // Good 1 / Good 2 indifference line through it, and sweep p_bundle.
    let mut p1_cands: Vec<f64> = Vec::with_capacity(d12s.len());
    for &p2_val in &v2s {
        p1_cands.clear();
        for &d in &d12s {
            let cand = p2_val + d;
            if cand >= 0.0 {
                p1_cands.push(cand);
            }
        }
        dedup_sorted(&mut p1_cands);
        for &p1_val in &p1_cands {
            sweep_axis(SweepAxis::Bundle, Some(p1_val), Some(p2_val));
        }
    }

    // Family 2: anchor (p1, p_bundle) and sweep p2.
    let mut pb_cands: Vec<f64> = Vec::with_capacity(vbs.len() + db1s.len());
    for &p1_val in &v1s {
        pb_cands.clear();
        pb_cands.extend_from_slice(&vbs);
        for &d in &db1s {
            let cand = p1_val + d;
            if cand >= 0.0 {
                pb_cands.push(cand);
            }
        }
        dedup_sorted(&mut pb_cands);
        for &p_bundle in &pb_cands {
            sweep_axis(SweepAxis::Good2, Some(p1_val), Some(p_bundle));
        }
    }
    let mut p1_from_pb: Vec<f64> = Vec::with_capacity(db1s.len());
    for &p_bundle in &vbs {
        // p1 = None, p_bundle in VB
        sweep_axis(SweepAxis::Good2, None, Some(p_bundle));
        // p1 = p_bundle - (vB - v1)
        p1_from_pb.clear();
        for &d in &db1s {
            let cand = p_bundle - d;
            if cand >= 0.0 {
                p1_from_pb.push(cand);
            }
        }
        dedup_sorted(&mut p1_from_pb);
        for &p1_val in &p1_from_pb {
            sweep_axis(SweepAxis::Good2, Some(p1_val), Some(p_bundle));
        }
    }

    // Family 3: anchor (p2, p_bundle) and sweep p1.
    for &p2_val in &v2s {
        pb_cands.clear();
        pb_cands.extend_from_slice(&vbs);
        for &d in &db2s {
            let cand = p2_val + d;
            if cand >= 0.0 {
                pb_cands.push(cand);
            }
        }
        dedup_sorted(&mut pb_cands);
        for &p_bundle in &pb_cands {
            sweep_axis(SweepAxis::Good1, Some(p2_val), Some(p_bundle));
        }
    }
    let mut p2_from_pb: Vec<f64> = Vec::with_capacity(db2s.len());
    for &p_bundle in &vbs {
        sweep_axis(SweepAxis::Good1, None, Some(p_bundle));
        p2_from_pb.clear();
        for &d in &db2s {
            let cand = p_bundle - d;
            if cand >= 0.0 {
                p2_from_pb.push(cand);
            }
        }
        dedup_sorted(&mut p2_from_pb);
        for &p2_val in &p2_from_pb {
            sweep_axis(SweepAxis::Good1, Some(p2_val), Some(p_bundle));
        }
    }

    evaluate_bundling(profiles, costs, best_menu)
}

/// Optimize and compare Pure Components, Pure Bundling, and Mixed Bundling on the same market
/// (Adams & Yellen 1976).
///
/// With few buyers, a bundle can look best by chance: see
/// [A method that picks always picks something](crate#a-method-that-picks-always-picks-something).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) or
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) under the same conditions as
/// [`optimize_mixed_bundling`], or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any
/// evaluation or strategy gain overflows.
pub fn compare_bundling_strategies(
    profiles: &[ReservationProfile],
    costs: UnitCosts,
) -> Result<BundlingComparison, Error> {
    let pure_components = optimize_pure_components(profiles, costs)?;
    let pure_bundling = optimize_pure_bundling(profiles, costs)?;
    let mixed_bundling = optimize_mixed_bundling(profiles, costs)?;
    finalize_bundling_comparison(pure_components, pure_bundling, mixed_bundling)
}

fn finalize_bundling_comparison(
    pure_components: BundlingEvaluation,
    pure_bundling: BundlingEvaluation,
    mixed_bundling: BundlingEvaluation,
) -> Result<BundlingComparison, Error> {
    let scale = pure_components
        .profit
        .abs()
        .max(pure_bundling.profit.abs())
        .max(mixed_bundling.profit.abs());
    let tol = 1e-11 * scale;

    let optimal_strategy = if mixed_bundling.profit - pure_components.profit > tol
        && mixed_bundling.profit - pure_bundling.profit > tol
    {
        BundlingStrategy::MixedBundling
    } else if pure_bundling.profit - pure_components.profit > tol {
        BundlingStrategy::PureBundling
    } else {
        BundlingStrategy::PureComponents
    };

    let mixed_over_components_gain = (mixed_bundling.profit - pure_components.profit).max(0.0);
    let mixed_over_pure_bundle_gain = (mixed_bundling.profit - pure_bundling.profit).max(0.0);
    if !mixed_over_components_gain.is_finite() || !mixed_over_pure_bundle_gain.is_finite() {
        return Err(Error::out_of_range(
            "bundling strategy comparison overflowed",
        ));
    }

    Ok(BundlingComparison {
        pure_components,
        pure_bundling,
        mixed_bundling,
        optimal_strategy,
        mixed_over_components_gain,
        mixed_over_pure_bundle_gain,
    })
}

/// Evaluate acquisition and transaction utility with asymmetric reference-price loss aversion.
///
/// The formulas below are this crate's. Background references: Thaler (1985, 2008, not opened) and
/// Tversky & Kahneman (1991, not opened).
///
/// - `acquisition_utility = reservation_price - offer_price`
/// - `reference_gap = reference_price - offer_price`
/// - `transaction_utility = gain_weight * reference_gap` if `reference_gap >= 0`, else
///   `loss_weight * reference_gap`
/// - `total_utility = acquisition_weight * acquisition_utility + transaction_utility`
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any price is negative or
/// nonfinite, or if `params` is invalid; [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange)
/// on overflow.
pub fn reference_price_utility(
    reservation_price: f64,
    offer_price: f64,
    reference_price: f64,
    params: ReferencePriceParams,
) -> Result<TransactionUtilityResult, Error> {
    params.validate()?;
    if !reservation_price.is_finite() || reservation_price < 0.0 {
        return Err(Error::invalid(
            "reservation_price must be finite and nonnegative",
        ));
    }
    if !offer_price.is_finite() || offer_price < 0.0 {
        return Err(Error::invalid("offer_price must be finite and nonnegative"));
    }
    if !reference_price.is_finite() || reference_price < 0.0 {
        return Err(Error::invalid(
            "reference_price must be finite and nonnegative",
        ));
    }

    let acq = reservation_price - offer_price;
    let gap = reference_price - offer_price;
    let trans = params.value_gap(gap);
    let total = params.acquisition_weight * acq + trans;
    if !acq.is_finite() || !gap.is_finite() || !trans.is_finite() || !total.is_finite() {
        return Err(Error::out_of_range("reference-price utility overflowed"));
    }
    Ok(TransactionUtilityResult {
        acquisition_utility: acq,
        reference_gap: gap,
        transaction_utility: trans,
        total_utility: total,
        is_gain: gap >= 0.0,
    })
}

/// Decompose perceived savings and transaction value of a bundle into individual-item savings and
/// additional bundle savings with this crate's formulas below (background references: Yadav &
/// Monroe 1993, not opened; Thaler 1985, 2008, not opened).
///
/// These identities hold in real arithmetic. The implementation sums item gaps directly and
/// subtracts the bundle price before rounding the compensated totals to individual outputs.
///
/// Given component reference prices `p_ref_j`, standalone component offer prices `p_j`, and a
/// bundle price `bundle_price`:
///
/// - `individual_item_savings = sum_j (p_ref_j - p_j)`
/// - `additional_bundle_savings = sum_j p_j - bundle_price`
/// - `total_savings = sum_j p_ref_j - bundle_price = individual_item_savings + additional_bundle_savings`
/// - `individual_transaction_utility = sum_j psi(p_ref_j - p_j)`
/// - `bundle_transaction_utility = psi(sum_j p_j - bundle_price)`
/// - `total_perceived_value = acquisition_weight * (bundle_reservation_value - bundle_price)
///    + individual_transaction_utility + bundle_transaction_utility`
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the slices are empty or
/// have unequal lengths, if any price or reservation value is negative or nonfinite, or if
/// `params` is invalid; [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn bundle_perceived_savings(
    bundle_reservation_value: f64,
    component_reference_prices: &[f64],
    component_offer_prices: &[f64],
    bundle_price: f64,
    params: ReferencePriceParams,
) -> Result<BundleSavingsDecomposition, Error> {
    params.validate()?;
    if component_reference_prices.is_empty() {
        return Err(Error::invalid("component price slices must not be empty"));
    }
    if component_reference_prices.len() != component_offer_prices.len() {
        return Err(Error::invalid(
            "component_reference_prices and component_offer_prices must have equal length",
        ));
    }
    if !bundle_reservation_value.is_finite() || bundle_reservation_value < 0.0 {
        return Err(Error::invalid(
            "bundle_reservation_value must be finite and nonnegative",
        ));
    }
    if !bundle_price.is_finite() || bundle_price < 0.0 {
        return Err(Error::invalid(
            "bundle_price must be finite and nonnegative",
        ));
    }

    let mut refs = Sum::default();
    let mut offers = Sum::default();
    let mut gaps = Sum::default();
    let mut utilities = Sum::default();
    for (&r, &p) in component_reference_prices
        .iter()
        .zip(component_offer_prices.iter())
    {
        if !r.is_finite() || r < 0.0 || !p.is_finite() || p < 0.0 {
            return Err(Error::invalid(
                "all component reference and offer prices must be finite and nonnegative",
            ));
        }
        refs.add(r);
        offers.add(p);
        gaps.add(r - p);
        utilities.add(params.value_gap(r - p));
    }

    let ref_sum = refs.total();
    let offer_sum = offers.total();
    let indiv_trans = utilities.total();
    let individual_item_savings = gaps.total();
    offers.add(-bundle_price);
    refs.add(-bundle_price);
    let additional_bundle_savings = offers.total();
    let total_savings = refs.total();
    let acquisition_utility = bundle_reservation_value - bundle_price;
    let bundle_transaction_utility = params.value_gap(additional_bundle_savings);
    let total_perceived_value =
        params.acquisition_weight * acquisition_utility + indiv_trans + bundle_transaction_utility;

    if !ref_sum.is_finite()
        || !offer_sum.is_finite()
        || !individual_item_savings.is_finite()
        || !indiv_trans.is_finite()
        || !bundle_transaction_utility.is_finite()
        || !total_perceived_value.is_finite()
    {
        return Err(Error::out_of_range(
            "bundle perceived savings calculation overflowed",
        ));
    }

    Ok(BundleSavingsDecomposition {
        component_reference_sum: ref_sum,
        component_price_sum: offer_sum,
        individual_item_savings,
        additional_bundle_savings,
        total_savings,
        acquisition_utility,
        individual_transaction_utility: indiv_trans,
        bundle_transaction_utility,
        total_perceived_value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn largest_addend_reaches_the_end_of_a_rounding_plateau() {
        let x = largest_addend(1., 1.).unwrap();
        assert_eq!(x, f64::EPSILON / 2.);
        assert!(1. + x.next_up() > 1.);
    }

    #[test]
    fn mixed_bundling_finds_off_grid_vertex_when_standalone_binds_to_bundle() {
        // Synthetic 6-consumer market where the global optimum requires p2 = pB - v1 = 13,
        // which is NOT in {v_i2} = {2, 9, 10, 12, 18}.
        let profiles = [
            ReservationProfile::additive(7.0, 10.0),
            ReservationProfile::additive(8.0, 12.0),
            ReservationProfile::additive(6.0, 10.0),
            ReservationProfile::additive(1.0, 18.0),
            ReservationProfile::additive(5.0, 9.0),
            ReservationProfile::additive(2.0, 2.0),
        ];
        let costs = UnitCosts::additive(4.0, 2.0);
        let mixed = optimize_mixed_bundling(&profiles, costs).unwrap();
        assert!((mixed.profit - 43.0).abs() < 1e-12);
    }

    #[test]
    fn refusals_cover_empty_negative_and_work_limit() {
        let costs = UnitCosts::additive(1.0, 1.0);
        assert_eq!(
            optimize_pure_components(&[], costs).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            evaluate_bundling(
                &[ReservationProfile::additive(-1.0, 5.0)],
                costs,
                PriceMenu::pure_bundling(4.0)
            )
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
        let too_many: Vec<ReservationProfile> = (1..=(MAX_EXACT_MIXED_BUNDLING_PROFILES + 1))
            .map(|i| ReservationProfile::additive(i as f64, (i * 2) as f64))
            .collect();
        assert_eq!(
            optimize_mixed_bundling(&too_many, costs)
                .unwrap_err()
                .kind(),
            ErrorKind::WorkLimit
        );
    }

    #[test]
    fn finalize_bundling_comparison_refuses_gain_overflow() {
        let base_eval = |profit: f64| BundlingEvaluation {
            menu: PriceMenu {
                p1: None,
                p2: None,
                p_bundle: None,
            },
            profit,
            revenue: 0.0,
            total_cost: 0.0,
            consumer_surplus: 0.0,
            total_welfare: profit,
            first_best_welfare: 0.0,
            deadweight_loss: 0.0,
            weight_good1: 0.0,
            weight_good2: 0.0,
            weight_bundle: 0.0,
            weight_none: 0.0,
            excluded_positive_surplus_weight: 0.0,
            inefficient_inclusion_weight: 0.0,
            choices: Vec::new(),
        };

        let err_pc =
            finalize_bundling_comparison(base_eval(-1.7e308), base_eval(0.0), base_eval(1.7e308))
                .unwrap_err();
        assert_eq!(err_pc.kind(), ErrorKind::OutOfRange);

        let err_pb =
            finalize_bundling_comparison(base_eval(0.0), base_eval(-1.7e308), base_eval(1.7e308))
                .unwrap_err();
        assert_eq!(err_pb.kind(), ErrorKind::OutOfRange);
    }
}
