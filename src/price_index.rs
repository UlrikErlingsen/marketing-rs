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

//! Matched-range bilateral price and volume indexes (Laspeyres, Paasche, and Fisher).
//!
//! Decomposes matched-assortment revenue changes between a base period (`0`) and a current
//! period (`t`) into bilateral Laspeyres, Paasche, and Fisher price and volume indexes while
//! separately reporting entrant (new) and exited (discontinued) assortment value turnover.
//!
//! # Sources
//!
//! - United Nations, European Commission, International Monetary Fund, Organisation for Economic
//!   Co-operation and Development, and World Bank (2009), *System of National Accounts 2008*
//!   (SNA 2008), Chapter 15 ("Price and volume measures"), pp. 296–298, paragraphs 15.16–15.18
//!   and 15.26–15.27, equations (1)–(4) and (8),
//!   [DOI: 10.18356/4fa11624-en](https://doi.org/10.18356/4fa11624-en)
//!   (<https://unstats.un.org/unsd/nationalaccount/docs/SNA2008.pdf>).

use crate::Error;
use crate::bgbb::dd;
use crate::exact_sum::ExactSum;

/// Maximum number of product records admitted by [`bilateral_indexes`].
pub const MAX_PRICE_INDEX_PRODUCTS: usize = 5_000_000;

/// Price and quantity observation for a single homogeneous product in one period.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeriodObservation {
    /// Positive unit price in currency units (`price > 0.0`, finite).
    pub price: f64,
    /// Non-negative physical/homogeneous quantity (`quantity >= 0.0`, finite).
    pub quantity: f64,
}

/// Matched or unmatched bilateral product observation between base and current periods.
///
/// - Both `Some`: matched product included in `v00`, `v10`, `v01`, `v11` and the Laspeyres,
///   Paasche, and Fisher price and volume indexes.
/// - `base: None, current: Some(_)`: entrant product contributing to `entrant_value` and gross value.
/// - `base: Some(_), current: None`: exited/discontinued product contributing to `exit_value` and gross value.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MatchedProduct {
    /// Observation in base period `0`.
    pub base: Option<PeriodObservation>,
    /// Observation in current period `t`.
    pub current: Option<PeriodObservation>,
}

/// Bilateral Laspeyres, Paasche, and Fisher price and volume indexes alongside assortment turnover.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BilateralIndexes {
    /// Count of matched products observed in both periods.
    pub matched_count: usize,
    /// Count of entrant products observed only in the current period.
    pub entrant_count: usize,
    /// Count of exited products observed only in the base period.
    pub exit_count: usize,
    /// Matched base-period value `V00 = sum p_i^0 q_i^0`.
    pub v00: f64,
    /// Matched cross-period value `V10 = sum p_i^t q_i^0` (current prices, base quantities).
    pub v10: f64,
    /// Matched cross-period value `V01 = sum p_i^0 q_i^t` (base prices, current quantities).
    pub v01: f64,
    /// Matched current-period value `V11 = sum p_i^t q_i^t`.
    pub v11: f64,
    /// Total current-period value from entrant products.
    pub entrant_value: f64,
    /// Total base-period value from exited products.
    pub exit_value: f64,
    /// Gross base-period value (`v00 + exit_value`).
    pub total_base_value: f64,
    /// Gross current-period value (`v11 + entrant_value`).
    pub total_current_value: f64,
    /// Matched-range value change ratio `I_V = V11 / V00`.
    pub matched_value_ratio: f64,
    /// Value ratio over all products, matched or not: `total_current_value / total_base_value`.
    pub gross_value_ratio: f64,
    /// Laspeyres price index `L_P = V10 / V00` (SNA 2008 eq. 1).
    pub laspeyres_price: f64,
    /// Paasche price index `P_P = V11 / V01` (SNA 2008 eq. 3).
    pub paasche_price: f64,
    /// Fisher price index `F_P = sqrt(L_P * P_P)` (SNA 2008 eq. 8).
    pub fisher_price: f64,
    /// Laspeyres volume index `L_Q = V01 / V00` (SNA 2008 eq. 2).
    pub laspeyres_volume: f64,
    /// Paasche volume index `P_Q = V11 / V10` (SNA 2008 eq. 4).
    pub paasche_volume: f64,
    /// Fisher volume index `F_Q = sqrt(L_Q * P_Q)` (SNA 2008 eq. 8).
    pub fisher_volume: f64,
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn checked_prod(p: f64, q: f64) -> Result<f64, Error> {
    let val = normalize_zero(p * q);
    if !val.is_finite() {
        return Err(Error::out_of_range(
            "Product price * quantity overflowed binary64.",
        ));
    }
    if p != 0.0 && q != 0.0 && (val == 0.0 || !val.is_normal()) {
        return Err(Error::below_normal(
            "Product value p * q underflowed to zero or subnormal binary64.",
            val,
        ));
    }
    Ok(val)
}

fn checked_ratio(num: f64, den: f64, label: &'static str) -> Result<f64, Error> {
    if den <= 0.0 {
        return Err(Error::not_identified(label));
    }
    let ratio = normalize_zero(num / den);
    if !ratio.is_finite() {
        return Err(Error::out_of_range("Index ratio overflowed binary64."));
    }
    if num != 0.0 && (ratio == 0.0 || !ratio.is_normal()) {
        return Err(Error::below_normal(
            "Index ratio underflowed to zero or subnormal binary64.",
            ratio,
        ));
    }
    Ok(ratio)
}

fn geom_mean_positive(a: f64, b: f64) -> Result<f64, Error> {
    let prod = a * b;
    let g = if prod.is_finite() && prod.is_normal() {
        prod.sqrt()
    } else {
        a.sqrt() * b.sqrt()
    };
    if !g.is_finite() {
        return Err(Error::out_of_range("Fisher index overflowed binary64."));
    }
    if a != 0.0 && b != 0.0 && (g == 0.0 || !g.is_normal()) {
        return Err(Error::below_normal(
            "Fisher index underflowed to zero or subnormal binary64.",
            g,
        ));
    }
    Ok(g)
}

/// The geometric mean of a Laspeyres and a Paasche index, from the four values behind them.
///
/// Rounding the two indexes first can move a mean of exactly 1 by one digit.
fn fisher(
    laspeyres: f64,
    paasche: f64,
    over: [&ExactSum; 2],
    under: [&ExactSum; 2],
) -> Result<f64, Error> {
    let rounded = geom_mean_positive(laspeyres, paasche)?;
    let product = |sums: [&ExactSum; 2]| Some(dd::mul(sums[0].double()?, sums[1].double()?));
    let square = product(over)
        .zip(product(under))
        .map(|(over, under)| dd::div(over, under).hi)
        .filter(|square| square.is_normal());
    Ok(square.map_or(rounded, f64::sqrt))
}

/// Computes bilateral Laspeyres, Paasche, and Fisher price and volume indexes over a matched
/// product range together with entrant and exit value turnover.
///
/// Follows *System of National Accounts 2008* (SNA 2008), Chapter 15, equations (1)–(4) and (8):
///
/// - `L_P = sum(p^t q^0) / sum(p^0 q^0)` and `L_Q = sum(p^0 q^t) / sum(p^0 q^0)`
/// - `P_P = sum(p^t q^t) / sum(p^0 q^t)` and `P_Q = sum(p^t q^t) / sum(p^t q^0)`
/// - `F_P = sqrt(L_P * P_P)` and `F_Q = sqrt(L_Q * P_Q)`
///
/// Satisfies both the bilateral factor-reversal decomposition `L_P * P_Q = P_P * L_Q = F_P * F_Q = V11 / V00`
/// on the matched set `M` and self-comparison identity (`L = P = F = 1` when base and current agree),
/// up to rounding.
///
/// # Units
///
/// - `products[i].base` / `current`: `price` in currency per unit (same currency across all
///   products), `quantity` in physical units (same unit per matched product across the two
///   periods).
/// - Returned price and volume indexes (`laspeyres_*`, `paasche_*`, `fisher_*`) and
///   `matched_value_ratio` / `gross_value_ratio`: dimensionless ratios (`1.0` = no change).
/// - Returned aggregate value fields (`v00`, `v10`, `v01`, `v11`, `exit_value`,
///   `entrant_value`, `total_base_value`, `total_current_value`): currency units.
///
/// # Limits
///
/// At most [`MAX_PRICE_INDEX_PRODUCTS`] (`5,000,000`) products.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `products` slice, a
///   product with both `base` and `current` absent (`None`), any non-finite price or quantity,
///   any price `<= 0.0`, or any quantity `< 0.0`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit):
///   `products.len() > MAX_PRICE_INDEX_PRODUCTS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): zero matched products (all
///   entries are entrants/exits) or any matched aggregate value `V00`, `V10`, `V01`, `V11`
///   equal to `0.0`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): any value sum, ratio, or Fisher
///   geometric mean overflows `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): a nonzero value product, ratio,
///   or Fisher index underflows into `0.0` or subnormal `binary64`.
///
/// # Source
///
/// - UN, EC, IMF, OECD, World Bank (2009), *System of National Accounts 2008* (SNA 2008),
///   Chapter 15 ("Price and volume measures"), pp. 296–298, paras. 15.16–15.18 and 15.26–15.27,
///   eqs. (1)–(4) and (8), [DOI: 10.18356/4fa11624-en](https://doi.org/10.18356/4fa11624-en).
///
/// # Examples
///
/// ```
/// use marketing::price_index::{MatchedProduct, PeriodObservation, bilateral_indexes};
///
/// let products = [
///     MatchedProduct {
///         base: Some(PeriodObservation { price: 2.0, quantity: 2.0 }),
///         current: Some(PeriodObservation { price: 3.0, quantity: 1.0 }),
///     },
///     MatchedProduct {
///         base: Some(PeriodObservation { price: 1.0, quantity: 2.0 }),
///         current: Some(PeriodObservation { price: 1.0, quantity: 3.0 }),
///     },
/// ];
/// let idx = bilateral_indexes(&products)?;
/// assert!((idx.laspeyres_price - 4.0 / 3.0).abs() < 1e-12);
/// assert!((idx.paasche_price - 6.0 / 5.0).abs() < 1e-12);
/// assert!((idx.fisher_price * idx.fisher_volume - idx.matched_value_ratio).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Passing raw parallel price and quantity slices is rejected at compile time:
///
/// ```compile_fail
/// use marketing::price_index::bilateral_indexes;
///
/// let _ = bilateral_indexes(&[2.0, 1.0], &[2.0, 2.0], &[3.0, 1.0], &[1.0, 3.0]);
/// ```
pub fn bilateral_indexes(products: &[MatchedProduct]) -> Result<BilateralIndexes, Error> {
    if products.is_empty() {
        return Err(Error::invalid("Product list must not be empty."));
    }
    if products.len() > MAX_PRICE_INDEX_PRODUCTS {
        return Err(Error::work_limit(
            "Product list exceeds MAX_PRICE_INDEX_PRODUCTS.",
        ));
    }

    let validate_obs = |obs: PeriodObservation| -> Result<(), Error> {
        if !obs.price.is_finite() || obs.price <= 0.0 {
            return Err(Error::invalid(
                "All observed prices must be finite and strictly positive (check that price and zero quantity were not swapped).",
            ));
        }
        if !obs.quantity.is_finite() || obs.quantity < 0.0 {
            return Err(Error::invalid(
                "All observed quantities must be finite and non-negative.",
            ));
        }
        Ok(())
    };

    let mut matched_count = 0usize;
    let mut entrant_count = 0usize;
    let mut exit_count = 0usize;

    let mut v00_acc = ExactSum::new();
    let mut v10_acc = ExactSum::new();
    let mut v01_acc = ExactSum::new();
    let mut v11_acc = ExactSum::new();
    let mut ent_acc = ExactSum::new();
    let mut ex_acc = ExactSum::new();

    for prod in products {
        match (prod.base, prod.current) {
            (Some(b), Some(c)) => {
                validate_obs(b)?;
                validate_obs(c)?;
                matched_count += 1;
                v00_acc.add(checked_prod(b.price, b.quantity)?);
                v10_acc.add(checked_prod(c.price, b.quantity)?);
                v01_acc.add(checked_prod(b.price, c.quantity)?);
                v11_acc.add(checked_prod(c.price, c.quantity)?);
            }
            (None, Some(c)) => {
                validate_obs(c)?;
                entrant_count += 1;
                ent_acc.add(checked_prod(c.price, c.quantity)?);
            }
            (Some(b), None) => {
                validate_obs(b)?;
                exit_count += 1;
                ex_acc.add(checked_prod(b.price, b.quantity)?);
            }
            (None, None) => {
                return Err(Error::invalid(
                    "Each product row must have a base and/or current observation.",
                ));
            }
        }
    }

    if matched_count == 0 {
        return Err(Error::not_identified(
            "No matched products observed in both periods; bilateral indexes are not identified.",
        ));
    }

    let v00 = v00_acc.sum("Aggregate value overflowed binary64.")?;
    let v10 = v10_acc.sum("Aggregate value overflowed binary64.")?;
    let v01 = v01_acc.sum("Aggregate value overflowed binary64.")?;
    let v11 = v11_acc.sum("Aggregate value overflowed binary64.")?;
    let entrant_value = ent_acc.sum("Aggregate value overflowed binary64.")?;
    let exit_value = ex_acc.sum("Aggregate value overflowed binary64.")?;

    if v00 <= 0.0 || v10 <= 0.0 || v01 <= 0.0 || v11 <= 0.0 {
        return Err(Error::not_identified(
            "Matched aggregate values (V00, V10, V01, V11) must all be strictly positive.",
        ));
    }

    let total_base_value = normalize_zero(v00 + exit_value);
    let total_current_value = normalize_zero(v11 + entrant_value);
    if !total_base_value.is_finite() || !total_current_value.is_finite() {
        return Err(Error::out_of_range(
            "Gross period value sum overflowed binary64.",
        ));
    }

    let laspeyres_price = checked_ratio(v10, v00, "Zero base value V00.")?;
    let paasche_price = checked_ratio(v11, v01, "Zero hybrid value V01.")?;
    let fisher_price = fisher(
        laspeyres_price,
        paasche_price,
        [&v10_acc, &v11_acc],
        [&v00_acc, &v01_acc],
    )?;

    let laspeyres_volume = checked_ratio(v01, v00, "Zero base value V00.")?;
    let paasche_volume = checked_ratio(v11, v10, "Zero hybrid value V10.")?;
    let fisher_volume = fisher(
        laspeyres_volume,
        paasche_volume,
        [&v01_acc, &v11_acc],
        [&v00_acc, &v10_acc],
    )?;

    let matched_value_ratio = checked_ratio(v11, v00, "Zero matched base value V00.")?;
    let gross_value_ratio = checked_ratio(
        total_current_value,
        total_base_value,
        "Zero gross base value.",
    )?;

    Ok(BilateralIndexes {
        matched_count,
        entrant_count,
        exit_count,
        v00,
        v10,
        v01,
        v11,
        entrant_value,
        exit_value,
        total_base_value,
        total_current_value,
        matched_value_ratio,
        gross_value_ratio,
        laspeyres_price,
        paasche_price,
        fisher_price,
        laspeyres_volume,
        paasche_volume,
        fisher_volume,
    })
}
