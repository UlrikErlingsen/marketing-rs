//! Transaction and date data preparation for customer lifetime value, RFM, and cohort analytics.
//!
//! This module transforms raw transaction logs and subscription histories into sufficient
//! statistics ready for the models in this crate:
//!
//! - Pure standard-library proleptic Gregorian calendar arithmetic ([`CivilDate`],
//!   [`days_between`], [`TimeUnit`]) and Unix timestamp conversion helpers.
//! - Customer-by-sufficient-statistic (CBS) builders ([`prepare_cbs`], [`prepare_cbs_split`])
//!   producing `(x, t_x, t_cal, monetary_mean)` summaries that map directly to [`crate::bgnbd`],
//!   [`crate::pareto_nbd`], [`crate::bgcnbdk`], and [`crate::gamma_gamma`], plus a data-adequacy
//!   and inter-purchase timing-regularity diagnostic ([`assess_cbs_regularity`]) guiding model
//!   selection between exponential-gap models (`bgnbd` / `pareto_nbd`) and Erlang-`k` (`bgcnbdk`).
//! - Discrete opportunity summary preparation ([`prepare_bgbb_summaries`]) producing exact binary
//!   opportunity counts `(x, t_x, n)` for [`crate::bgbb`].
//! - Subscription cohort survivor table builders ([`prepare_sbg_cohort`],
//!   [`prepare_sbg_cohort_matrix`]) producing right-censored monotonically non-increasing survivor
//!   counts `[N_0, N_1, ..., N_T]` for [`crate::sbg`].
//! - Raw RFM metric aggregation ([`prepare_rfm_inputs`]) producing `(recency_days, frequency,
//!   monetary)` inputs ready for [`crate::rfm::scores`].
//!
//! All amounts are dimensionless floating-point scalars in the caller's chosen unit. Currency
//! conversion, timezone rules, consent checks, and tax policy belong in callers outside this crate.
//!
//! # Sources and conventions
//!
//! - H. Hinnant (2021), *chrono-Compatible Low-Level Date Algorithms*
//!   (<https://howardhinnant.github.io/date_algorithms.html>, page dated 2021-09-01, not peer
//!   reviewed), proleptic Gregorian `days_from_civil` and `civil_from_days` epoch-day conversions
//!   anchored at `1970-01-01 = 0`.
//! - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "'Counting Your Customers' the Easy Way:
//!   An Alternative to the Pareto/NBD Model", *Marketing Science* 24(2), 275-284,
//!   <https://doi.org/10.1287/mksc.1040.0098>, for continuous-time CBS sufficient statistics
//!   `(x, t_x, T)` and repeat-purchase spend summaries.
//! - M. Platzer and T. Reutterer (2016), "Ticking Away the Moments: Timing Regularity Helps to
//!   Better Predict Customer Activity", *Marketing Science* 35(5), 779-799,
//!   <https://doi.org/10.1287/mksc.2015.0963>, for the coefficient of variation `1 / sqrt(k)` of
//!   Erlang-`k` gaps (p. 781, note 2) and its reading as regular, random or clumpy timing (p. 783).
//!   [`assess_cbs_regularity`] distinguishes within-customer inter-purchase timing regularity
//!   from cross-customer rate heterogeneity by this crate's own rules. It does not use the
//!   estimator in the paper's Eq. (1), p. 782, which takes two gaps per customer. The adequacy thresholds
//!   (`20` repeat purchases, `10` repeat customers, and CV cutoffs `0.85` / `1.25`) are crate
//!   diagnostic conventions.
//! - P. A. P. Moran (1951), "The Random Division of an Interval—Part II", *Journal of the Royal
//!   Statistical Society: Series B* 13(1), 147-150,
//!   <https://doi.org/10.1111/j.2517-6161.1951.tb00079.x> (not opened), for the logarithms of the parts of an
//!   interval as a test of random timing. The version for whole days is derived in this module.
//! - M. Dwass (1957), "Modified Randomization Tests for Nonparametric Hypotheses", *Annals of Mathematical
//!   Statistics* 28(1), 181-187, <https://doi.org/10.1214/aoms/1177707045> (not opened), for a test that draws some
//!   of the equally likely cases instead of listing them all.
//! - P. S. Fader, B. G. S. Hardie, and J. Shang (2010), "Customer-Base Analysis in a
//!   Discrete-Time Noncontractual Setting", *Marketing Science* 29(6), 1086-1108,
//!   <https://doi.org/10.1287/mksc.1100.0580>, for discrete binary purchase opportunity histories
//!   `(x, t_x, n)`.
//! - P. S. Fader and B. G. S. Hardie (2007), "How to Project Customer Retention", *Journal of
//!   Interactive Marketing* 21(1), 76-90, <https://doi.org/10.1002/dir.20074>, for contractual
//!   cohort survivor tables `[N_0, N_1, ..., N_T]`.
//!
//! # Aggregation and credit-note semantics
//!
//! - **Aggregation window (`aggregation_window_days`):** Default `1` collapses all transactions of
//!   a customer on the same day into one order event, preventing multi-line acquisition orders from
//!   being counted as repeat purchases. Setting `0` keeps raw transactions without collapsing. The rows
//!   of one day then count in the order in which they are given: the first of them on the first day is
//!   the acquisition, and the others are repeat purchases.
//!   Setting `w > 1` groups days into fixed calendar buckets via Euclidean floor division
//!   `day.div_euclid(w)`. Each CBS bucket takes its earliest transaction day as its timestamp, so
//!   `first_day` is always the exact acquisition day and distinct buckets have different days.
//! - **Negative amounts ([`NegativeAmountPolicy`]):** Negative amounts (credit notes or refunds)
//!   are never dropped silently. [`NegativeAmountPolicy::Refuse`] rejects any transaction with
//!   `amount < 0.0`. [`NegativeAmountPolicy::NetWithinBucket`] sums signed amounts within each
//!   customer bucket. Typed decimals are added as they are typed. A bucket that contained a negative
//!   transaction is excluded from purchase counts when its net amount is negative or within
//!   rounding of zero: at most the sum of `|amount| * f64::EPSILON` over its transactions. A
//!   refund of calculated amounts can leave a tiny positive number, and the margin
//!   treats such a full refund as a cancellation. A real net that small is treated the same
//!   way. The bucket's signed amount still counts in `total_spend`, and excluded bucket and
//!   customer counts are recorded. [`NegativeAmountPolicy::KeepSigned`] keeps every bucket with its signed sum.
//! - **Zero tenure ([`ZeroTenurePolicy`]):** Continuous lifetime models require `t_cal > 0`.
//!   [`ZeroTenurePolicy::Exclude`] (the default) excludes customers acquired on `calibration_end`
//!   and reports their count in `zero_tenure_excluded`.
//!
//! ```
//! use marketing::clv_prep::{
//!     CbsConfig, CivilDate, TimeUnit, Transaction, prepare_cbs,
//! };
//!
//! let d0 = CivilDate::parse_iso("2024-01-01")?;
//! let d1 = CivilDate::parse_iso("2024-01-15")?;
//! let cal_end = CivilDate::parse_iso("2024-01-29")?;
//!
//! let txns = vec![
//!     Transaction::from_date(1, d0, 40.0)?,
//!     Transaction::from_date(1, d0, 10.0)?, // Same-day line item, collapsed into acquisition.
//!     Transaction::from_date(1, d1, 60.0)?, // Repeat purchase at week 2.
//!     Transaction::from_date(2, d0, 25.0)?, // Single-purchase customer.
//! ];
//!
//! let cfg = CbsConfig::from_date(cal_end, TimeUnit::Weeks)?;
//! let summary = prepare_cbs(&txns, &cfg)?;
//! assert_eq!(summary.customers.len(), 2);
//! assert_eq!(summary.customers[0].x, 1);
//! assert!((summary.customers[0].t_x - 2.0).abs() < 1e-12);
//! assert!((summary.customers[0].t_cal - 4.0).abs() < 1e-12);
//! assert_eq!(summary.customers[0].initial_spend, 50.0);
//! assert_eq!(summary.customers[0].monetary_mean, Some(60.0));
//!
//! let bgnbd_histories = summary.to_bgnbd_histories()?;
//! assert_eq!(bgnbd_histories.len(), 2);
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

use crate::Error;
use crate::close_fit::on_paper;
use crate::clustering::SplitMix64;
use crate::exact_sum::{ExactSum, storage_rounding};
use crate::experiment::typed::whole_steps;
use std::collections::BTreeMap;
use std::fmt;

/// Maximum number of observed renewal periods permitted in [`prepare_sbg_cohort`] and
/// [`prepare_sbg_cohort_matrix`].
pub const MAX_COHORT_PERIODS: usize = 100_000;

/// Maximum number of discrete purchase opportunities admitted by [`BgBbConfig::uniform`].
pub const MAX_BGBB_OPPORTUNITIES: usize = 100_000;

/// Smallest epoch day representable by [`CivilDate`] (`-2147483648-01-01`).
pub const MIN_EPOCH_DAY: i64 = days_from_civil_unchecked(i32::MIN, 1, 1);

/// Largest epoch day representable by [`CivilDate`] (`2147483647-12-31`).
pub const MAX_EPOCH_DAY: i64 = days_from_civil_unchecked(i32::MAX, 12, 31);

const SECONDS_PER_DAY_I64: i64 = 86_400;
const MILLIS_PER_DAY_I64: i64 = 86_400_000;
const SECONDS_PER_DAY_F64: f64 = 86_400.0;
const EXACT_INT_F64_LIMIT: f64 = 9_007_199_254_740_992.0; // 2^53

const INVALID_MONTH: Error = Error::invalid("clv_prep: month must be in 1..=12");
const INVALID_DAY: Error =
    Error::invalid("clv_prep: day is out of range for the given Gregorian year and month");
const INVALID_ISO_FORMAT: Error =
    Error::invalid("clv_prep: ISO date must have the exact format YYYY-MM-DD");
const EPOCH_DAY_OUT_OF_RANGE: Error =
    Error::out_of_range("clv_prep: epoch day lies outside the CivilDate year range");
const UNIX_SECONDS_OUT_OF_RANGE: Error =
    Error::out_of_range("clv_prep: Unix timestamp overflows the supported range");
const INVALID_UNIX_TIMESTAMP: Error = Error::invalid("clv_prep: Unix timestamp must be finite");
const INVALID_PERIOD_DAYS: Error =
    Error::invalid("clv_prep: period_days must be finite and positive");
const INVALID_DURATION: Error = Error::invalid("clv_prep: duration value must be finite");
const DURATION_OVERFLOW: Error =
    Error::out_of_range("clv_prep: converted duration exceeds the finite binary64 range");
const INVALID_AMOUNT: Error = Error::invalid("clv_prep: transaction amount must be finite");
const NEGATIVE_AMOUNT_REFUSED: Error = Error::invalid(
    "clv_prep: negative transaction amount refused under NegativeAmountPolicy::Refuse",
);
const INVALID_AGGREGATION_WINDOW: Error =
    Error::invalid("clv_prep: aggregation_window_days must be nonnegative");
const INVALID_HOLDOUT_END: Error =
    Error::invalid("clv_prep: holdout_end must be strictly greater than calibration_end");
const MISSING_HOLDOUT_END: Error =
    Error::invalid("clv_prep: prepare_cbs_split requires holdout_end to be set");
const ZERO_TENURE_REFUSED: Error = Error::invalid(
    "clv_prep: zero-tenure customer (first_day == calibration_end) refused under ZeroTenurePolicy::Refuse",
);
const ZERO_OPPORTUNITY_REFUSED: Error = Error::invalid(
    "clv_prep: zero-opportunity customer (n == 0) refused under ZeroTenurePolicy::Refuse",
);
const ORDER_COUNT_OVERFLOW: Error =
    Error::out_of_range("clv_prep: customer order count exceeds u32::MAX");
const INVALID_BGBB_BOUNDARIES_LEN: Error = Error::invalid(
    "clv_prep: opportunity_boundaries must contain at least 3 timestamps (at least 2 opportunities)",
);
const INVALID_BGBB_BOUNDARIES_ORDER: Error =
    Error::invalid("clv_prep: opportunity_boundaries must be strictly increasing");
const INVALID_BGBB_WINDOW: Error = Error::invalid(
    "clv_prep: first_opportunity and last_opportunity must satisfy first_opportunity < last_opportunity < boundaries.len() - 1",
);
const INVALID_BGBB_UNIFORM: Error = Error::invalid(
    "clv_prep: uniform BG/BB schedule requires opportunity_length_days >= 1 and num_opportunities >= 2",
);
const BGBB_OPPORTUNITIES_EXCEED_LIMIT: Error =
    Error::work_limit("clv_prep: num_opportunities exceeds MAX_BGBB_OPPORTUNITIES");
const BGBB_BOUNDARY_OVERFLOW: Error =
    Error::out_of_range("clv_prep: uniform BG/BB boundaries overflow i64");
const INVALID_SUBSCRIPTION_RANGE: Error =
    Error::invalid("clv_prep: subscription end_day must be on or after start_day");
const EMPTY_COHORT: Error = Error::invalid(
    "clv_prep: cohort requires at least one subscription starting on or before observation_end",
);
const COHORT_PERIODS_EXCEED_LIMIT: Error =
    Error::work_limit("clv_prep: observed cohort periods exceed MAX_COHORT_PERIODS");
const INVALID_COHORT_WINDOW: Error =
    Error::invalid("clv_prep: FixedDays cohort grouping requires window_days >= 1");
const COHORT_START_OVERFLOW: Error =
    Error::out_of_range("clv_prep: cohort start day overflows i64");
const INVALID_RFM_WINDOW: Error =
    Error::invalid("clv_prep: RFM window_start must be on or before as_of_day");
const GAP_SUM_OVERFLOWED: &str =
    "clv_prep: sum of the gaps exceeds the finite binary64 range in the configured time unit";
const GAP_MOMENT_OVERFLOWED: &str = "clv_prep: gap moment exceeds the finite binary64 range";
const SPEND_OVERFLOWED: &str = "clv_prep: aggregated spend exceeds the finite binary64 range";
const ZERO_TENURE_MODEL_CONVERSION: Error = Error::invalid(
    "clv_prep: continuous lifetime models require t_cal > 0 (exclude or filter zero-tenure rows first)",
);

/// The sum of amounts divided by a number of purchases. Typed decimals are added as they are typed, and the answer
/// is rounded once: 0.40 less 0.10 is the number 0.30. Calculated amounts are added as they are stored, without any
/// rounding between them, so their order has no part in the sum.
fn spend(amounts: &[f64], purchases: u32) -> Result<f64, Error> {
    const EXACT: f64 = 9_007_199_254_740_992.0;
    if let Some(steps) = whole_steps([amounts]) {
        let sum: i128 = steps.lists[0].iter().map(|&s| s as i128).sum();
        let per_unit = steps.per_unit * f64::from(purchases);
        if sum.unsigned_abs() <= EXACT as u128 && per_unit <= EXACT {
            return Ok(sum as f64 / per_unit);
        }
    }
    let mut sum = ExactSum::new();
    amounts.iter().for_each(|&v| sum.add(v));
    let mean = sum.sum(SPEND_OVERFLOWED)? / f64::from(purchases);
    Ok(if mean == 0.0 { 0.0 } else { mean })
}

/// Whether a bucket nets to a credit note or a cancellation under
/// [`NegativeAmountPolicy::NetWithinBucket`]: it contained a negative amount, and its net is
/// negative or at most the sum of `|amount| * f64::EPSILON` over its transactions. Calculated amounts
/// are rounded, so a refund that cancels their total can leave a net of up to about half that size on either
/// side of zero. The net is compared with the exact sum, in which the order has no part.
fn nets_to_cancellation(net: f64, bucket: &[Transaction]) -> bool {
    let mut above = ExactSum::new();
    above.add(net);
    for t in bucket {
        above.add(-t.amount.abs() * f64::EPSILON);
    }
    !above.is_positive() && bucket.iter().any(|t| t.amount < 0.0)
}

/// Whether amounts that were typed cancel, so that a sum that is not zero consists of rounding.
fn cancel_on_paper(transactions: &[Transaction]) -> Result<bool, Error> {
    let amounts: Vec<f64> = transactions.iter().map(|t| t.amount).collect();
    let mut sum = ExactSum::new();
    on_paper(&amounts).iter().for_each(|&steps| sum.add(steps));
    Ok(sum.sum("Spend overflowed binary64.")? == 0.0)
}

/// Pure Hinnant (2021) `days_from_civil` algorithm over `i64` arithmetic.
const fn days_from_civil_unchecked(year: i32, month: u8, day: u8) -> i64 {
    let m = month as i64;
    let d = day as i64;
    let y = (year as i64) - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

// ============================================================================
// Part 1: Pure-std Civil Date & Time-Unit Conversion
// ============================================================================

/// A proleptic Gregorian calendar date with strict month, day, and leap-year validation.
///
/// Astronomical year numbering is used (`1` is 1 CE, `0` is 1 BCE, `-1` is 2 BCE). Epoch day `0`
/// corresponds to `1970-01-01`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CivilDate {
    /// Proleptic Gregorian year.
    pub year: i32,
    /// Month of the year in `1..=12`.
    pub month: u8,
    /// Day of the month in `1..=days_in_month(year, month)`.
    pub day: u8,
}

impl CivilDate {
    /// Returns `true` if `year` is a leap year in the proleptic Gregorian calendar:
    /// divisible by 4, except years divisible by 100 unless also divisible by 400.
    pub const fn is_leap_year(year: i32) -> bool {
        (year % 4 == 0) && ((year % 100 != 0) || (year % 400 == 0))
    }

    /// Returns the number of days in `(year, month)`, or `None` if `month` is not in `1..=12`.
    pub const fn days_in_month(year: i32, month: u8) -> Option<u8> {
        match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
            4 | 6 | 9 | 11 => Some(30),
            2 => Some(if Self::is_leap_year(year) { 29 } else { 28 }),
            _ => None,
        }
    }

    /// Constructs and validates a Gregorian [`CivilDate`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `month` is outside
    /// `1..=12` or `day` is outside `1..=days_in_month(year, month)`.
    pub fn new(year: i32, month: u8, day: u8) -> Result<Self, Error> {
        let Some(max_day) = Self::days_in_month(year, month) else {
            return Err(INVALID_MONTH);
        };
        if day == 0 || day > max_day {
            return Err(INVALID_DAY);
        }
        Ok(Self { year, month, day })
    }

    /// Validates that `self` represents a real Gregorian calendar date.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `month` or `day`
    /// is out of range.
    pub fn validate(&self) -> Result<(), Error> {
        Self::new(self.year, self.month, self.day).map(|_| ())
    }

    /// Parses a strict ISO-8601 extended calendar date of the exact form `"YYYY-MM-DD"`
    /// (4-digit nonnegative year `0000..=9999`, 2-digit month, 2-digit day) and validates
    /// Gregorian calendar rules.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the string does not
    /// match `"YYYY-MM-DD"` or names an invalid calendar date (such as `"1900-02-29"` or
    /// `"2023-02-29"`).
    pub fn parse_iso(s: &str) -> Result<Self, Error> {
        let b = s.as_bytes();
        if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
            return Err(INVALID_ISO_FORMAT);
        }
        let year = parse_ascii_digits(&b[0..4])? as i32;
        let month = parse_ascii_digits(&b[5..7])? as u8;
        let day = parse_ascii_digits(&b[8..10])? as u8;
        Self::new(year, month, day)
    }

    /// Converts this calendar date to signed days since `1970-01-01` using the Hinnant (2021)
    /// `days_from_civil` algorithm.
    ///
    /// Assumes `self` is a valid date as returned by [`CivilDate::new`], [`CivilDate::parse_iso`],
    /// or [`CivilDate::from_days_since_epoch`]. Use [`CivilDate::checked_to_days_since_epoch`] if
    /// the fields were populated directly without validation.
    pub const fn to_days_since_epoch(&self) -> i64 {
        days_from_civil_unchecked(self.year, self.month, self.day)
    }

    /// Validates `self` and converts it to signed days since `1970-01-01`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `self` is not a
    /// valid Gregorian date.
    pub fn checked_to_days_since_epoch(&self) -> Result<i64, Error> {
        self.validate()?;
        Ok(self.to_days_since_epoch())
    }

    /// Converts signed days since `1970-01-01` to a proleptic Gregorian [`CivilDate`] using the
    /// Hinnant (2021) `civil_from_days` algorithm.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `days` lies outside
    /// `[MIN_EPOCH_DAY, MAX_EPOCH_DAY]`.
    pub fn from_days_since_epoch(days: i64) -> Result<Self, Error> {
        if !(MIN_EPOCH_DAY..=MAX_EPOCH_DAY).contains(&days) {
            return Err(EPOCH_DAY_OUT_OF_RANGE);
        }
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = (z - era * 146_097) as u64;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let y = (yoe as i64) + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = (doy - (153 * mp + 2) / 5 + 1) as u8;
        let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u8;
        let year =
            i32::try_from(y + if m <= 2 { 1 } else { 0 }).map_err(|_| EPOCH_DAY_OUT_OF_RANGE)?;
        Ok(Self {
            year,
            month: m,
            day: d,
        })
    }

    /// Returns the calendar date `delta` days after `self` (or before `self` if negative).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `self` is invalid,
    /// or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the resulting date lies
    /// outside `[MIN_EPOCH_DAY, MAX_EPOCH_DAY]`.
    pub fn add_days(&self, delta: i64) -> Result<Self, Error> {
        let base = self.checked_to_days_since_epoch()?;
        let target = base.checked_add(delta).ok_or(EPOCH_DAY_OUT_OF_RANGE)?;
        Self::from_days_since_epoch(target)
    }
}

impl fmt::Display for CivilDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if (0..=9999).contains(&self.year) {
            write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
        } else {
            write!(f, "{:+05}-{:02}-{:02}", self.year, self.month, self.day)
        }
    }
}

fn parse_ascii_digits(bytes: &[u8]) -> Result<u32, Error> {
    let mut acc: u32 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return Err(INVALID_ISO_FORMAT);
        }
        acc = acc * 10 + u32::from(b - b'0');
    }
    Ok(acc)
}

/// Exact signed number of days from `start` to `end` (`end - start`).
///
/// Assumes both dates are valid Gregorian dates. Use [`checked_days_between`] to validate fields
/// populated without [`CivilDate::new`] or [`CivilDate::parse_iso`].
pub const fn days_between(start: CivilDate, end: CivilDate) -> i64 {
    end.to_days_since_epoch() - start.to_days_since_epoch()
}

/// Validates both dates and returns the exact signed number of days from `start` to `end`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if either date is invalid.
pub fn checked_days_between(start: CivilDate, end: CivilDate) -> Result<i64, Error> {
    Ok(end.checked_to_days_since_epoch()? - start.checked_to_days_since_epoch()?)
}

/// Converts a signed Unix timestamp in whole seconds to a signed UTC epoch day using Euclidean
/// floor division (`unix_seconds.div_euclid(86_400)`).
pub const fn unix_seconds_to_epoch_day(unix_seconds: i64) -> i64 {
    unix_seconds.div_euclid(SECONDS_PER_DAY_I64)
}

/// Converts a signed Unix timestamp in whole milliseconds to a signed UTC epoch day using
/// Euclidean floor division (`unix_millis.div_euclid(86_400_000)`).
pub const fn unix_millis_to_epoch_day(unix_millis: i64) -> i64 {
    unix_millis.div_euclid(MILLIS_PER_DAY_I64)
}

/// Converts a floating-point Unix timestamp in seconds to a signed UTC epoch day via floor
/// division by `86_400.0`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `unix_seconds` is not
/// finite, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the resulting epoch day
/// lies outside `[MIN_EPOCH_DAY, MAX_EPOCH_DAY]`.
pub fn unix_seconds_f64_to_epoch_day(unix_seconds: f64) -> Result<i64, Error> {
    if !unix_seconds.is_finite() {
        return Err(INVALID_UNIX_TIMESTAMP);
    }
    let day_f = (unix_seconds / SECONDS_PER_DAY_F64).floor();
    if !day_f.is_finite() || day_f < (MIN_EPOCH_DAY as f64) || day_f > (MAX_EPOCH_DAY as f64) {
        return Err(EPOCH_DAY_OUT_OF_RANGE);
    }
    if unix_seconds < 0.0 && day_f == 0.0 {
        return Ok(-1);
    }
    Ok(day_f as i64)
}

/// Converts a signed epoch day to Unix seconds at `00:00:00 UTC` (`day * 86_400`).
///
/// # Errors
///
/// Returns [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the product overflows `i64`.
pub fn epoch_day_to_unix_seconds(day: i64) -> Result<i64, Error> {
    day.checked_mul(SECONDS_PER_DAY_I64)
        .ok_or(UNIX_SECONDS_OUT_OF_RANGE)
}

/// Model time unit for converting day counts into continuous lifetime-model periods.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TimeUnit {
    /// One day (`1.0` day per period).
    Days,
    /// One week (`7.0` days per period).
    Weeks,
    /// Standard 30-day commercial month (`30.0` days per period).
    Months30,
    /// Standard 365-day year (`365.0` days per period).
    Years365,
    /// Julian year (`365.25` days per period). The average Gregorian year is `365.2425` days.
    Years36525,
    /// Caller-specified positive finite period length in days.
    CustomDays(f64),
}

impl TimeUnit {
    /// Returns the length of one period in days.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `self` is
    /// [`TimeUnit::CustomDays`] with a non-finite or non-positive value.
    pub fn period_days(self) -> Result<f64, Error> {
        let days = match self {
            Self::Days => 1.0,
            Self::Weeks => 7.0,
            Self::Months30 => 30.0,
            Self::Years365 => 365.0,
            Self::Years36525 => 365.25,
            Self::CustomDays(d) => d,
        };
        validate_period_days(days)?;
        Ok(days)
    }

    /// Converts a duration in days into units of `self` (`days / period_days`).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `days` is not
    /// finite or `self` has invalid `period_days`, or
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the quotient overflows `f64`.
    pub fn days_to_periods(self, days: f64) -> Result<f64, Error> {
        if !days.is_finite() {
            return Err(INVALID_DURATION);
        }
        let period = self.period_days()?;
        let out = days / period;
        if !out.is_finite() {
            return Err(DURATION_OVERFLOW);
        }
        Ok(if out == 0.0 { 0.0 } else { out })
    }

    /// Converts a duration in periods of `self` into days (`periods * period_days`).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `periods` is not
    /// finite or `self` has invalid `period_days`, or
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the product overflows `f64`.
    pub fn periods_to_days(self, periods: f64) -> Result<f64, Error> {
        if !periods.is_finite() {
            return Err(INVALID_DURATION);
        }
        let period = self.period_days()?;
        let out = periods * period;
        if !out.is_finite() {
            return Err(DURATION_OVERFLOW);
        }
        Ok(if out == 0.0 { 0.0 } else { out })
    }

    /// Converts a duration in seconds into periods of `self` (`seconds / (86_400.0 * period_days)`).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `seconds` is not
    /// finite or `self` has invalid `period_days`, or
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the conversion overflows `f64`.
    pub fn seconds_to_periods(self, seconds: f64) -> Result<f64, Error> {
        if !seconds.is_finite() {
            return Err(INVALID_DURATION);
        }
        let period = self.period_days()?;
        let days = seconds / SECONDS_PER_DAY_F64;
        let out = days / period;
        if !out.is_finite() {
            return Err(DURATION_OVERFLOW);
        }
        Ok(if out == 0.0 { 0.0 } else { out })
    }
}

fn validate_period_days(period_days: f64) -> Result<(), Error> {
    if !period_days.is_finite() || period_days <= 0.0 {
        return Err(INVALID_PERIOD_DAYS);
    }
    Ok(())
}

// ============================================================================
// Part 2: Transaction Log to CBS Sufficient Statistics
// ============================================================================

/// A single transaction log entry for a customer on a discrete day with a scalar amount.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Transaction {
    /// Customer identifier.
    pub customer_id: u64,
    /// Transaction day (for example, epoch days from [`CivilDate::to_days_since_epoch`]).
    pub day: i64,
    /// Transaction amount in the caller's unit.
    pub amount: f64,
}

impl Transaction {
    /// Creates a transaction directly from a customer identifier, integer day, and scalar amount.
    pub const fn new(customer_id: u64, day: i64, amount: f64) -> Self {
        Self {
            customer_id,
            day,
            amount,
        }
    }

    /// Validates `date` and creates a transaction anchored at `date.to_days_since_epoch()`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `date` is not a
    /// valid Gregorian date.
    pub fn from_date(customer_id: u64, date: CivilDate, amount: f64) -> Result<Self, Error> {
        let day = date.checked_to_days_since_epoch()?;
        Ok(Self {
            customer_id,
            day,
            amount,
        })
    }

    /// Creates a transaction from a signed Unix timestamp in whole seconds.
    pub const fn from_unix_seconds(customer_id: u64, unix_seconds: i64, amount: f64) -> Self {
        Self {
            customer_id,
            day: unix_seconds_to_epoch_day(unix_seconds),
            amount,
        }
    }

    /// Creates a transaction from a signed Unix timestamp in whole milliseconds.
    pub const fn from_unix_millis(customer_id: u64, unix_millis: i64, amount: f64) -> Self {
        Self {
            customer_id,
            day: unix_millis_to_epoch_day(unix_millis),
            amount,
        }
    }

    /// Creates a transaction from a floating-point Unix timestamp in seconds.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `unix_seconds` is
    /// not finite, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if it falls outside
    /// the supported epoch-day range.
    pub fn from_unix_seconds_f64(
        customer_id: u64,
        unix_seconds: f64,
        amount: f64,
    ) -> Result<Self, Error> {
        let day = unix_seconds_f64_to_epoch_day(unix_seconds)?;
        Ok(Self {
            customer_id,
            day,
            amount,
        })
    }
}

/// How negative transaction amounts (refunds and credit notes) are handled during aggregation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NegativeAmountPolicy {
    /// Refuse the call with [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any
    /// transaction has `amount < 0.0`.
    Refuse,
    /// Sum signed amounts within each customer aggregation bucket. A bucket that contained a
    /// negative transaction and whose net amount is negative, or within rounding of zero (at most
    /// the sum of `|amount| * f64::EPSILON` over its transactions), is treated as a credit note
    /// or cancellation and excluded from purchase event counts, while its signed amount remains
    /// in `total_spend` (or `holdout_spend`). With a zero aggregation window every negative
    /// transaction is excluded by itself.
    NetWithinBucket,
    /// Keep every aggregation bucket as an event with its signed summed amount.
    KeepSigned,
}

/// How customers with zero observation tenure (`first_day == calibration_end`, or `n == 0` in
/// BG/BB) are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ZeroTenurePolicy {
    /// Exclude zero-tenure customers from the returned list and report the count in
    /// `zero_tenure_excluded` (or `zero_opportunity_excluded`).
    Exclude,
    /// Retain zero-tenure customers in the returned list (`t_cal == 0.0` or `n == 0`).
    /// Continuous lifetime models (`bgnbd`, `pareto_nbd`, `bgcnbdk`) and `bgbb` refuse zero-age
    /// rows if passed directly to `fit`.
    Keep,
    /// Refuse the call with [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any
    /// customer has zero tenure.
    Refuse,
}

/// Configuration for [`prepare_cbs`] and [`prepare_cbs_split`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CbsConfig {
    /// Inclusive cutoff day ending the calibration period. Transactions after `calibration_end`
    /// are excluded from calibration (and placed into holdout by [`prepare_cbs_split`]).
    pub calibration_end: i64,
    /// Optional inclusive end day of the holdout window for [`prepare_cbs_split`]. When `Some`,
    /// must satisfy `holdout_end > calibration_end`.
    pub holdout_end: Option<i64>,
    /// Length of one model time period in days (must be finite and positive; e.g. `7.0` for weeks).
    pub period_days: f64,
    /// Bucket width in days for collapsing repeat events: `1` (default) collapses same-day orders,
    /// `0` keeps raw transactions without collapsing, and `w > 1` groups days via
    /// `day.div_euclid(w)`. With `0` the rows of one day count in the order in which they are given,
    /// so the first row of a customer's first day is the acquisition.
    pub aggregation_window_days: i64,
    /// Policy for negative transaction amounts (refunds and credit notes).
    pub negative_amount_policy: NegativeAmountPolicy,
    /// Policy for customers whose acquisition falls on `calibration_end` (`t_cal == 0`).
    pub zero_tenure_policy: ZeroTenurePolicy,
}

impl CbsConfig {
    /// Constructs a [`CbsConfig`] with default settings (`aggregation_window_days = 1`,
    /// `NegativeAmountPolicy::Refuse`, `ZeroTenurePolicy::Exclude`, `holdout_end = None`).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `unit` has an
    /// invalid period length.
    pub fn new(calibration_end: i64, unit: TimeUnit) -> Result<Self, Error> {
        let period_days = unit.period_days()?;
        Ok(Self {
            calibration_end,
            holdout_end: None,
            period_days,
            aggregation_window_days: 1,
            negative_amount_policy: NegativeAmountPolicy::Refuse,
            zero_tenure_policy: ZeroTenurePolicy::Exclude,
        })
    }

    /// Constructs a [`CbsConfig`] anchored at a Gregorian [`CivilDate`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `calibration_end`
    /// is not a valid date or `unit` has an invalid period length.
    pub fn from_date(calibration_end: CivilDate, unit: TimeUnit) -> Result<Self, Error> {
        let day = calibration_end.checked_to_days_since_epoch()?;
        Self::new(day, unit)
    }

    /// Sets `holdout_end` for backtesting splits via [`prepare_cbs_split`].
    pub const fn with_holdout_end(mut self, holdout_end: i64) -> Self {
        self.holdout_end = Some(holdout_end);
        self
    }

    /// Validates `holdout_end` as a Gregorian [`CivilDate`] and sets `holdout_end`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `holdout_end` is
    /// not a valid date.
    pub fn with_holdout_date(mut self, holdout_end: CivilDate) -> Result<Self, Error> {
        self.holdout_end = Some(holdout_end.checked_to_days_since_epoch()?);
        Ok(self)
    }

    /// Sets `aggregation_window_days` (`0` = raw events, `1` = same-day, `7` = weekly buckets).
    /// With `0` the rows of one day count in the order in which they are given.
    pub const fn with_aggregation_window_days(mut self, aggregation_window_days: i64) -> Self {
        self.aggregation_window_days = aggregation_window_days;
        self
    }

    /// Sets `negative_amount_policy`.
    pub const fn with_negative_amount_policy(
        mut self,
        negative_amount_policy: NegativeAmountPolicy,
    ) -> Self {
        self.negative_amount_policy = negative_amount_policy;
        self
    }

    /// Sets `zero_tenure_policy`.
    pub const fn with_zero_tenure_policy(mut self, zero_tenure_policy: ZeroTenurePolicy) -> Self {
        self.zero_tenure_policy = zero_tenure_policy;
        self
    }

    /// Validates configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `period_days` is
    /// non-finite or non-positive, `aggregation_window_days < 0`, or `holdout_end <= calibration_end`.
    pub fn validate(&self) -> Result<(), Error> {
        validate_period_days(self.period_days)?;
        if self.aggregation_window_days < 0 {
            return Err(INVALID_AGGREGATION_WINDOW);
        }
        if let Some(h_end) = self.holdout_end
            && h_end <= self.calibration_end
        {
            return Err(INVALID_HOLDOUT_END);
        }
        Ok(())
    }
}

/// Calibration-period sufficient statistics for one customer, ready for continuous lifetime and
/// spend models (`bgnbd`, `pareto_nbd`, `bgcnbdk`, `gamma_gamma`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CustomerCbs {
    /// Customer identifier.
    pub customer_id: u64,
    /// Day of the customer's first (acquisition) order.
    pub first_day: i64,
    /// Representative day of the customer's final calibration order (`first_day` when `x == 0`).
    pub last_day: i64,
    /// Total number of post-aggregation calibration orders (`total_orders >= 1`).
    pub total_orders: u32,
    /// Number of repeat orders after acquisition (`x == total_orders - 1`).
    pub x: u32,
    /// Recency in units of `period_days`: `(last_day - first_day) / period_days`, `0.0` when `x == 0`.
    pub t_x: f64,
    /// Calibration tenure in units of `period_days`: `(calibration_end - first_day) / period_days`.
    pub t_cal: f64,
    /// Mean spend over the `x` repeat orders for Gamma-Gamma (`None` when `x == 0`).
    pub monetary_mean: Option<f64>,
    /// Net sum of all calibration transaction amounts for this customer (including credit notes).
    pub total_spend: f64,
    /// Spend of the customer's first (acquisition) order.
    pub initial_spend: f64,
}

impl CustomerCbs {
    /// Converts this summary into a validated [`crate::bgnbd::History`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `t_cal <= 0.0` or
    /// any BG/NBD history invariant fails.
    pub fn to_bgnbd_history(&self) -> Result<crate::bgnbd::History, Error> {
        if self.t_cal <= 0.0 {
            return Err(ZERO_TENURE_MODEL_CONVERSION);
        }
        let history = crate::bgnbd::History::new(self.x, self.t_x, self.t_cal);
        history.validate()?;
        Ok(history)
    }

    /// Converts this summary into a validated [`crate::pareto_nbd::History`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `t_cal <= 0.0` or
    /// any Pareto/NBD history invariant fails.
    pub fn to_pareto_nbd_history(&self) -> Result<crate::pareto_nbd::History, Error> {
        if self.t_cal <= 0.0 {
            return Err(ZERO_TENURE_MODEL_CONVERSION);
        }
        let history = crate::pareto_nbd::History::new(self.x, self.t_x, self.t_cal);
        history.validate()?;
        Ok(history)
    }

    /// Converts this summary into a validated [`crate::bgcnbdk::CustomerHistory`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `t_cal <= 0.0`,
    /// `x > 0 && t_x == 0.0` (which can occur when `aggregation_window_days == 0` keeps multiple
    /// same-day acquisition orders uncollapsed), or any BG/CNBD-k invariant fails.
    pub fn to_bgcnbdk_history(&self) -> Result<crate::bgcnbdk::CustomerHistory, Error> {
        if self.t_cal <= 0.0 {
            return Err(ZERO_TENURE_MODEL_CONVERSION);
        }
        crate::bgcnbdk::CustomerHistory::new(self.x, self.t_x, self.t_cal)
    }

    /// Converts this summary into a [`crate::gamma_gamma::History`] when the customer has at least
    /// one repeat purchase (`x >= 1`) and a strictly positive finite repeat mean spend
    /// (`monetary_mean > 0.0`). Returns `None` otherwise.
    pub fn to_gamma_gamma_history(&self) -> Option<crate::gamma_gamma::History> {
        if self.x == 0 {
            return None;
        }
        let mean = self.monetary_mean?;
        if !mean.is_finite() || mean <= 0.0 {
            return None;
        }
        Some(crate::gamma_gamma::History::new(self.x, mean))
    }
}

/// Output of [`prepare_cbs`], including prepared customer summaries and exclusion counters.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CbsSummary {
    /// Prepared calibration summaries, sorted ascending by `customer_id`.
    pub customers: Vec<CustomerCbs>,
    /// Input transactions with `day > calibration_end` that were excluded.
    pub post_calibration_excluded: usize,
    /// Customers acquired on `calibration_end` (`t_cal == 0`) excluded under
    /// [`ZeroTenurePolicy::Exclude`].
    pub zero_tenure_excluded: usize,
    /// Customers with calibration transactions whose buckets all netted to cancellation under
    /// [`NegativeAmountPolicy::NetWithinBucket`].
    pub cancelled_customers_excluded: usize,
    /// Calibration aggregation buckets dropped as net credit notes or cancellations under
    /// [`NegativeAmountPolicy::NetWithinBucket`].
    pub cancelled_buckets_excluded: usize,
}

impl CbsSummary {
    /// Converts all customer summaries into [`crate::bgnbd::History`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any customer fails
    /// validation (for example, zero-tenure rows kept under [`ZeroTenurePolicy::Keep`]).
    pub fn to_bgnbd_histories(&self) -> Result<Vec<crate::bgnbd::History>, Error> {
        self.customers
            .iter()
            .map(CustomerCbs::to_bgnbd_history)
            .collect()
    }

    /// Converts all customer summaries into [`crate::pareto_nbd::History`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any customer fails
    /// validation.
    pub fn to_pareto_nbd_histories(&self) -> Result<Vec<crate::pareto_nbd::History>, Error> {
        self.customers
            .iter()
            .map(CustomerCbs::to_pareto_nbd_history)
            .collect()
    }

    /// Converts all customer summaries into [`crate::bgcnbdk::CustomerHistory`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any customer fails
    /// validation.
    pub fn to_bgcnbdk_histories(&self) -> Result<Vec<crate::bgcnbdk::CustomerHistory>, Error> {
        self.customers
            .iter()
            .map(CustomerCbs::to_bgcnbdk_history)
            .collect()
    }

    /// Collects [`crate::gamma_gamma::History`] values for all repeat buyers with positive
    /// `monetary_mean`.
    pub fn to_gamma_gamma_histories(&self) -> Vec<crate::gamma_gamma::History> {
        self.customers
            .iter()
            .filter_map(CustomerCbs::to_gamma_gamma_history)
            .collect()
    }
}

/// Calibration and holdout summary for one calibration-cohort customer from [`prepare_cbs_split`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CustomerCbsSplit {
    /// Calibration-period sufficient statistics.
    pub calibration: CustomerCbs,
    /// Post-aggregation transaction count in `(calibration_end, holdout_end]` (`x*`).
    pub holdout_transactions: u32,
    /// Net sum of holdout transaction amounts in `(calibration_end, holdout_end]`.
    pub holdout_spend: f64,
    /// Holdout window duration in units of `period_days`:
    /// `(holdout_end - calibration_end) / period_days` (`t*`).
    pub holdout_duration: f64,
}

/// Output of [`prepare_cbs_split`], including calibration/holdout rows and exclusion counters.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CbsSplitSummary {
    /// Prepared calibration-and-holdout summaries, sorted ascending by `customer_id`.
    pub customers: Vec<CustomerCbsSplit>,
    /// Input transactions with `day > holdout_end` that were excluded.
    pub post_holdout_excluded: usize,
    /// Calibration customers acquired on `calibration_end` (`t_cal == 0`) excluded under
    /// [`ZeroTenurePolicy::Exclude`].
    pub zero_tenure_excluded: usize,
    /// Customers whose transactions fell solely in the holdout period `(calibration_end, holdout_end]`
    /// (not part of the calibration cohort).
    pub holdout_only_customers_excluded: usize,
    /// Customers with calibration transactions whose calibration buckets all netted to
    /// cancellation under [`NegativeAmountPolicy::NetWithinBucket`].
    pub cancelled_customers_excluded: usize,
    /// Aggregation buckets dropped as net credit notes or cancellations under
    /// [`NegativeAmountPolicy::NetWithinBucket`]: every such calibration bucket, and the holdout
    /// buckets of the customers that the calibration window admits. The holdout buckets of an
    /// excluded customer are not examined, and with a window of more than one day a bucket that
    /// spans `calibration_end` is netted as two parts, so this can differ from the count for one
    /// unsplit window through `holdout_end`.
    pub cancelled_buckets_excluded: usize,
}

impl CbsSplitSummary {
    /// Converts all calibration rows into [`crate::bgnbd::History`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any customer fails
    /// validation.
    pub fn to_bgnbd_histories(&self) -> Result<Vec<crate::bgnbd::History>, Error> {
        self.customers
            .iter()
            .map(|row| row.calibration.to_bgnbd_history())
            .collect()
    }

    /// Converts all calibration rows into [`crate::pareto_nbd::History`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any customer fails
    /// validation.
    pub fn to_pareto_nbd_histories(&self) -> Result<Vec<crate::pareto_nbd::History>, Error> {
        self.customers
            .iter()
            .map(|row| row.calibration.to_pareto_nbd_history())
            .collect()
    }

    /// Converts all calibration rows into [`crate::bgcnbdk::CustomerHistory`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any customer fails
    /// validation.
    pub fn to_bgcnbdk_histories(&self) -> Result<Vec<crate::bgcnbdk::CustomerHistory>, Error> {
        self.customers
            .iter()
            .map(|row| row.calibration.to_bgcnbdk_history())
            .collect()
    }

    /// Collects [`crate::gamma_gamma::History`] values for all calibration repeat buyers with
    /// positive `monetary_mean`.
    pub fn to_gamma_gamma_histories(&self) -> Vec<crate::gamma_gamma::History> {
        self.customers
            .iter()
            .filter_map(|row| row.calibration.to_gamma_gamma_history())
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct AggregatedBucket {
    min_day: i64,
    max_day: i64,
    amount: f64,
    transactions: usize,
}

struct CustomerWindowAggregation {
    valid_buckets: Vec<AggregatedBucket>,
    total_spend: f64,
    cancelled_buckets: usize,
}

fn validate_transactions(
    transactions: &[Transaction],
    negative_policy: NegativeAmountPolicy,
) -> Result<(), Error> {
    if transactions.iter().any(|t| !t.amount.is_finite()) {
        return Err(INVALID_AMOUNT);
    }
    if negative_policy == NegativeAmountPolicy::Refuse
        && transactions.iter().any(|t| t.amount < 0.0)
    {
        return Err(NEGATIVE_AMOUNT_REFUSED);
    }
    Ok(())
}

/// Aggregates a single customer's transactions (already sorted stably by ascending `day`) into
/// post-aggregation buckets according to `aggregation_window_days` and `negative_policy`.
fn aggregate_customer_window(
    sorted_txns: &[Transaction],
    aggregation_window_days: i64,
    negative_policy: NegativeAmountPolicy,
) -> Result<CustomerWindowAggregation, Error> {
    let amounts: Vec<f64> = sorted_txns.iter().map(|t| t.amount).collect();
    let mut valid_buckets = Vec::new();
    let mut cancelled_buckets: usize = 0;

    if aggregation_window_days == 0 {
        for &txn in sorted_txns {
            let is_cancelled =
                negative_policy == NegativeAmountPolicy::NetWithinBucket && txn.amount < 0.0;
            if is_cancelled {
                cancelled_buckets += 1;
            } else {
                valid_buckets.push(AggregatedBucket {
                    min_day: txn.day,
                    max_day: txn.day,
                    amount: if txn.amount == 0.0 { 0.0 } else { txn.amount },
                    transactions: 1,
                });
            }
        }
    } else {
        let mut idx = 0;
        while idx < sorted_txns.len() {
            let bucket_key = sorted_txns[idx].day.div_euclid(aggregation_window_days);
            let min_day = sorted_txns[idx].day;
            let mut max_day = min_day;
            let start = idx;

            while idx < sorted_txns.len()
                && sorted_txns[idx].day.div_euclid(aggregation_window_days) == bucket_key
            {
                max_day = sorted_txns[idx].day;
                idx += 1;
            }

            let net_amount = spend(&amounts[start..idx], 1)?;
            let is_cancelled = negative_policy == NegativeAmountPolicy::NetWithinBucket
                && nets_to_cancellation(net_amount, &sorted_txns[start..idx]);
            if is_cancelled {
                cancelled_buckets += 1;
            } else {
                valid_buckets.push(AggregatedBucket {
                    min_day,
                    max_day,
                    amount: net_amount,
                    transactions: idx - start,
                });
            }
        }
    }

    Ok(CustomerWindowAggregation {
        valid_buckets,
        total_spend: spend(&amounts, 1)?,
        cancelled_buckets,
    })
}

fn day_diff_periods(start_day: i64, end_day: i64, period_days: f64) -> Result<f64, Error> {
    let diff = (end_day as i128) - (start_day as i128);
    let out = (diff as f64) / period_days;
    if !out.is_finite() {
        return Err(DURATION_OVERFLOW);
    }
    Ok(if out == 0.0 { 0.0 } else { out })
}

fn build_customer_cbs(
    customer_id: u64,
    sorted_txns: &[Transaction],
    agg: &CustomerWindowAggregation,
    config: &CbsConfig,
) -> Result<CustomerCbs, Error> {
    let total_orders = u32::try_from(agg.valid_buckets.len()).map_err(|_| ORDER_COUNT_OVERFLOW)?;
    let x = total_orders - 1;
    let first_day = agg.valid_buckets[0].min_day;
    let last_day = agg.valid_buckets[agg.valid_buckets.len() - 1].min_day;
    let t_x = if x == 0 {
        0.0
    } else {
        day_diff_periods(first_day, last_day, config.period_days)?
    };
    let t_cal = day_diff_periods(first_day, config.calibration_end, config.period_days)?;
    let initial_spend = agg.valid_buckets[0].amount;
    let monetary_mean = if x == 0 {
        None
    } else {
        let repeat: Vec<f64> = agg.valid_buckets[1..].iter().map(|b| b.amount).collect();
        let mean = spend(&repeat, x)?;
        // No bucket is left out under this policy, so the repeat transactions follow those of the first.
        let nothing = config.negative_amount_policy == NegativeAmountPolicy::KeepSigned
            && cancel_on_paper(&sorted_txns[agg.valid_buckets[0].transactions..])?;
        Some(if nothing { 0.0 } else { mean })
    };

    Ok(CustomerCbs {
        customer_id,
        first_day,
        last_day,
        total_orders,
        x,
        t_x,
        t_cal,
        monetary_mean,
        total_spend: agg.total_spend,
        initial_spend,
    })
}

/// Converts a raw transaction log into calibration-period CBS sufficient statistics
/// `(x, t_x, t_cal, monetary_mean)` for each customer.
///
/// Output customers are sorted ascending by `customer_id`. Transactions with
/// `day > config.calibration_end` are excluded and counted in `post_calibration_excluded`.
///
/// Typed amounts are added as they are typed, so 0.40 less 0.10 is 0.30. Calculated amounts are added
/// [as stored](crate#numbers-as-stored). Round them to cents first: a purchase
/// and its return that differ in the last digit can leave a tiny purchase.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `config` is invalid,
/// any transaction amount is non-finite, a negative amount is encountered under
/// [`NegativeAmountPolicy::Refuse`], or a zero-tenure customer is encountered under
/// [`ZeroTenurePolicy::Refuse`]. Returns [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange)
/// if converted durations, order counts, or summed spend overflow.
pub fn prepare_cbs(transactions: &[Transaction], config: &CbsConfig) -> Result<CbsSummary, Error> {
    config.validate()?;
    validate_transactions(transactions, config.negative_amount_policy)?;

    let mut cal_txns = Vec::with_capacity(transactions.len());
    let mut post_calibration_excluded: usize = 0;
    for &txn in transactions {
        if txn.day <= config.calibration_end {
            cal_txns.push(txn);
        } else {
            post_calibration_excluded += 1;
        }
    }

    // Stable sort by (customer_id, day) preserves input order for same-day ties and groups
    // fixed-width Euclidean day buckets contiguously.
    cal_txns.sort_by(|a, b| {
        a.customer_id
            .cmp(&b.customer_id)
            .then_with(|| a.day.cmp(&b.day))
    });

    let mut customers = Vec::new();
    let mut zero_tenure_excluded: usize = 0;
    let mut cancelled_customers_excluded: usize = 0;
    let mut cancelled_buckets_excluded: usize = 0;

    let mut i = 0;
    while i < cal_txns.len() {
        let cid = cal_txns[i].customer_id;
        let start = i;
        while i < cal_txns.len() && cal_txns[i].customer_id == cid {
            i += 1;
        }
        let agg = aggregate_customer_window(
            &cal_txns[start..i],
            config.aggregation_window_days,
            config.negative_amount_policy,
        )?;
        cancelled_buckets_excluded += agg.cancelled_buckets;
        if agg.valid_buckets.is_empty() {
            cancelled_customers_excluded += 1;
            continue;
        }
        let first_day = agg.valid_buckets[0].min_day;
        if first_day == config.calibration_end {
            match config.zero_tenure_policy {
                ZeroTenurePolicy::Exclude => {
                    zero_tenure_excluded += 1;
                    continue;
                }
                ZeroTenurePolicy::Refuse => return Err(ZERO_TENURE_REFUSED),
                ZeroTenurePolicy::Keep => {}
            }
        }
        customers.push(build_customer_cbs(cid, &cal_txns[start..i], &agg, config)?);
    }

    Ok(CbsSummary {
        customers,
        post_calibration_excluded,
        zero_tenure_excluded,
        cancelled_customers_excluded,
        cancelled_buckets_excluded,
    })
}

/// Converts a raw transaction log into paired calibration CBS statistics and holdout outcomes
/// `(x*, holdout_spend, t*)` for temporal backtesting.
///
/// Requires `config.holdout_end` to be `Some(h_end)` with `h_end > config.calibration_end`.
/// Only customers acquired on or before `config.calibration_end` appear in `customers`; customers
/// whose transactions fall strictly inside `(calibration_end, holdout_end]` are counted in
/// `holdout_only_customers_excluded`.
///
/// Typed amounts are added as they are typed, so 0.40 less 0.10 is 0.30. Calculated amounts are added
/// [as stored](crate#numbers-as-stored). Round them to cents first: a purchase
/// and its return that differ in the last digit can leave a tiny purchase.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `config` is invalid,
/// `config.holdout_end` is `None`, any amount is non-finite, a negative amount is refused, or a
/// zero-tenure customer is refused. Returns [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange)
/// if durations, order counts, or spend overflow.
pub fn prepare_cbs_split(
    transactions: &[Transaction],
    config: &CbsConfig,
) -> Result<CbsSplitSummary, Error> {
    config.validate()?;
    let holdout_end = config.holdout_end.ok_or(MISSING_HOLDOUT_END)?;
    let holdout_duration =
        day_diff_periods(config.calibration_end, holdout_end, config.period_days)?;
    validate_transactions(transactions, config.negative_amount_policy)?;

    let mut in_range = Vec::with_capacity(transactions.len());
    let mut post_holdout_excluded: usize = 0;
    for &txn in transactions {
        if txn.day <= holdout_end {
            in_range.push(txn);
        } else {
            post_holdout_excluded += 1;
        }
    }

    in_range.sort_by(|a, b| {
        a.customer_id
            .cmp(&b.customer_id)
            .then_with(|| a.day.cmp(&b.day))
    });

    let mut customers = Vec::new();
    let mut zero_tenure_excluded: usize = 0;
    let mut holdout_only_customers_excluded: usize = 0;
    let mut cancelled_customers_excluded: usize = 0;
    let mut cancelled_buckets_excluded: usize = 0;

    let mut i = 0;
    while i < in_range.len() {
        let cid = in_range[i].customer_id;
        let start = i;
        while i < in_range.len() && in_range[i].customer_id == cid {
            i += 1;
        }
        let slice = &in_range[start..i];
        let split_at = slice.partition_point(|t| t.day <= config.calibration_end);
        let cal_slice = &slice[..split_at];
        let hold_slice = &slice[split_at..];

        if cal_slice.is_empty() {
            holdout_only_customers_excluded += 1;
            continue;
        }

        let cal_agg = aggregate_customer_window(
            cal_slice,
            config.aggregation_window_days,
            config.negative_amount_policy,
        )?;
        cancelled_buckets_excluded += cal_agg.cancelled_buckets;

        if cal_agg.valid_buckets.is_empty() {
            cancelled_customers_excluded += 1;
            continue;
        }

        let first_day = cal_agg.valid_buckets[0].min_day;
        if first_day == config.calibration_end {
            match config.zero_tenure_policy {
                ZeroTenurePolicy::Exclude => {
                    zero_tenure_excluded += 1;
                    continue;
                }
                ZeroTenurePolicy::Refuse => return Err(ZERO_TENURE_REFUSED),
                ZeroTenurePolicy::Keep => {}
            }
        }

        let calibration = build_customer_cbs(cid, cal_slice, &cal_agg, config)?;

        let (holdout_transactions, holdout_spend) = if hold_slice.is_empty() {
            (0, 0.0)
        } else {
            let hold_agg = aggregate_customer_window(
                hold_slice,
                config.aggregation_window_days,
                config.negative_amount_policy,
            )?;
            cancelled_buckets_excluded += hold_agg.cancelled_buckets;
            let count =
                u32::try_from(hold_agg.valid_buckets.len()).map_err(|_| ORDER_COUNT_OVERFLOW)?;
            (count, hold_agg.total_spend)
        };

        customers.push(CustomerCbsSplit {
            calibration,
            holdout_transactions,
            holdout_spend,
            holdout_duration,
        });
    }

    Ok(CbsSplitSummary {
        customers,
        post_holdout_excluded,
        zero_tenure_excluded,
        holdout_only_customers_excluded,
        cancelled_customers_excluded,
        cancelled_buckets_excluded,
    })
}

/// Model-selection guidance returned by [`assess_cbs_regularity`].
///
/// The timing classes compare the effective coefficient of variation `1.0 / k.sqrt()`, computed
/// in binary64 from the returned [`TimingRegularityDiagnostic::implied_erlang_k`], with 0.85
/// and 1.25. A value within 1e-12 of a cutoff counts as on it, and on a cutoff no pattern is named.
/// With few Erlang gaps per customer, the raw
/// [`TimingRegularityDiagnostic::within_customer_cv_mean`] is biased downwards and can lie on the
/// other side of a threshold.
///
/// An estimate beyond a cutoff is not enough for a pattern. On few customers random timing often gives one:
/// with ten customers, two gaps each and a mean gap of 100 days it does so in 38% of samples. A pattern is
/// therefore named only when random timing is excluded as well, as [`assess_cbs_regularity`] describes.
///
/// The data minimums are checked first: below 20 repeat purchases or below 10 repeat customers
/// the guidance is [`Self::InsufficientData`], whatever the gaps are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TimingModelGuidance {
    /// Fewer than 20 total repeat purchases or fewer than 10 repeat customers in the calibration
    /// window; continuous-time purchase-rate and dropout parameters are poorly identified.
    InsufficientData,
    /// The diagnostic does not reject exponential gaps: fewer than 5 customers have two positive
    /// gaps, or the effective coefficient of variation is between 0.85 and 1.25 inclusive, or it is
    /// outside but random timing is not excluded. It does not show that the timing is random. It gives no reason
    /// to leave [`crate::bgnbd`] or [`crate::pareto_nbd`]. It does not check that those models
    /// accept the prepared histories.
    PoissonCompatible,
    /// Within-customer inter-purchase gaps are more regular than exponential: at
    /// least 5 customers have two positive gaps, the effective coefficient of variation is
    /// below 0.85 or every such customer has equal gaps (then no `implied_erlang_k` exists), and
    /// random timing is excluded.
    /// Prefer [`crate::bgcnbdk`] with Erlang-`k` selection (`k > 1`). The diagnostic does not
    /// check that [`crate::bgcnbdk`] accepts the prepared histories. For example, with a zero
    /// aggregation window a repeat buyer whose purchases all fall on the acquisition day has a
    /// last-repeat age of zero, which it refuses.
    RegularTiming,
    /// Within-customer inter-purchase gaps are more bursty/clumped than
    /// exponential: at least 5 customers have two positive gaps, the effective coefficient
    /// of variation is above 1.25, and random timing is excluded. Inspect the aggregation window or validate held-out forecasts
    /// carefully.
    ClumpedTiming,
}

/// Calibration-window data-adequacy and inter-purchase timing-regularity diagnostic from
/// [`assess_cbs_regularity`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct TimingRegularityDiagnostic {
    /// Number of included calibration customers.
    pub n_customers: usize,
    /// Number of included calibration customers with at least one repeat purchase (`x >= 1`).
    pub n_repeat_customers: usize,
    /// Total repeat purchases summed across included calibration customers.
    pub total_repeat_purchases: u64,
    /// Number of included customers with at least two positive inter-purchase gaps, who
    /// contribute to [`Self::within_customer_cv_mean`]. With an aggregation window of at least one
    /// day every gap is positive, and this is the number of customers with `x >= 2`. With a zero
    /// window, purchases on the same day are zero gaps and are not counted here.
    pub n_multi_gap_customers: usize,
    /// Mean inter-purchase gap across all observed repeat gaps in units of `config.period_days`,
    /// or `None` when no repeat purchase exists.
    pub pooled_gap_mean: Option<f64>,
    /// Sample standard deviation (`n - 1` denominator) of all observed repeat gaps in units of
    /// `config.period_days`, or `None` when fewer than two gaps exist.
    pub pooled_gap_std: Option<f64>,
    /// Pooled sample standard deviation divided by the pooled mean, or `None` when undefined.
    /// The ratio is computed in days before rounding the two outputs to the configured unit.
    /// Because cross-customer rate heterogeneity inflates pooled CV, prefer
    /// [`Self::within_customer_cv_mean`] when judging Erlang-`k` timing regularity.
    pub pooled_gap_cv: Option<f64>,
    /// Unweighted mean of per-customer gap coefficients of variation across customers with at
    /// least two positive inter-purchase gaps (`CV_i = s_i / mean_i`, over the customer's positive
    /// gaps). For an Erlang-`k` renewal process, each customer's asymptotic population CV equals
    /// `1 / sqrt(k)`.
    pub within_customer_cv_mean: Option<f64>,
    /// Bias-corrected Method-of-Moments implied Erlang regularity parameter `k` solving
    /// `(1/N) sum_i 1 / (k + 1/m_i) = (1/N) sum_i CV_i^2`, where `m_i >= 2` is customer `i`'s
    /// number of positive gaps (derived from `E[s_i^2 / mean_i^2] = E[s_i^2] / E[mean_i^2] = 1 / (k + 1/m_i)`
    /// by scale-ancillary independence under Gamma/Erlang gaps). `None` when no multi-gap customer
    /// has positive variance.
    pub implied_erlang_k: Option<f64>,
    /// Diagnostic guidance for selecting between [`crate::bgnbd`] / [`crate::pareto_nbd`] and
    /// [`crate::bgcnbdk`].
    pub guidance: TimingModelGuidance,
    /// Human-readable warnings: one for each diagnostic minimum that the sample size or the
    /// repeat counts miss, and one when repeat purchases fall on the day of the purchase before
    /// them. Empty otherwise.
    pub warnings: Vec<String>,
}

/// Aggregation windows from one purchase to the next one that counts. With a window of a day or none it is the gap
/// itself.
fn windows_between(day: i64, next: i64, window: i64) -> u64 {
    let w = window.max(1);
    next.div_euclid(w).abs_diff(day.div_euclid(w))
}

/// The test for exponential gaps behind [`assess_cbs_regularity`].
///
/// Purchases at random moments, seen by the day or by the aggregation window, fall in each window with one and the
/// same chance. Given the first and the last window with a purchase of a customer, `S` windows apart, and the number
/// `m` of waits `W_1..W_m` between purchases, every way to write `S` as `m` whole windows is then equally likely,
/// whatever the customer's rate is and whenever the data end. The statistic is `sum ln W_j`, as in Moran (1951).
/// For gamma gaps of shape `k` the likelihood given the sums is a constant times `exp((k - 1) sum ln D_j)` over
/// the parts `D_j` of the sum, so in continuous time no other test with the same share of false alarms finds regular
/// (large sum) or clumped timing (small sum) more often.
///
/// Counting draws assumes no shape for the distribution of the statistic, which has few values when the spans are short.
#[derive(Default)]
struct RandomDays {
    /// `S` and `m` of each customer whose waits could have been different.
    spans: Vec<(u64, usize)>,
    /// The waits of these customers.
    waits: Vec<u64>,
}

impl RandomDays {
    /// Draws, and how many of them may be as far out as the data, for this many purchases to place in each. When random
    /// timing goes as far in more than 2.5% of samples, so few do with a chance below one in a million:
    /// `P(Bin(9999, 0.025) <= 174)` is 1.7e-7 and `0.975^599` is 2.6e-7.
    fn draws(placed: u64) -> (usize, usize) {
        if placed <= 5_000 {
            (9_999, 174)
        } else {
            (599, 0)
        }
    }

    fn add(&mut self, waits: &[u64]) {
        let total: u64 = waits.iter().sum();
        // A purchase in every window leaves nothing to compare.
        if total > waits.len() as u64 {
            self.spans.push((total, waits.len()));
            self.waits.extend_from_slice(waits);
        }
    }

    /// Whether random timing gives waits at least as clumped, or at least as regular, in at most 2.5% of samples.
    /// `false` also when that cannot be shown.
    fn exclude_random(&mut self, clumped: bool) -> bool {
        if self.spans.is_empty() {
            return false;
        }
        self.spans.sort_unstable();
        self.waits.sort_unstable();
        let mut seen = LogProduct::default();
        self.waits.iter().for_each(|&w| seen.times(w));
        let seen = seen.ln();
        let placed = |&(total, m): &(u64, usize)| (m as u64 - 1).min(total - m as u64);
        let (draws, most_as_far) = Self::draws(self.spans.iter().map(placed).sum());

        // Equal counts as as far out, so the allowance covers all rounding. Up to `f` factors above one change a
        // product by at most `f` epsilons, the logarithms (`L` together) by `L`, and adding them by `f L / 11`, because
        // eleven factors or more go into each logarithm that is added. Both sides together stay below
        // `(f + 4) (1 + L)`. A draw that is less far out by so little can count too, which only keeps a pattern back.
        let (mut factors, mut largest) = (0.0, 1.0);
        for &(total, m) in &self.spans {
            let above_one = (m as u64).min(total - m as u64) as f64;
            factors += above_one;
            largest += above_one * (total as f64).ln();
        }
        let allowance = f64::EPSILON * (factors + 4.0) * largest;
        let mut rng = SplitMix64::new(0);
        let mut marks = Vec::new();
        let mut as_far = 0;
        for _ in 0..draws {
            let mut drawn = LogProduct::default();
            for &(total, m) in &self.spans {
                draw_waits(&mut rng, total, m as u64, &mut marks, |w| drawn.times(w));
            }
            let further = if clumped {
                seen - drawn.ln()
            } else {
                drawn.ln() - seen
            };
            as_far += usize::from(further >= -allowance);
            if as_far > most_as_far {
                return false;
            }
        }
        true
    }
}

/// The logarithm of a product of whole numbers.
struct LogProduct {
    sum: f64,
    product: f64,
}

impl Default for LogProduct {
    fn default() -> Self {
        Self {
            sum: 0.0,
            product: 1.0,
        }
    }
}

impl LogProduct {
    fn times(&mut self, factor: u64) {
        self.product *= factor as f64;
        if self.product > 1e200 {
            self.sum += self.product.ln();
            self.product = 1.0;
        }
    }

    fn ln(&self) -> f64 {
        self.sum + self.product.ln()
    }
}

/// Draws one of the ways to write `total` as `m` whole numbers, each with the same chance, and hands on the numbers.
/// Ones may be left out.
fn draw_waits(
    rng: &mut SplitMix64,
    total: u64,
    m: u64,
    marks: &mut Vec<u64>,
    mut wait: impl FnMut(u64),
) {
    // The purchases between the first and the last one fall on m - 1 of these places. The empty places are drawn
    // instead when they are fewer.
    let places = total - 1;
    let few = (m - 1).min(total - m) as usize;
    marks.clear();
    while marks.len() < few {
        for _ in marks.len()..few {
            marks.push(1 + rng.next_below(places));
        }
        marks.sort_unstable();
        marks.dedup();
    }
    let mut last = 0;
    if m - 1 <= total - m {
        for &purchase in marks.iter() {
            wait(purchase - last);
            last = purchase;
        }
        wait(total - last);
    } else {
        // A wait is one more than the empty places in a row before its purchase.
        let mut length = 1;
        for &empty in marks.iter() {
            if empty == last + 1 {
                length += 1;
            } else {
                wait(length);
                length = 2;
            }
            last = empty;
        }
        wait(length);
    }
}

/// Assesses calibration-window repeat-purchase adequacy and inter-purchase timing regularity from
/// raw transactions using the exact aggregation, negative-amount, and zero-tenure policies of
/// [`prepare_cbs`].
///
/// Computes the pooled inter-purchase gap statistics, the unweighted mean within-customer gap
/// coefficient of variation, and the finite-sample bias-corrected
/// Erlang-`k` Method-of-Moments estimate solving `(1/N) sum_i 1/(k + 1/m_i) = (1/N) sum_i CV_i^2`.
/// The moments use gaps in days. Each gap is also converted to the configured time unit, and
/// the call fails when a converted gap or the sum of the converted gaps is not finite. The
/// pooled mean and standard deviation are reported in that unit. Equal positive gaps give a
/// customer a CV of exactly zero.
///
/// The guidance is `InsufficientData` below 20 repeat purchases or below 10 repeat customers.
/// Otherwise, when at least 5 customers have two positive gaps, [`TimingModelGuidance`] uses
/// the binary64 value of `1.0 / k.sqrt()` for the returned `k`. Values below 0.85 can give
/// `RegularTiming` and values above 1.25 can give `ClumpedTiming`. Equal positive gaps within each
/// such customer can give `RegularTiming` and have no `k`. Each also needs the test below. In every other
/// case it is `PoissonCompatible`. A value within 1e-12 of a cutoff counts as on it, and on a cutoff no pattern is
/// named.
///
/// The order of the rows and the names of the customers have no part in the answer.
///
/// # When random timing is excluded
///
/// A pattern is named only when purchases at random moments would give gaps as regular, or as clumped, in at
/// most 2.5% of samples in each direction, 5% together. The test uses the sum of the logarithms of the gaps
/// (Moran 1951). Given how many gaps a customer has and how many days they span, purchases at random moments
/// make every division of those days equally likely, whatever the customer's rate is.
///
/// The function draws samples of such divisions and counts those that are as far out as the data, equal ones included
/// (Dwass 1957). It names a pattern when at most 174 of 9,999 are. A draw places the purchases between the first and the
/// last one of each customer, or the days without a purchase when they are fewer. With more than 5,000 of them the
/// function draws 599 samples, and none may be as far out. When random timing goes as far as the data in more than 2.5%
/// of samples, the draws let a pattern pass with a chance below one in a million, in both cases. No normal approximation
/// is used, so this also holds for few customers and for gaps of a few days, where the sum has few values.
///
/// The random numbers start from a fixed seed: the same purchases give the same answer every time. A clear pattern takes
/// all the draws, and the time grows with the number of repeat purchases.
///
/// The divisions are counted in whole days, so the rounding of times to days does not look like regular
/// timing. With an aggregation window of more than a day they are counted in whole windows, because no other purchase
/// can count within the window of the one before it. The coefficient of variation still uses the gaps in days. With
/// short gaps, or with a window of a week, it is often below 0.85 for random timing.
///
/// Of 10,000 simulated samples each, this many got a pattern. The last column is the share in which the coefficient
/// of variation alone was beyond a cutoff:
///
/// | Customers and gaps of each | Timing | Regular | Clumped | Estimate alone |
/// |---|---|---|---|---|
/// | 10, two gaps, mean 100 days | Random | 1.9% | 1.7% | 38% |
/// | 10, two gaps, mean 7 days | Random | 1.8% | 1.1% | 55% |
/// | 20, four gaps, mean 30 days, weekly windows | Random | 1.6% | 0.0% | 50% |
/// | 200, eight weeks, mean 10 days, weekly windows | Random | 1.7% | 0.0% | 100% |
/// | 10, two gaps, mean 30 days | Erlang 2 | 20.6% | 0.0% | 83% |
/// | 10, two gaps, mean 30 days | Erlang 3 | 54.2% | 0.0% | 98% |
/// | 50, two gaps, mean 30 days | Erlang 2 | 91.2% | 0.0% | 98% |
/// | 20, three gaps, mean 30 days | Erlang 3 | 99.9% | 0.0% | 100% |
/// | 20, three gaps, mean 30 days | Clumped | 0.0% | 80.4% | 80% |
///
/// In the clumped samples, seven of ten gaps are short, a fifth of the mean gap on average.
///
/// An answer of `PoissonCompatible` on few customers is therefore no evidence for random timing.
///
/// Purchases on every single day, or in every window, are no evidence for regular timing: very many purchases at
/// random moments look the same. The test knows random timing only. Shops that close on one day of the week, paydays or
/// seasons are patterns to it.
///
/// Typed amounts are added as they are typed, so 0.40 less 0.10 is 0.30. Calculated amounts are added
/// [as stored](crate#numbers-as-stored). Round them to cents first: a purchase
/// and its return that differ in the last digit can leave a tiny purchase.
///
/// # Errors
///
/// Returns the same validation errors as [`prepare_cbs`] if `config` or `transactions` are
/// invalid, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if a gap converted to
/// the configured time unit or the sum of those gaps exceeds the finite binary64 range.
pub fn assess_cbs_regularity(
    transactions: &[Transaction],
    config: &CbsConfig,
) -> Result<TimingRegularityDiagnostic, Error> {
    config.validate()?;
    validate_transactions(transactions, config.negative_amount_policy)?;

    let mut cal_txns = Vec::with_capacity(transactions.len());
    for &txn in transactions {
        if txn.day <= config.calibration_end {
            cal_txns.push(txn);
        }
    }
    // Customers stand in the order of what they bought, and purchases of one day in the order of their amounts. From here
    // on nothing can depend on the names or on the order of the rows, a refusal included.
    let by_purchase =
        |a: &Transaction, b: &Transaction| (a.day.cmp(&b.day)).then(a.amount.total_cmp(&b.amount));
    cal_txns.sort_unstable_by(|a, b| {
        (a.customer_id.cmp(&b.customer_id)).then_with(|| by_purchase(a, b))
    });
    let mut customers: Vec<_> = cal_txns
        .chunk_by(|a, b| a.customer_id == b.customer_id)
        .collect();
    customers.sort_unstable_by(|a, b| {
        let differs = a.iter().zip(*b).map(|(a, b)| by_purchase(a, b));
        (differs.into_iter().find(|order| order.is_ne())).unwrap_or(a.len().cmp(&b.len()))
    });

    let mut n_customers: usize = 0;
    let mut n_repeat_customers: usize = 0;
    let mut total_repeat_purchases: u64 = 0;
    let mut pooled_gaps: Vec<f64> = Vec::new();
    let mut pooled_days: u128 = 0;
    let mut gap_sum_in_periods = ExactSum::new();
    let mut n_multi_gap_customers: usize = 0;
    let (mut cv_sum, mut squared_cv_sum) = (ExactSum::new(), ExactSum::new());
    // Customers by their number of positive gaps.
    let mut by_gaps = BTreeMap::<usize, usize>::new();
    let mut waits = RandomDays::default();
    let mut zero_gaps: u64 = 0;

    for rows in customers {
        let agg = aggregate_customer_window(
            rows,
            config.aggregation_window_days,
            config.negative_amount_policy,
        )?;
        if agg.valid_buckets.is_empty() {
            continue;
        }
        let first_day = agg.valid_buckets[0].min_day;
        if first_day == config.calibration_end {
            match config.zero_tenure_policy {
                ZeroTenurePolicy::Exclude => continue,
                ZeroTenurePolicy::Refuse => return Err(ZERO_TENURE_REFUSED),
                ZeroTenurePolicy::Keep => {}
            }
        }
        n_customers += 1;
        let m = agg.valid_buckets.len();
        if m > 1 {
            n_repeat_customers += 1;
            total_repeat_purchases = total_repeat_purchases.saturating_add((m - 1) as u64);
            let mut cust_gaps = Vec::with_capacity(m - 1);
            let mut cust_waits = Vec::with_capacity(m - 1);
            for w in agg.valid_buckets.windows(2) {
                // Keep the range checks on each converted gap and their sum. Use only days
                // for the moments so that conversion rounding cannot affect the guidance.
                gap_sum_in_periods.add(day_diff_periods(
                    w[0].min_day,
                    w[1].min_day,
                    config.period_days,
                )?);
                let gap = w[1].min_day.abs_diff(w[0].min_day);
                pooled_gaps.push(gap as f64);
                pooled_days += u128::from(gap);
                // A zero gap is two purchases on one day, kept apart by a zero aggregation
                // window. It is no observation of the time between purchases.
                if gap > 0 {
                    cust_gaps.push(gap);
                    cust_waits.push(windows_between(
                        w[0].min_day,
                        w[1].min_day,
                        config.aggregation_window_days,
                    ));
                } else {
                    zero_gaps = zero_gaps.saturating_add(1);
                }
            }
            if cust_gaps.len() >= 2 {
                n_multi_gap_customers += 1;
                *by_gaps.entry(cust_gaps.len()).or_default() += 1;
                // With `m` gaps of `S` days together, the squared CV is the sum of `((m g - S) / S)^2 / (m - 1)`. The
                // whole number `m g - S` is exact, and below 2^127, so nothing cancels and equal gaps give zero.
                let m = cust_gaps.len();
                let span: i128 = cust_gaps.iter().map(|&g| i128::from(g)).sum();
                let mut squares = ExactSum::new();
                for &g in &cust_gaps {
                    let d = (m as i128 * i128::from(g) - span) as f64 / span as f64;
                    squares.add(d * d);
                }
                let squared_cv = squares.mean(m - 1, GAP_MOMENT_OVERFLOWED)?;
                cv_sum.add(squared_cv.sqrt());
                squared_cv_sum.add(squared_cv);
                waits.add(&cust_waits);
            }
        }
    }

    gap_sum_in_periods.sum(GAP_SUM_OVERFLOWED)?;
    let pooled_mean_days = if pooled_gaps.is_empty() {
        None
    } else if pooled_gaps.iter().all(|&g| g == pooled_gaps[0]) {
        Some(pooled_gaps[0])
    } else {
        Some(pooled_days as f64 / pooled_gaps.len() as f64)
    };
    let pooled_std_days = match (pooled_mean_days, pooled_gaps.len()) {
        (Some(mean), n) if n >= 2 => {
            let mut squares = ExactSum::new();
            for &g in &pooled_gaps {
                squares.add((g - mean) * (g - mean));
            }
            Some(squares.mean(n - 1, GAP_MOMENT_OVERFLOWED)?.sqrt())
        }
        _ => None,
    };
    let pooled_gap_cv = match (pooled_mean_days, pooled_std_days) {
        (Some(mean), Some(sd)) if mean > 0.0 => {
            let cv = sd / mean;
            cv.is_finite().then_some(cv)
        }
        _ => None,
    };

    let within_customer_cv_mean = (n_multi_gap_customers > 0)
        .then(|| cv_sum.mean(n_multi_gap_customers, GAP_MOMENT_OVERFLOWED))
        .transpose()?;
    // The squared CVs are zero only when the gaps of each customer are equal.
    let implied_erlang_k = if n_multi_gap_customers == 0 || squared_cv_sum.is_exact_zero() {
        None
    } else {
        // The mean of `1 / (k + 1 / m)` over the customers. It falls as `k` rises, and as computed
        // it never rises.
        let expected = |k: f64| {
            let mut sum = ExactSum::new();
            for (&m, &customers) in &by_gaps {
                sum.add(customers as f64 / (k + 1.0 / m as f64));
            }
            sum.mean(n_multi_gap_customers, GAP_MOMENT_OVERFLOWED)
        };
        // Unequal gaps have a squared CV below their number, so on paper this mean is below the one for `k = 0`. With one
        // gap that is 2^53 times the others it can round to the same number.
        let observed = squared_cv_sum
            .mean(n_multi_gap_customers, GAP_MOMENT_OVERFLOWED)?
            .min(expected(0.0)?.next_down());
        let mut lo = 0.0_f64;
        let mut hi = (1.0 / observed).max(1.0);
        while expected(hi)? > observed {
            lo = hi;
            hi *= 2.0;
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if mid == lo || mid == hi {
                break;
            }
            if expected(mid)? > observed {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(0.5 * (lo + hi))
    };

    let mut warnings = Vec::new();
    if total_repeat_purchases < 20 {
        warnings.push(format!(
            "Only {total_repeat_purchases} repeat purchases in calibration (< 20); continuous-time CLV parameters may be poorly identified."
        ));
    }
    if n_repeat_customers < 10 {
        warnings.push(format!(
            "Only {n_repeat_customers} repeat customers in calibration (< 10); dropout heterogeneity is weakly identified."
        ));
    }
    if n_multi_gap_customers < 5 {
        warnings.push(format!(
            "Only {n_multi_gap_customers} customers have >= 2 positive inter-purchase gaps (< 5); within-customer timing regularity cannot be reliably judged."
        ));
    }
    if zero_gaps > 0 {
        warnings.push(format!(
            "Repeat purchases on the day of the purchase before them (zero gaps): {zero_gaps}. They are left out of the within-customer timing statistics. A repeat buyer whose purchases all fall on the acquisition day has a last-repeat age of zero, which bgcnbdk refuses."
        ));
    }

    let guidance = if total_repeat_purchases < 20 || n_repeat_customers < 10 {
        TimingModelGuidance::InsufficientData
    } else if n_multi_gap_customers >= 5 {
        let equal_gaps = within_customer_cv_mean == Some(0.0) && implied_erlang_k.is_none();
        let eff_cv = implied_erlang_k.map(|k| 1.0 / k.sqrt());
        // A squared CV carries at most 5 epsilons of itself, the two means 5 more, and nothing cancels in them. Near the
        // cutoffs `k` is at least 0.64 and there are two gaps or more, so `k` changes by less than 1.8 times as much and
        // its root by half of that. With the end of the search, the root and the division it stays below 20 epsilons,
        // 5e-15, and what is on a cutoff on paper lies well within this room.
        const ROOM: f64 = 1e-12;
        if (equal_gaps || eff_cv.is_some_and(|cv| cv < 0.85 - ROOM)) && waits.exclude_random(false)
        {
            TimingModelGuidance::RegularTiming
        } else if eff_cv.is_some_and(|cv| cv > 1.25 + ROOM) && waits.exclude_random(true) {
            TimingModelGuidance::ClumpedTiming
        } else {
            TimingModelGuidance::PoissonCompatible
        }
    } else {
        TimingModelGuidance::PoissonCompatible
    };

    Ok(TimingRegularityDiagnostic {
        n_customers,
        n_repeat_customers,
        total_repeat_purchases,
        n_multi_gap_customers,
        pooled_gap_mean: pooled_mean_days.map(|g| g / config.period_days),
        pooled_gap_std: pooled_std_days.map(|g| g / config.period_days),
        pooled_gap_cv,
        within_customer_cv_mean,
        implied_erlang_k,
        guidance,
        warnings,
    })
}

// ============================================================================
// Part 3: Discrete Opportunity Summary Builder for BG/BB
// ============================================================================

/// Configuration for [`prepare_bgbb_summaries`].
///
/// `opportunity_boundaries` defines half-open discrete opportunity intervals
/// `[boundaries[k], boundaries[k + 1])` for `k = 0 .. boundaries.len() - 1`. Only transactions
/// falling inside opportunities `first_opportunity..=last_opportunity` (that is, days in
/// `[boundaries[first_opportunity], boundaries[last_opportunity + 1])`) enter the summary.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BgBbConfig {
    /// Strictly increasing opportunity boundary days. Length must be at least 3 (defining at
    /// least 2 opportunity buckets).
    pub opportunity_boundaries: Vec<i64>,
    /// Inclusive index of the earliest opportunity in the observation window.
    pub first_opportunity: usize,
    /// Inclusive index of the final opportunity in the observation window
    /// (`first_opportunity < last_opportunity < opportunity_boundaries.len() - 1`).
    pub last_opportunity: usize,
    /// Policy for negative transaction amounts (refunds and credit notes).
    pub negative_amount_policy: NegativeAmountPolicy,
    /// Policy for customers whose acquisition falls in `last_opportunity` (`n == 0`).
    pub zero_opportunity_policy: ZeroTenurePolicy,
}

impl BgBbConfig {
    /// Constructs a validated [`BgBbConfig`] from explicit boundary days and an inclusive
    /// `(first_opportunity, last_opportunity)` index range.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the boundaries are
    /// too short, not strictly increasing, or the opportunity range is out of bounds, or
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `last_opportunity -
    /// first_opportunity` exceeds `u32::MAX`.
    pub fn from_boundaries(
        opportunity_boundaries: Vec<i64>,
        first_opportunity: usize,
        last_opportunity: usize,
    ) -> Result<Self, Error> {
        let cfg = Self {
            opportunity_boundaries,
            first_opportunity,
            last_opportunity,
            negative_amount_policy: NegativeAmountPolicy::Refuse,
            zero_opportunity_policy: ZeroTenurePolicy::Exclude,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Constructs a validated [`BgBbConfig`] from Gregorian [`CivilDate`] boundaries (for example,
    /// annual or monthly campaign start dates plus one closing boundary date).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any date is invalid
    /// or the resulting boundaries fail validation, or
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `last_opportunity -
    /// first_opportunity` exceeds `u32::MAX`.
    pub fn from_dates(
        opportunity_dates: &[CivilDate],
        first_opportunity: usize,
        last_opportunity: usize,
    ) -> Result<Self, Error> {
        let mut boundaries = Vec::with_capacity(opportunity_dates.len());
        for date in opportunity_dates {
            boundaries.push(date.checked_to_days_since_epoch()?);
        }
        Self::from_boundaries(boundaries, first_opportunity, last_opportunity)
    }

    /// Constructs a uniform-width [`BgBbConfig`] covering `num_opportunities` consecutive
    /// intervals of length `opportunity_length_days` starting at `first_opportunity_start`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `opportunity_length_days < 1` or `num_opportunities < 2`,
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `num_opportunities - 1`
    /// exceeds `u32::MAX` or any boundary overflows `i64`, or
    /// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `num_opportunities` exceeds
    /// [`MAX_BGBB_OPPORTUNITIES`].
    pub fn uniform(
        first_opportunity_start: i64,
        opportunity_length_days: i64,
        num_opportunities: usize,
    ) -> Result<Self, Error> {
        if opportunity_length_days < 1 || num_opportunities < 2 {
            return Err(INVALID_BGBB_UNIFORM);
        }
        u32::try_from(num_opportunities - 1).map_err(|_| ORDER_COUNT_OVERFLOW)?;
        if num_opportunities > MAX_BGBB_OPPORTUNITIES {
            return Err(BGBB_OPPORTUNITIES_EXCEED_LIMIT);
        }
        let final_boundary = (first_opportunity_start as i128)
            + (num_opportunities as i128) * (opportunity_length_days as i128);
        if i64::try_from(final_boundary).is_err() {
            return Err(BGBB_BOUNDARY_OVERFLOW);
        }
        let mut boundaries = Vec::with_capacity(num_opportunities + 1);
        let mut cur = first_opportunity_start;
        boundaries.push(cur);
        for _ in 0..num_opportunities {
            cur = cur
                .checked_add(opportunity_length_days)
                .ok_or(BGBB_BOUNDARY_OVERFLOW)?;
            boundaries.push(cur);
        }
        Self::from_boundaries(boundaries, 0, num_opportunities - 1)
    }

    /// Sets `negative_amount_policy`.
    pub const fn with_negative_amount_policy(
        mut self,
        negative_amount_policy: NegativeAmountPolicy,
    ) -> Self {
        self.negative_amount_policy = negative_amount_policy;
        self
    }

    /// Sets `zero_opportunity_policy`.
    pub const fn with_zero_opportunity_policy(
        mut self,
        zero_opportunity_policy: ZeroTenurePolicy,
    ) -> Self {
        self.zero_opportunity_policy = zero_opportunity_policy;
        self
    }

    /// Validates boundaries and opportunity index bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any boundary or
    /// index invariant fails, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if
    /// `last_opportunity - first_opportunity` exceeds `u32::MAX`.
    pub fn validate(&self) -> Result<(), Error> {
        if self.opportunity_boundaries.len() < 3 {
            return Err(INVALID_BGBB_BOUNDARIES_LEN);
        }
        for pair in self.opportunity_boundaries.windows(2) {
            if pair[0] >= pair[1] {
                return Err(INVALID_BGBB_BOUNDARIES_ORDER);
            }
        }
        let num_opportunities = self.opportunity_boundaries.len() - 1;
        if self.first_opportunity >= self.last_opportunity
            || self.last_opportunity >= num_opportunities
        {
            return Err(INVALID_BGBB_WINDOW);
        }
        u32::try_from(self.last_opportunity - self.first_opportunity)
            .map_err(|_| ORDER_COUNT_OVERFLOW)?;
        Ok(())
    }
}

/// Discrete-opportunity sufficient statistics for one customer, ready for [`crate::bgbb`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BgBbSummary {
    /// Customer identifier.
    pub customer_id: u64,
    /// Number of distinct post-acquisition opportunities containing a purchase (`0 <= x <= t_x`).
    pub x: u32,
    /// Index (`1..=n`) of the last post-acquisition opportunity with a purchase (`0` when `x == 0`).
    pub t_x: u32,
    /// Number of observed post-acquisition opportunities (`last_opportunity - acquisition_opportunity`).
    pub n: u32,
    /// Mean net spend per repeat purchase opportunity (`None` when `x == 0`).
    pub monetary_mean: Option<f64>,
}

impl BgBbSummary {
    /// Converts this summary into a validated [`crate::bgbb::History`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `n == 0` or any
    /// BG/BB invariant fails.
    pub fn to_bgbb_history(&self) -> Result<crate::bgbb::History, Error> {
        let history = crate::bgbb::History::new(self.n, self.t_x, self.x);
        history.validate()?;
        Ok(history)
    }

    /// Converts this summary into a [`crate::gamma_gamma::History`] when `x >= 1` and
    /// `monetary_mean` is positive and finite. Returns `None` otherwise.
    pub fn to_gamma_gamma_history(&self) -> Option<crate::gamma_gamma::History> {
        if self.x == 0 {
            return None;
        }
        let mean = self.monetary_mean?;
        if !mean.is_finite() || mean <= 0.0 {
            return None;
        }
        Some(crate::gamma_gamma::History::new(self.x, mean))
    }
}

/// Output of [`prepare_bgbb_summaries`], including prepared customer summaries and exclusion counters.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BgBbResult {
    /// Prepared BG/BB summaries, sorted ascending by `customer_id`.
    pub customers: Vec<BgBbSummary>,
    /// Input transactions outside `[boundaries[first_opportunity], boundaries[last_opportunity + 1])`.
    pub out_of_window_excluded: usize,
    /// Customers acquired in `last_opportunity` (`n == 0`) excluded under
    /// [`ZeroTenurePolicy::Exclude`].
    pub zero_opportunity_excluded: usize,
    /// Customers whose opportunity buckets all netted to cancellation under
    /// [`NegativeAmountPolicy::NetWithinBucket`].
    pub cancelled_customers_excluded: usize,
    /// Opportunity buckets dropped as net credit notes or cancellations under
    /// [`NegativeAmountPolicy::NetWithinBucket`].
    pub cancelled_opportunities_excluded: usize,
}

impl BgBbResult {
    /// Converts all summaries into [`crate::bgbb::History`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any summary fails
    /// validation (for example, `n == 0` kept under [`ZeroTenurePolicy::Keep`]).
    pub fn to_bgbb_histories(&self) -> Result<Vec<crate::bgbb::History>, Error> {
        self.customers
            .iter()
            .map(BgBbSummary::to_bgbb_history)
            .collect()
    }

    /// Collects [`crate::gamma_gamma::History`] values for all repeat buyers with positive
    /// `monetary_mean`.
    pub fn to_gamma_gamma_histories(&self) -> Vec<crate::gamma_gamma::History> {
        self.customers
            .iter()
            .filter_map(BgBbSummary::to_gamma_gamma_history)
            .collect()
    }
}

/// Converts a raw transaction log and discrete opportunity boundaries into BG/BB summaries
/// `(x, t_x, n, monetary_mean)`.
///
/// Multiple transactions by a customer within the same opportunity bucket count at most once as a
/// binary purchase event (with their amounts summed into that opportunity's spend). Every returned
/// summary with `n >= 1` satisfies `0 <= x <= t_x <= n` and `x == 0` if and only if `t_x == 0`.
///
/// Typed amounts are added as they are typed, so 0.40 less 0.10 is 0.30. Calculated amounts are added
/// [as stored](crate#numbers-as-stored). Round them to cents first: a purchase
/// and its return that differ in the last digit can leave a tiny purchase.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `config` is invalid,
/// any amount is non-finite, a negative amount is refused, or a zero-opportunity customer is
/// refused. Returns [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the opportunity
/// span exceeds `u32::MAX` or summed spend overflows.
pub fn prepare_bgbb_summaries(
    transactions: &[Transaction],
    config: &BgBbConfig,
) -> Result<BgBbResult, Error> {
    config.validate()?;
    validate_transactions(transactions, config.negative_amount_policy)?;

    let window_start_day = config.opportunity_boundaries[config.first_opportunity];
    let window_end_day = config.opportunity_boundaries[config.last_opportunity + 1];
    let active_bounds =
        &config.opportunity_boundaries[config.first_opportunity..=config.last_opportunity + 1];

    let mut in_window = Vec::with_capacity(transactions.len());
    let mut out_of_window_excluded: usize = 0;
    for &txn in transactions {
        if txn.day >= window_start_day && txn.day < window_end_day {
            in_window.push(txn);
        } else {
            out_of_window_excluded += 1;
        }
    }

    in_window.sort_by(|a, b| {
        a.customer_id
            .cmp(&b.customer_id)
            .then_with(|| a.day.cmp(&b.day))
    });

    let mut customers = Vec::new();
    let mut zero_opportunity_excluded: usize = 0;
    let mut cancelled_customers_excluded: usize = 0;
    let mut cancelled_opportunities_excluded: usize = 0;

    let mut i = 0;
    while i < in_window.len() {
        let cid = in_window[i].customer_id;
        let start = i;
        while i < in_window.len() && in_window[i].customer_id == cid {
            i += 1;
        }
        let slice = &in_window[start..i];
        let amounts: Vec<f64> = slice.iter().map(|t| t.amount).collect();

        // Group contiguous transactions that map to the same opportunity index.
        let mut valid_opps: Vec<(usize, f64)> = Vec::new();
        let mut first_end = 0;
        let mut idx = 0;
        while idx < slice.len() {
            let opp_rel = active_bounds.partition_point(|&b| b <= slice[idx].day) - 1;
            let opp_idx = config.first_opportunity + opp_rel;
            let opp_start = idx;
            while idx < slice.len() {
                let next_rel = active_bounds.partition_point(|&b| b <= slice[idx].day) - 1;
                if config.first_opportunity + next_rel != opp_idx {
                    break;
                }
                idx += 1;
            }
            let net = spend(&amounts[opp_start..idx], 1)?;
            let is_cancelled = config.negative_amount_policy
                == NegativeAmountPolicy::NetWithinBucket
                && nets_to_cancellation(net, &slice[opp_start..idx]);
            if is_cancelled {
                cancelled_opportunities_excluded += 1;
            } else {
                if valid_opps.is_empty() {
                    first_end = idx;
                }
                valid_opps.push((opp_idx, net));
            }
        }

        if valid_opps.is_empty() {
            cancelled_customers_excluded += 1;
            continue;
        }

        let acq_opp = valid_opps[0].0;
        let n = (config.last_opportunity - acq_opp) as u32;
        if n == 0 {
            match config.zero_opportunity_policy {
                ZeroTenurePolicy::Exclude => {
                    zero_opportunity_excluded += 1;
                    continue;
                }
                ZeroTenurePolicy::Refuse => return Err(ZERO_OPPORTUNITY_REFUSED),
                ZeroTenurePolicy::Keep => {}
            }
        }

        let x = (valid_opps.len() - 1) as u32;
        let t_x = if x == 0 {
            0
        } else {
            (valid_opps[valid_opps.len() - 1].0 - acq_opp) as u32
        };
        let monetary_mean = if x == 0 {
            None
        } else {
            let repeat: Vec<f64> = valid_opps[1..].iter().map(|&(_, net)| net).collect();
            let mean = spend(&repeat, x)?;
            let nothing = config.negative_amount_policy == NegativeAmountPolicy::KeepSigned
                && cancel_on_paper(&slice[first_end..])?;
            Some(if nothing { 0.0 } else { mean })
        };

        customers.push(BgBbSummary {
            customer_id: cid,
            x,
            t_x,
            n,
            monetary_mean,
        });
    }

    Ok(BgBbResult {
        customers,
        out_of_window_excluded,
        zero_opportunity_excluded,
        cancelled_customers_excluded,
        cancelled_opportunities_excluded,
    })
}

// ============================================================================
// Part 4: Subscription Cohort Survivor Table Builder for sBG
// ============================================================================

/// A contractual subscription record: the first day with service and, if it ended, the first day without.
///
/// `end_day == None` indicates a right-censored subscription that is still active as of the
/// observation cutoff. Any `end_day > Some(observation_end)` is likewise treated as right-censored
/// active as of `observation_end` to prevent look-ahead leakage in historical evaluations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Subscription {
    /// Day the subscription began (inclusive).
    pub start_day: i64,
    /// First day without service, or `None` if active (right-censored). If your system stores the last day with
    /// service, add one. For contracts of whole periods longer than a day both days give the same survivor table.
    pub end_day: Option<i64>,
}

impl Subscription {
    /// Constructs and validates a [`Subscription`].
    ///
    /// `end_day` is the first day without service. If your system stores the last day with service, add one. For
    /// contracts of whole periods longer than a day both days give the same survivor table, so that a mistake
    /// there costs nothing.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `end_day` is
    /// strictly earlier than `start_day`.
    pub fn new(start_day: i64, end_day: Option<i64>) -> Result<Self, Error> {
        let sub = Self { start_day, end_day };
        sub.validate()?;
        Ok(sub)
    }

    /// Constructs and validates a [`Subscription`] from Gregorian [`CivilDate`] values. `end` is the first day
    /// without service, as in [`Subscription::new`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if either date is
    /// invalid or `end` precedes `start`.
    pub fn from_dates(start: CivilDate, end: Option<CivilDate>) -> Result<Self, Error> {
        let start_day = start.checked_to_days_since_epoch()?;
        let end_day = match end {
            Some(d) => Some(d.checked_to_days_since_epoch()?),
            None => None,
        };
        Self::new(start_day, end_day)
    }

    /// Validates that `end_day`, when present, is on or after `start_day`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if an end day is given
    /// and lies before `start_day`.
    pub fn validate(&self) -> Result<(), Error> {
        if let Some(end) = self.end_day
            && end < self.start_day
        {
            return Err(INVALID_SUBSCRIPTION_RANGE);
        }
        Ok(())
    }
}

/// How [`prepare_sbg_cohort_matrix`] groups subscription start days into cohorts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CohortGrouping {
    /// Fixed-width day buckets anchored by Euclidean division (`start_day.div_euclid(window_days)`).
    FixedDays(i64),
    /// Proleptic Gregorian calendar month of `start_day`.
    CalendarMonth,
    /// Proleptic Gregorian calendar quarter (`Q1..=Q4`) of `start_day`.
    CalendarQuarter,
    /// Proleptic Gregorian calendar year of `start_day`.
    CalendarYear,
}

/// Prepared survivor table for one subscription cohort, in the format of [`crate::sbg::fit`] and
/// [`crate::sbg::fit_mean_polarization`]. Both need at least two renewal opportunities.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SbgCohort {
    /// Anchor start day of this cohort (the cohort window start in [`prepare_sbg_cohort_matrix`],
    /// or `earliest_start_day` in [`prepare_sbg_cohort`]).
    pub cohort_start_day: i64,
    /// Earliest subscription `start_day` among included cohort members.
    pub earliest_start_day: i64,
    /// Latest subscription `start_day` among included cohort members.
    pub latest_start_day: i64,
    /// Monotonically non-increasing survivor counts `[N_0, N_1, ..., N_T]` where `N_k` is the
    /// number of cohort subscribers who renewed at least `k` times. Every member is observed for at
    /// least `T` full periods as of `observation_end`.
    pub survivors: Vec<u64>,
    /// Number of input subscriptions excluded because `start_day > observation_end`.
    pub post_observation_excluded: usize,
}

impl SbgCohort {
    /// Initial cohort size `N_0` (`0` if `survivors` is empty).
    pub fn cohort_size(&self) -> u64 {
        self.survivors.first().copied().unwrap_or(0)
    }

    /// Number of observed renewal periods `T` (`survivors.len() - 1`, or 0 for an empty table).
    pub fn observed_periods(&self) -> usize {
        self.survivors.len().saturating_sub(1)
    }

    /// Cumulative survival proportions `[N_0 / N_0, N_1 / N_0, ..., N_T / N_0]`.
    ///
    /// Returns an empty vector if `survivors` is empty, or all `0.0` if `N_0 == 0`. If `survivors`
    /// was constructed manually with non-monotone counts, each step is clamped to the running
    /// minimum so every returned proportion remains non-increasing within `[0.0, 1.0]`.
    pub fn survival_rates(&self) -> Vec<f64> {
        let Some(&n0) = self.survivors.first() else {
            return Vec::new();
        };
        if n0 == 0 {
            return vec![0.0; self.survivors.len()];
        }
        let n0_f = n0 as f64;
        let mut prev = n0;
        self.survivors
            .iter()
            .map(|&n| {
                prev = prev.min(n);
                (prev as f64) / n0_f
            })
            .collect()
    }

    /// Period-by-period retention rates `[N_1 / N_0, N_2 / N_1, ..., N_T / N_{T-1}]`, with `None`
    /// where `N_{k-1} == 0`.
    ///
    /// If `survivors` was constructed manually with `N_k > N_{k-1}`, `N_k` is clamped to `N_{k-1}`
    /// so every returned rate remains within `[0.0, 1.0]`.
    pub fn retention_rates(&self) -> Vec<Option<f64>> {
        self.survivors
            .windows(2)
            .map(|w| {
                if w[0] == 0 {
                    None
                } else {
                    Some((w[1].min(w[0]) as f64) / (w[0] as f64))
                }
            })
            .collect()
    }

    /// Fits the shifted Beta-Geometric model via [`crate::sbg::fit`].
    ///
    /// # Errors
    ///
    /// Propagates any error from [`crate::sbg::fit`] (for example, if fewer than 3 survivor
    /// counts `[N_0, N_1, N_2]` are present).
    pub fn fit(&self) -> Result<crate::sbg::Fit, Error> {
        crate::sbg::fit(&self.survivors)
    }

    /// Fits the mean-polarization shifted Beta-Geometric model via
    /// [`crate::sbg::fit_mean_polarization`].
    ///
    /// # Errors
    ///
    /// Propagates any error from [`crate::sbg::fit_mean_polarization`].
    pub fn fit_mean_polarization(&self) -> Result<crate::sbg::MeanPolarizationFit, Error> {
        crate::sbg::fit_mean_polarization(&self.survivors)
    }
}

/// Multi-cohort survivor matrix returned by [`prepare_sbg_cohort_matrix`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SbgCohortMatrix {
    /// Cohorts sorted chronologically ascending by `cohort_start_day`.
    pub cohorts: Vec<SbgCohort>,
    /// Input subscriptions excluded because `start_day > observation_end`.
    pub post_observation_excluded: usize,
}

/// The number of renewal days up to `duration_days` after the start, and whether the last of them is that day.
///
/// The day counts as a renewal day when the rounded quotient is a whole number, or when the last digit with which
/// `period_days` is stored explains the distance. Thus 21 days are 30 periods of 0.7 days and 33 days are 30 of 1.1,
/// though `binary64` gives 30.000000000000004 and 29.999999999999996.
fn renewal_days(duration_days: i128, period_days: f64) -> (f64, bool) {
    let days = duration_days as f64;
    let ratio = days / period_days;
    let nearest = ratio.round();
    let on_paper = nearest >= 1.0
        && (nearest.mul_add(-period_days, days)).abs() <= nearest * storage_rounding(period_days);
    if nearest == ratio || on_paper {
        (nearest, true)
    } else {
        (ratio.floor(), false)
    }
}

/// How often a member renewed whose first day without service comes `duration_days` after the start, at most `cap`.
///
/// Renewal `k` counts when service went on after its day, `duration_days > k * period_days`. An end that is on a
/// renewal day on paper is no renewal.
fn renewals_capped(duration_days: i128, period_days: f64, cap: usize) -> usize {
    if duration_days <= 0 {
        return 0;
    }
    if period_days.fract() == 0.0 && period_days <= EXACT_INT_F64_LIMIT {
        let renewals = (duration_days - 1) / period_days as i128;
        return usize::try_from(renewals).map_or(cap, |r| r.min(cap));
    }
    let (count, is_last_day) = renewal_days(duration_days, period_days);
    // An infinite quotient saturates and meets the cap.
    (count - f64::from(u8::from(is_last_day))).min(cap as f64) as usize
}

/// Number of completed renewal periods for a nonnegative day duration.
///
/// A whole-number period of at most `2^53` days is divided in exact integer arithmetic. Otherwise the count follows
/// [`renewal_days`], so that a period given as `365.0 / 12.0`, stored slightly above 365/12, completes twelve times in
/// 365 days. A duration above `2^53` days is rounded to binary64 before the division, and the count can then be one
/// period too low or too high.
fn completed_periods_checked(duration_days: i128, period_days: f64) -> Result<usize, Error> {
    if duration_days <= 0 {
        return Ok(0);
    }
    if period_days.fract() == 0.0 && period_days <= EXACT_INT_F64_LIMIT {
        let p = period_days as i128;
        let q = duration_days / p;
        if q > MAX_COHORT_PERIODS as i128 {
            return Err(COHORT_PERIODS_EXCEED_LIMIT);
        }
        return Ok(q as usize);
    }
    if !((duration_days as f64) / period_days).is_finite() {
        return Err(DURATION_OVERFLOW);
    }
    let (count, _) = renewal_days(duration_days, period_days);
    if count > MAX_COHORT_PERIODS as f64 {
        return Err(COHORT_PERIODS_EXCEED_LIMIT);
    }
    Ok(count as usize)
}

fn build_sbg_cohort_from_active(
    active_subs: &[Subscription],
    cohort_start_day_override: Option<i64>,
    observation_end: i64,
    period_days: f64,
    post_observation_excluded: usize,
) -> Result<SbgCohort, Error> {
    if active_subs.is_empty() {
        return Err(EMPTY_COHORT);
    }
    let mut earliest_start = active_subs[0].start_day;
    let mut latest_start = active_subs[0].start_day;
    for sub in active_subs {
        if sub.start_day < earliest_start {
            earliest_start = sub.start_day;
        }
        if sub.start_day > latest_start {
            latest_start = sub.start_day;
        }
    }

    // All members in the cohort must be observed for the full T_common periods to avoid
    // right-censoring bias.
    let min_obs_duration = (observation_end as i128) - (latest_start as i128);
    let t_common = completed_periods_checked(min_obs_duration, period_days)?;

    // Count how many subscriptions renewed at least `k` times using a difference array.
    // `exits_at[k]` stores the count of subscriptions whose last survived period is `k` (so they
    // drop out before period `k + 1`).
    let mut exits_after = vec![0u64; t_common + 1];
    for sub in active_subs {
        let survived_k = match sub.end_day {
            Some(end) if end <= observation_end => {
                let dur = (end as i128) - (sub.start_day as i128);
                renewals_capped(dur, period_days, t_common)
            }
            // Active or ended after observation_end: right-censored alive across all T_common.
            _ => t_common,
        };
        exits_after[survived_k] += 1;
    }

    let mut survivors = vec![0u64; t_common + 1];
    let mut running: u64 = 0;
    for k in (0..=t_common).rev() {
        running += exits_after[k];
        survivors[k] = running;
    }

    Ok(SbgCohort {
        cohort_start_day: cohort_start_day_override.unwrap_or(earliest_start),
        earliest_start_day: earliest_start,
        latest_start_day: latest_start,
        survivors,
        post_observation_excluded,
    })
}

/// Converts subscription records into an exact monotonically non-increasing cohort survivor table
/// `[N_0, N_1, ..., N_T]` in the format of [`crate::sbg::fit`] and
/// [`crate::sbg::fit_mean_polarization`].
///
/// Subscriptions with `start_day > observation_end` are excluded and counted in
/// `post_observation_excluded`. Subscriptions with `end_day == None` or `end_day > Some(observation_end)`
/// are treated as right-censored active as of `observation_end`. The horizon `T` is the largest
/// integer number of full `period_days` intervals observed for every included member
/// (`floor((observation_end - max(start_day)) / period_days)`), preventing right-censoring bias.
/// A whole-number `period_days` of at most `2^53` days is divided in exact integer arithmetic.
/// Otherwise a period that ends on the observation day on paper is complete, whichever way the
/// quotient is rounded: `365.0 / 12.0` completes twelve times in 365 days, and 1.1 thirty times in 33.
///
/// Every included member counts in `N_0`. For `k` of 1 or more, a member counts in `N_k` when service went on after the
/// `k`-th renewal day, `end_day > start_day + k * period_days`,
/// where `end_day` is the [first day without service](Subscription::end_day). A contract of 30 days that starts on day
/// 0 and is not renewed ends on day 30 and is in `N_0` only. An end that is on a renewal day on paper counts as
/// on it.
///
/// Calendar months do not fit an average month: a contract for January lasts 31 days, more than `365.0 / 12.0`, and
/// would count as renewed. For contracts by the calendar month, count the renewals yourself and pass the table to
/// [`crate::sbg::fit`].
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `period_days` is
/// non-finite or non-positive, any subscription has `end_day < start_day`, or no subscription
/// starts on or before `observation_end`. Returns
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if the observed period count exceeds
/// [`MAX_COHORT_PERIODS`], or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on
/// floating-point duration overflow.
pub fn prepare_sbg_cohort(
    subscriptions: &[Subscription],
    observation_end: i64,
    period_days: f64,
) -> Result<SbgCohort, Error> {
    validate_period_days(period_days)?;
    let mut active = Vec::with_capacity(subscriptions.len());
    let mut post_observation_excluded: usize = 0;
    for &sub in subscriptions {
        sub.validate()?;
        if sub.start_day <= observation_end {
            active.push(sub);
        } else {
            post_observation_excluded += 1;
        }
    }
    build_sbg_cohort_from_active(
        &active,
        None,
        observation_end,
        period_days,
        post_observation_excluded,
    )
}

fn cohort_anchor_day(start_day: i64, grouping: CohortGrouping) -> Result<i64, Error> {
    match grouping {
        CohortGrouping::FixedDays(window_days) => {
            if window_days < 1 {
                return Err(INVALID_COHORT_WINDOW);
            }
            let bucket = start_day.div_euclid(window_days);
            bucket.checked_mul(window_days).ok_or(COHORT_START_OVERFLOW)
        }
        CohortGrouping::CalendarMonth => {
            let d = CivilDate::from_days_since_epoch(start_day)?;
            Ok(CivilDate::new(d.year, d.month, 1)?.to_days_since_epoch())
        }
        CohortGrouping::CalendarQuarter => {
            let d = CivilDate::from_days_since_epoch(start_day)?;
            let start_month = ((d.month - 1) / 3) * 3 + 1;
            Ok(CivilDate::new(d.year, start_month, 1)?.to_days_since_epoch())
        }
        CohortGrouping::CalendarYear => {
            let d = CivilDate::from_days_since_epoch(start_day)?;
            Ok(CivilDate::new(d.year, 1, 1)?.to_days_since_epoch())
        }
    }
}

/// Groups subscriptions by start window ([`CohortGrouping`]) and builds one exact survivor vector
/// for each.
///
/// Each cohort's survivor vector `[N_0, ..., N_{T_c}]` is constructed with the exact same rule as
/// [`prepare_sbg_cohort`], sorted chronologically ascending by `cohort_start_day`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `period_days` is
/// invalid, `CohortGrouping::FixedDays(w)` has `w < 1`, or any subscription has
/// `end_day < start_day`. Returns [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if
/// cohort anchor days overflow or fall outside [`CivilDate`] range, or
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if any cohort exceeds
/// [`MAX_COHORT_PERIODS`].
pub fn prepare_sbg_cohort_matrix(
    subscriptions: &[Subscription],
    observation_end: i64,
    period_days: f64,
    grouping: CohortGrouping,
) -> Result<SbgCohortMatrix, Error> {
    validate_period_days(period_days)?;
    if let CohortGrouping::FixedDays(w) = grouping
        && w < 1
    {
        return Err(INVALID_COHORT_WINDOW);
    }

    let mut groups: BTreeMap<i64, Vec<Subscription>> = BTreeMap::new();
    let mut post_observation_excluded: usize = 0;

    for &sub in subscriptions {
        sub.validate()?;
        if sub.start_day > observation_end {
            post_observation_excluded += 1;
            continue;
        }
        let anchor = cohort_anchor_day(sub.start_day, grouping)?;
        groups.entry(anchor).or_default().push(sub);
    }

    let mut cohorts = Vec::with_capacity(groups.len());
    for (anchor, subs) in groups {
        cohorts.push(build_sbg_cohort_from_active(
            &subs,
            Some(anchor),
            observation_end,
            period_days,
            0,
        )?);
    }

    Ok(SbgCohortMatrix {
        cohorts,
        post_observation_excluded,
    })
}

// ============================================================================
// Part 5: RFM Raw Metric Builder
// ============================================================================

/// How per-customer monetary value is aggregated in [`prepare_rfm_inputs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RfmMonetaryAggregation {
    /// Total net spend across the customer's transactions in the RFM window.
    Sum,
    /// Average spend per post-aggregation order (`total_spend / frequency`).
    Mean,
}

/// Configuration for [`prepare_rfm_inputs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RfmConfig {
    /// Inclusive reference day as of which recency (`as_of_day - last_purchase_day`) is computed.
    /// Transactions with `day > as_of_day` are excluded.
    pub as_of_day: i64,
    /// Optional inclusive start day of the RFM lookback window (`day < window_start` excluded).
    pub window_start: Option<i64>,
    /// Bucket width in days for collapsing repeat orders (`1` = same-day deduplication,
    /// `0` = raw event level). The order of the rows has no part in the answer, also with `0`.
    pub aggregation_window_days: i64,
    /// Policy for negative transaction amounts (refunds and credit notes).
    pub negative_amount_policy: NegativeAmountPolicy,
    /// Monetary metric aggregation mode ([`RfmMonetaryAggregation::Sum`] by default).
    pub monetary_aggregation: RfmMonetaryAggregation,
}

impl RfmConfig {
    /// Constructs an [`RfmConfig`] with default settings (`window_start = None`,
    /// `aggregation_window_days = 1`, `NegativeAmountPolicy::Refuse`,
    /// `RfmMonetaryAggregation::Sum`).
    pub const fn new(as_of_day: i64) -> Self {
        Self {
            as_of_day,
            window_start: None,
            aggregation_window_days: 1,
            negative_amount_policy: NegativeAmountPolicy::Refuse,
            monetary_aggregation: RfmMonetaryAggregation::Sum,
        }
    }

    /// Constructs an [`RfmConfig`] anchored at a Gregorian [`CivilDate`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `as_of_date` is not
    /// a valid Gregorian date.
    pub fn from_date(as_of_date: CivilDate) -> Result<Self, Error> {
        Ok(Self::new(as_of_date.checked_to_days_since_epoch()?))
    }

    /// Sets the inclusive lookback start day (`day < window_start` excluded).
    pub const fn with_window_start(mut self, window_start: i64) -> Self {
        self.window_start = Some(window_start);
        self
    }

    /// Validates `window_start` as a Gregorian [`CivilDate`] and sets the lookback start day.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `window_start` is
    /// invalid.
    pub fn with_window_start_date(mut self, window_start: CivilDate) -> Result<Self, Error> {
        self.window_start = Some(window_start.checked_to_days_since_epoch()?);
        Ok(self)
    }

    /// Sets `aggregation_window_days`.
    pub const fn with_aggregation_window_days(mut self, aggregation_window_days: i64) -> Self {
        self.aggregation_window_days = aggregation_window_days;
        self
    }

    /// Sets `negative_amount_policy`.
    pub const fn with_negative_amount_policy(
        mut self,
        negative_amount_policy: NegativeAmountPolicy,
    ) -> Self {
        self.negative_amount_policy = negative_amount_policy;
        self
    }

    /// Sets `monetary_aggregation`.
    pub const fn with_monetary_aggregation(
        mut self,
        monetary_aggregation: RfmMonetaryAggregation,
    ) -> Self {
        self.monetary_aggregation = monetary_aggregation;
        self
    }

    /// Validates configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `aggregation_window_days < 0` or `window_start > Some(as_of_day)`.
    pub fn validate(&self) -> Result<(), Error> {
        if self.aggregation_window_days < 0 {
            return Err(INVALID_AGGREGATION_WINDOW);
        }
        if let Some(start) = self.window_start
            && start > self.as_of_day
        {
            return Err(INVALID_RFM_WINDOW);
        }
        Ok(())
    }
}

/// Prepared raw RFM metrics for one customer, ready for [`crate::rfm::scores`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CustomerRfmInput {
    /// Customer identifier.
    pub customer_id: u64,
    /// Days elapsed since the customer's most recent valid order (`as_of_day - last_day >= 0`).
    /// Lower is better (band 1 in [`crate::rfm::scores`]).
    pub recency_days: f64,
    /// Number of post-aggregation orders within the RFM window (`frequency >= 1`).
    pub frequency: u32,
    /// Customer monetary value (total spend under `Sum`, or average spend per order under `Mean`).
    pub monetary: f64,
}

/// Output of [`prepare_rfm_inputs`], including per-customer RFM metrics and exclusion counters.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RfmInputs {
    /// Per-customer RFM metrics, sorted ascending by `customer_id`.
    pub customers: Vec<CustomerRfmInput>,
    /// Input transactions outside `[window_start, as_of_day]` that were excluded.
    pub out_of_window_excluded: usize,
    /// Customers whose in-window buckets all netted to cancellation under
    /// [`NegativeAmountPolicy::NetWithinBucket`].
    pub cancelled_customers_excluded: usize,
    /// In-window aggregation buckets dropped as net credit notes or cancellations under
    /// [`NegativeAmountPolicy::NetWithinBucket`].
    pub cancelled_buckets_excluded: usize,
}

impl RfmInputs {
    /// Extracts parallel `(recency_days, frequency, monetary)` slices formatted for
    /// [`crate::rfm::scores`].
    pub fn to_columns(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut r = Vec::with_capacity(self.customers.len());
        let mut f = Vec::with_capacity(self.customers.len());
        let mut m = Vec::with_capacity(self.customers.len());
        for c in &self.customers {
            r.push(c.recency_days);
            f.push(f64::from(c.frequency));
            m.push(c.monetary);
        }
        (r, f, m)
    }

    /// Computes RFM quantile scores directly via [`crate::rfm::scores`], preserving the ascending
    /// `customer_id` row order of `self.customers`.
    ///
    /// Values are ranked [as stored](crate#numbers-as-stored). Round calculated amounts to cents before they
    /// are prepared.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`crate::rfm::scores`] (for example, `groups == 0`).
    pub fn score(
        &self,
        groups: u8,
        scoring: crate::rfm::Scoring,
    ) -> Result<Vec<crate::rfm::RfmScore>, Error> {
        let (r, f, m) = self.to_columns();
        crate::rfm::scores(&r, &f, &m, groups, scoring)
    }
}

/// Converts a raw transaction log into per-customer `(customer_id, recency_days, frequency,
/// monetary)` inputs ready for [`crate::rfm::scores`].
///
/// `recency_days` is measured as `as_of_day - last_purchase_day` (where `last_purchase_day` is
/// the latest transaction day in the customer's final non-cancelled bucket), so smaller values
/// indicate more recent activity and receive better recency ranks in [`crate::rfm::scores`].
///
/// Typed amounts are added as they are typed, so 0.40 less 0.10 is 0.30. Calculated amounts are added
/// [as stored](crate#numbers-as-stored). Round them to cents first: a purchase
/// and its return that differ in the last digit can leave a tiny purchase.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `config` is invalid,
/// any amount is non-finite, or a negative amount is encountered under
/// [`NegativeAmountPolicy::Refuse`]. Returns
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if order counts or summed spend
/// overflow.
pub fn prepare_rfm_inputs(
    transactions: &[Transaction],
    config: &RfmConfig,
) -> Result<RfmInputs, Error> {
    config.validate()?;
    validate_transactions(transactions, config.negative_amount_policy)?;

    let mut in_window = Vec::with_capacity(transactions.len());
    let mut out_of_window_excluded: usize = 0;
    for &txn in transactions {
        let after_start = config.window_start.is_none_or(|start| txn.day >= start);
        if after_start && txn.day <= config.as_of_day {
            in_window.push(txn);
        } else {
            out_of_window_excluded += 1;
        }
    }

    in_window.sort_by(|a, b| {
        a.customer_id
            .cmp(&b.customer_id)
            .then_with(|| a.day.cmp(&b.day))
    });

    let mut customers = Vec::new();
    let mut cancelled_customers_excluded: usize = 0;
    let mut cancelled_buckets_excluded: usize = 0;

    let mut i = 0;
    while i < in_window.len() {
        let cid = in_window[i].customer_id;
        let start = i;
        while i < in_window.len() && in_window[i].customer_id == cid {
            i += 1;
        }
        let agg = aggregate_customer_window(
            &in_window[start..i],
            config.aggregation_window_days,
            config.negative_amount_policy,
        )?;
        cancelled_buckets_excluded += agg.cancelled_buckets;
        if agg.valid_buckets.is_empty() {
            cancelled_customers_excluded += 1;
            continue;
        }

        let frequency = u32::try_from(agg.valid_buckets.len()).map_err(|_| ORDER_COUNT_OVERFLOW)?;
        let last_day = agg.valid_buckets[agg.valid_buckets.len() - 1].max_day;
        let recency_days = ((config.as_of_day as i128) - (last_day as i128)) as f64;
        let monetary = match config.monetary_aggregation {
            RfmMonetaryAggregation::Sum => agg.total_spend,
            RfmMonetaryAggregation::Mean => {
                let amounts: Vec<f64> = in_window[start..i].iter().map(|t| t.amount).collect();
                spend(&amounts, frequency)?
            }
        };

        customers.push(CustomerRfmInput {
            customer_id: cid,
            recency_days,
            frequency,
            monetary,
        });
    }

    Ok(RfmInputs {
        customers,
        out_of_window_excluded,
        cancelled_customers_excluded,
        cancelled_buckets_excluded,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn leap_year_and_hinnant_round_trip() {
        assert!(!CivilDate::is_leap_year(1900));
        assert!(CivilDate::is_leap_year(2000));
        assert!(CivilDate::is_leap_year(2024));
        assert!(!CivilDate::is_leap_year(2023));
        assert!(!CivilDate::is_leap_year(2100));
        assert!(CivilDate::is_leap_year(0)); // 1 BCE in astronomical numbering

        assert_eq!(
            CivilDate::new(1900, 2, 29).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert!(CivilDate::new(2000, 2, 29).is_ok());
        assert!(CivilDate::new(2024, 2, 29).is_ok());
        assert_eq!(
            CivilDate::new(2023, 2, 29).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        // Epoch anchor.
        let epoch = CivilDate::new(1970, 1, 1).unwrap();
        assert_eq!(epoch.to_days_since_epoch(), 0);
        assert_eq!(CivilDate::from_days_since_epoch(0).unwrap(), epoch);

        // Exhaustive day-by-day round-trip over a full 400-year Gregorian cycle (146,097 days).
        let start = CivilDate::new(1800, 1, 1).unwrap().to_days_since_epoch();
        for offset in 0..146_097_i64 {
            let day = start + offset;
            let date = CivilDate::from_days_since_epoch(day).unwrap();
            date.validate().unwrap();
            assert_eq!(date.to_days_since_epoch(), day);
            if offset > 0 {
                let prev = CivilDate::from_days_since_epoch(day - 1).unwrap();
                assert_eq!(days_between(prev, date), 1);
            }
        }

        // Extremes of i32 year range.
        let min_d = CivilDate::from_days_since_epoch(MIN_EPOCH_DAY).unwrap();
        assert_eq!(min_d, CivilDate::new(i32::MIN, 1, 1).unwrap());
        let max_d = CivilDate::from_days_since_epoch(MAX_EPOCH_DAY).unwrap();
        assert_eq!(max_d, CivilDate::new(i32::MAX, 12, 31).unwrap());
        assert_eq!(
            CivilDate::from_days_since_epoch(MIN_EPOCH_DAY - 1)
                .unwrap_err()
                .kind(),
            ErrorKind::OutOfRange
        );
        assert_eq!(
            CivilDate::from_days_since_epoch(MAX_EPOCH_DAY + 1)
                .unwrap_err()
                .kind(),
            ErrorKind::OutOfRange
        );
    }

    #[test]
    fn unix_timestamp_floor_division() {
        assert_eq!(unix_seconds_to_epoch_day(0), 0);
        assert_eq!(unix_seconds_to_epoch_day(86_399), 0);
        assert_eq!(unix_seconds_to_epoch_day(86_400), 1);
        assert_eq!(unix_seconds_to_epoch_day(-1), -1);
        assert_eq!(unix_seconds_to_epoch_day(-86_400), -1);
        assert_eq!(unix_seconds_to_epoch_day(-86_401), -2);
        assert_eq!(unix_millis_to_epoch_day(-1), -1);
        assert_eq!(unix_millis_to_epoch_day(-86_400_000), -1);
        assert_eq!(unix_millis_to_epoch_day(-86_400_001), -2);
        assert_eq!(unix_seconds_f64_to_epoch_day(-0.5).unwrap(), -1);
        assert_eq!(epoch_day_to_unix_seconds(1).unwrap(), 86_400);
        assert_eq!(
            epoch_day_to_unix_seconds(i64::MAX).unwrap_err().kind(),
            ErrorKind::OutOfRange
        );
    }

    #[test]
    fn same_day_dedup_prevents_fake_repeat() {
        let txns = [
            Transaction::new(10, 100, 15.0),
            Transaction::new(10, 100, 25.0),
            Transaction::new(10, 100, 10.0),
        ];
        let cfg = CbsConfig::new(128, TimeUnit::Weeks).unwrap();
        let res = prepare_cbs(&txns, &cfg).unwrap();
        assert_eq!(res.customers.len(), 1);
        let c = res.customers[0];
        assert_eq!(c.total_orders, 1);
        assert_eq!(c.x, 0);
        assert_eq!(c.t_x, 0.0);
        assert_eq!(c.t_cal, 4.0);
        assert_eq!(c.initial_spend, 50.0);
        assert_eq!(c.total_spend, 50.0);
        assert_eq!(c.monetary_mean, None);
    }
}

#[cfg(kani)]
mod timestamp_proofs {
    use super::*;

    #[kani::proof]
    fn midnight_fits_exactly_when_representable() {
        let day: i64 = kani::any();
        let seconds = i128::from(day) * 86_400;
        match epoch_day_to_unix_seconds(day) {
            Ok(value) => {
                assert_eq!(i128::from(value), seconds);
            }
            Err(_) => {
                assert!(seconds < i128::from(i64::MIN) || seconds > i128::from(i64::MAX));
            }
        }
    }
}

#[cfg(test)]
mod random_days_tests {
    use super::*;

    /// Every way to write `total` as `m` whole numbers.
    fn ways(total: u64, m: usize) -> Vec<Vec<u64>> {
        if m == 1 {
            return vec![vec![total]];
        }
        (1..=total - m as u64 + 1)
            .flat_map(|first| {
                ways(total - first, m - 1).into_iter().map(move |mut rest| {
                    rest.push(first);
                    rest
                })
            })
            .collect()
    }

    /// Few purchases or few empty places are drawn, whichever are fewer. Every way must be as likely as any other.
    #[test]
    fn draws_reach_every_way_equally_often() {
        for (total, m) in [
            (2, 2),
            (3, 2),
            (9, 2),
            (9, 4),
            (8, 5),
            (9, 7),
            (6, 6),
            (7, 6),
        ] {
            let expected = ways(total, m).len();
            let mut counts = BTreeMap::new();
            let (mut rng, mut marks) = (SplitMix64::new(3), Vec::new());
            let draws = 2_000 * expected;
            for _ in 0..draws {
                let mut way = Vec::new();
                draw_waits(&mut rng, total, m as u64, &mut marks, |w| {
                    if w > 1 {
                        way.push(w);
                    }
                });
                *counts.entry(way).or_insert(0_usize) += 1;
            }
            // Ways that differ only in where the ones stand look the same here.
            let mut merged = BTreeMap::new();
            for way in ways(total, m) {
                let key: Vec<u64> = way.into_iter().rev().filter(|&w| w > 1).collect();
                *merged.entry(key).or_insert(0_usize) += 1;
            }
            assert_eq!(counts.len(), merged.len(), "{total} {m}");
            for (way, same) in merged {
                let mean = 2_000.0 * same as f64;
                let off = (counts[&way] as f64 - mean).abs() / mean.sqrt();
                assert!(off < 5.0, "{total} {m} {way:?}: {off}");
            }
        }
    }
}
