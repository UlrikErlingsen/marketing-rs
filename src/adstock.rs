//! Geometric carryover (adstock) of a supplied nonnegative input series, and its half-life.
//!
//! [`geometric_adstock`] returns `A[t] = x[t] + r * A[t-1]` for the periods `t = 0, 1, ...` of an
//! input series `x`, with `A[-1] = 0` and retention `r`. [`adstock_rows`] does the same for several
//! rows of equal length, each with its own retention. [`adstock_half_life`] returns the number of
//! periods `h` with `r^h = 1/2`, and 0 for a retention of 0. The caller supplies the retention. This
//! module estimates nothing, and it computes no sales response, uncertainty or attribution. Results
//! have the unit of the input.
//!
//! # Source and conventions
//!
//! Source: D. G. Clarke (1976), "Econometric measurement of the duration of advertising effect on
//! sales", *Journal of Marketing Research* 13(4), 345-357. <https://doi.org/10.1177/002224377601300404>.
//!
//! Each statement below says whether it is stated by Clarke (1976), derived here, or a convention of
//! this crate.
//!
//! - Stated by Clarke, equation (1), page 346: sales at time `t` are an intercept plus current and
//!   lagged advertising, weighted by free coefficients `b_j` for the lags `j = 0` to `n`, plus a
//!   disturbance.
//! - Stated by Clarke, pages 346 to 347: the geometric lag. With an unbounded number of lags and
//!   `0 <= lambda < 1`, each coefficient is `lambda` times the one before, so `b_j = lambda^j * b_0`.
//!   Equation (3), page 347, is the transformed form with lagged sales on the right-hand side.
//! - Derived here: `A[t] = sum over k = 0..t of r^k * x[t-k]` is the advertising sum of equation (1),
//!   without the intercept and the disturbance and with unbounded `n`, with `b_j = r^j`, so
//!   `b_0 = 1`, and no input before the first period. Taking the term `k = 0` out of the sum leaves
//!   `r * A[t-1]`, so `A[t] = x[t] + r * A[t-1]` with `A[-1] = 0`. Clarke states no such recurrence.
//! - Conventions of this crate: the weight at lag 0 is 1, the history before the first period is
//!   zero, and no factor normalises the weights. The retention may be any number from 0 through 1.
//!   At 0 the carryover returns the input, and at 1 it returns the running sum. On page 347 Clarke's
//!   range for `lambda` excludes 1; his restatement of the condition on page 351 prints
//!   `0 < lambda <= 1`. Periods must be complete and of equal length, and a zero input is an observed
//!   zero, not a missing value.
//! - Derived here: for `r` above 0 the half-life `h` solves `r^h = 1/2`, so `h = ln(1/2) / ln(r)`.
//!   An input's weight at age `h`, relative to its weight at age 0, is `r^h = 1/2`.
//! - Stated by Clarke, pages 346 and 348: a duration interval is the number of periods in which a
//!   share `p` of the cumulative effect of one advertising input has occurred, the share being the
//!   sum of the weights so far over the sum of all weights. Equation (5) on page 348 is for a model
//!   with one more lagged advertising term. The text below it gives the pure geometric case as
//!   `log(1 - p) / log(lambda)`. Clarke uses the value without rounding it to a whole number.
//! - Derived here: for `r` above 0 the half-life equals Clarke's duration interval at `p = 1/2`.
//!   Counting the input's own period as the first, the weights of the first `n` periods sum to `(1 -
//!   r^n) / (1 - r)` and all weights to `1 / (1 - r)`, so the cumulative share is `1 - r^n`, which is
//!   1/2 at `n = h`. Clarke's pure geometric expression gives this share when the input's own period
//!   is counted as the first, which is the count used here; the steps printed on page 348 do not all
//!   use the same count. The half-life therefore has two readings: the age at which an input's weight
//!   has halved (derived here), and Clarke's number of periods in which half of the input's
//!   cumulative effect has occurred.
//! - Conventions of this crate: the half-life is 0 at retention 0, and retention 1 is refused.
//! - Stated by Clarke, page 346 (the data interval), Table 2 on page 351, and pages 351, 353 and 355
//!   to 356: a retention estimated from data belongs to the length of the data interval. In his
//!   survey the durations implied by annual data were many times longer than those implied by
//!   monthly data, and he advises against annual data. Clarke states no formula that converts a
//!   retention from one interval length to another, and this module has none.
//!
//! Symbols: Clarke's `lambda` is `retention` here. Clarke's lag-0 weight is a coefficient `b_0`
//! estimated from sales; here it is 1. In Clarke's transformed form the lag acts on lagged sales;
//! here it acts on a stock of the input. Clarke's lag index starts at 0. His pure geometric duration
//! expression holds when the input's period is counted as period 1, the count used here.
//!
//! # Arithmetic
//!
//! The statements in this section describe this crate's code, and the bounds in it are derived here.
//!
//! Each period computes `carry = fl(r * A[t-1])` and then `A[t] = fl(x[t] + carry)`, where `fl`
//! rounds to the nearest binary64 number, ties to even. These are two separately rounded operations,
//! with no fused multiply-add. The returned series is exactly this two-step recurrence, value for
//! value. The inputs enter it as given, with no scaling or conversion, so these two operations are
//! the only roundings between the inputs and a returned value.
//!
//! A product never overflows, because `r <= 1` and the carried value is finite. A sum that rounds
//! beyond the largest finite number is refused, and a refusal returns no partial values. Every input
//! is checked before any arithmetic, so an invalid input is reported even when an earlier period or
//! row would overflow.
//!
//! Gradual underflow is kept. A product below 2^-1022, the smallest normal number, rounds to the
//! nearest subnormal number or to zero, and the result is returned. A later input still adds to the
//! carry that remains. With retention above one half, a positive carry never reaches zero. Write the
//! carry as `k * 2^-1074` with no new input: the exact product `r * k * 2^-1074` lies `(1 - r) * k`
//! units of 2^-1074 below it, so it rounds back to `k * 2^-1074` once `(1 - r) * k < 1/2`. At `k = 1`
//! that holds for every `r > 1/2`. At retention 0.8 it holds for `k = 1` and `k = 2`, so in a series
//! that falls silent a carry of two units or more decays to `2 * 2^-1074` and stays there until new
//! input arrives, and a carry of exactly one unit, `2^-1074`, stays at one unit. Either value is
//! still the correctly rounded two-step recurrence, within the bound below.
//!
//! Error against the exact recurrence. Let `u = 2^-53`, and let `B[n]` be the `n`-th returned value
//! (`n` counts from 1) and `A[n]` the exact value of the recurrence on the same inputs. A product
//! whose exact value is at least 2^-1022 has a relative error of at most `u`. A product whose exact
//! value is below 2^-1022 has an absolute error of at most 2^-1075, half the spacing of subnormal
//! numbers; its relative error can be as large as 1. A sum has a relative error of at most `u`, and a sum
//! below 2^-1022 is exact, because both terms are multiples of 2^-1074. Every term is nonnegative and
//! `r <= 1`, so by induction on `n`
//! `|B[n] - A[n]| <= ((1 + u)^(2n) - 1) * A[n] + k * (1 + u)^(2n) * 2^-1075`,
//! where `k <= n` is the number of the first `n` periods whose exact product `r * B` is positive and
//! below 2^-1022. In the induction step the product and the sum together multiply the upper bound
//! by at most `(1 + u)^2` and add at most `(1 + u) * 2^-1075` for each such product. On the lower
//! side they multiply by at least `(1 - u)^2` and subtract no more, and
//! `1 - (1 - u)^(2n) <= (1 + u)^(2n) - 1`. The module does not return the exact recurrence rounded
//! once.
//! The answer key in the crate's repository checks every returned value of its series against this
//! bound in exact rational arithmetic.
//!
//! For `r` above 0, [`adstock_half_life`] computes `ln(0.5) / ln(r)`: two logarithms from the
//! platform's math library and one rounded division. Its accuracy follows that library, and this
//! module promises no bound for it. From `r = 2^-1074` to `r = 1 - 2^-53` the logarithm of `r` lies
//! between about -744.4 and -1.1e-16, so the half-life lies between about 9.3e-4 and 6.2e15. The
//! answer key in the crate's repository checks both ends.
//!
//! ```
//! use marketing::adstock::{adstock_half_life, adstock_rows, geometric_adstock};
//! assert_eq!(geometric_adstock(&[8.0, 0.0, 0.0], 0.5)?, vec![8.0, 4.0, 2.0]);
//! assert_eq!(geometric_adstock(&[1.0, 2.0, 3.0], 1.0)?, vec![1.0, 3.0, 6.0]);
//! assert_eq!(adstock_rows(&[&[1.0, 0.0], &[4.0, 4.0]], &[0.5, 0.25])?, vec![vec![1.0, 0.5], vec![4.0, 5.0]]);
//! assert_eq!(adstock_half_life(0.5)?, 1.0);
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

const RETENTION: Error =
    crate::Error::invalid("adstock retention must be a number from 0 through 1");
const SERIES: Error =
    crate::Error::invalid("adstock input must be a nonempty series of finite nonnegative numbers");
const OVERFLOW: Error =
    crate::Error::out_of_range("adstock carryover exceeds the largest finite number");
const ALLOCATION: Error =
    crate::Error::work_limit("adstock could not reserve memory for its result");
const HALF_LIFE_AT_ONE: Error =
    crate::Error::not_convergent("adstock retention 1 has no finite half-life");
const NO_ROWS: Error = crate::Error::invalid("adstock batch needs at least one row");
const SHAPE: Error = crate::Error::invalid(
    "adstock batch rows need the same nonzero number of periods and one retention each",
);

fn check_retention(retention: f64) -> Result<(), Error> {
    // A NaN is outside every range; negative zero is inside.
    if !(0.0..=1.0).contains(&retention) {
        return Err(RETENTION);
    }
    Ok(())
}

fn check_series(input: &[f64], retention: f64) -> Result<(), Error> {
    check_retention(retention)?;
    if input.is_empty() || input.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(SERIES);
    }
    Ok(())
}

/// The recurrence on checked inputs. It refuses only overflow and allocation failure, and never
/// returns partial values.
fn carry(input: &[f64], retention: f64) -> Result<Vec<f64>, Error> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(input.len())
        .map_err(|_| ALLOCATION)?;
    let mut carried = 0.0;
    for &amount in input {
        // Two rounded operations in this order. The product is finite because the retention is at
        // most one and `carried` is finite.
        let carry = retention * carried;
        carried = amount + carry;
        if !carried.is_finite() {
            return Err(OVERFLOW);
        }
        output.push(carried);
    }
    Ok(output)
}

/// Apply geometric carryover to a nonempty series of finite nonnegative inputs.
///
/// Returns `A[t] = x[t] + retention * A[t-1]` for every period, with `A[-1] = 0`, so the first value
/// is the first input. Retention 0 returns the input, and retention 1 returns the running sum.
/// Negative zero is accepted as an input and as a retention. Carries that decay below the normal
/// range are returned as subnormal numbers or zero. The module documentation gives the arithmetic
/// and its error bound.
///
/// # Errors
///
/// - The retention is not a number from 0 through 1 (a NaN, an infinity, a negative number or a
///   number above 1).
/// - The series is empty, or an input is a NaN, an infinity or negative.
/// - A carried value exceeds the largest finite number.
/// - The memory for the result cannot be reserved.
///
/// The retention is checked first, then the inputs, both before any arithmetic. A refusal returns no
/// partial result.
pub fn geometric_adstock(input: &[f64], retention: f64) -> Result<Vec<f64>, Error> {
    check_series(input, retention)?;
    carry(input, retention)
}

/// Apply geometric carryover to rows of equal length, each with its own retention.
///
/// Row `i` is carried with `retentions[i]`, exactly as [`geometric_adstock`] carries it. Retentions
/// match rows by position.
///
/// # Errors
///
/// - There is no row.
/// - The number of retentions differs from the number of rows, the first row is empty, or a row has
///   a different length from the first.
/// - A row has a retention or an input that [`geometric_adstock`] refuses. The first such row is
///   reported, with the error that [`geometric_adstock`] would return for it.
/// - The memory for the result cannot be reserved.
/// - A carried value in some row exceeds the largest finite number.
///
/// The checks run in this order, and every row is checked before any arithmetic, so an invalid row
/// is reported even when an earlier row would overflow. Any refusal refuses the whole batch and
/// returns no partial result.
pub fn adstock_rows(rows: &[&[f64]], retentions: &[f64]) -> Result<Vec<Vec<f64>>, Error> {
    let Some(first) = rows.first() else {
        return Err(NO_ROWS);
    };
    if rows.len() != retentions.len()
        || first.is_empty()
        || rows.iter().any(|row| row.len() != first.len())
    {
        return Err(SHAPE);
    }
    for (row, &retention) in rows.iter().zip(retentions) {
        check_series(row, retention)?;
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(rows.len())
        .map_err(|_| ALLOCATION)?;
    for (row, &retention) in rows.iter().zip(retentions) {
        output.push(carry(row, retention)?);
    }
    Ok(output)
}

/// Return the half-life in periods: `ln(1/2) / ln(retention)` for a retention above 0 and below 1,
/// and 0 for a retention of 0.
///
/// For a retention above 0, an input's weight at this age is half its weight at age 0, with the
/// input's own period at age 0. The value is also the number of periods in which half of the input's
/// cumulative effect has occurred, counting the input's own period as the first. Negative zero
/// counts as 0. The module documentation gives the source of each reading and the range of the
/// result.
///
/// # Errors
///
/// - The retention is not a number from 0 through 1 (a NaN, an infinity, a negative number or a
///   number above 1).
/// - The retention is 1, where the half-life is infinite.
pub fn adstock_half_life(retention: f64) -> Result<f64, Error> {
    check_retention(retention)?;
    if retention == 1.0 {
        return Err(HALF_LIFE_AT_ONE);
    }
    if retention == 0.0 {
        return Ok(0.0);
    }
    Ok(0.5_f64.ln() / retention.ln())
}
