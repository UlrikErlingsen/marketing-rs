//! Logistic regression for binary outcomes with unpenalized maximum likelihood.
//!
//! The model uses a stable logistic link, Newton score steps and Cholesky solves by the
//! crate's own solver.
//! A halving line search accepts a step unless its computed log likelihood falls below the
//! current one by more than the sum of the two values' bounds on rounding (derived in the
//! source). A fit stops only after a Newton step taken in full, not halved, whose largest
//! entry in the standardised coefficients (see below) is below `1e-8`, with at most 500
//! Newton iterations and 40 line-search attempts per iteration.
//! Only [`prepare`] and [`Prepared::from_design`] construct a prepared design. Its fields are private; read them through its methods.
//! The fit has no limit on rows. Its time and memory grow in proportion to the rows: the
//! prepared design and the fit's standardised copy of it take 16 bytes per cell (rows times
//! design terms), and each Newton step reads every cell. Observed on Linux x86_64 on a
//! synthetic design at the limit of 64 terms (`tools/reference/logistic_cost/` in the crate's
//! repository), the fit took 0.23 seconds at 10,000 rows, 2.4 at 100,000, 22 at 1,000,000
//! and 62 at 3,000,000, and the process held 2.1 GB per 1,000,000 rows at its peak, the
//! caller's own columns of 16 bytes per cell included. At 10,000,000 rows and 10 terms the fit
//! took 13 seconds and the process held 4.0 GB. With more data than fits in memory, fit a random
//! sample of the rows; rows with identical predictors can be fitted together only by a
//! weighted fit, which this module does not have.
//!
//! A separated design costs less or more than an ordinary fit, depending on whether the
//! separation test (below) finds it. In one run on that machine at 64 terms, with figures from
//! that run only: an ordinary fit took 2.0 seconds at 100,000 rows and 20 at 1,000,000; a
//! design whose rare 0/1 dummy has rows of one outcome only, which the test finds, refused in
//! 0.33 and 4.0 seconds; and the same dummy coded 0.1 and 1.1, which the test misses, refused
//! through the solver's accuracy test after many Newton steps, in 9.1 and 95 seconds.
//! Coefficient uncertainty is the inverse observed information, with Wald
//! chi-square tests. Singular information and failed convergence return errors.
//!
//! The fit standardises every column but the intercept: it subtracts the column's mean and
//! divides by its standard deviation. It solves the standardised design, and maps the
//! coefficients and the standard errors back to the design as given: a slope and its
//! standard error are divided by the column's standard deviation, and the intercept is the
//! standardised intercept less each mean times its slope, with the variance that the full
//! covariance gives it. A column far from zero with little spread, such as a raw Unix
//! timestamp, a day number or a running order id, is therefore solved as well as the same
//! column counted from its start, and a column in milliseconds as well as one in days. The
//! stopping rule and the cap of `1e4` on the size of a coefficient apply to the
//! standardised coefficients, so neither depends on the units or the offset of a column.
//! A fit that does not stop within 500 Newton steps, or whose line search accepts no step,
//! returns "The logistic model did not converge." This also meets some outcomes that overlap
//! only in a narrow band although a maximum exists: the fit reaches it, but rounding keeps
//! every Newton step above `1e-8` there. The test
//! `a_narrow_overlap_whose_steps_stay_above_the_tolerance_does_not_converge` of
//! `tests/solver_refusals.rs` in the crate's repository has such a design, at a standardised
//! slope near 200. A fit that stops with a standardised
//! coefficient above `1e4` returns "A coefficient of the logistic fit grew past 1e4 on the
//! standardised scale (per standard deviation of its predictor), so the outcomes overlap only
//! in a narrow band and almost every row is predicted with a probability of 0 or 1. Check the
//! predictor that drives it, collect more rows where the outcomes overlap, or combine levels."
//! Separated outcomes are mostly refused before that (see below), so the cap acts on outcomes
//! that overlap only in a narrow band: a maximum exists (derived below), but at a
//! slope so steep that the fitted probabilities of almost every row are 0 or 1 in binary64.
//! The test `a_narrow_overlap_beyond_the_cap_refuses_and_one_below_it_answers` of
//! `tests/solver_refusals.rs` in the crate's repository has such a design. A guard returns "A
//! logistic coefficient overflows on the scale of the design as given. Rescale the predictor,
//! for example to other units." when a coefficient overflows as it is mapped back to the design
//! as given. The cap makes it unreachable (derived here). A column is divided only by a positive
//! standard deviation `s_j`, computed as the square root of a mean of squares; a mean of squares
//! that is not 0 is at least the smallest subnormal number, so `s_j` is at least about 2.2e-162,
//! and a slope `c_j / s_j` with `|c_j| <= 1e4` stays finite. The intercept less `c_0` is a sum
//! of `k - 1` terms `m_j c_j / s_j`: the values of a column that are not all equal differ by at
//! least about a unit in the last place of their mean `m_j`, so `|m_j| / s_j` is at most about
//! `2^53 sqrt(n)`, and each term stays far inside the range of binary64. A column whose standard
//! deviation overflows keeps `s_j = 1`; its centred values are then at least about
//! `2^-54 |m_j|`, so a mean above 1e302 makes the information matrix overflow at the first
//! Newton step, which the solver refuses.
//!
//! Before the Newton steps the fit tests whether a combination of the predictors separates the
//! outcomes: puts every row with outcome 1 on one side and every row with outcome 0 on the other,
//! or on the boundary between them. The likelihood then has no maximum, and the fit returns "The
//! predictors separate the outcomes: a combination of them puts every row with outcome 1 on one
//! side and every row with outcome 0 on the other, or on the boundary, so the likelihood has no
//! maximum and some coefficient would grow without bound. This often comes from a category level
//! or a flag whose rows all have the same outcome, or a predictor above or below some value only
//! for one outcome. Merge or drop that level or predictor, or collect rows with both outcomes
//! there." The test searches for a separating direction with a linear program and refuses only
//! after confirming the direction in exact arithmetic on the design as given, so outcomes that
//! overlap, however slightly, never get this refusal. The test confirms separation mainly when
//! the separating combination has a short exact form: in the measured samples, a rare 0/1 dummy
//! or category level whose rows all have one outcome, and predictors with small integer values.
//! It often misses other separations, including a single 0/1 flag that equals the outcome when
//! real-valued predictors stand beside it, combinations of real-valued predictors, and codings
//! such as 0.1 and 1.1. On such data the usual route to a refusal is the solver's accuracy test
//! after the Newton steps, not this test, with the message that names near separation as one of
//! its two causes. On the ignored test `where_the_separation_test_can_miss` of
//! `tests/logistic_separation.rs` in the crate's repository the separation test found 39 of 48
//! designs with two predictors of two decimals that a plane separates, 2 of 50 with ten such
//! predictors, 0 of 1,650 rare dummies coded 0.1 and 1.1, and 25 of 50 designs with a 0/1 flag
//! that equals the outcome beside 1 to 10 two-decimal predictors. Each of the 1,732 designs it
//! missed refused and none answered, an observation on that sample and not a guarantee. A
//! missed separated design takes longer to refuse than one the test finds (see the costs
//! above).
//!
//! When a maximum exists (derived here). Let `s_i` be +1 for a row with outcome 1 and -1 for
//! outcome 0, and `m_i(d) = s_i x_i d` the margin of row `i` along a direction `d`. The outcomes
//! are separated when some `d` has `m_i(d) >= 0` for every row and `m_i(d) > 0` for at least
//! one: completely when some `d` has `m_i(d) > 0` for every row, quasi-completely when they are
//! separated but not completely. A `d` whose margins are all 0, such as `d = 0` or a direction
//! the design maps to 0, does not separate. The outcomes overlap when they are not separated:
//! every `d` with some margin not 0 has some margin below 0. The log likelihood
//! `l(b) = -sum_i softplus(-m_i(b))` is concave, as `softplus` is convex. Under separation by
//! `d`, every term of `l(b + t d)` is nondecreasing in `t` and one increases, so `l` has no
//! maximum. Under overlap, on the unit vectors `d` orthogonal to the directions the design maps
//! to 0, `c(d) = max_i max(0, -m_i(d))` is positive and continuous, so it has a positive minimum
//! `c`. As `softplus(z) >= z`, `l(t d) <= -t c` for `t >= 0`, so the points of that space where
//! `l >= l(0) = -n ln 2` lie within the radius `n ln 2 / c`: a closed and bounded set, on which
//! the continuous `l` has a maximum, and `l` is constant along the directions the design maps
//! to 0. When the design has full column rank, the Hessian `-X' W X` with the positive weights
//! `p_i (1 - p_i)` is negative definite, so `l` is strictly concave and the maximum is unique.
//! The result is Theorem 3 (p. 7) of Albert and Anderson (1984), whose proof refers to
//! Silvapulle (1981); part (iii) of Silvapulle's Theorem (p. 311) gives existence and uniqueness
//! for the logit model with an intercept. Albert and Anderson's Theorems 1 (p. 3) and 2 (p. 5)
//! give the absence of a maximum under complete and quasi-complete separation. The definitions
//! above correspond to their eqs. (4), (6) and (15), with the zero direction excluded as Santner
//! and Duffy (1986, pp. 755-756) note; the exclusion here of every direction the design maps to
//! 0 is the general form of that. Albert and Anderson assume an intercept and a design of full
//! column rank, as does part (iii) of Silvapulle's Theorem; the existence derived here needs
//! neither.
//!
//! The solver refuses an information matrix of the standardised design whose condition number,
//! after scaling the matrix to a unit diagonal, is above 1e10, and one that is not positive
//! definite. The fit then returns "The logistic fit cannot be solved accurately, for one of
//! two reasons. Some predictors may be nearly collinear: then remove or combine predictors
//! that carry nearly the same information, and centre a variable before forming its powers
//! or products. Or a predictor may nearly separate the outcomes, so that its coefficient
//! grows without bound.", in a Newton step or for the standard errors. Collinear predictors
//! are one cause: on designs of 1,000 rows the refusal starts when two predictors have a
//! correlation above about 0.9999999998, and centring does not change a correlation. A
//! raw year beside its square stays below that on the tests' 10,000 rows. A predictor that
//! nearly separates the outcomes is the other cause: the weights `p (1 - p)` of the rows that
//! it predicts almost perfectly vanish as its coefficient grows. The tests in
//! `tests/solver_refusals.rs` in the crate's repository check these designs, and its
//! ignored test `where_the_refusal_starts` measures the correlation edge, an observation
//! on its design; for two columns of equal weight the scaled condition number is about
//! `2 / (1 - r)` (derived here). A refused fit returns no partial result.
//!
//! Accuracy, observations on two samples and not bounds. The samples are the 185 designs of
//! `tools/reference/logistic_designs/` in the crate's repository (correlated predictors, rare
//! levels, columns of very different sizes, raw timestamps, ids and day numbers, polynomials,
//! strong effects and separated outcomes, on 200 to 20,000 rows), of which the fit answers 142,
//! and the 62 designs of the ignored test `record_the_refusal_edge` of
//! `tests/solver_refusals.rs` (two predictors on 1,000 rows with correlations from `1 - 1e-6` to
//! the solver's refusal), of which it answers 27. Against a 50-digit fit of the same data, every
//! coefficient is within 4.0e-11 standard errors; on the first sample within 2.2e-12 on Linux
//! x86_64 and 3.4e-12 on macOS arm64. The error of a standard error depends on the conditioning
//! of the design. With `kappa` the condition number that the solver tests (see above), `n` the
//! rows and `u = 2^-53`: on the first sample `kappa` is at most 1.1e7, every standard error is
//! within 2.6e-9 relative, and the largest ratio of an error to `(kappa + n) u` is 5.8 on Linux
//! x86_64 and 5.59 on macOS arm64 (two predictors correlated 0.9999 on 10,000 rows). On the
//! second, 26 designs have `kappa` from 1.8e9 to 8.6e9, just below the refusal at 1e10; their
//! standard errors are within 4.9e-6 relative and within `5.2 kappa u`. On both samples every
//! standard error is within `0.1 kappa n u`. These ratios hold for these samples only.
//! `tools/reference/logistic_designs/reference.py --all --condition` in the repository computes
//! these errors and condition numbers. These figures are not a promise of accuracy. The tests in
//! the crate's repository check standard errors to 1e-8 relative only on the cases they name.
//! Outside the two samples, the errors of the standard errors can be larger than on them, for
//! example for a year beside its square on many rows, a design whose outcomes nearly separate,
//! or a narrowly overlapping design. No bound on the standard errors is derived.
//!
//! Extreme finite linear predictors can round probabilities to zero or one in
//! binary64. These numerical endpoints do not establish certainty.
//!
//! Numeric missing values use the median across all supplied rows before missing
//! outcomes are filtered. Empty numeric columns use zero. Categorical levels are
//! sorted in Unicode scalar lexicographic order, and the first level in that
//! sorted order is the baseline, whatever order the rows supply.
//! Missing categories have all dummy coefficients zero. Predictions align with
//! the original rows and retain unknown outcomes as `None`.
//!
//! The null log likelihood is that of the intercept-only model at its maximum, where the
//! fitted probability is the observed share of outcome 1; it is computed in closed form.
//! These estimates describe conditional associations. A successful fit does not
//! certify calibration or causal effects. Outcomes that overlap only slightly, as when a
//! flag predicts all but a few rows, still answer, with large standard errors.
//!
//! When a level of a predictor has no outcome, the fit refuses under separation.
//! Count the outcomes in each level of each predictor before reading a p-value,
//! and treat a level with only a handful of outcomes as sparse.
//!
//! This module maximizes the full likelihood by Newton steps. [`Fit::lr_statistic`] is
//! twice the fitted minus the null log likelihood, or zero when that is negative, and
//! [`Fit::lr_df`] is the number of non-intercept terms. This module applies the large-sample chi-square
//! approximations of the likelihood-ratio test and of the Wald tests to fixed predictors.
//!
//! ```
//! use marketing::logistic::{prepare, fit};
//! let rows = [Some(false), Some(true), Some(false), Some(true)];
//! let result = fit(&prepare(&[], &rows)?)?;
//! assert_eq!(result.base_rate, 0.5);
//! # Ok::<(), marketing::Error>(())
//! ```
//!
//! Sources: Berkson, J. (1944), "Application of the Logistic Function to Bio-Assay,"
//! *Journal of the American Statistical Association* 39(227), 357-365,
//! <https://doi.org/10.1080/01621459.1944.10500699>. Not opened.
//! Cox, D. R. (1958), "The Regression Analysis of Binary Sequences,"
//! *Journal of the Royal Statistical Society, Series B* 20(2), 215-232,
//! <https://doi.org/10.1111/j.2517-6161.1958.tb00292.x>. Not opened.
//! Wilks, S. S. (1938), "The Large-Sample Distribution of the Likelihood Ratio
//! for Testing Composite Hypotheses," *The Annals of Mathematical Statistics*
//! 9(1), 60-62, <https://doi.org/10.1214/aoms/1177732360>. Not opened.
//! Wald, A. (1943), "Tests of Statistical Hypotheses Concerning Several Parameters
//! When the Number of Observations is Large," *Transactions of the American
//! Mathematical Society* 54(3), 426-482,
//! <https://doi.org/10.1090/S0002-9947-1943-0012401-3>. Not opened.
//! Albert, A. and Anderson, J. A. (1984), "On the existence of maximum likelihood estimates
//! in logistic regression models," *Biometrika* 71(1), 1-10,
//! <https://doi.org/10.1093/biomet/71.1.1>.
//! Silvapulle, M. J. (1981), "On the existence of maximum likelihood estimators for the
//! binomial response models," *Journal of the Royal Statistical Society, Series B* 43(3),
//! 310-313.
//! Santner, T. J. and Duffy, D. E. (1986), "A note on A. Albert and J. A. Anderson's
//! conditions for the existence of maximum likelihood estimates in logistic regression
//! models," *Biometrika* 73(3), 755-758, <https://doi.org/10.2307/2336546>.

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
use crate::cholesky;
use statrs::distribution::{ChiSquared, ContinuousCDF};
use std::collections::BTreeSet;
fn invalid(message: &'static str) -> Error {
    crate::Error::invalid(message)
}
/// The solver's refusals, in a Newton step or for the standard errors: the accuracy test, a matrix that is not
/// positive definite and a pivot below the floor. Each comes from predictors that are collinear or nearly so, or
/// from a predictor that separates or nearly separates the outcomes, whose rows then get weights `p (1 - p)` near
/// zero.
const ILL_CONDITIONED: &str = "The logistic fit cannot be solved accurately, for one of two reasons. Some \
     predictors may be nearly collinear: then remove or combine predictors that carry nearly the same \
     information, and centre a variable before forming its powers or products. Or a predictor may nearly \
     separate the outcomes, so that its coefficient grows without bound.";
/// The refusal of a design whose outcomes a combination of the predictors separates, found before the Newton
/// steps by the exact test of the crate's `separation` module.
const SEPARATED: &str = "The predictors separate the outcomes: a combination of them puts every row with \
     outcome 1 on one side and every row with outcome 0 on the other, or on the boundary, so the likelihood has \
     no maximum and some coefficient would grow without bound. This often comes from a category level or a flag \
     whose rows all have the same outcome, or a predictor above or below some value only for one outcome. Merge \
     or drop that level or predictor, or collect rows with both outcomes there.";
/// The refusal when the Newton steps do not stop within 500 steps, or when no step of the line search is accepted.
const NOT_CONVERGED: &str = "The logistic model did not converge.";
/// The refusal when a coefficient of the standardised design ends above 1e4 in size.
const BEYOND_CAP: &str = "A coefficient of the logistic fit grew past 1e4 on the standardised scale (per \
     standard deviation of its predictor), so the outcomes overlap only in a narrow band and almost every row is \
     predicted with a probability of 0 or 1. Check the predictor that drives it, collect more rows where the \
     outcomes overlap, or combine levels.";
/// The refusal when a coefficient overflows on mapping it back to the design as given.
const OVERFLOW: &str = "A logistic coefficient overflows on the scale of the design as given. Rescale the \
     predictor, for example to other units.";
/// The transformation fitted from all supplied predictor rows.
#[derive(Debug, Clone, PartialEq)]
pub enum Definition {
    /// Median imputation for one numeric predictor.
    Numeric {
        /// Predictor name.
        name: String,
        /// Imputation value, or zero if no value was observed.
        median: f64,
    },
    /// Dummy coding for an ordered set of observed categorical levels.
    Categorical {
        /// Predictor name.
        name: String,
        /// Sorted levels; the first level is the baseline.
        levels: Vec<String>,
    },
}
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
/// Borrowed predictor values; missing entries use the preparation conventions.
pub enum Data<'a> {
    /// Numeric values with median imputation for missing entries.
    Numeric(&'a [Option<f64>]),
    /// Categorical values with dummy coding in Unicode scalar lexicographic order (the first
    /// sorted level is the baseline); missing entries have all dummy columns zero, matching
    /// the baseline level.
    Categorical(&'a [Option<&'a str>]),
}
#[derive(Debug, Clone, Copy)]
/// One named predictor column.
pub struct Column<'a> {
    /// Predictor name.
    pub name: &'a str,
    /// Borrowed predictor values.
    pub data: Data<'a>,
}
#[derive(Debug, Clone)]
/// Prepared design and original-row alignment. Fit validates dimensions and finite values.
///
/// ```compile_fail
/// use marketing::logistic::Prepared;
/// let forged = Prepared { original_rows: usize::MAX };
/// ```
pub struct Prepared {
    /// Design rows including the leading intercept.
    design: Vec<Vec<f64>>,
    /// Coefficient names in design-column order.
    terms: Vec<String>,
    /// Observed binary responses in design-row order.
    outcomes: Vec<bool>,
    /// Original row indices for the retained observations.
    valid_indices: Vec<usize>,
    /// Number of supplied outcome rows before filtering.
    original_rows: usize,
    /// Preparation transformations fitted across all supplied rows.
    definitions: Vec<Definition>,
}
impl Prepared {
    /// A prepared design from parts, for a design built outside [`prepare`].
    ///
    /// `design` holds one row per outcome and `terms` one name per column, in column order. Put a
    /// column of ones first for an intercept, named as you choose; [`prepare`] names it `const`.
    /// Every row keeps its outcome, so [`Fit::predictions`] has one entry per row and no `None`, and
    /// [`Prepared::definitions`] is empty. [`fit`] runs its own checks on top, such as both outcomes
    /// present and more rows than columns.
    ///
    /// Returns an error when the number of rows differs from the number of outcomes, a row's length
    /// differs from the number of names, there are no names or more than 64, or a value is not
    /// finite.
    ///
    /// ```
    /// use marketing::logistic::{Prepared, fit};
    /// let design = vec![vec![1.0, 0.0], vec![1.0, 1.0], vec![1.0, 2.0], vec![1.0, 3.0]];
    /// let terms = vec!["const".to_string(), "visits".to_string()];
    /// let outcomes = vec![false, true, false, true];
    /// let result = fit(&Prepared::from_design(design, terms, outcomes)?)?;
    /// assert_eq!(result.coefficients.len(), 2);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn from_design(
        design: Vec<Vec<f64>>,
        terms: Vec<String>,
        outcomes: Vec<bool>,
    ) -> Result<Self, Error> {
        let k = terms.len();
        if design.len() != outcomes.len()
            || k == 0
            || k > 64
            || design
                .iter()
                .any(|r| r.len() != k || r.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid(
                "A logistic design needs one row per outcome, one name per column, 1 to 64 columns and finite values.",
            ));
        }
        let n = outcomes.len();
        Ok(Self {
            design,
            terms,
            outcomes,
            valid_indices: (0..n).collect(),
            original_rows: n,
            definitions: Vec::new(),
        })
    }
    /// Read the numeric design rows, including the leading intercept.
    pub fn design(&self) -> &[Vec<f64>] {
        &self.design
    }
    /// Read coefficient names in design-column order.
    pub fn terms(&self) -> &[String] {
        &self.terms
    }
    /// Read the retained binary outcomes.
    pub fn outcomes(&self) -> &[bool] {
        &self.outcomes
    }
    /// Read original indices of the retained outcome rows.
    pub fn valid_indices(&self) -> &[usize] {
        &self.valid_indices
    }
    /// Read the number of supplied outcome rows.
    pub fn original_rows(&self) -> usize {
        self.original_rows
    }
    /// Read transformations fitted across all supplied predictor rows.
    pub fn definitions(&self) -> &[Definition] {
        &self.definitions
    }
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.;
    }
    values.sort_by(f64::total_cmp);
    let i = values.len() / 2;
    if values.len().is_multiple_of(2) {
        values[i - 1] + (values[i] - values[i - 1]) * 0.5
    } else {
        values[i]
    }
}
// Run the admission checks of `prepare` in its order, counting design terms
// without building any column. Level counting stops once the 64-term limit is
// exceeded, so memory stays bounded however many distinct levels a column has.
fn check_admission(columns: &[Column<'_>], n: usize) -> Result<(), Error> {
    const MAX_TERMS: usize = 64;
    let mut names = BTreeSet::new();
    let mut terms = 1usize;
    for column in columns {
        if column.name.is_empty() || !names.insert(column.name) {
            return Err(invalid("Predictor names must be nonempty and unique."));
        }
        match column.data {
            Data::Numeric(values) => {
                if values.len() != n || values.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(invalid(
                        "Finite numeric predictors must align with outcomes.",
                    ));
                }
                terms += 1;
            }
            Data::Categorical(values) => {
                if values.len() != n {
                    return Err(invalid("Categorical predictors must align with outcomes."));
                }
                if terms <= MAX_TERMS {
                    // One more level than the remaining dummy budget is enough to refuse.
                    let cap = MAX_TERMS - terms + 2;
                    let mut levels = BTreeSet::new();
                    for value in values.iter().flatten() {
                        levels.insert(*value);
                        if levels.len() == cap {
                            break;
                        }
                    }
                    terms += levels.len().saturating_sub(1);
                }
            }
        }
    }
    if terms > MAX_TERMS {
        return Err(crate::Error::work_limit(
            "At most 64 logistic design terms are supported.",
        ));
    }
    Ok(())
}
/// Prepare an intercept, numeric columns and categorical dummy columns.
///
/// # Errors
///
/// - A predictor name is empty or repeats an earlier name.
/// - A numeric column does not have one entry per outcome, or a supplied numeric value is not
///   finite.
/// - A categorical column does not have one entry per outcome.
/// - The design would have more than 64 terms: the intercept, one per numeric column and one per
///   categorical level after the first.
pub fn prepare(columns: &[Column<'_>], outcomes: &[Option<bool>]) -> Result<Prepared, Error> {
    check_admission(columns, outcomes.len())?;
    let n = outcomes.len();
    let mut names = BTreeSet::new();
    let mut transformed = Vec::new();
    let mut terms = vec!["const".into()];
    let mut definitions = Vec::new();
    for column in columns {
        if column.name.is_empty() || !names.insert(column.name) {
            return Err(invalid("Predictor names must be nonempty and unique."));
        }
        match column.data {
            Data::Numeric(values) => {
                if values.len() != n || values.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(invalid(
                        "Finite numeric predictors must align with outcomes.",
                    ));
                }
                let mut observed: Vec<_> = values.iter().flatten().copied().collect();
                let fill = median(&mut observed);
                transformed.push(values.iter().map(|v| v.unwrap_or(fill)).collect::<Vec<_>>());
                terms.push(column.name.into());
                definitions.push(Definition::Numeric {
                    name: column.name.into(),
                    median: fill,
                });
            }
            Data::Categorical(values) => {
                if values.len() != n {
                    return Err(invalid("Categorical predictors must align with outcomes."));
                }
                let levels: BTreeSet<_> = values.iter().flatten().copied().collect();
                let levels: Vec<_> = levels.into_iter().collect();
                for level in levels.iter().skip(1) {
                    transformed.push(
                        values
                            .iter()
                            .map(|v| f64::from(v == &Some(*level)))
                            .collect(),
                    );
                    terms.push(format!("{}_{}", column.name, level));
                }
                definitions.push(Definition::Categorical {
                    name: column.name.into(),
                    levels: levels.iter().map(|v| (*v).into()).collect(),
                });
            }
        }
    }
    if terms.len() > 64 {
        return Err(crate::Error::work_limit(
            "At most 64 logistic design terms are supported.",
        ));
    }
    let valid_indices: Vec<_> = outcomes
        .iter()
        .enumerate()
        .filter_map(|(i, y)| y.map(|_| i))
        .collect();
    let y = valid_indices
        .iter()
        .map(|i| outcomes[*i].unwrap())
        .collect();
    let design = valid_indices
        .iter()
        .map(|i| {
            std::iter::once(1.)
                .chain(transformed.iter().map(|v| v[*i]))
                .collect()
        })
        .collect();
    Ok(Prepared {
        design,
        terms,
        outcomes: y,
        valid_indices,
        original_rows: n,
        definitions,
    })
}
#[derive(Debug, Clone)]
/// One fitted coefficient and its observed-information uncertainty.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Coefficient {
    /// Design term name.
    pub term: String,
    /// Maximum-likelihood coefficient estimate.
    pub coefficient: f64,
    /// Square root of the inverse-information diagonal.
    pub std_error: f64,
    /// The square of the coefficient divided by its standard error, `(coefficient / std_error)^2`.
    ///
    /// Wald (1943, not opened) is listed under Sources in the module documentation. The statistic
    /// tests one coefficient and uses the observed information.
    pub wald: f64,
    /// Upper-tail chi-square probability with one degree of freedom.
    ///
    /// When a level of a predictor has no outcome, the fit refuses under separation.
    /// Count the outcomes in each level of each predictor before reading a p-value,
    /// and treat a level with only a handful of outcomes as sparse.
    pub p_value: f64,
    /// Exponentiated coefficient, absent when it overflows.
    pub odds_ratio: Option<f64>,
}
#[derive(Debug, Clone)]
/// A converged logistic fit with original-row predictions.
/// Future releases may add result fields.
///
/// ```compile_fail
/// fn inspect(value: marketing::logistic::Fit) {
///     let marketing::logistic::Fit {
///         coefficients: _, predictions: _, log_likelihood: _,
///         null_log_likelihood: _, minus_two_log_likelihood: _,
///         lr_statistic: _, lr_df: _, lr_p_value: _, base_rate: _,
///         converged: _, observations: _, preparation: _,
///     } = value;
/// }
/// ```
#[non_exhaustive]
pub struct Fit {
    /// Fitted coefficients in design-column order.
    pub coefficients: Vec<Coefficient>,
    /// Fitted probabilities at retained original row indices.
    pub predictions: Vec<Option<f64>>,
    /// Bernoulli log likelihood at the fitted coefficients.
    pub log_likelihood: f64,
    /// Log likelihood of the intercept-only model at its maximum, where the fitted probability is the observed
    /// share of outcome 1.
    pub null_log_likelihood: f64,
    /// Negative twice the fitted log likelihood.
    pub minus_two_log_likelihood: f64,
    /// Nonnegative twice the fitted minus null likelihood.
    pub lr_statistic: f64,
    /// Number of non-intercept terms.
    pub lr_df: usize,
    /// Chi-square upper tail, absent for intercept-only designs.
    pub lr_p_value: Option<f64>,
    /// Observed fraction of positive responses.
    pub base_rate: f64,
    /// Always `true`: a fit whose Newton steps do not converge returns an error instead of a `Fit`, so every
    /// returned fit has converged. The field is kept for compatibility and carries no further information.
    pub converged: bool,
    /// Number of retained responses.
    pub observations: usize,
    /// Transformations used for the supplied design.
    pub preparation: Vec<Definition>,
}
fn sigmoid(z: f64) -> f64 {
    if z >= 0. {
        1. / (1. + (-z).exp())
    } else {
        let e = z.exp();
        e / (1. + e)
    }
}
fn softplus(z: f64) -> f64 {
    z.max(0.) + (-z.abs()).exp().ln_1p()
}
fn likelihood(design: &[Vec<f64>], y: &[bool], b: &[f64]) -> f64 {
    likelihood_and_bound(design, y, b).0
}
/// The log likelihood, and a bound on the rounding error of its computed value.
///
/// The bound (derived here; the line search of `fit` uses it). Let `u = 2^-53` be the unit roundoff and
/// `gamma_m = m u / (1 - m u)` for `m u < 1`. Every rounded operation returns `(a op b)(1 + delta)` with
/// `|delta| <= u`, as long as no result underflows or overflows.
///
/// A product of `m` such factors is within `gamma_m` of 1: `(1 + u)^m - 1 <= exp(m u) - 1 <= m u / (1 - m u)`,
/// because `exp(t) <= 1 / (1 - t)` for `0 <= t < 1`, and `1 - (1 - u)^m <= m u <= gamma_m` by Bernoulli's
/// inequality.
///
/// A sum `a_1 + ... + a_n` added in order is `sum_i a_i P_i`, where `P_i` is the product of the factors of the
/// additions after `a_i` entered: `n - 1` factors for `a_1` and `a_2`, and `n - i + 1` for `a_i` with `i > 1`.
/// So its error is at most `gamma_{n-1} sum_i |a_i|`. A dot product `sum_j x_j b_j` of `k` terms adds a factor
/// for each product, so its error is at most `gamma_k sum_j |x_j b_j|`. Three errors enter the likelihood, the
/// sum of the `n` terms `l_i = -softplus(+-z_i)` with the linear predictor `z_i` a dot product of `k` terms:
/// - `z_i` is off by at most `gamma_k sum_j |x_ij b_j|`. `softplus` has a derivative between 0 and 1, so that
///   error carries into `l_i` at most unchanged.
/// - `softplus(z) = max(z, 0) + ln_1p(t)` with `t = exp(-|z|)`. Assume `exp` and `ln_1p` are each within one
///   unit in the last place, a relative error of at most `2 u`. An error `t theta` in `t` changes `ln_1p(t)` by
///   at most `t |theta| / (1 + t)`, and `ln_1p(t) >= t / (1 + t)`, so it is at most `|theta|` relative. The
///   computed `ln_1p` is then within `2 u + 2 u` relative, and adding the exact nonnegative `max(z, 0)` adds
///   one rounding: `5 u` to first order, and `8 u` covers the second-order terms.
/// - Adding the `n` terms in order is off by at most `gamma_{n-1} sum_i |l_i|`; `gamma_n` is used in its place.
///
/// The bound is `(gamma_n + 8 u) sum_i |l_i| + gamma_k sum_i sum_j |x_ij b_j|`, evaluated in binary64. Not
/// covered: that evaluation, which changes the bound itself by a relative amount of order `gamma_n`, and products
/// `x_ij b_j` that underflow, each off by at most `2^-1075` in absolute terms. Rust does not promise that `exp`
/// and `ln_1p` are within one unit in the last place. If the platform's are farther off, the bound can be too
/// small, and the line search can then reject a step whose computed loss is only rounding. It halves the step;
/// the fit stops only on a later full step, and when none of the 40 step lengths of one step (the full step and
/// 39 halvings) is accepted it refuses at once with "The logistic model did not converge." The bound never makes
/// the fit stop early.
fn likelihood_and_bound(design: &[Vec<f64>], y: &[bool], b: &[f64]) -> (f64, f64) {
    let u = f64::EPSILON / 2.;
    let gamma = |m: usize| {
        let m = m as f64 * u;
        m / (1. - m)
    };
    let (mut sum, mut terms, mut dots) = (-0., 0., 0.);
    for (row, y) in design.iter().zip(y) {
        let z = row.iter().zip(b.iter()).map(|(x, b)| x * b).sum::<f64>();
        let l = if *y { -softplus(-z) } else { -softplus(z) };
        sum += l;
        terms -= l;
        dots += row
            .iter()
            .zip(b.iter())
            .map(|(x, b)| (x * b).abs())
            .sum::<f64>();
    }
    (
        sum,
        (gamma(design.len()) + 8. * u) * terms + gamma(b.len()) * dots,
    )
}
/// The log likelihood of the intercept-only model at its maximum (derived here): with `n1` rows of outcome 1 and
/// `n0` of outcome 0, the score of the intercept is `n1 - n p`, so the maximum is at the observed share
/// `p = n1 / n`, and the log likelihood there is `n1 ln(n1 / n) + n0 ln(n0 / n)`. With `m` the smaller count and
/// `q = m / n <= 1/2`, it is evaluated as `m ln(q) + (n - m) ln_1p(-q)`, so that neither logarithm is taken of a
/// value near 1. Both counts are positive: `fit` refuses outcomes of one kind before it gets here.
fn null_likelihood(y: &[bool]) -> f64 {
    let n = y.len();
    let ones = y.iter().filter(|y| **y).count();
    let small = ones.min(n - ones);
    let q = small as f64 / n as f64;
    small as f64 * q.ln() + (n - small) as f64 * (-q).ln_1p()
}
/// Fit unpenalized logistic maximum likelihood and observed-information uncertainty.
///
/// When a level of a predictor has no outcome, the fit refuses under separation.
/// Count the outcomes in each level of each predictor before reading a p-value,
/// and treat a level with only a handful of outcomes as sparse.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): the response does not
///   contain both a 0 and a 1, design is empty or has more than 64 columns, row/column dimensions or valid
///   indices mismatch, nonfinite design entries appear, or observations do not exceed terms.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): complete or
///   quasi-complete separation (including any outcome-less predictor level), or a
///   standardized fitted coefficient is nonfinite or exceeds `1e4` in magnitude.
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed): the line search fails
///   when none of 40 step lengths (the full step and 39 halvings) is accepted, or 500 Newton
///   iterations end without an unhalved step satisfying `max |delta| < 1e-8`.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): Cholesky
///   factorization or solve fails on the observed information matrix, or any standard error,
///   Wald statistic, or p-value is nonfinite or has `std_error <= 0`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): unstandardized coefficients or
///   intercept overflow `f64`.
pub fn fit(prepared: &Prepared) -> Result<Fit, Error> {
    let x = &prepared.design;
    let y = &prepared.outcomes;
    let k = prepared.terms.len();
    let n = y.len();
    if n == 0 || y.iter().all(|y| *y) || y.iter().all(|y| !*y) {
        return Err(invalid("The response column must contain both 0 and 1."));
    }
    if x.len() != n
        || k == 0
        || k > 64
        || n <= k
        || prepared.valid_indices.len() != n
        || prepared
            .valid_indices
            .iter()
            .any(|i| *i >= prepared.original_rows)
        || x.iter()
            .any(|r| r.len() != k || r.iter().any(|v| !v.is_finite()))
    {
        return Err(invalid(
            "Insufficient aligned finite observations for the logistic design.",
        ));
    }
    // Standardise every column but the intercept: subtract its mean `m_j` and divide by its standard
    // deviation `s_j`, and fit the standardised design. With `c` its coefficients, the design as given has the
    // slopes `b_j = c_j / s_j` and the intercept `b_0 = c_0 - sum_j m_j c_j / s_j` (derived here:
    // `x b = c_0 + sum_j c_j (x_j - m_j) / s_j`). A slope per millisecond and a slope per day are then of the
    // same size, so the stopping rule below and the cap of 1e4 do not depend on the units of a column. A column
    // whose mean, or one of whose centred values, is not finite keeps `m_j = 0`, and one whose standard
    // deviation is zero or not finite keeps `s_j = 1`; so does every column of a design whose first column is
    // not all ones.
    let intercept = x.iter().all(|r| r[0] == 1.);
    let means: Vec<f64> = (0..k)
        .map(|j| {
            if j == 0 || !intercept {
                return 0.;
            }
            let m = x.iter().map(|r| r[j] / n as f64).sum::<f64>();
            if m.is_finite() && x.iter().all(|r| (r[j] - m).is_finite()) {
                m
            } else {
                0.
            }
        })
        .collect();
    let scales: Vec<f64> = (0..k)
        .map(|j| {
            if j == 0 || !intercept {
                return 1.;
            }
            let s = x
                .iter()
                .map(|r| (r[j] - means[j]) * (r[j] - means[j]) / n as f64)
                .sum::<f64>()
                .sqrt();
            if s.is_finite() && s > 0. && x.iter().all(|r| ((r[j] - means[j]) / s).is_finite()) {
                s
            } else {
                1.
            }
        })
        .collect();
    let centred: Vec<Vec<f64>> = x
        .iter()
        .map(|r| {
            r.iter()
                .zip(&means)
                .zip(&scales)
                .map(|((v, m), s)| (v - m) / s)
                .collect()
        })
        .collect();
    let x = &centred;
    if crate::separation::separated(&prepared.design, x, y, &means, &scales) {
        return Err(crate::Error::not_identified(SEPARATED));
    }
    let mut b = vec![0.; k];
    let mut converged = false;
    for _ in 0..500 {
        // Row-major; the solver reads the lower triangle only.
        let mut information = vec![0.; k * k];
        let mut score = vec![0.; k];
        for (row, y) in x.iter().zip(y) {
            let z = row.iter().zip(&b).map(|(x, b)| x * b).sum::<f64>();
            let p = sigmoid(z);
            let w = p * (1. - p);
            let residual = f64::from(*y) - p;
            for i in 0..k {
                score[i] += row[i] * residual;
                for j in 0..=i {
                    information[i * k + j] += w * row[i] * row[j];
                }
            }
        }
        let solver = cholesky::solver(k, &information)
            .map_err(|_| crate::Error::precision(ILL_CONDITIONED))?;
        let Ok(step) = solver.solve(&score) else {
            return Err(crate::Error::precision(
                "Insufficient precision for the logistic step.",
            ));
        };
        // The line search accepts a step unless its computed log likelihood is below the current one by more
        // than the two values' bounds on rounding (see `likelihood_and_bound`): a smaller loss cannot be told
        // from rounding. The fit stops only after a step taken in full, unhalved, whose largest entry is below
        // 1e-8. A halved step never stops it: the halving says the full step was too long, not that the
        // optimum is near.
        let (before, before_bound) = likelihood_and_bound(x, y, &b);
        let mut scale = 1.;
        let mut accepted = false;
        for _ in 0..40 {
            let candidate: Vec<f64> = b.iter().zip(&step).map(|(b, s)| b + scale * s).collect();
            let (ll, bound) = likelihood_and_bound(x, y, &candidate);
            if ll.is_finite() && ll >= before - (before_bound + bound) {
                b = candidate;
                accepted = true;
                break;
            }
            scale *= 0.5;
        }
        if !accepted {
            return Err(crate::Error::search_failed(NOT_CONVERGED));
        }
        // The size test reads the full step, so with `scale < 1.` it passes only after that full step, below
        // 1e-8, was rejected; such a short Newton step cannot lower the likelihood unless the absolute entries
        // of one row of the standardised design add up to about 1e8, and an entry is at most `sqrt(n - 1)`, so
        // that needs at least `(1e8 / (k - 1))^2` rows, about 2.5e12 at 64 terms.
        if scale == 1. && step.iter().fold(0., |m: f64, v| m.max(v.abs())) < 1e-8 {
            converged = true;
            break;
        }
    }
    // The coefficients of the design as given. The cap of 1e4 applies to the coefficients the Newton steps
    // iterate, those of the standardised design: the intercept of the design as given also carries the
    // centring, and is large for a column far from zero such as a raw timestamp, without any coefficient growing.
    let mut given: Vec<f64> = b.iter().zip(&scales).map(|(c, s)| c / s).collect();
    given[0] = b[0] - (1..k).map(|j| means[j] * given[j]).sum::<f64>();
    if !converged {
        return Err(crate::Error::search_failed(NOT_CONVERGED));
    }
    if b.iter().any(|v| !v.is_finite() || v.abs() > 1e4) {
        return Err(crate::Error::not_identified(BEYOND_CAP));
    }
    if given.iter().any(|v| !v.is_finite()) {
        return Err(crate::Error::out_of_range(OVERFLOW));
    }
    let mut info = vec![0.; k * k];
    let mut predictions = vec![None; prepared.original_rows];
    for ((row, index), _) in x.iter().zip(&prepared.valid_indices).zip(y) {
        let p = sigmoid(row.iter().zip(&b).map(|(x, b)| x * b).sum());
        predictions[*index] = Some(p);
        let w = p * (1. - p);
        for i in 0..k {
            for j in 0..=i {
                info[i * k + j] += w * row[i] * row[j];
            }
        }
    }
    let solver =
        cholesky::solver(k, &info).map_err(|_| crate::Error::precision(ILL_CONDITIONED))?;
    let covariance = solver.inverse();
    // The variance of the intercept of the design as given: `t' V t` for the covariance `V` of the standardised
    // coefficients and `t = (1, -m_1 / s_1, ..., -m_{k-1} / s_{k-1})`; a slope's variance is `V_jj / s_j^2`.
    let t: Vec<f64> = (0..k)
        .map(|j| if j == 0 { 1. } else { -means[j] / scales[j] })
        .collect();
    let intercept_variance = (0..k)
        .map(|a| t[a] * (0..k).map(|c| covariance[a * k + c] * t[c]).sum::<f64>())
        .sum::<f64>();
    let chi = ChiSquared::new(1.).unwrap();
    let coefficients: Vec<_> = (0..k)
        .map(|i| {
            let se = if i == 0 {
                intercept_variance.sqrt()
            } else {
                covariance[i * k + i].sqrt() / scales[i]
            };
            let wald = (given[i] / se).powi(2);
            Coefficient {
                term: prepared.terms[i].clone(),
                coefficient: given[i],
                std_error: se,
                wald,
                p_value: chi.sf(wald),
                odds_ratio: given[i].exp().is_finite().then_some(given[i].exp()),
            }
        })
        .collect();
    if coefficients.iter().any(|v| {
        !v.std_error.is_finite()
            || v.std_error <= 0.
            || !v.wald.is_finite()
            || !v.p_value.is_finite()
    }) {
        return Err(crate::Error::precision(
            "Insufficient precision for logistic coefficient uncertainty.",
        ));
    }
    let ll = likelihood(x, y, &b);
    let base = y.iter().filter(|y| **y).count() as f64 / n as f64;
    let null = null_likelihood(y);
    let lr = (2. * (ll - null)).max(0.);
    let df = k - 1;
    Ok(Fit {
        coefficients,
        predictions,
        log_likelihood: ll,
        null_log_likelihood: null,
        minus_two_log_likelihood: -2. * ll,
        lr_statistic: lr,
        lr_df: df,
        lr_p_value: if df > 0 {
            Some(ChiSquared::new(df as f64).unwrap().sf(lr))
        } else {
            None
        },
        base_rate: base,
        converged: true,
        observations: n,
        preparation: prepared.definitions.clone(),
    })
}
/// Predict probabilities for finite coefficients and aligned design rows.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): the coefficients are empty
///   or nonfinite, or a design row has the wrong length or a nonfinite entry.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): the linear
///   predictor of a row is not finite although every input is finite, for example a
///   coefficient of `f64::MAX` and a design value of `2` (the returned error text calls this
///   overflowed linear predictor `"the predicted utility"`).
pub fn predict(coefficients: &[f64], design: &[Vec<f64>]) -> Result<Vec<f64>, Error> {
    if coefficients.is_empty()
        || coefficients.iter().any(|v| !v.is_finite())
        || design
            .iter()
            .any(|row| row.len() != coefficients.len() || row.iter().any(|v| !v.is_finite()))
    {
        return Err(invalid(
            "Finite coefficients and aligned finite design rows are required.",
        ));
    }
    design
        .iter()
        .map(|row| {
            let z = row
                .iter()
                .zip(coefficients)
                .map(|(x, b)| x * b)
                .sum::<f64>();
            if z.is_finite() {
                Ok(sigmoid(z))
            } else {
                Err(crate::Error::precision(
                    "Insufficient precision for the predicted utility.",
                ))
            }
        })
        .collect()
}
/// Strict cut-off, including the model's base-rate cut-off; unknown scores remain unknown.
/// Classify known probabilities using a strict greater-than cutoff.
///
/// # Errors
///
/// The cutoff, or a known probability, is not finite or lies outside 0 through 1.
pub fn classify(probabilities: &[Option<f64>], cutoff: f64) -> Result<Vec<Option<bool>>, Error> {
    if !cutoff.is_finite()
        || !(0. ..=1.).contains(&cutoff)
        || probabilities
            .iter()
            .flatten()
            .any(|p| !p.is_finite() || !(0. ..=1.).contains(p))
    {
        return Err(invalid(
            "Probabilities and the classification cut-off must be finite and between 0 and 1.",
        ));
    }
    Ok(probabilities
        .iter()
        .map(|p| p.map(|p| p > cutoff))
        .collect())
}
