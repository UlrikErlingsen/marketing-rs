//! Logistic regression for binary outcomes with unpenalized maximum likelihood ([`fit`]),
//! Firth-type Jeffreys-prior penalized maximum likelihood ([`fit_firth`]), and event-count
//! diagnostics ([`event_counts`]).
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
//! Both an ordinary fit and a separated design that triggers the separation screen cost on
//! the same order once the predictors are standardized and checked. In one run of
//! `tools/reference/logistic_cost` on Linux x86_64 at 64 terms, with figures from that run only:
//! an ordinary fit took 2.4 seconds at 100,000 rows and 28 seconds at 1,000,000; a design
//! whose rare 0/1 dummy has rows of one outcome only refused as separated in 2.6 and 29 seconds;
//! and the same dummy coded 0.1 and 1.1 was caught by the separation test as well, refusing in
//! 2.5 and 27 seconds.
//! Coefficient uncertainty is the inverse observed information, with Wald
//! chi-square tests. Singular information and failed convergence return errors.
//!
//! The fit standardises every column but the intercept: it subtracts the column's mean and
//! divides by its standard deviation. It solves the standardised design, and maps the
//! coefficients and the standard errors back to the design as given: a slope and its
//! standard error are divided by the column's standard deviation, and the intercept is the
//! standardised intercept less each mean times its slope, with the variance that the full
//! covariance gives it. The stopping rule and the `1e4` coefficient cap apply on the
//! standardized scale. Changes of units or large offsets can still change the rounded
//! design and the fit.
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
//! `tests/solver_refusals.rs` in the crate's repository has such a design. Standardization
//! computes each non-intercept column mean with a shifted anchor and scales deviations by their
//! largest magnitude before squaring, so the RMS deviation `s_j` avoids intermediate overflow and
//! underflow across the full binary64 range (and no-intercept designs scale every column by its
//! RMS without shifting). A guard returns "A logistic coefficient overflows on the scale of the
//! design as given. Rescale the predictor, for example to other units." when a slope `c_j / s_j`
//! or the back-transformed intercept overflows binary64, such as on a predictor with subnormal or
//! tiny spread `s_j`.
//!
//! Before the Newton steps, the fit looks for a direction separating the outcomes. A confirmed
//! direction means there is no finite maximum and the fit returns
//! [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified). The search uses numerical
//! methods and can miss a direction. A missed separation may later cause a precision error.
//! [`check_separation`] verifies a proposed direction in exact arithmetic on the supplied
//! design before reporting separation.
//!
//! On the ignored test `where_the_separation_test_can_miss` of
//! `tests/logistic_separation.rs` in the crate's repository the separation test
//! finds all 48 of 48 designs with two predictors of two decimals that a plane
//! separates, all 50 of 50 with ten such predictors, all 1,650 of 1,650 rare
//! dummies coded 0.1 and 1.1, and all 50 of 50 designs with a 0/1 flag that
//! equals the outcome beside 1 to 10 two-decimal predictors (all 1,798
//! designs identified as separated, 0 missed, and 0 answered), returning
//! [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) with a separation diagnostic rather than a solver
//! precision error.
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
//! **Accuracy of the unpenalized fit.** We compared version 0.4.0 on Linux x86_64
//! with 50-digit fits of the same data. Coefficient errors below use the reference
//! standard error as the unit. Standard-error differences are relative to the reference.
//!
//! - Of 185 designs with 200 to 20,000 rows, 142 returned a fit. The largest
//!   coefficient error was about `1.13e-12` standard errors. The largest relative
//!   error in a standard error was about `2.11e-8`, for a year fitted alongside
//!   its square on 10,000 rows.
//! - Near the solver's refusal threshold, a search on two correlated predictors
//!   and 1,000 rows visited 59 distinct designs in 62 calls. Of those designs, 27
//!   returned a fit. The corresponding maxima were about `4.04e-11` standard
//!   errors and `3.07e-6` relative.
//!
//! These measurements describe the samples. Nearly collinear predictors and outcomes
//! close to separation can give larger errors. The `1e-8` relative tolerance in
//! individual tests applies only to their fixtures. The repository's
//! `tools/reference/logistic_designs/README.md` gives the design families,
//! condition numbers and reproduction commands.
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
//! When a level of a predictor has no outcome, the unpenalized fit refuses under separation.
//! Count the outcomes in each level of each predictor (using [`event_counts`] or
//! [`Fit::event_counts`], plus 2x2 cell counts of binary
//! indicators) before reading a Wald p-value, and treat a cell count at or below
//! [`SPARSE_CELL_THRESHOLD`] (3, a crate choice) as sparse. For small samples, sparse binary
//! indicators, or complete and quasi-complete separation, use [`fit_firth`] for Firth-type
//! Jeffreys-prior bias-reduced penalized logistic regression and [`firth_profile_lr`] for
//! profile penalized likelihood-ratio tests.
//!
//! The Firth-type fit in this crate maximizes the penalized log likelihood
//! `ell*(beta) = ell(beta) + 0.5 * ln det(X' W X)`, whose score equation is
//! `U*(beta) = X' (y - p + h (0.5 - p)) = 0` with hat-matrix leverages
//! `h_i = w_i x_i' (X' W X)^(-1) x_i`. Because `det(T' I T) = (det T)^2 det(I)` adds only a
//! constant `ln |det T|` under any invertible linear reparameterization `Z = X T`, [`fit_firth`]
//! solves in standardized coordinates and maps the estimates, Fisher covariance
//! `V = T I_Z^(-1) T'`, and penalized log likelihood back to the design as given. The global
//! penalized likelihood-ratio statistic and [`firth_profile_lr`] evaluate the same full-model
//! penalized log likelihood at the constrained maximizer, so both
//! statistics are invariant in real arithmetic under invertible linear transformations
//! that preserve the null model. A shift can change the model without an intercept
//! or change the hypothesis when testing the intercept. Rounding can also affect the fit.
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
//! McCullagh, P. and Nelder, J. A. (1989, not opened), *Generalized Linear Models*, 2nd ed.,
//! Chapman and Hall, London, <https://doi.org/10.1201/9780203753736>.
//! Firth, D. (1993, not opened), "Bias reduction of maximum likelihood estimates," *Biometrika*
//! 80(1), 27-38, <https://doi.org/10.1093/biomet/80.1.27>.
//! Heinze, G. and Schemper, M. (2002, not opened), "A solution to the problem of separation in
//! logistic regression," *Statistics in Medicine* 21(16), 2409-2419,
//! <https://doi.org/10.1002/sim.1047>.
//! Kosmidis, I. and Firth, D. (2009, not opened), "Bias reduction in exponential family nonlinear
//! models," *Biometrika* 96(4), 793-804, <https://doi.org/10.1093/biomet/asp055>.
//! Peduzzi, P., Concato, J., Kemper, E., Holford, T. R., and Feinstein, A. R. (1996, not opened),
//! "A simulation study of the number of events per variable in logistic regression
//! analysis," *Journal of Clinical Epidemiology* 49(12), 1373-1379,
//! <https://doi.org/10.1016/S0895-4356(96)00236-3>.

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
/// steps by the screen in the crate's `separation` module.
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
/// Threshold on binary 2x2 cell counts at or below which [`EventCountDiagnostic::has_sparse_events`]
/// and [`BinaryPredictorCounts::is_sparse`] flag sparse outcomes.
///
/// This crate uses a threshold of three observations per cell. For the separate
/// events-per-predictor measure, see [`EventCountDiagnostic::events_per_predictor`].
pub const SPARSE_CELL_THRESHOLD: usize = 3;
/// The transformation fitted from all supplied predictor rows.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
/// 2x2 outcome cross-tabulation for one binary (0/1) predictor column.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BinaryPredictorCounts {
    /// Design term name of the binary predictor.
    pub term: String,
    /// Column index of the binary predictor in the design matrix.
    pub column_index: usize,
    /// Observations with `x = 0` and `y = 0`.
    pub x0_y0: usize,
    /// Observations with `x = 0` and `y = 1`.
    pub x0_y1: usize,
    /// Observations with `x = 1` and `y = 0`.
    pub x1_y0: usize,
    /// Observations with `x = 1` and `y = 1`.
    pub x1_y1: usize,
    /// Smallest of the four 2x2 cell counts.
    pub min_cell_count: usize,
    /// `true` when at least one cell is zero (`min_cell_count == 0`), indicating
    /// complete or quasi-complete separation on this binary predictor.
    pub has_zero_cell: bool,
    /// `true` when `min_cell_count <= SPARSE_CELL_THRESHOLD` (3, a crate choice), where unpenalized
    /// Wald tests suffer inflated false-positive rates and finite-sample bias.
    pub is_sparse: bool,
}
/// Summary of outcome counts, events per predictor, and binary-predictor 2x2 cell counts.
///
/// Use [`event_counts`] before fitting, or read [`Fit::event_counts`] and
/// [`FirthFit::event_counts`] after fitting, to detect sparse binary indicators and low
/// events per variable (EPV) before relying on unpenalized Wald inference.
///
/// Sources: Peduzzi, P., Concato, J., Kemper, E., Holford, T. R., and Feinstein, A. R.
/// (1996, not opened), "A simulation study of the number of events per variable in logistic regression
/// analysis," *Journal of Clinical Epidemiology* 49(12), 1373-1379,
/// <https://doi.org/10.1016/S0895-4356(96)00236-3>.
/// Firth, D. (1993, not opened), "Bias reduction of maximum likelihood estimates," *Biometrika* 80(1),
/// 27-38, <https://doi.org/10.1093/biomet/80.1.27>.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct EventCountDiagnostic {
    /// Total number of retained observations (`events + non_events`).
    pub observations: usize,
    /// Total positive outcomes (`y = 1`).
    pub events: usize,
    /// Total negative outcomes (`y = 0`).
    pub non_events: usize,
    /// Number of non-intercept predictors `p` (`k - 1` with an intercept, `k` without).
    pub predictors: usize,
    /// Events per predictor, `min(events, non_events) / predictors`, or `None` for an
    /// intercept-only design (`predictors == 0`).
    pub events_per_predictor: Option<f64>,
    /// 2x2 outcome cross-tabulation for every non-intercept binary (0/1) column in which both
    /// `0` and `1` appear. Constant all-0 or all-1 columns are rank-deficient rather than
    /// separated and are excluded.
    pub binary_predictors: Vec<BinaryPredictorCounts>,
    /// Smallest cell count across all binary (0/1) predictors, or `None` when no
    /// non-intercept binary (0/1) column is present.
    pub min_binary_cell_count: Option<usize>,
    /// `true` when any binary (0/1) predictor has a zero cell (`min_cell_count == 0`).
    pub has_binary_separation: bool,
    /// `true` when `min(events, non_events) <= SPARSE_CELL_THRESHOLD` or any binary
    /// predictor has `min_cell_count <= SPARSE_CELL_THRESHOLD` (3, a crate choice), signalling that
    /// unpenalized Wald inference may be unreliable and [`fit_firth`] should be considered.
    pub has_sparse_events: bool,
}

/// Result of separation screening from [`check_separation`].
///
/// A design is reported as separated only when a separating direction `d` has been verified
/// in exact arithmetic on the binary64 inputs (`s_i x_i d >= 0` for all observations and
/// strictly positive for at least one). Overlapping designs therefore never report
/// `is_separated == true`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct SeparationDiagnostic {
    /// `true` when an exact separating direction was found and confirmed.
    pub is_separated: bool,
    /// `true` when every observation lies strictly on its outcome's side of the confirmed
    /// hyperplane (`s_i x_i d > 0`, complete separation); `false` for quasi-complete separation
    /// or when no separation was confirmed.
    pub is_complete: bool,
    /// Names of the design terms with non-zero weight in the confirmed separating direction,
    /// in design-column order (empty when `is_separated` is `false`).
    pub separating_terms: Vec<String>,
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
///         event_counts: _,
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
    /// Event-count and sparse binary-cell diagnostic for the fitted design.
    pub event_counts: EventCountDiagnostic,
}
/// A converged Firth-type Jeffreys-prior penalized logistic regression fit.
///
/// Maximizes `ell*(beta) = ell(beta) + 0.5 * ln det(X' W X)` via damped Newton-Fisher
/// steps in standardized coordinates and maps the estimates, inverse Fisher information
/// covariance matrix, and penalized log likelihood back to the original coordinates.
///
/// Sources: Firth, D. (1993, not opened), *Biometrika* 80(1), 27-38,
/// <https://doi.org/10.1093/biomet/80.1.27>.
/// Heinze, G. and Schemper, M. (2002, not opened), *Statistics in Medicine* 21(16), 2409-2419,
/// <https://doi.org/10.1002/sim.1047>.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct FirthFit {
    /// Penalized maximum-likelihood coefficients with inverse-Fisher Wald standard errors,
    /// chi-square statistics, p-values, and odds ratios in original coordinates.
    pub coefficients: Vec<Coefficient>,
    /// Row-major `k * k` inverse Fisher information covariance matrix `(X' W X)^(-1)` in
    /// original unscaled coordinates, symmetric bit for bit.
    pub covariance: Vec<f64>,
    /// Fitted probabilities at retained original row indices.
    pub predictions: Vec<Option<f64>>,
    /// Unpenalized Bernoulli log likelihood `ell(beta)` evaluated at the Firth estimates.
    pub log_likelihood: f64,
    /// Penalized log likelihood `ell*(beta) = ell(beta) + 0.5 * ln det(X' W X)` in original
    /// unscaled coordinates.
    pub penalized_log_likelihood: f64,
    /// Constrained null penalized log likelihood evaluated under the full-model Jeffreys
    /// penalty (intercept-only maximum when an intercept is present; zero vector otherwise).
    pub null_penalized_log_likelihood: f64,
    /// Global penalized likelihood-ratio statistic
    /// `2 * (penalized_log_likelihood - null_penalized_log_likelihood)`, subject to rounding.
    pub penalized_lr_statistic: f64,
    /// Degrees of freedom of the global penalized likelihood-ratio test (`k - 1` with an
    /// intercept, `k` without).
    pub lr_df: usize,
    /// Chi-square upper-tail p-value for `penalized_lr_statistic`, absent when `lr_df == 0`.
    pub penalized_lr_p_value: Option<f64>,
    /// Observed fraction of positive responses.
    pub base_rate: f64,
    /// Number of damped Newton-Fisher iterations performed.
    pub iterations: usize,
    /// Always `true`: non-convergence returns an error instead of a `FirthFit`.
    pub converged: bool,
    /// Number of retained responses.
    pub observations: usize,
    /// Transformations used for the supplied design.
    pub preparation: Vec<Definition>,
    /// Event-count and sparse binary-cell diagnostic for the fitted design.
    pub event_counts: EventCountDiagnostic,
}
/// Profile penalized likelihood-ratio test for a single coefficient `H_0: beta_j = 0`.
///
/// The likelihood ratio compares two fitted objectives under the same penalty.
/// A change of coordinates must preserve both models for the theoretical ratio to agree.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ProfileLrTest {
    /// Name of the tested coefficient term.
    pub term: String,
    /// Column index of the tested coefficient in the design matrix.
    pub column_index: usize,
    /// Maximum of the full-model penalized log likelihood `ell*(beta)` subject to
    /// `beta[column_index] = 0`.
    pub constrained_penalized_log_likelihood: f64,
    /// Penalized likelihood-ratio statistic `2 * (ell*(beta_hat) - ell*(beta_constrained))`.
    pub statistic: f64,
    /// Upper-tail chi-square probability with one degree of freedom.
    pub p_value: f64,
    /// Profile-likelihood equivalent standard error `|beta_hat| / sqrt(statistic)`,
    /// or `None` when `statistic == 0`.
    pub profile_std_error: Option<f64>,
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
fn l2_norm(v: &[f64]) -> f64 {
    let max_abs = v.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    max_abs
        * v.iter()
            .map(|&x| {
                let r = x / max_abs;
                r * r
            })
            .sum::<f64>()
            .sqrt()
}

fn neumaier_sum(iter: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for term in iter {
        let next = sum + term;
        if sum.abs() >= term.abs() {
            comp += (sum - next) + term;
        } else {
            comp += (term - next) + sum;
        }
        sum = next;
    }
    sum + comp
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Divide `num` sequentially by `a` and `b` without forming `a * b`, choosing the division
/// order that moves away from overflow and underflow.
fn divide_by_pair(num: f64, a: f64, b: f64) -> f64 {
    if (num.abs() < 1.0) == (a < b) {
        (num / a) / b
    } else {
        (num / b) / a
    }
}

/// Column-centered and RMS-scaled view of a design matrix `X`, with exact affine
/// back-transformation `beta = T c` and covariance congruence `V = T V_std T'`.
struct StandardizedDesign {
    has_intercept: bool,
    means: Vec<f64>,
    scales: Vec<f64>,
    design: Vec<Vec<f64>>,
}

impl StandardizedDesign {
    fn from_design(x: &[Vec<f64>], k: usize) -> Self {
        let n = x.len();
        let has_intercept = x.iter().all(|r| r[0] == 1.);
        let means: Vec<f64> = (0..k)
            .map(|j| {
                if j == 0 || !has_intercept {
                    return 0.;
                }
                // Shifted-anchor mean avoids cancellation on columns with a large constant offset.
                let anchor = x[0][j];
                let candidate = if x.iter().all(|r| (r[j] - anchor).is_finite()) {
                    anchor + x.iter().map(|r| (r[j] - anchor) / n as f64).sum::<f64>()
                } else {
                    x.iter().map(|r| r[j] / n as f64).sum::<f64>()
                };
                if candidate.is_finite() && x.iter().all(|r| (r[j] - candidate).is_finite()) {
                    candidate
                } else {
                    let fallback = x.iter().map(|r| r[j] / n as f64).sum::<f64>();
                    if fallback.is_finite() && x.iter().all(|r| (r[j] - fallback).is_finite()) {
                        fallback
                    } else {
                        0.
                    }
                }
            })
            .collect();
        let scales: Vec<f64> = (0..k)
            .map(|j| {
                if j == 0 && has_intercept {
                    return 1.;
                }
                // Scale deviations by max_abs before squaring so extreme magnitudes do not
                // overflow or underflow the RMS computation.
                let max_abs = x
                    .iter()
                    .fold(0.0_f64, |acc, r| acc.max((r[j] - means[j]).abs()));
                if max_abs == 0.0 || !max_abs.is_finite() {
                    return 1.;
                }
                let s = max_abs
                    * (x.iter()
                        .map(|r| {
                            let d = (r[j] - means[j]) / max_abs;
                            d * d
                        })
                        .sum::<f64>()
                        / n as f64)
                        .sqrt();
                if s.is_finite() && s > 0. && x.iter().all(|r| ((r[j] - means[j]) / s).is_finite())
                {
                    s
                } else {
                    1.
                }
            })
            .collect();
        let design: Vec<Vec<f64>> = x
            .iter()
            .map(|r| {
                r.iter()
                    .zip(&means)
                    .zip(&scales)
                    .map(|((v, m), s)| (v - m) / s)
                    .collect()
            })
            .collect();
        Self {
            has_intercept,
            means,
            scales,
            design,
        }
    }

    fn back_transform_coefficients(&self, c: &[f64]) -> Vec<f64> {
        let k = c.len();
        let mut given: Vec<f64> = c.iter().zip(&self.scales).map(|(ci, si)| ci / si).collect();
        if self.has_intercept {
            given[0] = neumaier_sum(
                std::iter::once(c[0]).chain((1..k).map(|j| -self.means[j] * given[j])),
            );
        }
        given
    }

    /// Standard errors in original coordinates. Uses `||L^(-1) t||_2` for the intercept so
    /// large predictor offsets do not lose digits to cancellation in `t' V t`.
    fn std_errors(&self, solver: &cholesky::Solver) -> Result<Vec<f64>, Error> {
        let k = self.scales.len();
        let cov_std = solver.inverse();
        let mut se = vec![0.0; k];
        if self.has_intercept {
            let t = self.intercept_row();
            let mut u = vec![0.0; k];
            solver.solve_lower_into(&t, &mut u).map_err(|_| {
                crate::Error::precision(
                    "Insufficient precision for logistic coefficient uncertainty.",
                )
            })?;
            se[0] = l2_norm(&u);
            for i in 1..k {
                se[i] = cov_std[i * k + i].sqrt() / self.scales[i];
            }
        } else {
            for i in 0..k {
                se[i] = cov_std[i * k + i].sqrt() / self.scales[i];
            }
        }
        Ok(se)
    }

    /// Full symmetric `k * k` covariance matrix `V = T V_std T'` in original coordinates,
    /// together with its square-root standard errors.
    fn covariance_and_std_errors(
        &self,
        solver: &cholesky::Solver,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let k = self.scales.len();
        let cov_std = solver.inverse();
        let se = self.std_errors(solver)?;
        let mut cov = vec![0.0; k * k];
        if self.has_intercept {
            let t = self.intercept_row();
            cov[0] = se[0] * se[0];
            for j in 1..k {
                let entry =
                    neumaier_sum((0..k).map(|a| t[a] * cov_std[a * k + j])) / self.scales[j];
                cov[j] = entry;
                cov[j * k] = entry;
            }
            for i in 1..k {
                cov[i * k + i] = se[i] * se[i];
                for j in 1..i {
                    let entry = divide_by_pair(cov_std[i * k + j], self.scales[i], self.scales[j]);
                    cov[i * k + j] = entry;
                    cov[j * k + i] = entry;
                }
            }
        } else {
            for i in 0..k {
                cov[i * k + i] = se[i] * se[i];
                for j in 0..i {
                    let entry = divide_by_pair(cov_std[i * k + j], self.scales[i], self.scales[j]);
                    cov[i * k + j] = entry;
                    cov[j * k + i] = entry;
                }
            }
        }
        Ok((cov, se))
    }

    /// Row 0 of the back-transformation matrix `T`: `t = (1, -m_1/s_1, ..., -m_{k-1}/s_{k-1})`.
    fn intercept_row(&self) -> Vec<f64> {
        (0..self.scales.len())
            .map(|j| {
                if j == 0 {
                    1.
                } else {
                    -self.means[j] / self.scales[j]
                }
            })
            .collect()
    }

    /// Additive shift `0.5 * ln det(I_X) - 0.5 * ln det(I_Z) = sum_j ln(s_j)`.
    fn log_det_shift(&self) -> f64 {
        self.scales.iter().map(|s| s.ln()).sum()
    }
}

fn validate_basic_design(prepared: &Prepared) -> Result<(), Error> {
    let x = &prepared.design;
    let y = &prepared.outcomes;
    let k = prepared.terms.len();
    let n = y.len();
    if n == 0
        || x.len() != n
        || k == 0
        || k > 64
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
    Ok(())
}

fn validate_for_fit(prepared: &Prepared) -> Result<(), Error> {
    let y = &prepared.outcomes;
    let k = prepared.terms.len();
    let n = y.len();
    if n == 0 || y.iter().all(|y| *y) || y.iter().all(|y| !*y) {
        return Err(invalid("The response column must contain both 0 and 1."));
    }
    validate_basic_design(prepared)?;
    if n <= k {
        return Err(invalid(
            "Insufficient aligned finite observations for the logistic design.",
        ));
    }
    Ok(())
}

fn compute_event_counts(
    design: &[Vec<f64>],
    terms: &[String],
    outcomes: &[bool],
) -> EventCountDiagnostic {
    let n = outcomes.len();
    let k = terms.len();
    let has_intercept = n > 0 && k > 0 && design.iter().all(|r| r[0] == 1.);
    let events = outcomes.iter().filter(|y| **y).count();
    let non_events = n - events;
    let predictors = if has_intercept { k - 1 } else { k };
    let events_per_predictor = if predictors > 0 {
        Some(events.min(non_events) as f64 / predictors as f64)
    } else {
        None
    };
    let start_col = usize::from(has_intercept);
    let mut binary_predictors = Vec::new();
    for j in start_col..k {
        if design.iter().all(|r| r[j] == 0.0 || r[j] == 1.0) {
            let (mut x0_y0, mut x0_y1, mut x1_y0, mut x1_y1) = (0usize, 0usize, 0usize, 0usize);
            for (row, &y) in design.iter().zip(outcomes) {
                match (row[j] == 1.0, y) {
                    (false, false) => x0_y0 += 1,
                    (false, true) => x0_y1 += 1,
                    (true, false) => x1_y0 += 1,
                    (true, true) => x1_y1 += 1,
                }
            }
            let x0_total = x0_y0 + x0_y1;
            let x1_total = x1_y0 + x1_y1;
            if x0_total == 0 || x1_total == 0 {
                // Constant all-0 or all-1 columns are rank-deficient, not separated indicators.
                continue;
            }
            let min_cell_count = x0_y0.min(x0_y1).min(x1_y0).min(x1_y1);
            binary_predictors.push(BinaryPredictorCounts {
                term: terms[j].clone(),
                column_index: j,
                x0_y0,
                x0_y1,
                x1_y0,
                x1_y1,
                min_cell_count,
                has_zero_cell: min_cell_count == 0,
                is_sparse: min_cell_count <= SPARSE_CELL_THRESHOLD,
            });
        }
    }
    let min_binary_cell_count = binary_predictors.iter().map(|b| b.min_cell_count).min();
    let has_binary_separation = binary_predictors.iter().any(|b| b.has_zero_cell);
    let has_sparse_events = events.min(non_events) <= SPARSE_CELL_THRESHOLD
        || binary_predictors.iter().any(|b| b.is_sparse);
    EventCountDiagnostic {
        observations: n,
        events,
        non_events,
        predictors,
        events_per_predictor,
        binary_predictors,
        min_binary_cell_count,
        has_binary_separation,
        has_sparse_events,
    }
}

/// Inspect outcome counts, events per predictor (EPV), and 2x2 cell counts of every binary
/// (0/1) predictor in a prepared design.
///
/// Unlike [`fit`], this helper succeeds even on separated or single-outcome designs so callers
/// can diagnose zero cells or sparse indicators before choosing between [`fit`] and
/// [`fit_firth`].
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the prepared design
/// has zero observations, zero or more than 64 columns, misaligned rows, or non-finite values.
pub fn event_counts(prepared: &Prepared) -> Result<EventCountDiagnostic, Error> {
    validate_basic_design(prepared)?;
    Ok(compute_event_counts(
        &prepared.design,
        &prepared.terms,
        &prepared.outcomes,
    ))
}

/// Screen a prepared logistic design for complete or quasi-complete separation and report the
/// participating design terms when an exact separating direction is confirmed.
///
/// The check never produces false positives: `is_separated` is `true` only after verifying
/// `s_i x_i d >= 0` (with at least one strict inequality) in exact arithmetic without rounding.
/// The numerical search can miss a separating direction. A `false` result means that no
/// direction was confirmed. It does not establish overlap.
/// When separation is confirmed, callers can inspect [`SeparationDiagnostic::separating_terms`]
/// to identify the offending predictors or switch to [`fit_firth`].
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the prepared design
/// has zero observations, zero or more than 64 columns, misaligned rows, or non-finite values.
pub fn check_separation(prepared: &Prepared) -> Result<SeparationDiagnostic, Error> {
    validate_basic_design(prepared)?;
    let k = prepared.terms.len();
    let std_design = StandardizedDesign::from_design(&prepared.design, k);
    match crate::separation::find_separating_direction(
        &prepared.design,
        &std_design.design,
        &prepared.outcomes,
        &std_design.means,
        &std_design.scales,
    ) {
        Some(confirmed) => {
            let separating_terms = prepared
                .terms
                .iter()
                .zip(&confirmed.direction)
                .filter(|&(_, &weight)| weight != 0.0)
                .map(|(term, _)| term.clone())
                .collect();
            Ok(SeparationDiagnostic {
                is_separated: true,
                is_complete: confirmed.complete,
                separating_terms,
            })
        }
        None => Ok(SeparationDiagnostic {
            is_separated: false,
            is_complete: false,
            separating_terms: Vec::new(),
        }),
    }
}

fn build_coefficients(
    terms: &[String],
    given: &[f64],
    se: &[f64],
) -> Result<Vec<Coefficient>, Error> {
    let chi = ChiSquared::new(1.).unwrap();
    let coefficients: Vec<_> = (0..terms.len())
        .map(|i| {
            let wald = (given[i] / se[i]).powi(2);
            Coefficient {
                term: terms[i].clone(),
                coefficient: given[i],
                std_error: se[i],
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
    Ok(coefficients)
}

/// Fit unpenalized logistic maximum likelihood and observed-information uncertainty.
///
/// When a level of a predictor has no outcome, the fit refuses under separation.
/// Inspect [`Fit::event_counts`] or call [`event_counts`] before reading a Wald p-value,
/// and use [`fit_firth`] when binary cell counts are sparse (`<= 3`) or separated.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): the response does not
///   contain both a 0 and a 1, design is empty or has more than 64 columns, row/column dimensions or valid
///   indices mismatch, nonfinite design entries appear, or observations do not exceed terms.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): confirmed complete or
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
    validate_for_fit(prepared)?;
    let y = &prepared.outcomes;
    let k = prepared.terms.len();
    let n = y.len();
    // Standardise every non-intercept column (and RMS-scale every column of a no-intercept design):
    // subtract its mean `m_j` and divide by its RMS deviation `s_j`, fit the standardised design,
    // and map coefficients and uncertainty back through the exact affine transformation `beta = T c`.
    let std_design = StandardizedDesign::from_design(&prepared.design, k);
    let x = &std_design.design;
    if crate::separation::separated(
        &prepared.design,
        x,
        y,
        &std_design.means,
        &std_design.scales,
    ) {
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
    let given = std_design.back_transform_coefficients(&b);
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
    let se = std_design.std_errors(&solver)?;
    let coefficients = build_coefficients(&prepared.terms, &given, &se)?;
    let ll = likelihood(x, y, &b);
    let base = y.iter().filter(|y| **y).count() as f64 / n as f64;
    let null = null_likelihood(y);
    let lr = (2. * (ll - null)).max(0.);
    let df = k - 1;
    let diagnostics = compute_event_counts(&prepared.design, &prepared.terms, y);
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
        event_counts: diagnostics,
    })
}

struct FirthState {
    ll: f64,
    ll_bound: f64,
    pen_ll: f64,
    solver: cholesky::Solver,
    p: Vec<f64>,
}

fn evaluate_firth_state(z: &[Vec<f64>], y: &[bool], c: &[f64]) -> Result<FirthState, Error> {
    let k = c.len();
    let n = z.len();
    let (ll, ll_bound) = likelihood_and_bound(z, y, c);
    if !ll.is_finite() {
        return Err(crate::Error::precision(ILL_CONDITIONED));
    }
    let mut info = vec![0.0; k * k];
    let mut p = Vec::with_capacity(n);
    for row in z {
        let eta = dot(row, c);
        let pi = sigmoid(eta);
        p.push(pi);
        let w = pi * (1. - pi);
        for i in 0..k {
            for j in 0..=i {
                info[i * k + j] += w * row[i] * row[j];
            }
        }
    }
    let solver =
        cholesky::solver(k, &info).map_err(|_| crate::Error::precision(ILL_CONDITIONED))?;
    let pen_ll = ll + solver.half_log_det();
    if !pen_ll.is_finite() {
        return Err(crate::Error::precision(ILL_CONDITIONED));
    }
    Ok(FirthState {
        ll,
        ll_bound,
        pen_ll,
        solver,
        p,
    })
}

fn firth_modified_score(
    z: &[Vec<f64>],
    y: &[bool],
    state: &FirthState,
    scratch: &mut [f64],
) -> Result<Vec<f64>, Error> {
    let k = scratch.len();
    let mut score = vec![0.0; k];
    for ((row, &yi), &pi) in z.iter().zip(y).zip(&state.p) {
        let w = pi * (1. - pi);
        let h = if w > 0.0 {
            state.solver.solve_lower_into(row, scratch).map_err(|_| {
                crate::Error::precision("Insufficient precision for the Firth leverage step.")
            })?;
            let norm = l2_norm(scratch);
            (w.sqrt() * norm).powi(2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let adj = (f64::from(yi) - pi) + h * (0.5 - pi);
        for j in 0..k {
            score[j] += row[j] * adj;
        }
    }
    Ok(score)
}

enum LinearConstraint<'a> {
    Coordinate(usize),
    Hyperplane(&'a [f64]),
}

struct FirthSolution {
    c: Vec<f64>,
    state: FirthState,
    half_log_det_at_zero: f64,
    iterations: usize,
}

fn firth_pen_ll_noise(k: usize, state: &FirthState) -> f64 {
    let u = f64::EPSILON * 0.5;
    let det_noise = (k * (k + 1)) as f64 * u * state.solver.condition()
        + 16.0 * (k as f64) * f64::EPSILON * (1.0 + state.pen_ll.abs());
    state.ll_bound + det_noise
}

fn firth_step_and_score(
    z: &[Vec<f64>],
    y: &[bool],
    state: &FirthState,
    constraint_vec: Option<&[f64]>,
    scratch: &mut [f64],
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let score = firth_modified_score(z, y, state, scratch)?;
    let delta_0 = state
        .solver
        .solve(&score)
        .map_err(|_| crate::Error::precision("Insufficient precision for the logistic step."))?;
    if let Some(a) = constraint_vec {
        let v = state.solver.solve(a).map_err(|_| {
            crate::Error::precision("Insufficient precision for the logistic step.")
        })?;
        let denom = dot(a, &v);
        if !denom.is_finite() || denom <= 0.0 {
            return Err(crate::Error::precision(ILL_CONDITIONED));
        }
        let lambda = dot(a, &delta_0) / denom;
        let d: Vec<f64> = delta_0
            .iter()
            .zip(&v)
            .map(|(di, vi)| di - lambda * vi)
            .collect();
        let s: Vec<f64> = score
            .iter()
            .zip(a)
            .map(|(si, ai)| si - lambda * ai)
            .collect();
        Ok((d, s))
    } else {
        Ok((delta_0, score))
    }
}

fn solve_firth_standardized(
    z: &[Vec<f64>],
    y: &[bool],
    constraint: Option<LinearConstraint<'_>>,
) -> Result<FirthSolution, Error> {
    const MAX_ITERS: usize = 500;
    const MAX_HALVINGS: usize = 40;
    const MIN_FALLBACK_SCALE: f64 = 1.0 / 1024.0;
    const MAX_CONSECUTIVE_FALLBACKS: usize = 10;

    let n = z.len();
    let k = z[0].len();
    let mut c = vec![0.0; k];
    let mut state = evaluate_firth_state(z, y, &c)?;
    let half_log_det_at_zero = state.solver.half_log_det();
    let mut scratch = vec![0.0; k];
    let score_scale = (n as f64).max(1.0);
    let mut converged = false;
    let mut iterations = 0usize;
    let mut consecutive_fallbacks = 0usize;

    let mut constraint_vec: Option<Vec<f64>> = None;
    let mut constraint_norm_sq = 0.0_f64;
    if let Some(ref con) = constraint {
        match con {
            LinearConstraint::Coordinate(col) => {
                let mut e = vec![0.0; k];
                e[*col] = 1.0;
                constraint_norm_sq = 1.0;
                constraint_vec = Some(e);
            }
            LinearConstraint::Hyperplane(a) => {
                let norm = l2_norm(a);
                if !norm.is_finite() || norm == 0.0 {
                    return Err(crate::Error::out_of_range(OVERFLOW));
                }
                let unit: Vec<f64> = a.iter().map(|v| v / norm).collect();
                constraint_norm_sq = dot(&unit, &unit);
                constraint_vec = Some(unit);
            }
        }
    }

    for _ in 0..MAX_ITERS {
        let (delta, eff_score) =
            firth_step_and_score(z, y, &state, constraint_vec.as_deref(), &mut scratch)?;
        let max_delta = delta.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let max_score = eff_score.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let step_tol = 1e-10_f64
            .max(8.0 * (k as f64) * state.solver.condition() * (f64::EPSILON * 0.5))
            .min(1e-6);
        let stationary = max_score <= 1e-10
            && delta
                .iter()
                .zip(&c)
                .all(|(step, value)| step.abs() <= 1e-9 * value.abs().max(1.0));
        if max_delta < step_tol && max_score < 1e-7 * score_scale {
            converged = true;
            break;
        }

        let max_step = c.iter().fold(5.0_f64, |bound, x| bound.max(0.1 * x.abs()));
        let step_dir: Vec<f64> = if max_delta > max_step {
            let factor = max_step / max_delta;
            delta.iter().map(|v| v * factor).collect()
        } else {
            delta
        };

        let strict_tol = 16.0 * (k as f64) * f64::EPSILON * (1.0 + state.pen_ll.abs());
        let before_noise = firth_pen_ll_noise(k, &state);
        let mut scale = 1.0_f64;
        let mut accepted = false;
        let mut fallback: Option<(Vec<f64>, FirthState)> = None;

        for halving in 0..MAX_HALVINGS {
            let mut candidate: Vec<f64> = c
                .iter()
                .zip(&step_dir)
                .map(|(ci, si)| ci + scale * si)
                .collect();
            match constraint {
                Some(LinearConstraint::Coordinate(col)) => {
                    candidate[col] = 0.0;
                }
                Some(LinearConstraint::Hyperplane(_)) => {
                    if let Some(ref a) = constraint_vec {
                        let proj = dot(a, &candidate) / constraint_norm_sq;
                        for (ci, ai) in candidate.iter_mut().zip(a) {
                            *ci -= proj * ai;
                        }
                    }
                }
                None => {}
            }
            if candidate != c
                && candidate.iter().all(|v| v.is_finite())
                && let Ok(cand_state) = evaluate_firth_state(z, y, &candidate)
            {
                if cand_state.pen_ll >= state.pen_ll - strict_tol {
                    c = candidate;
                    state = cand_state;
                    accepted = true;
                    consecutive_fallbacks = 0;
                    break;
                }
                let noise_tol = before_noise + firth_pen_ll_noise(k, &cand_state);
                if cand_state.pen_ll >= state.pen_ll - noise_tol {
                    if halving == 0
                        && max_delta <= max_step
                        && let Ok((_, cand_score)) = firth_step_and_score(
                            z,
                            y,
                            &cand_state,
                            constraint_vec.as_deref(),
                            &mut scratch,
                        )
                    {
                        let cand_max_score = cand_score.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                        if cand_max_score < max_score {
                            c = candidate;
                            state = cand_state;
                            accepted = true;
                            consecutive_fallbacks = 0;
                            break;
                        }
                    }
                    if fallback.is_none() && scale >= MIN_FALLBACK_SCALE {
                        fallback = Some((candidate, cand_state));
                    }
                }
            }
            scale *= 0.5;
        }

        iterations += 1;
        if !accepted {
            if stationary || (max_delta < step_tol.max(1e-8) && max_score < 1e-6 * score_scale) {
                converged = true;
                break;
            }
            if let Some((fb_c, fb_state)) = fallback
                && fb_c != c
            {
                consecutive_fallbacks += 1;
                if consecutive_fallbacks > MAX_CONSECUTIVE_FALLBACKS {
                    if max_delta < step_tol.max(1e-7) && max_score < 1e-5 * score_scale {
                        converged = true;
                        break;
                    }
                    return Err(crate::Error::search_failed(NOT_CONVERGED));
                }
                c = fb_c;
                state = fb_state;
            } else {
                return Err(crate::Error::search_failed(NOT_CONVERGED));
            }
        }
    }

    if !converged {
        let (delta, eff_score) =
            firth_step_and_score(z, y, &state, constraint_vec.as_deref(), &mut scratch)?;
        let max_delta = delta.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let max_score = eff_score.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let step_tol = 1e-8_f64
            .max(8.0 * (k as f64) * state.solver.condition() * (f64::EPSILON * 0.5))
            .min(1e-6);
        if max_delta < step_tol && max_score < 1e-6 * score_scale {
            converged = true;
        }
    }

    if !converged {
        return Err(crate::Error::search_failed(NOT_CONVERGED));
    }

    Ok(FirthSolution {
        c,
        state,
        half_log_det_at_zero,
        iterations,
    })
}

/// Fit Firth-type Jeffreys-prior bias-reduced penalized logistic regression.
///
/// Maximizes the penalized log likelihood `ell*(beta) = ell(beta) + 0.5 * ln det(X' W X)` by
/// solving the modified score equation `U*(beta) = X' (y - p + h (0.5 - p)) = 0` in centered
/// and scaled coordinates with damped Newton-Fisher steps and step-halving line search.
///
/// Unlike unpenalized [`fit`], `fit_firth` produces finite, bias-reduced estimates under both
/// complete and quasi-complete separation, and reduces finite-sample bias on sparse binary
/// indicators (such as 1 to 3 outcomes in a group). Pair with [`firth_profile_lr`] for
/// profile penalized likelihood-ratio tests that avoid the
/// Hauck-Donner loss of Wald power under separation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): outcomes do not contain both
///   `false` and `true`, `n <= k`, or the prepared design is malformed.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): the design
///   is collinear or rank-deficient (`X' W X` fails the Cholesky condition check).
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed): damped Newton-Fisher
///   iteration did not converge within 500 steps.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): back-transformed coefficients or
///   covariance overflow binary64.
///
/// Sources: Firth, D. (1993, not opened), "Bias reduction of maximum likelihood estimates," *Biometrika*
/// 80(1), 27-38, <https://doi.org/10.1093/biomet/80.1.27>.
/// Heinze, G. and Schemper, M. (2002, not opened), "A solution to the problem of separation in logistic
/// regression," *Statistics in Medicine* 21(16), 2409-2419,
/// <https://doi.org/10.1002/sim.1047>.
/// Kosmidis, I. and Firth, D. (2009, not opened), "Bias reduction in exponential family nonlinear models,"
/// *Biometrika* 96(4), 793-804, <https://doi.org/10.1093/biomet/asp055>.
pub fn fit_firth(prepared: &Prepared) -> Result<FirthFit, Error> {
    validate_for_fit(prepared)?;
    let y = &prepared.outcomes;
    let k = prepared.terms.len();
    let n = y.len();
    let std_design = StandardizedDesign::from_design(&prepared.design, k);
    let sol = solve_firth_standardized(&std_design.design, y, None)?;

    let given = std_design.back_transform_coefficients(&sol.c);
    if given.iter().any(|v| !v.is_finite()) {
        return Err(crate::Error::out_of_range(OVERFLOW));
    }
    let (covariance, se) = std_design.covariance_and_std_errors(&sol.state.solver)?;
    if covariance.iter().any(|v| !v.is_finite()) {
        return Err(crate::Error::out_of_range(OVERFLOW));
    }
    let coefficients = build_coefficients(&prepared.terms, &given, &se)?;

    let mut predictions = vec![None; prepared.original_rows];
    for (&index, &pi) in prepared.valid_indices.iter().zip(&sol.state.p) {
        predictions[index] = Some(pi);
    }

    let log_det_shift = std_design.log_det_shift();
    let pen_ll_orig = sol.state.pen_ll + log_det_shift;
    let ones = y.iter().filter(|y| **y).count();
    let zeros = n - ones;
    let (null_pen_ll_z, lr_df) = if std_design.has_intercept {
        // Under H_0: beta_1 = ... = beta_{k-1} = 0 with the full k x k Jeffreys penalty,
        // I_Z(alpha, 0) = p (1 - p) Z' Z, so 0.5 ln det I_Z = (k/2) ln(p(1-p)) + 0.5 ln det(Z' Z),
        // maximized at p = (n_1 + k/2) / (n + k). Since I_Z(0) = (1/4) Z' Z,
        // 0.5 ln det(Z' Z) = half_log_det_at_zero + k ln 2.
        let half_log_det_ztz = sol.half_log_det_at_zero + (k as f64) * 2.0_f64.ln();
        let small = ones.min(zeros) as f64 + 0.5 * k as f64;
        let large = ones.max(zeros) as f64 + 0.5 * k as f64;
        let q = small / (n as f64 + k as f64);
        let null_z = small * q.ln() + large * (-q).ln_1p() + half_log_det_ztz;
        (null_z, k - 1)
    } else {
        let null_z = -(n as f64) * 2.0_f64.ln() + sol.half_log_det_at_zero;
        (null_z, k)
    };
    let null_pen_ll_orig = null_pen_ll_z + log_det_shift;
    let plr = (2.0 * (sol.state.pen_ll - null_pen_ll_z)).max(0.0);
    let plr_p = if lr_df > 0 {
        Some(ChiSquared::new(lr_df as f64).unwrap().sf(plr))
    } else {
        None
    };
    let base = ones as f64 / n as f64;
    let diagnostics = compute_event_counts(&prepared.design, &prepared.terms, y);
    Ok(FirthFit {
        coefficients,
        covariance,
        predictions,
        log_likelihood: sol.state.ll,
        penalized_log_likelihood: pen_ll_orig,
        null_penalized_log_likelihood: null_pen_ll_orig,
        penalized_lr_statistic: plr,
        lr_df,
        penalized_lr_p_value: plr_p,
        base_rate: base,
        iterations: sol.iterations,
        converged: true,
        observations: n,
        preparation: prepared.definitions.clone(),
        event_counts: diagnostics,
    })
}

/// Compute a profile penalized likelihood-ratio test for
/// `H_0: beta[term_index] = 0` from a converged [`FirthFit`].
///
/// Maximizes the full-model penalized log likelihood `ell*(beta) = ell(beta) + 0.5 * ln det(X' W X)`
/// subject to `beta[term_index] = 0` with the full `k x k` Jeffreys penalty.
/// This avoids dividing the coefficient by its Wald standard error.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `term_index >= k`, `fit` is not
///   converged or does not match `prepared` (term names, length, observation count, `predictions`
///   length, `base_rate`, finite `log_likelihood` / `penalized_log_likelihood` / coefficients, or
///   consistency of `fit` coefficients, likelihoods, and Firth score stationarity with
///   `prepared`), or `prepared` fails validation.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): the likelihood-ratio statistic or
///   back-transformed constraint overflows binary64.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) /
///   [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed): the constrained optimization
///   could not be solved or did not converge.
///
/// Source: Heinze, G. and Schemper, M. (2002, not opened), "A solution to the problem of separation in
/// logistic regression," *Statistics in Medicine* 21(16), 2409-2419,
/// <https://doi.org/10.1002/sim.1047>.
pub fn firth_profile_lr(
    prepared: &Prepared,
    fit: &FirthFit,
    term_index: usize,
) -> Result<ProfileLrTest, Error> {
    validate_for_fit(prepared)?;
    let k = prepared.terms.len();
    let n = prepared.outcomes.len();
    let ones = prepared.outcomes.iter().filter(|y| **y).count();
    let base_rate = ones as f64 / n as f64;
    if term_index >= k
        || !fit.converged
        || fit.coefficients.len() != k
        || fit.observations != n
        || fit.predictions.len() != prepared.original_rows
        || !fit.log_likelihood.is_finite()
        || !fit.penalized_log_likelihood.is_finite()
        || !fit.base_rate.is_finite()
        || (fit.base_rate - base_rate).abs() > 1e-12 * (1.0 + base_rate)
        || !fit
            .coefficients
            .iter()
            .zip(&prepared.terms)
            .all(|(c, t)| c.term == *t && c.coefficient.is_finite())
    {
        return Err(invalid(
            "The Firth profile test requires a valid term index and matching converged fit.",
        ));
    }
    let std_design = StandardizedDesign::from_design(&prepared.design, k);
    let log_det_shift = std_design.log_det_shift();

    let mut c_fit = vec![0.0_f64; k];
    for ((dst, coef), &scale) in c_fit
        .iter_mut()
        .zip(&fit.coefficients)
        .zip(&std_design.scales)
    {
        *dst = coef.coefficient * scale;
    }
    if std_design.has_intercept {
        c_fit[0] = neumaier_sum(
            std::iter::once(fit.coefficients[0].coefficient)
                .chain((1..k).map(|j| std_design.means[j] * fit.coefficients[j].coefficient)),
        );
    }
    if c_fit.iter().any(|v| !v.is_finite()) {
        return Err(invalid(
            "The Firth fit coefficients do not match the prepared design.",
        ));
    }
    let fit_state = evaluate_firth_state(&std_design.design, &prepared.outcomes, &c_fit)
        .map_err(|_| invalid("The Firth fit does not evaluate finitely on the prepared data."))?;
    let mut scratch = vec![0.0_f64; k];
    let score = firth_modified_score(
        &std_design.design,
        &prepared.outcomes,
        &fit_state,
        &mut scratch,
    )
    .map_err(|_| invalid("The Firth fit score could not be evaluated on the prepared data."))?;
    let scale0 = fit.coefficients[0].coefficient.abs()
        + (1..k)
            .map(|j| (std_design.means[j] * fit.coefficients[j].coefficient).abs())
            .sum::<f64>();
    let n_f = n as f64;
    let ll_tol = 1e-6 * (1.0 + fit_state.ll.abs() + fit_state.ll_bound) + scale0 * n_f * 1e-12;
    let max_score = score.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let score_tol = 1e-4 * n_f.max(1.0) + scale0 * n_f * 1e-11;
    if (fit.log_likelihood - fit_state.ll).abs() > ll_tol || max_score > score_tol {
        return Err(invalid(
            "The Firth fit does not match the prepared outcomes and design.",
        ));
    }

    let constrained_pen_ll_orig = if k == 1 {
        let zero_state = evaluate_firth_state(&std_design.design, &prepared.outcomes, &[0.0])?;
        zero_state.pen_ll + log_det_shift
    } else if std_design.has_intercept && term_index == 0 {
        let t = std_design.intercept_row();
        if t.iter().any(|v| !v.is_finite()) {
            return Err(crate::Error::out_of_range(OVERFLOW));
        }
        let sol = solve_firth_standardized(
            &std_design.design,
            &prepared.outcomes,
            Some(LinearConstraint::Hyperplane(&t)),
        )?;
        sol.state.pen_ll + log_det_shift
    } else {
        let sol = solve_firth_standardized(
            &std_design.design,
            &prepared.outcomes,
            Some(LinearConstraint::Coordinate(term_index)),
        )?;
        sol.state.pen_ll + log_det_shift
    };

    let diff = fit.penalized_log_likelihood - constrained_pen_ll_orig;
    let raw_stat = 2.0 * diff;
    if !diff.is_finite() || !raw_stat.is_finite() {
        return Err(crate::Error::out_of_range(
            "The Firth profile likelihood-ratio statistic overflows.",
        ));
    }
    let expected_pen_ll = fit_state.pen_ll + log_det_shift;
    let pen_tol = 1e-6 * (1.0 + expected_pen_ll.abs() + log_det_shift.abs()) + scale0 * n_f * 1e-12;
    if (fit.penalized_log_likelihood - expected_pen_ll).abs() > pen_tol {
        return Err(invalid(
            "The Firth fit penalized log likelihood does not match the prepared data.",
        ));
    }
    let statistic = raw_stat.max(0.0);
    let p_value = ChiSquared::new(1.).unwrap().sf(statistic);
    if !p_value.is_finite() {
        return Err(crate::Error::precision(
            "Insufficient precision for the Firth profile p-value.",
        ));
    }
    let profile_std_error = if statistic > 0.0 {
        let se = fit.coefficients[term_index].coefficient.abs() / statistic.sqrt();
        se.is_finite().then_some(se)
    } else {
        None
    };

    Ok(ProfileLrTest {
        term: prepared.terms[term_index].clone(),
        column_index: term_index,
        constrained_penalized_log_likelihood: constrained_pen_ll_orig,
        statistic,
        p_value,
        profile_std_error,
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
            // A large intercept can cancel a product to fewer than one significant digit.
            // Keep the old summation for same-sign products. For mixed signs recover each
            // product's residual with an FMA and compensate the additions as well.
            let mut positive = false;
            let mut negative = false;
            let z = row
                .iter()
                .zip(coefficients)
                .map(|(&x, &b)| {
                    let product = x * b;
                    positive |= product > 0.;
                    negative |= product < 0.;
                    product
                })
                .sum::<f64>();
            let z = if positive && negative {
                neumaier_sum(row.iter().zip(coefficients).flat_map(|(&x, &b)| {
                    let product = x * b;
                    [product, x.mul_add(b, -product)]
                }))
            } else {
                z
            };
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
