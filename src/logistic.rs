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
//! design terms), and each Newton step reads every cell. With the caller's own columns that is
//! 32 bytes per cell, about 2 GB for 1,000,000 rows at the limit of 64 terms. With more data
//! than fits in memory, fit a random sample of the rows; rows with identical predictors can be
//! fitted together only by a weighted fit, which this module does not have.
//!
//! Both an ordinary fit and a separated design that triggers the separation screen cost on the
//! same order once the predictors are standardized and checked.
//! `tools/reference/logistic_cost/` in the crate's repository measures the time of the
//! preparation and the fit on your machine.
//! Coefficient uncertainty is the inverse observed information, with Wald
//! chi-square tests. Singular information and failed convergence return errors.
//!
//! With an intercept, the fit standardises every other column: it subtracts the column's mean and
//! divides by its standard deviation. Without one it only divides each column by its root mean
//! square. It solves the standardised design, and maps the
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
//! standardised scale (per standard deviation of its predictor). Predictors that are nearly the
//! same cause this, and so do outcomes that overlap only in a narrow band. Drop one of the
//! predictors, collect more rows where the outcomes overlap, or combine levels."
//! Separated outcomes are mostly refused before that (see below), so the cap acts on predictors
//! that are nearly the same and on outcomes that overlap only in a narrow band: a maximum exists
//! (derived below), but at very steep slopes.
//! The test `a_narrow_overlap_beyond_the_cap_refuses_and_one_below_it_answers` of
//! `tests/solver_refusals.rs` in the crate's repository has such a design. Standardization
//! computes each non-intercept column mean with a shifted anchor and scales deviations by their
//! largest magnitude before squaring, so that very large or small units do not overflow or
//! underflow the RMS deviation `s_j`. A guard returns "A logistic coefficient overflows on the scale of the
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
//! maximum. When the design maps every direction to 0, `l` is constant. Otherwise, under overlap, on the unit
//! vectors `d` orthogonal to the directions the design maps to 0, `c(d) = max_i max(0, -m_i(d))` is positive
//! and continuous, so it has a positive minimum `c`. As `softplus(z) >= z`, `l(t d) <= -t c` for `t >= 0`, so
//! the points of that space where `l >= l(0) = -n ln 2` lie within the radius `n ln 2 / c`: a closed and
//! bounded set, on which the continuous `l` has a maximum, and `l` is constant along the directions the
//! design maps to 0. When the design has full column rank, the Hessian `-X' W X` with the positive weights
//! `p_i (1 - p_i)` is negative definite, so `l` is strictly concave and the maximum is unique. The result is
//! Theorem 3 (p. 7) of Albert and Anderson (1984), whose proof refers to Silvapulle (1981); part (iii) of
//! Silvapulle's Theorem (p. 311) gives existence and uniqueness for the logit model with an intercept. Albert
//! and Anderson's Theorems 1 (p. 3) and 2 (p. 5) give the absence of a maximum under complete and
//! quasi-complete separation. The definitions above correspond to their eqs. (4), (6) and (15), with the zero
//! direction excluded as Santner and Duffy (1986, pp. 755-756) note; the exclusion here of every direction
//! the design maps to 0 is the general form of that. Albert and Anderson assume an intercept and a design of
//! full column rank, as does part (iii) of Silvapulle's Theorem; the existence derived here needs neither.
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
//! With an intercept, a first column of ones, the null log likelihood is that of the intercept-only model at its
//! maximum, where the fitted probability is the observed share of outcome 1; it is computed in closed form.
//! Without one, the null model has every coefficient at zero, a probability of one half for everybody.
//! These estimates describe conditional associations. A successful fit does not
//! certify calibration or causal effects. Outcomes that overlap only slightly, as when a
//! flag predicts all but a few rows, still answer, with large standard errors.
//!
//! With an intercept, a column of zeros and ones separates the outcomes when they are all the
//! same at one of its values, and the unpenalized fit refuses. Count the outcomes in each level of each predictor
//! (using [`event_counts`] or [`Fit::event_counts`], plus 2x2 cell counts of binary indicators) before reading a Wald
//! p-value, and treat a cell count at or below [`SPARSE_CELL_THRESHOLD`] (3, a crate choice) as sparse. For small
//! samples, sparse binary indicators, or complete and quasi-complete separation, use [`fit_firth`] for Firth-type
//! Jeffreys-prior bias-reduced penalized logistic regression and [`firth_profile_lr`] for profile penalized
//! likelihood-ratio tests.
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
//! twice the fitted minus the null log likelihood, or zero when that is negative. It is added up from what each row
//! gains, so that a small effect in a long file keeps its digits. [`Fit::lr_df`] is the number of non-intercept terms,
//! all columns when there is no intercept. This module applies the large-sample chi-square approximations of the likelihood-ratio test and of the Wald tests to fixed predictors.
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
use crate::bgbb::dd::{self, Dd};
use crate::cholesky;
use crate::exact_sum::ExactSum;
use crate::products::{self, Products, add_scaled};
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
     standard deviation of its predictor). Predictors that are nearly the same cause this, and so do outcomes that \
     overlap only in a narrow band. Drop one of the predictors, collect more rows where the outcomes overlap, or \
     combine levels.";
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
        let between = values[i] - values[i - 1];
        if between.is_finite() {
            values[i - 1] + between * 0.5
        } else {
            values[i - 1].midpoint(values[i])
        }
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
    /// With an intercept, a column of zeros and ones separates the outcomes when they are all the
    /// same at one of its values, and the fit refuses. Count the outcomes in each level of each predictor before
    /// reading a p-value, and treat a level with only a handful of outcomes as sparse.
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
    /// `true` when at least one cell is zero (`min_cell_count == 0`). With an intercept in the
    /// design, this predictor then separates the outcomes.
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
    /// `0` and `1` appear. Constant columns are left out.
    pub binary_predictors: Vec<BinaryPredictorCounts>,
    /// Smallest cell count across `binary_predictors`, or `None` when there are none.
    pub min_binary_cell_count: Option<usize>,
    /// `true` when any of `binary_predictors` has a zero cell (`min_cell_count == 0`). That is an empty cell, not
    /// proof of separation, which [`fit`] checks itself and refuses.
    pub has_binary_separation: bool,
    /// `true` when `min(events, non_events) <= SPARSE_CELL_THRESHOLD` or any of
    /// `binary_predictors` has `min_cell_count <= SPARSE_CELL_THRESHOLD` (3, a crate choice), signalling that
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
    /// Log likelihood of the null model. With an intercept (a first column of ones) that is the intercept-only model
    /// at its maximum, where the fitted probability is the observed share of outcome 1. Without one it is the
    /// model with every coefficient at zero, `-n ln 2` for `n` observations.
    pub null_log_likelihood: f64,
    /// Negative twice the fitted log likelihood.
    pub minus_two_log_likelihood: f64,
    /// Nonnegative twice the fitted minus null log likelihood, added up from what each row gains. The two rounded
    /// likelihoods above can differ from it in their last digits.
    pub lr_statistic: f64,
    /// Degrees of freedom of the likelihood-ratio test: `k - 1` of the `k` columns with an intercept, `k` without.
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
    /// `2 * (penalized_log_likelihood - null_penalized_log_likelihood)`, added up from what each row gains. The two
    /// rounded likelihoods can differ from it in their last digits.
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
    /// Penalized likelihood-ratio statistic `2 * (ell*(beta_hat) - ell*(beta_constrained))`, added up from what each
    /// row gains. Zero when the term moves the linear predictor of no row by more than rounding.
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
///   at most `|theta|` relative, because `ln_1p` is concave, increasing and zero at 0. The
///   computed `ln_1p` is then within `2 u + 2 u` relative, and adding the exact nonnegative `max(z, 0)` adds
///   one rounding: `5 u` to first order, and `8 u` covers the second-order terms.
/// - The `n` terms are added exactly and rounded once, because the statistics are small differences between two
///   such sums. The bound keeps the room that adding them in order would need: at most `gamma_{n-1} sum_i |l_i|`,
///   with `gamma_n` in its place.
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
    let mut sum = ExactSum::new();
    let (mut terms, mut dots) = (0., 0.);
    for (row, y) in design.iter().zip(y) {
        let z = row.iter().zip(b.iter()).map(|(x, b)| x * b).sum::<f64>();
        let l = if *y { -softplus(-z) } else { -softplus(z) };
        if !l.is_finite() {
            return (l, f64::INFINITY);
        }
        sum.add(l);
        terms -= l;
        dots += row
            .iter()
            .zip(b.iter())
            .map(|(x, b)| (x * b).abs())
            .sum::<f64>();
    }
    (
        sum.sum("The log likelihood overflows.")
            .unwrap_or(f64::NEG_INFINITY),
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
/// What one row adds to the log likelihood when its linear predictor goes from `at` to `at + step`.
fn row_gain(at: f64, step: f64, y: bool) -> f64 {
    let (at, step) = if y { (-at, -step) } else { (at, step) };
    if step.abs() <= 1.0 {
        -(step.exp_m1() * sigmoid(at)).ln_1p()
    } else {
        softplus(at) - softplus(at + step)
    }
}
/// How much the weight `p (1 - p)` of a row changes when its linear predictor goes from `at` to `at + step`.
fn weight_change(at: f64, step: f64) -> f64 {
    let weight = |z: f64| sigmoid(z) * sigmoid(-z);
    if step.abs() <= 1.0 {
        let e = step.exp_m1();
        let more = weight(at) * e / (1.0 + sigmoid(at) * e);
        more * (-(0.5 * at).tanh() - more)
    } else {
        weight(at + step) - weight(at)
    }
}
/// What the log likelihood gains from the coefficients `from` to the coefficients `to`, and with `is_penalized` also
/// what half the log determinant of the information gains.
///
/// Each likelihood is a sum over all rows, and a small effect in a long file changes it in the last digits only. So the
/// changes of the rows are added, and not the likelihoods subtracted. The change of the information is added up in
/// the same way.
fn gain(
    z: &[Vec<f64>],
    y: &[bool],
    from: &[f64],
    to: &[f64],
    is_penalized: bool,
) -> Result<f64, Error> {
    let k = from.len();
    let step: Vec<f64> = to.iter().zip(from).map(|(to, from)| to - from).collect();
    let mut sum = ExactSum::new();
    let (mut before, mut change) = (Products::new(k), Products::new(k));
    for (row, &y) in z.iter().zip(y) {
        let (at, step) = (dot(row, from), dot(row, &step));
        sum.add(row_gain(at, step, y));
        if is_penalized {
            before.add(sigmoid(at) * sigmoid(-at), row);
            change.add(weight_change(at, step), row);
        }
    }
    let gain = sum.sum("The likelihood-ratio statistic overflows.")?;
    if !is_penalized {
        return Ok(gain);
    }
    let before = before.matrix();
    let after: Vec<Dd> = (before.iter().zip(change.matrix()))
        .map(|(&before, change)| dd::add(before, change))
        .collect();
    let factor = |information: &[Dd]| {
        products::Factor::new(k, information).ok_or(crate::Error::precision(ILL_CONDITIONED))
    };
    Ok(gain + factor(&after)?.half_log_det_above(&factor(&before)?))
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
    // Without a column of ones, a constant column can stand in for the intercept.
    let design = &prepared.design;
    if design.iter().all(|row| row[0] == 1.)
        && (1..k).any(|j| crate::close_fit::constant(design.iter().map(|row| row[j])))
    {
        return Err(Error::not_identified(
            "A predictor is constant within rounding.",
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
                // A constant column has no 2x2 table.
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
/// A predictor is binary when both 0 and 1 appear in it and nothing else, which is [compared as
/// stored](crate#numbers-as-stored). A calculated 1 may miss it.
///
/// The reference level of a predictor with three or more levels has no column, so its cells are not counted here:
/// count its outcomes too.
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
/// With an intercept, a column of zeros and ones separates the outcomes when they are all the
/// same at one of its values, and the fit refuses. Inspect [`Fit::event_counts`] or call [`event_counts`] before
/// reading a Wald p-value, and use [`fit_firth`] when binary cell counts are sparse (`<= 3`) or separated. Count the
/// outcomes of the reference level of each predictor yourself: it has no column.
///
/// Every row counts as independent. With 20 rows of each account and a predictor that belongs to the
/// account, a predictor without any effect had a p-value below 0.05 in 36 of 100 simulated samples with 6 accounts,
/// and in 35 with 20 and with 200: see [Rows that belong together](crate#rows-that-belong-together).
///
/// With 10 rows and one predictor without any effect, `lr_p_value` was below 0.05 in 7 of 100 simulated samples: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): the response does not
///   contain both a 0 and a 1, design is empty or has more than 64 columns, row/column dimensions or valid
///   indices mismatch, nonfinite design entries appear, or observations do not exceed terms.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): confirmed complete or
///   quasi-complete separation (with an intercept, also by one column of zeros and ones), a predictor next to
///   an intercept that is constant or varies only by rounding (see
///   [predictor precision](crate::panel#predictor-precision)), or a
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
        let mut information = Products::new(k);
        let mut score = vec![dd::ZERO; k];
        for (row, y) in x.iter().zip(y) {
            let z = row.iter().zip(&b).map(|(x, b)| x * b).sum::<f64>();
            let p = sigmoid(z);
            let w = p * (1. - p);
            add_scaled(&mut score, row, f64::from(*y) - p);
            information.add(w, row);
        }
        let solver = cholesky::precise_solver(k, &information.matrix())
            .map_err(|_| crate::Error::precision(ILL_CONDITIONED))?;
        let Ok(step) = solver.solve_double(&score) else {
            return Err(crate::Error::precision(
                "Insufficient precision for the logistic step.",
            ));
        };
        let step = products::rounded(&step);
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
        // of one row of the standardised design add up to about 1e8, and an entry is at most `sqrt(n)`, so
        // that needs at least `(1e8 / k)^2` rows, about 2.4e12 at 64 terms.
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
    let mut information = Products::new(k);
    let mut predictions = vec![None; prepared.original_rows];
    for ((row, index), _) in x.iter().zip(&prepared.valid_indices).zip(y) {
        let p = sigmoid(row.iter().zip(&b).map(|(x, b)| x * b).sum());
        predictions[*index] = Some(p);
        information.add(p * (1. - p), row);
    }
    let solver = cholesky::precise_solver(k, &information.matrix())
        .map_err(|_| crate::Error::precision(ILL_CONDITIONED))?;
    let se = std_design.std_errors(&solver)?;
    let coefficients = build_coefficients(&prepared.terms, &given, &se)?;
    let ll = likelihood(x, y, &b);
    let base = y.iter().filter(|y| **y).count() as f64 / n as f64;
    let mut null_b = vec![0.; k];
    let (null, df) = if std_design.has_intercept {
        let ones = y.iter().filter(|y| **y).count();
        null_b[0] = (ones as f64 / (n - ones) as f64).ln();
        (null_likelihood(y), k - 1)
    } else {
        (-(n as f64) * std::f64::consts::LN_2, k)
    };
    let lr = (2. * gain(x, y, &null_b, &b, false)?).max(0.);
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
    let mut information = Products::new(k);
    let mut p = Vec::with_capacity(n);
    for row in z {
        let eta = dot(row, c);
        let pi = sigmoid(eta);
        p.push(pi);
        information.add(pi * (1. - pi), row);
    }
    let solver = cholesky::precise_solver(k, &information.matrix())
        .map_err(|_| crate::Error::precision(ILL_CONDITIONED))?;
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
    let mut score = vec![dd::ZERO; scratch.len()];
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
        add_scaled(&mut score, row, (f64::from(yi) - pi) + h * (0.5 - pi));
    }
    Ok(products::rounded(&score))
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
    constrained_step(state, score, constraint_vec)
}

/// The Newton-Fisher step for a score and the score itself, both along the constraint.
fn constrained_step(
    state: &FirthState,
    score: Vec<f64>,
    constraint_vec: Option<&[f64]>,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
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

/// Holds a point on the constraint, where rounding moved it off.
fn onto_constraint(c: &mut [f64], constraint: &Option<LinearConstraint<'_>>, unit: Option<&[f64]>) {
    match (constraint, unit) {
        (Some(LinearConstraint::Coordinate(col)), _) => c[*col] = 0.0,
        (Some(LinearConstraint::Hyperplane(_)), Some(a)) => {
            let proj = dot(a, c) / dot(a, a);
            for (ci, ai) in c.iter_mut().zip(a) {
                *ci -= proj * ai;
            }
        }
        _ => {}
    }
}

/// A row is far when the ordinary rows know less about its log odds than this many times what a single row could
/// tell: `x' (X_o' X_o)^-1 x` above it, over the ordinary rows `o`. A row like an ordinary one stays below 1.
const FAR_LEVERAGE: f64 = 1.5;
/// The farthest rows, at most this many, take part in the starts.
const MOST_FAR_ROWS: usize = 5;

/// The distinct rows, each with the places where it stands, in an order that does not depend on the order of the rows.
fn distinct_rows(z: &[Vec<f64>]) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..z.len()).collect();
    order.sort_by(|&a, &b| {
        (z[a].iter().zip(&z[b]))
            .map(|(a, b)| a.total_cmp(b))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut rows: Vec<Vec<usize>> = Vec::new();
    for i in order {
        match rows.last_mut() {
            Some(places) if z[places[0]] == z[i] => places.push(i),
            _ => rows.push(vec![i]),
        }
    }
    rows
}

/// Adds `weight x x'` to the lower triangle of `matrix`.
fn add_row(matrix: &mut [f64], x: &[f64], weight: f64) {
    let k = x.len();
    for i in 0..k {
        for j in 0..=i {
            matrix[i * k + j] += weight * x[i] * x[j];
        }
    }
}

/// The far rows, each standing for the rows next to it, the farthest first, whether each distinct row is ordinary, and
/// the leverage of one such row among all of them.
///
/// Two far rows can hide each other. So the rows are taken off one at a time, always the one that the others know least
/// about, and those that the remaining ones do know come back. A row without which a coefficient has no estimate is
/// needed in every term of the determinant, which leaves no choice, and it stays.
fn far_rows(z: &[Vec<f64>], rows: &[Vec<usize>]) -> (Vec<usize>, Vec<bool>, Vec<f64>) {
    const MOST_TAKEN: usize = 12;
    let k = z[0].len();
    let leverages = |ordinary: &[bool]| {
        let mut matrix = vec![0.0; k * k];
        for (places, _) in rows.iter().zip(ordinary).filter(|(_, o)| **o) {
            add_row(&mut matrix, &z[places[0]], places.len() as f64);
        }
        let solver = cholesky::solver(k, &matrix).ok()?;
        let mut u = vec![0.0; k];
        let of = |places: &Vec<usize>| {
            solver.solve_lower_into(&z[places[0]], &mut u).ok()?;
            Some(dot(&u, &u))
        };
        rows.iter().map(of).collect::<Option<Vec<f64>>>()
    };
    // Against the other rows. A row that is needed gives `None`.
    let against_others = |leverage: f64, row: &Vec<usize>| {
        let left = 1.0 - row.len() as f64 * leverage;
        (left > 1e-9).then_some(leverage / left)
    };
    let mut ordinary = vec![true; rows.len()];
    let Some(mut leverage) = leverages(&ordinary) else {
        return (Vec::new(), ordinary, Vec::new());
    };
    let among_all = leverage.clone();
    let far_from_all: Vec<bool> = (leverage.iter().zip(rows))
        .map(|(&h, row)| against_others(h, row).is_some_and(|h| h > FAR_LEVERAGE))
        .collect();
    let mut needed = vec![false; rows.len()];
    let mut taken = Vec::new();
    while taken.len() < MOST_TAKEN {
        let farthest = (0..rows.len())
            .filter(|&g| ordinary[g] && !needed[g])
            .filter_map(|g| Some((g, against_others(leverage[g], &rows[g])?)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        // So many far rows in one place would each have more than this.
        let Some((g, _)) = farthest.filter(|f| f.1 * (MOST_TAKEN + 1) as f64 > 1.0) else {
            break;
        };
        ordinary[g] = false;
        if let Some(next) = leverages(&ordinary) {
            leverage = next;
            taken.push(g);
        } else {
            ordinary[g] = true;
            needed[g] = true;
        }
    }
    loop {
        let before = taken.len();
        taken.retain(|&g| {
            ordinary[g] = leverage[g] <= FAR_LEVERAGE;
            !ordinary[g]
        });
        match leverages(&ordinary) {
            Some(next) if taken.len() < before => leverage = next,
            _ => break,
        }
    }
    for (ordinary, far) in ordinary.iter_mut().zip(far_from_all) {
        *ordinary &= !far;
    }

    // Rows near each other act as one: neither is far once the other counts as ordinary.
    let mut matrix = vec![0.0; k * k];
    for (places, &ordinary) in rows.iter().zip(&ordinary) {
        let weight = if ordinary { places.len() as f64 } else { 1e-6 };
        add_row(&mut matrix, &z[places[0]], weight);
    }
    let Ok(solver) = cholesky::solver(k, &matrix) else {
        return (Vec::new(), ordinary, among_all);
    };
    let mut far: Vec<(f64, usize, Vec<f64>)> = Vec::new();
    for (g, places) in rows.iter().enumerate().filter(|(g, _)| !ordinary[*g]) {
        let mut u = vec![0.0; k];
        if solver.solve_lower_into(&z[places[0]], &mut u).is_ok() {
            far.push((dot(&u, &u), g, u));
        }
    }
    far.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut chosen: Vec<(f64, usize, Vec<f64>)> = Vec::new();
    for (h, g, u) in far {
        let near = |other: &(f64, usize, Vec<f64>)| {
            let shared = dot(&u, &other.2).powi(2);
            h - shared / (1.0 + other.0) <= FAR_LEVERAGE
                && other.0 - shared / (1.0 + h) <= FAR_LEVERAGE
        };
        if chosen.len() < MOST_FAR_ROWS && !chosen.iter().any(near) {
            chosen.push((h, g, u));
        }
    }
    (chosen.iter().map(|c| c.1).collect(), ordinary, among_all)
}

/// Solves `matrix step = right`, along the constraint if there is one.
fn step_along(matrix: &[f64], right: &[f64], unit: Option<&[f64]>) -> Option<Vec<f64>> {
    let solver = cholesky::solver(right.len(), matrix).ok()?;
    let mut step = solver.solve(right).ok()?;
    if let Some(a) = unit {
        let v = solver.solve(a).ok()?;
        let lambda = dot(a, &step) / dot(a, &v);
        for (s, v) in step.iter_mut().zip(&v) {
            *s -= lambda * v;
        }
    }
    step.iter().all(|v| v.is_finite()).then_some(step)
}

/// Starts for each way in which the far rows can stand: settled by the others, or still undecided and leaning to
/// either side.
///
/// By the Cauchy-Binet formula `det(X' W X)` is the sum over all choices of `k` rows of the squared determinant of
/// those rows times their weights `p (1 - p)`. So the penalized likelihood, taken twice and exponentiated, is a sum
/// of terms that each have one peak. The terms of ordinary rows peak together. A far row parts the terms in two groups:
/// with it, where its chance stays away from 0 and 1, and without it.
///
/// The first start is the least squares solution where each ordinary row has log odds of 1 towards its own outcome
/// and each undecided far row has 1 or -1 with a large weight. From there the ordinary fit takes six steps with the
/// undecided rows held in place, and the points after three and six steps are starts as well. Where the predictors separate the ordinary
/// rows, those points lie farther out than any least squares solution.
fn starts_by_far_rows(
    z: &[Vec<f64>],
    y: &[bool],
    rows: &[Vec<usize>],
    (far, ordinary): (&[usize], &[bool]),
    unit: Option<&[f64]>,
) -> Vec<Vec<f64>> {
    const UNDECIDED_WEIGHT: f64 = 1e3;
    // So that every coefficient has a value when the settled rows are the only ones that know it.
    const SETTLED_WEIGHT: f64 = 1e-5;
    let k = z[0].len();
    // Without a far row this is the ordinary fit, whose steps are starts already.
    let held_steps = if far.is_empty() { 0 } else { 6 };
    let mut matrix = vec![0.0; k * k];
    let mut towards = vec![0.0; k];
    for (places, &ordinary) in rows.iter().zip(ordinary) {
        let weight = if ordinary { 1.0 } else { SETTLED_WEIGHT };
        let x = &z[places[0]];
        add_row(&mut matrix, x, weight * places.len() as f64);
        let more: f64 = places.iter().map(|&i| if y[i] { 1.0 } else { -1.0 }).sum();
        for (sum, x) in towards.iter_mut().zip(x) {
            *sum += weight * more * x;
        }
    }
    let mut starts = Vec::new();
    for undecided in 0..1_usize << far.len() {
        let members: Vec<&[f64]> = (far.iter().enumerate())
            .filter(|(bit, _)| undecided >> bit & 1 == 1)
            .map(|(_, &g)| z[rows[g][0]].as_slice())
            .collect();
        let mut near = matrix.clone();
        for x in &members {
            add_row(&mut near, x, UNDECIDED_WEIGHT);
        }
        for sides in 0..1_usize << members.len() {
            let side = |bit: usize| if sides >> bit & 1 == 1 { -1.0 } else { 1.0 };
            let mut right = towards.clone();
            for (bit, x) in members.iter().enumerate() {
                for (sum, x) in right.iter_mut().zip(*x) {
                    *sum += side(bit) * UNDECIDED_WEIGHT * x;
                }
            }
            let Some(mut c) = step_along(&near, &right, unit) else {
                continue;
            };
            starts.push(c.clone());
            for step in 1..=held_steps {
                let mut matrix = vec![0.0; k * k];
                let mut score = vec![0.0; k];
                for (row, &y) in z.iter().zip(y) {
                    let p = sigmoid(dot(row, &c));
                    add_row(&mut matrix, row, p * (1.0 - p));
                    for (sum, x) in score.iter_mut().zip(row) {
                        *sum += (f64::from(y) - p) * x;
                    }
                }
                for (bit, x) in members.iter().enumerate() {
                    let off = side(bit) - dot(x, &c);
                    add_row(&mut matrix, x, UNDECIDED_WEIGHT);
                    for (sum, x) in score.iter_mut().zip(*x) {
                        *sum += UNDECIDED_WEIGHT * off * x;
                    }
                }
                let Some(delta) = step_along(&matrix, &score, unit) else {
                    break;
                };
                for (c, d) in c.iter_mut().zip(&delta) {
                    *c += d;
                }
                if step % 3 == 0 {
                    starts.push(c.clone());
                }
            }
        }
    }
    starts
}

/// One start for each choice of as many distinct rows as there are free coefficients, where those choices are few.
///
/// The formula of [`starts_by_far_rows`] has one term for each choice. A fit of the chosen rows alone gives each row the
/// chance `(bought + 1/2) / (rows + 1)`, and there the climb starts.
fn starts_by_choice(z: &[Vec<f64>], y: &[bool], unit: Option<&[f64]>) -> Vec<Vec<f64>> {
    const MOST_CHOICES: usize = 200;
    let k = z[0].len();
    let rows = distinct_rows(z);
    let size = k - usize::from(unit.is_some());
    if size == 0 || size > rows.len() {
        return Vec::new();
    }
    let mut choices = 1;
    for i in 0..size.min(rows.len() - size) {
        choices = choices * (rows.len() - i) / (i + 1);
        if choices > MOST_CHOICES {
            return Vec::new();
        }
    }
    let log_odds: Vec<f64> = rows
        .iter()
        .map(|places| {
            let bought = places.iter().filter(|&&i| y[i]).count() as f64;
            ((bought + 0.5) / (places.len() as f64 - bought + 0.5)).ln()
        })
        .collect();
    let mut starts = Vec::new();
    let mut chosen: Vec<usize> = (0..size).collect();
    loop {
        let mut matrix = vec![0.0; k * k];
        let mut right = vec![0.0; k];
        if let Some(a) = unit {
            add_row(&mut matrix, a, 1.0);
        }
        for &g in &chosen {
            let x = &z[rows[g][0]];
            add_row(&mut matrix, x, 1.0);
            for (sum, x) in right.iter_mut().zip(x) {
                *sum += log_odds[g] * x;
            }
        }
        starts.extend(step_along(&matrix, &right, None));
        // The next choice in order: the last place that can still move up, and the ones after it next to it.
        let Some(at) = (0..size).rfind(|&at| chosen[at] < rows.len() - size + at) else {
            break;
        };
        chosen[at] += 1;
        for later in at + 1..size {
            chosen[later] = chosen[later - 1] + 1;
        }
    }
    starts
}

/// The distinct rows of which one alone has at least a twentieth of its own fitted value, at most the 40 highest.
///
/// Far rows and the rows of a rare dummy are often such rows.
fn heavy_rows<'a>(rows: &'a [Vec<usize>], leverages: &[f64]) -> Vec<&'a Vec<usize>> {
    const HEAVY: f64 = 0.05;
    const MOST_HEAVY_ROWS: usize = 40;
    let mut heavy: Vec<(f64, &Vec<usize>)> = (leverages.iter().copied())
        .zip(rows)
        .filter(|(h, _)| *h >= HEAVY)
        .collect();
    heavy.sort_by(|a, b| b.0.total_cmp(&a.0));
    heavy.truncate(MOST_HEAVY_ROWS);
    heavy.into_iter().map(|(_, places)| places).collect()
}

/// The leverage of each row when only the choices of `k` rows with the row at `places` count, or only those without it.
///
/// The leverage `h` of a row is the share of the choices that hold it, each weighed by its term of the determinant (see
/// [`starts_by_far_rows`]). With `g` the entry of the hat matrix for two rows, the share of the one is `h_i - g^2 / h`
/// among the choices with the other and `h_i + g^2 / (1 - h)` among those without. They still add up to `k` (derived
/// here). The first call decides which of the two it is: the smaller part.
fn turned_leverages(
    z: &[Vec<f64>],
    y: &[bool],
    c: &[f64],
    places: &[usize],
    joins: &mut Option<bool>,
) -> Option<Vec<f64>> {
    let state = evaluate_firth_state(z, y, c).ok()?;
    let weight = |i: usize| state.p[i] * (1.0 - state.p[i]);
    let count = places.len() as f64;
    let mut turned = vec![0.0; c.len()];
    (state.solver)
        .solve_lower_into(&z[places[0]], &mut turned)
        .ok()?;
    let own = dot(&turned, &turned);
    let share = count * weight(places[0]) * own;
    let joins = *joins.get_or_insert(share <= 0.5);
    // Without a row that every choice needs there is no choice left.
    if own <= 0.0 || (!joins && 1.0 - share < 1e-9) {
        return None;
    }
    let change = if joins {
        -1.0 / own
    } else {
        count * weight(places[0]) / (1.0 - share)
    };
    let mut u = vec![0.0; c.len()];
    let mut leverages = Vec::with_capacity(z.len());
    for (i, row) in z.iter().enumerate() {
        state.solver.solve_lower_into(row, &mut u).ok()?;
        let h = weight(i) * (dot(&u, &u) + change * dot(&u, &turned).powi(2));
        leverages.push(h.clamp(0.0, 1.0));
    }
    for &i in places {
        leverages[i] = if joins { 1.0 / count } else { 0.0 };
    }
    Some(leverages)
}

/// The penalized fit with the leverages held at `h`, which has one maximum, by a few steps from `c`.
fn climb_with_leverages(
    z: &[Vec<f64>],
    y: &[bool],
    h: &[f64],
    c: &mut Vec<f64>,
    unit: Option<&[f64]>,
) {
    const MOST_STEPS: usize = 6;
    let k = c.len();
    let value = |c: &[f64]| -> f64 {
        (z.iter().zip(y).zip(h))
            .map(|((row, &y), h)| {
                let eta = dot(row, c);
                (f64::from(y) + 0.5 * h) * eta - (1.0 + h) * softplus(eta)
            })
            .sum()
    };
    let mut height = value(c);
    for _ in 0..MOST_STEPS {
        let mut matrix = vec![0.0; k * k];
        let mut score = vec![0.0; k];
        for ((row, &y), h) in z.iter().zip(y).zip(h) {
            let p = sigmoid(dot(row, c));
            add_row(&mut matrix, row, (1.0 + h) * p * (1.0 - p));
            for (sum, x) in score.iter_mut().zip(row) {
                *sum += (f64::from(y) - p + h * (0.5 - p)) * x;
            }
        }
        let Some(step) = step_along(&matrix, &score, unit) else {
            return;
        };
        let longest = step.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let mut scale = (5.0 / longest).min(1.0);
        let (next, found) = loop {
            let next: Vec<f64> = c.iter().zip(&step).map(|(c, d)| c + scale * d).collect();
            let found = value(&next);
            if found > height {
                break (next, found);
            }
            scale *= 0.5;
            if scale < 1e-6 {
                return;
            }
        };
        let gain = found - height;
        (*c, height) = (next, found);
        if gain < 1e-3 {
            return;
        }
    }
}

/// Starts in which the part of one of the `heavy` rows in the maximum at `c` is turned.
///
/// A dummy that is 1 in three rows needs one of them in every choice of `k` rows, and which one it is can make a maximum
/// of its own. So where few choices hold a row only those are kept, and otherwise only those without it. Up to
/// three rounds climb towards the maximum of what is kept, and the climb over all choices starts there.
fn starts_by_turning(
    z: &[Vec<f64>],
    y: &[bool],
    heavy: &[&Vec<usize>],
    from: &[f64],
    unit: Option<&[f64]>,
) -> Vec<Vec<f64>> {
    let mut starts = Vec::new();
    for places in heavy {
        let mut c = from.to_vec();
        let mut joins = None;
        for _ in 0..3 {
            let Some(h) = turned_leverages(z, y, &c, places, &mut joins) else {
                break;
            };
            climb_with_leverages(z, y, &h, &mut c, unit);
        }
        if c != from {
            starts.push(c);
        }
    }
    starts
}

/// The curvature that the penalty adds, along the constraint if there is one.
///
/// In the coordinates where `X' W X` is the identity the second derivative of the penalized log likelihood is
/// `B - I`, with `u` the row, `h = w u'u`, `q = 1 - 2 p` and
/// `B = 0.5 sum h (q^2 - 2 w) u u' - 0.5 <T_a, T_b>`, `T_a = sum w q u_a u u'`. Differentiating
/// `0.5 ln det(X' W X)` twice gives it (derived here).
fn penalty_curvature(z: &[Vec<f64>], state: &FirthState, unit: Option<&[f64]>) -> Option<Vec<f64>> {
    let k = z[0].len();
    let mut u = vec![0.0; k];
    let mut b = vec![0.0; k * k];
    let mut t = vec![0.0; k * k * k];
    for (row, &p) in z.iter().zip(&state.p) {
        let (w, q) = (p * (1.0 - p), 1.0 - 2.0 * p);
        state.solver.solve_lower_into(row, &mut u).ok()?;
        let share = 0.5 * w * dot(&u, &u) * (q * q - 2.0 * w);
        for i in 0..k {
            for j in 0..k {
                b[i * k + j] += share * u[i] * u[j];
                let pair = w * q * u[i] * u[j];
                for l in 0..k {
                    t[(i * k + j) * k + l] += pair * u[l];
                }
            }
        }
    }
    for i in 0..k {
        for j in 0..=i {
            let square = dot(
                &t[i * k * k..(i + 1) * k * k],
                &t[j * k * k..(j + 1) * k * k],
            );
            let value = 0.5 * (b[i * k + j] + b[j * k + i]) - 0.5 * square;
            b[i * k + j] = value;
            b[j * k + i] = value;
        }
    }
    if let Some(a) = unit {
        state.solver.solve_lower_into(a, &mut u).ok()?;
        let norm = l2_norm(&u);
        u.iter_mut().for_each(|v| *v /= norm);
        let by: Vec<f64> = (0..k).map(|i| dot(&b[i * k..(i + 1) * k], &u)).collect();
        let both = dot(&by, &u);
        for i in 0..k {
            for j in 0..k {
                b[i * k + j] += both * u[i] * u[j] - by[i] * u[j] - u[i] * by[j];
            }
        }
    }
    Some(b)
}

/// The direction in which a point without slope still curves upwards, or `None` at a maximum.
fn rising_direction(z: &[Vec<f64>], state: &FirthState, unit: Option<&[f64]>) -> Option<Vec<f64>> {
    let k = z[0].len();
    let mut u = vec![0.0; k];
    // `B - I` is at most `sum (h q^2 - h w - w) u u'`, so where no row has a positive term this is a maximum.
    let may_rise = z.iter().zip(&state.p).any(|(row, &p)| {
        let (w, q) = (p * (1.0 - p), 1.0 - 2.0 * p);
        state.solver.solve_lower_into(row, &mut u).is_err() || {
            let own = dot(&u, &u);
            own * q * q > 1.0 + w * own
        }
    });
    if !may_rise {
        return None;
    }
    let b = penalty_curvature(z, state, unit)?;
    let (values, vectors) = crate::measure::jacobi_symmetric_eigen(&b, k).ok()?;
    if values[0] <= 1.0 + 1e-7 {
        return None;
    }
    state.solver.solve_upper(&vectors[0]).ok()
}

/// The Newton step with the whole curvature, for a score along the constraint, where that curvature is one of a maximum.
fn full_newton_step(
    z: &[Vec<f64>],
    state: &FirthState,
    score: &[f64],
    unit: Option<&[f64]>,
) -> Option<Vec<f64>> {
    let k = score.len();
    let mut matrix = penalty_curvature(z, state, unit)?;
    for (at, v) in matrix.iter_mut().enumerate() {
        *v = if at % (k + 1) == 0 { 1.0 - *v } else { -*v };
    }
    let mut right = vec![0.0; k];
    state.solver.solve_lower_into(score, &mut right).ok()?;
    let step = cholesky::solver(k, &matrix).ok()?.solve(&right).ok()?;
    state.solver.solve_upper(&step).ok()
}

/// How a climb ended.
enum Climb {
    /// At a point without slope.
    Settled(FirthSolution),
    /// Next to a point that an earlier climb settled at.
    Known,
    /// Before it settled, at this place and height.
    Open(Vec<f64>, f64, Error),
}

/// The penalized likelihood of one data set, on the constraint if there is one, and what the climbs found so far.
struct FirthSearch<'a> {
    z: &'a [Vec<f64>],
    y: &'a [bool],
    constraint: Option<LinearConstraint<'a>>,
    unit: Option<Vec<f64>>,
    half_log_det_at_zero: f64,
    known: Vec<Vec<f64>>,
    /// The heights and places of the maxima among them.
    maxima: Vec<(f64, Vec<f64>)>,
    best: Option<FirthSolution>,
    /// The highest point of the climbs that did not settle, and why the first one did not.
    unsettled: f64,
    refusal: Option<Error>,
}

impl<'a> FirthSearch<'a> {
    fn new(
        z: &'a [Vec<f64>],
        y: &'a [bool],
        constraint: Option<LinearConstraint<'a>>,
        half_log_det_at_zero: f64,
    ) -> Self {
        Self {
            z,
            y,
            constraint,
            unit: None,
            half_log_det_at_zero,
            known: Vec::new(),
            maxima: Vec::new(),
            best: None,
            unsettled: f64::NEG_INFINITY,
            refusal: None,
        }
    }

    /// Climbs from `c` until it settles, or for `steps` steps.
    fn climb(&self, mut c: Vec<f64>, steps: usize) -> Climb {
        let mut state = match evaluate_firth_state(self.z, self.y, &c) {
            Ok(state) => state,
            Err(error) => return Climb::Open(c, f64::NEG_INFINITY, error),
        };
        match self.climb_from(&mut c, &mut state, steps) {
            Ok(Some(iterations)) => Climb::Settled(FirthSolution {
                c,
                state,
                half_log_det_at_zero: self.half_log_det_at_zero,
                iterations,
            }),
            Ok(None) => Climb::Known,
            Err(error) => Climb::Open(c, state.pen_ll, error),
        }
    }

    /// Moves `c` upwards. The number of steps when it settled, or `None` next to a point of `known`.
    fn climb_from(
        &self,
        c: &mut Vec<f64>,
        state: &mut FirthState,
        steps: usize,
    ) -> Result<Option<usize>, Error> {
        let (z, y, constraint) = (self.z, self.y, &self.constraint);
        let constraint_vec = self.unit.as_deref();
        const MAX_HALVINGS: usize = 40;
        const MIN_FALLBACK_SCALE: f64 = 1.0 / 1024.0;
        const MAX_CONSECUTIVE_FALLBACKS: usize = 10;
        const SLOW: usize = 40;

        let n = z.len();
        let k = c.len();
        let mut scratch = vec![0.0; k];
        let score_scale = (n as f64).max(1.0);
        let mut converged = false;
        let mut iterations = 0usize;
        let mut consecutive_fallbacks = 0usize;
        let mut last: Option<(Vec<f64>, Vec<f64>)> = None;

        for _ in 0..steps {
            let is_known = |known: &Vec<f64>| {
                (known.iter().zip(c.iter())).all(|(k, c)| (k - c).abs() <= 1e-5 * (1.0 + k.abs()))
            };
            if self.known.iter().any(is_known) {
                return Ok(None);
            }
            let (delta, eff_score) =
                firth_step_and_score(z, y, state, constraint_vec, &mut scratch)?;
            let max_delta = delta.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let max_score = eff_score.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let step_tol = 1e-10_f64
                .max(8.0 * (k as f64) * state.solver.condition() * (f64::EPSILON * 0.5))
                .min(1e-6);
            let stationary = max_score <= 1e-10
                && delta
                    .iter()
                    .zip(c.iter())
                    .all(|(step, value)| step.abs() <= 1e-9 * value.abs().max(1.0));
            if max_delta < step_tol && max_score < 1e-7 * score_scale {
                converged = true;
                break;
            }

            // Without the curvature of the penalty the steps shrink slowly at a flat maximum.
            let full = (iterations >= SLOW)
                .then(|| full_newton_step(z, state, &eff_score, constraint_vec))
                .flatten();
            let delta = full.unwrap_or(delta);
            let max_delta = delta.iter().fold(0.0_f64, |m, v| m.max(v.abs()));

            let max_step = c.iter().fold(5.0_f64, |bound, x| bound.max(0.1 * x.abs()));
            let step_dir: Vec<f64> = if max_delta > max_step {
                let factor = max_step / max_delta;
                delta.iter().map(|v| v * factor).collect()
            } else {
                // The curvature in use lacks that of the penalty. Where the true one is larger, full steps swing across the
                // maximum. The last step and the change of the next one show by how much, and the step is shortened.
                let swing = last.as_ref().map_or(0.0, |(from, step)| {
                    let (mut turned, mut moved) = (0.0, 0.0);
                    for i in 0..k {
                        let way: f64 = c[i] - from[i];
                        turned += way * (step[i] - delta[i]);
                        moved += way * way;
                    }
                    turned / moved
                });
                last = Some((c.clone(), delta.clone()));
                if swing > 1.5 {
                    delta.iter().map(|v| v / swing).collect()
                } else {
                    delta
                }
            };

            let strict_tol = 16.0 * (k as f64) * f64::EPSILON * (1.0 + state.pen_ll.abs());
            let before_noise = firth_pen_ll_noise(k, state);
            let mut scale = 1.0_f64;
            let mut accepted = false;
            let mut fallback: Option<(Vec<f64>, FirthState)> = None;

            for halving in 0..MAX_HALVINGS {
                let mut candidate: Vec<f64> = c
                    .iter()
                    .zip(&step_dir)
                    .map(|(ci, si)| ci + scale * si)
                    .collect();
                onto_constraint(&mut candidate, constraint, constraint_vec);
                if candidate != *c
                    && candidate.iter().all(|v| v.is_finite())
                    && let Ok(cand_state) = evaluate_firth_state(z, y, &candidate)
                {
                    if cand_state.pen_ll >= state.pen_ll - strict_tol {
                        *c = candidate;
                        *state = cand_state;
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
                                constraint_vec,
                                &mut scratch,
                            )
                        {
                            let cand_max_score =
                                cand_score.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                            if cand_max_score < max_score {
                                *c = candidate;
                                *state = cand_state;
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
                if stationary || (max_delta < step_tol.max(1e-8) && max_score < 1e-6 * score_scale)
                {
                    converged = true;
                    break;
                }
                if let Some((fb_c, fb_state)) = fallback
                    && fb_c != *c
                {
                    consecutive_fallbacks += 1;
                    if consecutive_fallbacks > MAX_CONSECUTIVE_FALLBACKS {
                        if max_delta < step_tol.max(1e-7) && max_score < 1e-5 * score_scale {
                            converged = true;
                            break;
                        }
                        return Err(crate::Error::search_failed(NOT_CONVERGED));
                    }
                    *c = fb_c;
                    *state = fb_state;
                } else {
                    return Err(crate::Error::search_failed(NOT_CONVERGED));
                }
            }
        }

        if !converged {
            let (delta, eff_score) =
                firth_step_and_score(z, y, state, constraint_vec, &mut scratch)?;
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
        Ok(Some(iterations))
    }

    /// Climbs from `c` and keeps what is better. At a point that is no maximum it steps off to both sides.
    fn follow(&mut self, c: Vec<f64>) {
        const MOST_CLIMBS: usize = 64;
        let k = c.len();
        let mut waiting = vec![c];
        let mut climbs = 0;
        while let Some(c) = waiting.pop() {
            climbs += 1;
            let found = match self.climb(c, MAX_FIRTH_STEPS) {
                Climb::Known => continue,
                Climb::Open(_, height, error) => {
                    self.unsettled = self.unsettled.max(height);
                    self.refusal.get_or_insert(error);
                    continue;
                }
                Climb::Settled(found) => found,
            };
            self.known.push(found.c.clone());
            let height = found.state.pen_ll;
            if let Some(direction) = rising_direction(self.z, &found.state, self.unit.as_deref()) {
                let mut left = false;
                for side in [1.0, -1.0] {
                    let mut size = side;
                    for _ in 0..20 {
                        let mut next: Vec<f64> = (found.c.iter().zip(&direction))
                            .map(|(c, d)| c + size * d)
                            .collect();
                        onto_constraint(&mut next, &self.constraint, self.unit.as_deref());
                        if let Ok(state) = evaluate_firth_state(self.z, self.y, &next)
                            && state.pen_ll
                                > height
                                    + firth_pen_ll_noise(k, &state)
                                    + firth_pen_ll_noise(k, &found.state)
                        {
                            left = true;
                            if climbs + waiting.len() < MOST_CLIMBS {
                                waiting.push(next);
                            } else {
                                self.unsettled = self.unsettled.max(state.pen_ll);
                            }
                            break;
                        }
                        size *= 0.5;
                    }
                }
                if left {
                    continue;
                }
            }
            self.maxima.push((height, found.c.clone()));
            // An equal maximum changes nothing, so that the answer keeps the digits of the search from zero.
            let is_better = self.best.as_ref().is_none_or(|best| {
                height
                    > best.state.pen_ll
                        + firth_pen_ll_noise(k, &best.state)
                        + firth_pen_ll_noise(k, &found.state)
            });
            if is_better {
                self.best = Some(found);
            }
        }
    }
}

const MAX_FIRTH_STEPS: usize = 500;

impl FirthSearch<'_> {
    /// Climbs from the starts that a few steps show to be worth it.
    fn follow_the_best_of(&mut self, starts: impl IntoIterator<Item = Vec<f64>>) {
        const FIRST_STEPS: usize = 4;
        const MOST_FOLLOWED: usize = 8;
        let mut open: Vec<(f64, Vec<f64>)> = Vec::new();
        for mut start in starts {
            onto_constraint(&mut start, &self.constraint, self.unit.as_deref());
            match self.climb(start, FIRST_STEPS) {
                Climb::Settled(found) => open.push((found.state.pen_ll, found.c)),
                Climb::Open(c, height, _) if height.is_finite() => open.push((height, c)),
                _ => {}
            }
        }
        open.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut followed = 0;
        let mut passed: Vec<Vec<f64>> = Vec::new();
        for (_, c) in open {
            // Within a fifth of a standard error of a point that was followed, or that a climb ended at.
            let near = |other: &Vec<f64>| {
                let apart: Vec<f64> = other.iter().zip(&c).map(|(a, b)| a - b).collect();
                let square = |row: &Vec<f64>| {
                    let p = sigmoid(dot(row, &c));
                    p * (1.0 - p) * dot(row, &apart).powi(2)
                };
                self.z.iter().map(square).sum::<f64>() <= 0.04
            };
            if followed < MOST_FOLLOWED && !passed.iter().chain(&self.known).any(near) {
                followed += 1;
                passed.push(c.clone());
                self.follow(c);
            }
        }
    }
}

/// The best maximum of the penalized likelihood that a fixed set of starts reaches: zero, the first steps of the
/// ordinary fit, one start for each way in which far rows can stand, one for each choice of rows in very small data,
/// `also`, and then up to three rounds of starts in which one heavy row turns its part in a maximum found before.
///
/// The first step of the ordinary fit is also the first step of the search from zero.
fn solve_firth_standardized(
    z: &[Vec<f64>],
    y: &[bool],
    constraint: Option<LinearConstraint<'_>>,
    also: &[Vec<f64>],
) -> Result<FirthSolution, Error> {
    const ORDINARY_STEPS: usize = 8;
    const TURNING_ROUNDS: usize = 3;
    const MOST_TURNED: usize = 4;
    let k = z[0].len();
    let mut unit: Option<Vec<f64>> = None;
    if let Some(ref con) = constraint {
        match con {
            LinearConstraint::Coordinate(col) => {
                let mut e = vec![0.0; k];
                e[*col] = 1.0;
                unit = Some(e);
            }
            LinearConstraint::Hyperplane(a) => {
                let norm = l2_norm(a);
                if !norm.is_finite() || norm == 0.0 {
                    return Err(crate::Error::out_of_range(OVERFLOW));
                }
                unit = Some(a.iter().map(|v| v / norm).collect());
            }
        }
    }

    let zero = vec![0.0; k];
    let half_log_det_at_zero = evaluate_firth_state(z, y, &zero)?.solver.half_log_det();
    let mut search = FirthSearch::new(z, y, constraint, half_log_det_at_zero);
    search.unit = unit.clone();
    let unit = unit.as_deref();
    search.follow(zero.clone());

    let mut c = zero;
    for step in 1..=ORDINARY_STEPS {
        let Ok(state) = evaluate_firth_state(z, y, &c) else {
            break;
        };
        let mut score = vec![0.0; k];
        for ((row, &yi), &pi) in z.iter().zip(y).zip(&state.p) {
            for (sum, x) in score.iter_mut().zip(row) {
                *sum += x * (f64::from(yi) - pi);
            }
        }
        let Ok((delta, _)) = constrained_step(&state, score, unit) else {
            break;
        };
        let mut scale = 1.0_f64;
        let next = loop {
            let mut next: Vec<f64> = c.iter().zip(&delta).map(|(c, d)| c + scale * d).collect();
            onto_constraint(&mut next, &search.constraint, unit);
            let ll = likelihood(z, y, &next);
            if ll.is_finite() && ll >= state.ll {
                break Some(next);
            }
            scale *= 0.5;
            if scale < 1e-9 {
                break None;
            }
        };
        let Some(next) = next else {
            break;
        };
        let moved = next
            .iter()
            .zip(&c)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        c = next;
        if step > 1 {
            search.follow(c.clone());
        }
        if moved < 1e-6 {
            break;
        }
    }

    let rows = distinct_rows(z);
    let (far, ordinary, leverages) = far_rows(z, &rows);
    let starts = (starts_by_far_rows(z, y, &rows, (&far, &ordinary), unit).into_iter())
        .chain(starts_by_choice(z, y, unit))
        .chain(also.iter().cloned());
    search.follow_the_best_of(starts);

    let mut heavy = heavy_rows(&rows, &leverages);
    // The far rows had a start for every way in which they can stand.
    if (heavy.iter()).all(|places| far.iter().any(|&g| rows[g] == **places)) {
        heavy.clear();
    }
    let mut turned = 0;
    for _ in 0..TURNING_ROUNDS {
        // From the best maxima that were not used yet.
        let mut from = search.maxima.split_off(turned.min(search.maxima.len()));
        from.sort_by(|a, b| b.0.total_cmp(&a.0));
        turned += from.len();
        let starts: Vec<Vec<f64>> = (from.iter().take(MOST_TURNED))
            .flat_map(|(_, c)| starts_by_turning(z, y, &heavy, c, unit))
            .collect();
        search.maxima.append(&mut from);
        if starts.is_empty() {
            break;
        }
        search.follow_the_best_of(starts);
    }

    let Some(mut best) = search.best else {
        return Err(search
            .refusal
            .unwrap_or(crate::Error::search_failed(NOT_CONVERGED)));
    };
    if search.unsettled > best.state.pen_ll + firth_pen_ll_noise(k, &best.state) {
        return Err(crate::Error::search_failed(NOT_CONVERGED));
    }

    (best.c, best.state) = last_steps(z, y, best.c, best.state, (&search.constraint, unit));
    Ok(best)
}

/// The coefficients after the last steps to the maximum, taken for as long as they come closer.
///
/// The search stops at a step below `1e-10`, which a very small effect in a long file would show, and coefficients that
/// were stored in the units of the caller come back rounded.
fn last_steps(
    z: &[Vec<f64>],
    y: &[bool],
    mut c: Vec<f64>,
    mut state: FirthState,
    (constraint, unit): (&Option<LinearConstraint<'_>>, Option<&[f64]>),
) -> (Vec<f64>, FirthState) {
    const LAST_STEPS: usize = 4;
    let largest = |v: &[f64]| v.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut scratch = vec![0.0; c.len()];
    let mut here = firth_step_and_score(z, y, &state, unit, &mut scratch);
    for _ in 0..LAST_STEPS {
        let Ok((delta, score)) = &here else {
            break;
        };
        let mut next: Vec<f64> = c.iter().zip(delta).map(|(c, d)| c + d).collect();
        onto_constraint(&mut next, constraint, unit);
        let Ok(next_state) = evaluate_firth_state(z, y, &next) else {
            break;
        };
        let after = firth_step_and_score(z, y, &next_state, unit, &mut scratch);
        if !(after.as_ref()).is_ok_and(|(_, after)| largest(after) < 0.5 * largest(score)) {
            break;
        }
        (c, state, here) = (next, next_state, after);
    }
    (c, state)
}

/// Fit Firth-type Jeffreys-prior bias-reduced penalized logistic regression.
///
/// Maximizes the penalized log likelihood `ell*(beta) = ell(beta) + 0.5 * ln det(X' W X)` by
/// solving the modified score equation `U*(beta) = X' (y - p + h (0.5 - p)) = 0` in centered
/// and scaled coordinates with damped Newton-Fisher steps and step-halving line search.
///
/// This likelihood can have several maxima, above all when one value of a predictor lies far from the others, such
/// as one visitor with 51 visits among visitors with 0 or 2. In one maximum such a row is almost certain and the others
/// decide, in others it is not. The search starts from zero, from the first steps of the ordinary fit, and from each such
/// case for the five farthest rows, where rows next to each other count as one. Where there are at most 200 choices
/// of as many different rows as there are coefficients, it also starts from the fit of each choice that has one, with
/// the outcomes of equal rows counted together. The rows of a
/// rare dummy, one that is 1 in a few rows only, make several maxima as well: one of them stays undecided, and it can
/// be any. So the search takes the best maxima it found, changes the part of one such row at a time and climbs again,
/// for a few rounds. It follows the starts that a few steps show to be the best, checks that it ended on a maximum,
/// but for rounding, and keeps the highest.
///
/// A higher maximum can still be missed: look at values far from the rest and at rare dummies first. Two maxima can
/// also be equally high with different coefficients, and the answer is one of them.
///
/// Unlike unpenalized [`fit`], `fit_firth` produces finite, bias-reduced estimates under both
/// complete and quasi-complete separation, and reduces finite-sample bias on sparse binary
/// indicators (such as 1 to 3 outcomes in a group). Pair with [`firth_profile_lr`] for
/// profile penalized likelihood-ratio tests that avoid the
/// Hauck-Donner loss of Wald power under separation.
///
/// Every row counts as independent, as in [`fit`]: see
/// [Rows that belong together](crate#rows-that-belong-together).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): outcomes do not contain both
///   `false` and `true`, `n <= k`, or the prepared design is malformed.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): a predictor next to an
///   intercept is constant or varies only by rounding (see
///   [predictor precision](crate::panel#predictor-precision)).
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
    let sol = solve_firth_standardized(&std_design.design, y, None, &[])?;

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
    let mut null_c = vec![0.0; k];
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
        null_c[0] = ((ones as f64 + 0.5 * k as f64) / (zeros as f64 + 0.5 * k as f64)).ln();
        (null_z, k - 1)
    } else {
        let null_z = -(n as f64) * 2.0_f64.ln() + sol.half_log_det_at_zero;
        (null_z, k)
    };
    let null_pen_ll_orig = null_pen_ll_z + log_det_shift;
    let plr = (2.0 * gain(&std_design.design, y, &null_c, &sol.c, true)?).max(0.0);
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
/// The search is that of [`fit_firth`] and starts from `fit` as well. If it misses a better maximum of the model
/// without the term, `statistic` is too large. If `fit` itself is not the best maximum, `statistic` can be too small.
///
/// Every row counts as independent: see [Rows that belong together](crate#rows-that-belong-together).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `term_index >= k`, `fit` is not
///   converged or does not match `prepared` (term names, length, observation count, `predictions`
///   length, `base_rate`, finite `log_likelihood` / `penalized_log_likelihood` / coefficients, or
///   consistency of `fit` coefficients, likelihoods, and Firth score stationarity with
///   `prepared`), or `prepared` fails validation.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): a predictor of `prepared` next
///   to an intercept is constant or varies only by rounding, as in [`fit_firth`].
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): the likelihood-ratio statistic or
///   back-transformed constraint overflows binary64.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) /
///   [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed): the constrained optimization
///   could not be solved or did not converge, or the search found more than `fit` has, which is then not the maximum.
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
    let expected_pen_ll = fit_state.pen_ll + log_det_shift;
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
    let design = &std_design.design;
    let (c_fit, _) = last_steps(design, &prepared.outcomes, c_fit, fit_state, (&None, None));

    let (restricted, constrained_pen_ll) = if k == 1 {
        let zero_state = evaluate_firth_state(&std_design.design, &prepared.outcomes, &[0.0])?;
        (vec![0.0], zero_state.pen_ll)
    } else if std_design.has_intercept && term_index == 0 {
        let t = std_design.intercept_row();
        if t.iter().any(|v| !v.is_finite()) {
            return Err(crate::Error::out_of_range(OVERFLOW));
        }
        let sol = solve_firth_standardized(
            &std_design.design,
            &prepared.outcomes,
            Some(LinearConstraint::Hyperplane(&t)),
            std::slice::from_ref(&c_fit),
        )?;
        (sol.c, sol.state.pen_ll)
    } else {
        let sol = solve_firth_standardized(
            &std_design.design,
            &prepared.outcomes,
            Some(LinearConstraint::Coordinate(term_index)),
            std::slice::from_ref(&c_fit),
        )?;
        (sol.c, sol.state.pen_ll)
    };

    let constrained_pen_ll_orig = constrained_pen_ll + log_det_shift;
    if !(2.0 * (fit.penalized_log_likelihood - constrained_pen_ll_orig)).is_finite() {
        return Err(crate::Error::out_of_range(
            "The Firth profile likelihood-ratio statistic overflows.",
        ));
    }
    // An effect that moves no row by more than rounding is none.
    let is_none = std_design.design.iter().all(|row| {
        let (with, without) = (dot(row, &c_fit), dot(row, &restricted));
        (with - without).abs() <= 1e-12 * (1.0 + with.abs())
    });
    let diff = if is_none {
        0.0
    } else {
        gain(
            &std_design.design,
            &prepared.outcomes,
            &restricted,
            &c_fit,
            true,
        )?
    };
    let pen_tol = 1e-6 * (1.0 + expected_pen_ll.abs() + log_det_shift.abs()) + scale0 * n_f * 1e-12;
    if (fit.penalized_log_likelihood - expected_pen_ll).abs() > pen_tol {
        return Err(invalid(
            "The Firth fit penalized log likelihood does not match the prepared data.",
        ));
    }
    if diff < -pen_tol {
        return Err(crate::Error::search_failed(
            "The Firth fit lies under its own fit without this term, so it is not the maximum.",
        ));
    }
    if k > 1 {
        // From the best point without this term a climb with all terms must not end above the fit.
        let mut search = FirthSearch::new(&std_design.design, &prepared.outcomes, None, 0.0);
        search.known.push(c_fit);
        search.follow(restricted);
        if (search.best).is_some_and(|b| b.state.pen_ll + log_det_shift > expected_pen_ll + pen_tol)
        {
            return Err(crate::Error::search_failed(
                "The Firth fit is not the maximum: a search from its own fit without this term ends higher.",
            ));
        }
    }
    let statistic = (2.0 * diff).max(0.0);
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
/// A probability is [compared as stored](crate#numbers-as-stored) with the cutoff.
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
