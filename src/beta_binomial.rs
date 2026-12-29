//! Supplied-prior beta-binomial response counts for one comparable group.
//!
//! Binary outcomes are conditionally independent at a common response rate.
//! Callers choose the prior, observation group and eligible trials. Future trials
//! must use the same rate. No prior fitting, group pooling or causal lift is inferred.
//! Rate uncertainty and future count variation are separate outputs.
//!
//! The prior is Beta(`alpha`, `beta`). `alpha` pairs with successes and `beta`
//! with failures: observing `successes` in `trials` gives the posterior
//! Beta(`alpha + successes`, `beta + trials - successes`). The prior mean of the
//! rate is `alpha / (alpha + beta)`.
//!
//! Counts may reach `2^53 - 1`. Predictive mass may underflow to zero; use
//! `log_pmf` for a rare event's finite log mass. Intervals are equal-tailed.
//!
//! # Numerical limits
//!
//! `Predictive::log_pmf` and `Predictive::pmf` sum log-scale terms and also sum
//! their absolute values (the scale). They refuse when the worst-case rounding
//! bound `32 * f64::EPSILON * (1 + scale)` exceeds `1e-8`, which happens at a
//! scale of about 1.4 million. This guard is a proof bound, not a measured
//! error. Up to 128 future trials, the rising-factorial sum has at most 192
//! terms, each below 1,455 in magnitude, so the guard cannot trip there. Above
//! 128 future trials, `log_pmf` evaluates two exact algebraic decompositions
//! and keeps the one with the smaller scale:
//!
//! - a count-paired Stirling form (`ln(Gamma(a+k)/k!) + ln(Gamma(b+m)/m!) -
//!   ln(Gamma(a+b+n)/n!) - ln B(a, b)`), whose scale stays small when the prior
//!   or posterior shapes are moderate and the future trial count `n` is huge
//!   (up to `MAX_EXACT_COUNT`);
//! - a shape-paired binomial-plus-overdispersion form (`ln C(n, k) +
//!   k ln(a/(a+b)) + m ln(b/(a+b)) + delta_Gamma(a, k) + delta_Gamma(b, m) -
//!   delta_Gamma(a + b, n)`, where `delta_Gamma(x, t) = ln(Gamma(x + t) /
//!   Gamma(x)) - t ln(x)` uses cancellation-free `ln(1 + u) - u` series), whose
//!   scale stays small when a large observed history makes `a + b` large while
//!   `n` is moderate.
//!
//! Example: the prior (1, 1) updated with 500 successes in 100,000 trials gives
//! the posterior (501, 99501). The shape-paired decomposition answers `pmf` and
//! `log_pmf` accurately across 129, 250, 500, 1,000, 10,000 and 100,000 future
//! trials under the same `1e-8` rounding proof. Extreme inputs where both
//! decompositions exceed the `1e-8` rounding bound (for example prior
//! `(1e16, 1e16)` at 1,000,000 future trials, or `(501, 99501)` at 1,000,000
//! future trials where the scale exceeds 1.4 million) still refuse.
//! `Posterior::credible_interval` applies the same guard to the front factor of
//! its tail evaluation.
//!
//! When the guard refuses, `Predictive::moments` can still answer. Other outputs refuse when a
//! result is not finite or falls outside its valid range, for example a variance that rounds to
//! zero.
//!
//! For [`Posterior::credible_interval`], sample sizes with a uniform `Beta(1, 1)`
//! prior meet this tail guard early at large counts: at 1,500,000 trials it answers
//! at a 0.67% success rate and refuses at 20%; at 2,000,000 trials it refuses at 0.2%; from
//! 3,000,000 trials it refuses at every tested rate. A refusal does not mean there is anything
//! wrong with the data.
//!
//! # Sources
//!
//! J. G. Skellam, 1948, "A Probability Distribution Derived from the Binomial
//! Distribution by Regarding the Probability of Success as Variable between the
//! Sets of Trials", Journal of the Royal Statistical Society Series B 10(2),
//! 257-261. <https://doi.org/10.1111/j.2517-6161.1948.tb00014.x>. Not opened. This crate
//! computes the predictive distribution as the beta-binomial distribution of the success count,
//! with the posterior shapes of Gelman and others as its beta shapes.
//!
//! Andrew Gelman, John B. Carlin, Hal S. Stern, David B. Dunson, Aki Vehtari and
//! Donald B. Rubin, 2013, "Bayesian Data Analysis", 3rd edition, Chapman and
//! Hall/CRC, chapter 2, "Single-parameter models".
//! <https://doi.org/10.1201/b16018>. Section 2.4 gives the conjugate beta update
//! for binomial data. The section is cited, not a page, because the authors' free
//! electronic edition numbers its pages differently from the print.
//!
//! Symbols: Gelman and others, section 2.4, write the response rate as `theta`,
//! the prior as Beta(`alpha`, `beta`), and the data as `y` successes in `n`
//! trials. This crate calls the data the arguments `successes` and `trials` of
//! [`Prior::update`] and [`Posterior::update`]. The shapes keep their names
//! ([`Prior::alpha`], [`Prior::beta`], [`Posterior::alpha`],
//! [`Posterior::beta`]), and the posterior shapes `alpha + y` and `beta + n - y`
//! are those of the text. The book's section 2.3 uses alpha for the tail
//! probability of a `100(1 - alpha)` percent interval; the argument `coverage` of
//! [`Posterior::credible_interval`] is one minus that tail probability. In the
//! predictive distribution, the argument `future_trials` of [`Posterior::predictive`]
//! is the number of trials, and the argument `successes` of [`Predictive::pmf`] and
//! [`Predictive::log_pmf`] is the success count.
//!
//! ```
//! use marketing::beta_binomial::Prior;
//! // Prior mean 2 / (2 + 8) = 0.2. Observe 3 successes and 7 failures.
//! let posterior = Prior::new(2.0, 8.0)?.update(3, 10)?;
//! assert_eq!(posterior.alpha(), 5.0); // 2 + 3 successes
//! assert_eq!(posterior.beta(), 15.0); // 8 + 7 failures
//! let rate = posterior.moments()?;
//! let interval = posterior.credible_interval(0.95)?;
//! let future = posterior.predictive(20)?;
//! assert_eq!(rate.mean(), 0.25);
//! assert!(interval.lower() < rate.mean() && rate.mean() < interval.upper());
//! assert!((future.moments()?.mean() - 5.0).abs() < 1e-14);
//! assert!(future.pmf(4)? > 0.0);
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

/// Largest admitted count. Every integer through this bound, and its successor,
/// has an exact binary64 representation. Numerical operations can still refuse;
/// see the module's numerical limits. The bound comes from the binary64 format, so it does not
/// change between releases.
pub const MAX_EXACT_COUNT: u64 = (1_u64 << 53) - 1;

use crate::Error;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Shapes {
    a: f64,
    b: f64,
}
impl Shapes {
    fn new(a: f64, b: f64) -> Result<Self, Error> {
        if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
            return Err(crate::Error::invalid(
                "Beta shapes must be positive and finite",
            ));
        }
        if !(a + b).is_finite() {
            return Err(crate::Error::precision(
                "requested computation exceeds supported binary64 precision or range",
            ));
        }
        Ok(Self { a, b })
    }
    fn update(self, successes: u64, trials: u64) -> Result<Self, Error> {
        validate_counts(successes, trials)?;
        let a = add_observations(self.a, successes)?;
        let b = add_observations(self.b, trials - successes)?;
        Self::new(a, b)
    }
    fn proportions(self) -> Result<(f64, f64), Error> {
        let p = self.a / (self.a + self.b);
        let q = self.b / (self.a + self.b);
        if !(p > 0.0 && p < 1.0 && q > 0.0 && q <= 1.0) {
            return Err(crate::Error::precision(
                "requested computation exceeds supported binary64 precision or range",
            ));
        }
        Ok((p, q))
    }
    fn moments(self) -> Result<RateMoments, Error> {
        let (p, q) = self.proportions()?;
        let variance = p * q / (self.a + self.b + 1.0);
        if !(variance > 0.0 && variance.is_finite()) {
            return Err(crate::Error::precision(
                "requested computation exceeds supported binary64 precision or range",
            ));
        }
        Ok(RateMoments { mean: p, variance })
    }
}

/// A caller-supplied Beta prior for one comparable group. Fields are private;
/// there is no deserialization path that bypasses validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prior {
    shapes: Shapes,
}
impl Prior {
    /// Construct a validated prior from positive finite Beta shapes. `alpha`
    /// pairs with successes and `beta` with failures.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) when a
    /// shape is not positive and finite, and
    /// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision)
    /// when `alpha + beta` overflows `f64` (for example `Prior::new(f64::MAX, f64::MAX)`).
    pub fn new(alpha: f64, beta: f64) -> Result<Self, Error> {
        Ok(Self {
            shapes: Shapes::new(alpha, beta)?,
        })
    }
    /// Return the first Beta shape, which pairs with successes.
    pub fn alpha(self) -> f64 {
        self.shapes.a
    }
    /// Return the second Beta shape, which pairs with failures.
    pub fn beta(self) -> f64 {
        self.shapes.b
    }
    /// Update with successes and eligible trials from this group only.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `successes > trials` or `trials > MAX_EXACT_COUNT`, and
    /// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision)
    /// if adding counts overflows `f64`, leaves a shape unchanged by rounding, or makes
    /// the updated `alpha + beta` sum overflow.
    pub fn update(self, successes: u64, trials: u64) -> Result<Posterior, Error> {
        Ok(Posterior {
            shapes: self.shapes.update(successes, trials)?,
        })
    }
}

/// Posterior uncertainty about a latent response rate, in probability units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Posterior {
    shapes: Shapes,
}
impl Posterior {
    /// Return the first Beta shape: the prior `alpha` plus all successes.
    pub fn alpha(self) -> f64 {
        self.shapes.a
    }
    /// Return the second Beta shape: the prior `beta` plus all failures.
    pub fn beta(self) -> f64 {
        self.shapes.b
    }
    /// Add more comparable observations from the same group.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `successes > trials` or `trials > MAX_EXACT_COUNT`, and
    /// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision)
    /// if adding counts overflows `f64`, leaves a shape unchanged by rounding, or makes
    /// the updated `alpha + beta` sum overflow.
    pub fn update(self, successes: u64, trials: u64) -> Result<Self, Error> {
        Ok(Self {
            shapes: self.shapes.update(successes, trials)?,
        })
    }
    /// Return the mean and variance, or refuse unsupported arithmetic.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision)
    /// if either rate proportion leaves `(0, 1]`/`(0, 1)` or the variance underflows to
    /// zero or is nonfinite.
    pub fn moments(self) -> Result<RateMoments, Error> {
        self.shapes.moments()
    }
    /// Central equal-tailed interval for the rate. Both tails must be supported.
    ///
    /// Counts are whole numbers, so a 95% interval can miss the true rate a little more or less often than 5%: see
    /// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `coverage`
    /// is not finite or not strictly between zero and one, and
    /// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if
    /// the log-beta front factor exceeds the `1e-8` rounding budget, quantile inversion fails
    /// to resolve distinct endpoints inside `(0, 1)`, or tail verification fails after
    /// 1,200 bisection steps (with a uniform prior, refusals were measured from 1,500,000
    /// trials at rates of 20% or more; see `# Numerical limits`).
    pub fn credible_interval(self, coverage: f64) -> Result<CredibleInterval, Error> {
        if !coverage.is_finite() || coverage <= 0.0 || coverage >= 1.0 {
            return Err(crate::Error::invalid(
                "coverage must be finite and strictly between zero and one",
            ));
        }
        let tail = (1.0 - coverage) / 2.0;
        let lower = lower_quantile(self.shapes.a, self.shapes.b, tail)?;
        let upper_distance = lower_quantile(self.shapes.b, self.shapes.a, tail)?;
        let upper = 1.0 - upper_distance;
        // Reflection can round a valid tiny tail distance to the endpoint 1.
        // Check the tail at the actual returned binary64 endpoint as well.
        if !(lower > 0.0 && lower < upper && upper < 1.0) {
            return Err(crate::Error::precision(
                "requested computation exceeds supported binary64 precision or range",
            ));
        }
        check_tail(self.shapes.b, self.shapes.a, 1.0 - upper, tail)?;
        Ok(CredibleInterval {
            lower,
            upper,
            coverage,
        })
    }
    /// Predict counts in a declared number of future comparable trials.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `future_trials > MAX_EXACT_COUNT`.
    pub fn predictive(self, future_trials: u64) -> Result<Predictive, Error> {
        validate_counts(0, future_trials)?;
        Ok(Predictive {
            shapes: self.shapes,
            trials: future_trials,
        })
    }
}

/// Rate mean and variance. Variance has squared-probability units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateMoments {
    mean: f64,
    variance: f64,
}
impl RateMoments {
    /// Return the mean.
    pub fn mean(self) -> f64 {
        self.mean
    }
    /// Return the variance.
    pub fn variance(self) -> f64 {
        self.variance
    }
}

/// Rate interval with its caller-supplied coverage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CredibleInterval {
    lower: f64,
    upper: f64,
    coverage: f64,
}
impl CredibleInterval {
    /// Return the lower credible bound.
    pub fn lower(self) -> f64 {
        self.lower
    }
    /// Return the upper credible bound.
    pub fn upper(self) -> f64 {
        self.upper
    }
    /// Return the requested posterior coverage.
    pub fn coverage(self) -> f64 {
        self.coverage
    }
}

/// Predictive count distribution, distinct from uncertainty about the rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Predictive {
    shapes: Shapes,
    trials: u64,
}
impl Predictive {
    /// Return the declared future trial count.
    pub fn trials(self) -> u64 {
        self.trials
    }
    /// Return the mean and variance, or refuse unsupported arithmetic.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision)
    /// when `trials > 0` and normalized rate proportions fail or the computed mean/variance
    /// is nonfinite or the variance rounds to zero or below.
    pub fn moments(self) -> Result<CountMoments, Error> {
        if self.trials == 0 {
            return Ok(CountMoments {
                mean: 0.0,
                variance: 0.0,
            });
        }
        let (p, q) = self.shapes.proportions()?;
        let n = self.trials as f64;
        let total = self.shapes.a + self.shapes.b;
        let mean = n * p;
        let variance = (n * p) * q * (1.0 + (n - 1.0) / (total + 1.0));
        if !mean.is_finite() || !variance.is_finite() || variance <= 0.0 {
            return Err(crate::Error::precision(
                "requested computation exceeds supported binary64 precision or range",
            ));
        }
        Ok(CountMoments { mean, variance })
    }
    /// Natural log of a scalar predictive mass. Remains useful when PMF underflows.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `successes > self.trials()`, and
    /// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if
    /// the worst-case rounding bound `32 * f64::EPSILON * (1 + scale)` exceeds `1e-8` or
    /// the computed log mass is nonfinite or, with at least one trial, nonnegative. With no trials
    /// it is 0.
    pub fn log_pmf(self, successes: u64) -> Result<f64, Error> {
        validate_counts(successes, self.trials)?;
        if self.trials == 0 {
            return Ok(0.0);
        }
        if self.shapes.a == 1.0 && self.shapes.b == 1.0 {
            return Ok(-(self.trials as f64 + 1.0).ln());
        }
        let a = self.shapes.a;
        let b = self.shapes.b;
        let n = self.trials;
        let k = successes;
        let m = n - k;
        let log = if n <= 128 {
            // Short log-rising-factorial form avoids cancellation for very
            // concentrated priors. No factorials or probability products.
            let mut log = LogValue::zero();
            for j in 0..k.min(m) {
                log.add(((n - j) as f64).ln() - ((j + 1) as f64).ln());
            }
            for j in 0..k {
                log.add(log_ratio(a + j as f64, a + b + j as f64));
            }
            for j in 0..m {
                log.add(log_ratio(b + j as f64, a + b + (k + j) as f64));
            }
            log
        } else {
            // Evaluate both exact algebraic decompositions and keep whichever
            // has the smaller provable rounding scale:
            // 1. Count-paired form: scales like O((a + b) ln(a + b + n)), best
            //    when n dwarfs a + b (small/moderate shapes, huge future n).
            // 2. Shape-paired form: scales like O(n + n^2 / (a + b)), best when
            //    a large observed history makes a + b large relative to n.
            let count_paired = log_pmf_count_paired(a, b, n, k, m);
            let shape_paired = log_pmf_shape_paired(a, b, n, k, m);
            let count_ok = count_paired.value.is_finite() && count_paired.scale.is_finite();
            let shape_ok = shape_paired.value.is_finite() && shape_paired.scale.is_finite();
            if count_ok && (!shape_ok || count_paired.scale <= shape_paired.scale) {
                count_paired
            } else {
                shape_paired
            }
        };
        let value = log.checked()?;
        if value >= 0.0 {
            return Err(crate::Error::precision(
                "requested computation exceeds supported binary64 precision or range",
            ));
        }
        Ok(value)
    }
    /// Scalar predictive mass. May underflow to zero; use `log_pmf` for rare events.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `successes > self.trials()`, and
    /// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision), unless
    /// both posterior shapes equal 1, whenever [`Predictive::log_pmf`] refuses.
    pub fn pmf(self, successes: u64) -> Result<f64, Error> {
        // Preserve the uniform-prior identity directly, including large counts.
        validate_counts(successes, self.trials)?;
        if self.shapes.a == 1.0 && self.shapes.b == 1.0 {
            return Ok(1.0 / (self.trials as f64 + 1.0));
        }
        Ok(self.log_pmf(successes)?.exp())
    }
}

/// Count mean and variance, in counts and squared counts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CountMoments {
    mean: f64,
    variance: f64,
}
impl CountMoments {
    /// Return the mean.
    pub fn mean(self) -> f64 {
        self.mean
    }
    /// Return the variance.
    pub fn variance(self) -> f64 {
        self.variance
    }
}

fn validate_counts(successes: u64, trials: u64) -> Result<(), Error> {
    if successes > trials {
        return Err(crate::Error::invalid("successes must not exceed trials"));
    }
    if trials > MAX_EXACT_COUNT {
        return Err(crate::Error::invalid(
            "count exceeds the exact binary64 integer range",
        ));
    }
    Ok(())
}

fn add_observations(shape: f64, count: u64) -> Result<f64, Error> {
    if count == 0 {
        return Ok(shape);
    }
    let updated = shape + count as f64;
    if !updated.is_finite() || updated == shape {
        return Err(crate::Error::precision(
            "requested computation exceeds supported binary64 precision or range",
        ));
    }
    Ok(updated)
}

// An absolute log-scale rounding budget, not a probability clamp. Operations
// whose accumulated terms cannot resolve this budget refuse their result.
const LOG_ERROR_BUDGET: f64 = 1e-8;
const TAIL_RELATIVE_TOLERANCE: f64 = 1e-8;
const TAIL_ABSOLUTE_TOLERANCE: f64 = 3e-12;
const ROUNDING_FACTOR: f64 = 32.0 * f64::EPSILON;

#[derive(Clone, Copy)]
struct LogValue {
    value: f64,
    scale: f64,
}
impl LogValue {
    fn zero() -> Self {
        Self {
            value: 0.0,
            scale: 0.0,
        }
    }
    fn add(&mut self, term: f64) {
        self.value += term;
        self.scale += term.abs();
    }
    fn checked(self) -> Result<f64, Error> {
        if !self.value.is_finite()
            || !self.scale.is_finite()
            || ROUNDING_FACTOR * (1.0 + self.scale) > LOG_ERROR_BUDGET
        {
            return Err(crate::Error::precision(
                "requested computation exceeds supported binary64 precision or range",
            ));
        }
        Ok(self.value)
    }
}

// Log(x/y) for 0<x<=y, with log1p near equality and no ratio underflow.
fn log_ratio(x: f64, y: f64) -> f64 {
    if x > y / 2.0 {
        ((x - y) / y).ln_1p()
    } else {
        x.ln() - y.ln()
    }
}

// Stirling series: F. W. J. Olver et al., eds., NIST Digital Library of Mathematical Functions,
// Release 1.2.8 of 2026-09-15, section 5.11.1, https://dlmf.nist.gov/5.11.E1.
// Stirling's correction through x^-17, used only at x>=8. The next
// asymptotic term is below 1e-17 at 8 and decreases thereafter.
fn correction(x: f64) -> f64 {
    let r = 1.0 / x;
    let z = r * r;
    r * (1.0 / 12.0
        + z * (-1.0 / 360.0
            + z * (1.0 / 1260.0
                + z * (-1.0 / 1680.0
                    + z * (1.0 / 1188.0
                        + z * (-691.0 / 360360.0
                            + z * (1.0 / 156.0
                                + z * (-3617.0 / 122400.0 + z * 43867.0 / 244188.0))))))))
}

// Stable log B(a,b). Recurrence brings both arguments to 8 before applying
// Stirling. log1p retains the entropy term when one shape dwarfs the other.
fn log_beta(mut a: f64, mut b: f64) -> LogValue {
    let mut result = LogValue::zero();
    while a < 8.0 {
        result.add(-log_ratio(a, a + b));
        a += 1.0;
    }
    while b < 8.0 {
        result.add(-log_ratio(b, a + b));
        b += 1.0;
    }
    let total = a + b;
    let log_a = if b / a < f64::MAX {
        -(b / a).ln_1p()
    } else {
        a.ln() - total.ln()
    };
    let log_b = if a / b < f64::MAX {
        -(a / b).ln_1p()
    } else {
        b.ln() - total.ln()
    };
    result.add((a - 0.5) * log_a);
    result.add((b - 0.5) * log_b);
    result.add(0.5 * (std::f64::consts::TAU.ln() - total.ln()));
    result.add(correction(a) + correction(b) - correction(total));
    result
}

// log Gamma(x+t)/Gamma(x), t>=0. Shift small x, then evaluate the
// Stirling difference algebraically rather than subtracting two log gammas.
fn gamma_increment(mut x: f64, t: f64) -> LogValue {
    let mut result = LogValue::zero();
    while x < 8.0 {
        result.add(-(t / x).ln_1p());
        x += 1.0;
    }
    result.add(t * x.ln());
    result.add((x + t - 0.5) * (t / x).ln_1p());
    result.add(-t);
    result.add(correction(x + t) - correction(x));
    result
}

fn gamma_over_factorial(shape: f64, count: u64) -> LogValue {
    if shape >= 1.0 {
        gamma_increment(count as f64 + 1.0, shape - 1.0)
    } else {
        let mut log = gamma_increment(count as f64 + shape, 1.0 - shape);
        log.value = -log.value;
        log
    }
}

// `ln(1 + x) - x` without cancellation near `x = 0` for `x > -1`.
// With `v = x / (2 + x)`, `ln((1 + v) / (1 - v)) - 2v / (1 - v)` expands to
// `-2 * sum_{m >= 1} (v^(2m) + (2m / (2m + 1)) * v^(2m + 1))`, where every
// term has the same sign for `x > 0`.
pub(crate) fn ln1pm(x: f64) -> f64 {
    if x.abs() <= 0.5 {
        let v = x / (2.0 + x);
        let v2 = v * v;
        let mut sum = 0.0;
        let mut p = v2;
        for m in 1..=32u32 {
            let mf = f64::from(m);
            let term = p * (1.0 + (2.0 * mf / (2.0 * mf + 1.0)) * v);
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
            p *= v2;
        }
        -2.0 * sum
    } else {
        x.ln_1p() - x
    }
}

// Count-paired decomposition:
// `ln(Gamma(a + k) / k!) + ln(Gamma(b + m) / m!) - ln(Gamma(a + b + n) / n!) - ln B(a, b)`.
fn log_pmf_count_paired(a: f64, b: f64, n: u64, k: u64, m: u64) -> LogValue {
    let x = gamma_over_factorial(a, k);
    let y = gamma_over_factorial(b, m);
    let z = gamma_over_factorial(a + b, n);
    let prior = log_beta(a, b);
    LogValue {
        value: (x.value + y.value) - z.value - prior.value,
        scale: x.scale + y.scale + z.scale + prior.scale,
    }
}

// `delta_Gamma(x, t) = ln(Gamma(x + t) / Gamma(x)) - t * ln(x)` for `x > 0, t >= 0`.
// Shifting `x` up to 8 and writing `(x + t - 0.5) * ln(1 + t/x) - t = x * ln1pm(t/x) + (t - 0.5) * ln(1 + t/x)`
// avoids O(x) cancellation when `x` dwarfs `t`.
fn delta_gamma(mut x: f64, count: u64) -> LogValue {
    let mut result = LogValue::zero();
    if count == 0 {
        return result;
    }
    let t = count as f64;
    let x0 = x;
    while x < 8.0 {
        let term = if t / x < f64::MAX {
            -(t / x).ln_1p()
        } else {
            x.ln() - (x + t).ln()
        };
        result.add(term);
        x += 1.0;
    }
    if x > x0 {
        let shift = (x - x0) / x0;
        let term = if shift < f64::MAX {
            t * shift.ln_1p()
        } else {
            t * (x.ln() - x0.ln())
        };
        result.add(term);
    }
    let u = t / x;
    result.add(x * ln1pm(u));
    result.add((t - 0.5) * u.ln_1p());
    result.add(correction(x + t) - correction(x));
    result
}

// Shape-paired decomposition:
// `ln C(n, k) + k * ln(a / (a + b)) + m * ln(b / (a + b)) + delta_Gamma(a, k) + delta_Gamma(b, m) - delta_Gamma(a + b, n)`.
// Exact algebraic identity with zero O(a + b) cancellation when `a + b` is large relative to `n`.
fn log_pmf_shape_paired(a: f64, b: f64, n: u64, k: u64, m: u64) -> LogValue {
    let mut result = LogValue::zero();
    if k > 0 && m > 0 {
        let lb = log_beta(k as f64 + 1.0, m as f64 + 1.0);
        let ln_np1 = (n as f64 + 1.0).ln();
        result.value -= lb.value + ln_np1;
        result.scale += lb.scale + ln_np1.abs();
    }
    let total = a + b;
    if k > 0 {
        result.add(k as f64 * log_ratio(a, total));
    }
    if m > 0 {
        result.add(m as f64 * log_ratio(b, total));
    }
    // Account for rounding of `total = a + b` inside `k * ln(a / total) + m * ln(b / total)`:
    // a relative error <= 0.5 * eps in `total` shifts the sum by at most 0.5 * n * eps.
    result.scale += n as f64;
    let da = delta_gamma(a, k);
    let db = delta_gamma(b, m);
    let dab = delta_gamma(total, n);
    result.value += (da.value + db.value) - dab.value;
    result.scale += da.scale + db.scale + dab.scale;
    result
}

// Direct lower tail at x. Reflection selects the convergent side of the
// incomplete-beta continued fraction. Unlike statrs 0.18's 140-step routine,
// exhaustion returns an error. No public posterior-tail API is provided.
fn beta_lower(a: f64, b: f64, x: f64) -> Result<f64, Error> {
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    if !(x > 0.0 && x < 1.0) {
        return Err(crate::Error::precision(
            "requested computation exceeds supported binary64 precision or range",
        ));
    }
    if b == 1.0 {
        return Ok((a * x.ln()).exp());
    }
    if a == 1.0 {
        return Ok(-(b * (-x).ln_1p()).exp_m1());
    }
    if x > (a + 1.0) / (a + b + 2.0) {
        return Ok(1.0 - beta_lower_direct(b, a, 1.0 - x)?);
    }
    beta_lower_direct(a, b, x)
}

// Incomplete-beta continued fraction: F. W. J. Olver et al., eds., NIST Digital Library of
// Mathematical Functions, Release 1.2.8 of 2026-09-15, section 8.17(v), https://dlmf.nist.gov/8.17#v.
// Modified Lentz evaluation; this crate cites I. J. Thompson and A. R. Barnett (1986), "Coulomb and
// Bessel Functions of Complex Arguments and Order", Journal of Computational Physics 64(2), 490-509,
// https://doi.org/10.1016/0021-9991(86)90046-X. Not opened.
fn beta_lower_direct(a: f64, b: f64, x: f64) -> Result<f64, Error> {
    let lb = log_beta(a, b);
    let front = LogValue {
        value: a * x.ln() + b * (-x).ln_1p() - lb.value,
        scale: (a * x.ln()).abs() + (b * (-x).ln_1p()).abs() + lb.scale,
    }
    .checked()?;
    let mut c = 1.0;
    let mut d = 1.0 / (1.0 - ((a + b) / (a + 1.0)) * x);
    let mut fraction = d;
    let mut converged = 0;
    for step in 1..=10000 {
        let m = f64::from(step);
        let even = (m / (a + 2.0 * m - 1.0)) * ((b - m) / (a + 2.0 * m)) * x;
        let odd = -((a + m) / (a + 2.0 * m)) * ((a + b + m) / (a + 2.0 * m + 1.0)) * x;
        let mut change: f64 = 0.0;
        for term in [even, odd] {
            let denominator = 1.0 + term * d;
            c = 1.0 + term / c;
            if denominator == 0.0 || c == 0.0 {
                return Err(crate::Error::precision(
                    "requested computation exceeds supported binary64 precision or range",
                ));
            }
            d = 1.0 / denominator;
            let delta = c * d;
            fraction *= delta;
            change = change.max((delta - 1.0).abs());
        }
        if !fraction.is_finite() || fraction <= 0.0 {
            return Err(crate::Error::precision(
                "requested computation exceeds supported binary64 precision or range",
            ));
        }
        if change <= 4.0 * f64::EPSILON {
            converged += 1;
        } else {
            converged = 0;
        }
        if converged >= 3 {
            let value = (front + fraction.ln() - a.ln()).exp();
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(crate::Error::precision(
                    "requested computation exceeds supported binary64 precision or range",
                ));
            }
            return Ok(value);
        }
    }
    Err(crate::Error::precision(
        "requested computation exceeds supported binary64 precision or range",
    ))
}

fn check_tail(a: f64, b: f64, x: f64, target: f64) -> Result<(), Error> {
    let actual = beta_lower(a, b, x)?;
    if (actual - target).abs() > (TAIL_RELATIVE_TOLERANCE * target).min(TAIL_ABSOLUTE_TOLERANCE) {
        return Err(crate::Error::precision(
            "requested computation exceeds supported binary64 precision or range",
        ));
    }
    Ok(())
}

fn lower_quantile(a: f64, b: f64, target: f64) -> Result<f64, Error> {
    // Bisection terminates even for subnormal endpoints. The budget covers
    // all 1074 binary exponents and significand bits; adjacent floats refuse
    // unless they meet the requested tail residual.
    let mut low = 0.0;
    let mut high = 1.0;
    for _ in 0..1200 {
        let x = low + (high - low) / 2.0;
        if x == low || x == high {
            break;
        }
        let value = beta_lower(a, b, x)?;
        if value > 0.0 && (value - target).abs() <= target * 1e-12 {
            check_tail(a, b, x, target)?;
            return Ok(x);
        }
        if value < target {
            low = x;
        } else {
            high = x;
        }
    }
    for x in [low, high] {
        if x > 0.0 && x < 1.0 && check_tail(a, b, x, target).is_ok() {
            return Ok(x);
        }
    }
    Err(crate::Error::precision(
        "requested computation exceeds supported binary64 precision or range",
    ))
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/beta_binomial_tail.rs"]
mod golden;
