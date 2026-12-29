//! Fixed-coefficient Teunter-Syntetos-Babai intermittent-demand smoothing.
//!
//! Ruud H. Teunter, Aris A. Syntetos and Mohamed Zied Babai, 2011,
//! "Intermittent demand: Linking forecasting to inventory obsolescence",
//! European Journal of Operational Research 214(3), 606-615,
//! <https://doi.org/10.1016/j.ejor.2011.05.018>, section 3.1 on page 608,
//! which gives the two updates. The article requires both smoothing constants to
//! lie in `[0, 1]`, as this crate does.
//!
//! Symbols: the article writes the demand in period `t` as `Y_t`, the demand size
//! as `z_t` and the demand indicator as `p_t`. Its end-of-period estimates are
//! `p'_t` for the probability of a demand, `z'_t` for the mean demand size and
//! `Y'_t = p'_t z'_t` for the mean demand per period. Here the first argument of
//! [`Parameters::new`], `alpha_size` (read back by [`Parameters::alpha_size`]),
//! is the article's smoothing constant alpha for the size, and the second,
//! `beta_probability` ([`Parameters::beta_probability`]), its constant beta for
//! the probability. An [`Estimate`]'s [`probability`](Estimate::probability)
//! and [`positive_size`](Estimate::positive_size) are `p'` and `z'`, and its
//! [`rate`](Estimate::rate) is `Y'`.
//!
//! Inputs are nonnegative finite demand in one unit, at complete equally spaced
//! periods. Zeros must be observed demand zeros, with availability known, rather
//! than missing or stockout-censored sales. Callers handle dates and returns.
//! There is no parameter fitting, pooling, seasonality, interval or inventory rule.
//! A smoothed rate is neither a causal effect nor a full demand distribution.
//!
//! The paper gives the recurrences but leaves initialization open. The rules
//! below for [`State::new`], [`State::from_known`] and
//! [`State::from_zero_history`] are this crate's choice.
//!
//! [`State::new`] starts causally. The first observation seeds probability with
//! its positive-demand indicator, and size stays absent until a positive occurs.
//! That first positive seeds size but updates any existing probability. The first
//! fitted prediction is absent. Later fitted predictions use only the state
//! before their observation, including labelled absent-size zero estimates.
//! An all-zero history yields an empirical zero point, never proof of no demand.
//!
//! [`State::from_known`] instead accepts a supplied positive size and probability.
//! Its first one-step prediction uses that supplied state. [`State::forecast`]
//! repeats the current rate without advancing time or treating unknown futures
//! as zeros. Only actual observations change state. Positive probabilities and rates
//! that round to zero return an error. Representable subnormals remain supported.
//! Streaming and batch updates leave their input state unchanged on any refusal.
//!
//! ```
//! use marketing::tsb::{filter, OutputBudget, Parameters};
//! let parameters = Parameters::new(0.5, 0.25)?;
//! let budget = OutputBudget::new(8192, 100);
//! let result = filter(parameters, &[0.0, 0.0, 8.0, 0.0], budget)?;
//! assert_eq!(result.steps[0].one_step, None);
//! assert_eq!(result.steps[2].after.probability, 0.25);
//! assert_eq!(result.final_state.forecast(3, budget)?, vec![1.5; 3]);
//! # Ok::<(), marketing::Error>(())
//! ```
//!
//! # Rejected call shapes
//!
//! Invalid shapes and unsupported requests have no callable typed interface.
//! TSB accepts a one-dimensional demand slice, an unsigned horizon and explicit
//! fixed coefficients. Interval and automatic-search arguments are absent.
//!
//! ```compile_fail
//! use marketing::tsb::*;
//! let p = Parameters::new(0.5, 0.5).unwrap();
//! let budget = OutputBudget::new(1024, 100);
//! filter(p, &[vec![1.0, 0.0], vec![0.0, 1.0]], budget).unwrap();
//! ```
//! ```compile_fail
//! use marketing::tsb::*;
//! let s = State::from_known(Parameters::new(0.5, 0.5).unwrap(), 8.0, 0.5).unwrap();
//! s.forecast(-1, OutputBudget::new(1024, 100)).unwrap();
//! ```
//! ```compile_fail
//! use marketing::tsb::*;
//! let s = State::from_known(Parameters::new(0.5, 0.5).unwrap(), 8.0, 0.5).unwrap();
//! s.forecast(3, OutputBudget::new(1024, 100), &[95]).unwrap();
//! ```
//! ```compile_fail
//! use marketing::tsb::*;
//! Parameters::automatic(&[1.0, 0.0, 3.0]).unwrap();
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

/// Validated coefficients. Zero freezes its component after initialization;
/// one replaces it with the current positive size or occurrence indicator.
/// Size still initializes on the first positive when alpha_size is zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parameters {
    alpha_size: f64,
    beta_probability: f64,
}

impl Parameters {
    /// Validate finite size and probability coefficients in the closed unit interval.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `alpha_size` or `beta_probability` is not finite or outside `[0, 1]`.
    pub fn new(alpha_size: f64, beta_probability: f64) -> Result<Self, Error> {
        if !unit_interval(alpha_size) || !unit_interval(beta_probability) {
            return Err(crate::Error::invalid(
                "invalid TSB input: coefficients must be finite and in [0, 1]",
            ));
        }
        Ok(Self {
            alpha_size,
            beta_probability,
        })
    }

    /// Return the positive-size smoothing coefficient.
    pub fn alpha_size(self) -> f64 {
        self.alpha_size
    }

    /// Return the occurrence-probability smoothing coefficient.
    pub fn beta_probability(self) -> f64 {
        self.beta_probability
    }
}

/// Explicit limits for an allocated trace or forecast. Byte accounting covers
/// the requested vector payload, excluding the input slice and allocator overhead.
/// The implementation uses checked lengths and fallible exact reservation.
/// Each returned step consumes one unit of `max_steps`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct OutputBudget {
    /// Maximum bytes in the returned vector payload, excluding allocator overhead.
    pub max_output_bytes: usize,
    /// Maximum returned trace steps or forecast periods.
    pub max_steps: usize,
}
impl OutputBudget {
    /// A budget of at most `max_output_bytes` bytes of returned payload and `max_steps` steps or periods.
    pub fn new(max_output_bytes: usize, max_steps: usize) -> Self {
        Self {
            max_output_bytes,
            max_steps,
        }
    }
}

/// A point estimate. None size means no positive demand has initialized size.
/// Its rate is an empirical zero under this initialization policy, not certainty.
/// Probability and conditional size remain separate from their product, rate.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Estimate {
    /// Smoothed positive demand size, absent until a positive observation initializes it.
    pub positive_size: Option<f64>,
    /// Smoothed probability of positive demand in a period.
    pub probability: f64,
    /// Point forecast of demand per period, the product of probability and size.
    pub rate: f64,
}

/// Prediction before, and estimate after, one newly observed period.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Step {
    /// Estimate before this observation, absent for the first causal prediction.
    pub one_step: Option<Estimate>,
    /// Estimate after this observation.
    pub after: Estimate,
}

/// Constant-memory streaming state. Private fields prevent unchecked admission.
///
/// [`State::observed_periods`] counts the periods the state has seen. A prior estimate
/// from [`State::from_known`] counts no period. A declared all-zero history from
/// [`State::from_zero_history`] counts its periods, because it stands for that
/// many observed zeros. An estimate has relative period [`State::observed_periods`];
/// callers supply calendar dates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State {
    parameters: Parameters,
    current: Option<Estimate>,
    observed_periods: usize,
}

impl State {
    /// No observations or prior size/probability. The first fitted value is absent.
    pub fn new(parameters: Parameters) -> Self {
        Self {
            parameters,
            current: None,
            observed_periods: 0,
        }
    }

    /// A declared prior state. `positive_size` must be finite and strictly positive;
    /// `probability` must be finite in `[0, 1]`, including a true supplied zero.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `positive_size`
    /// is not positive finite or `probability` is not finite in `[0, 1]`, and
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the product
    /// `probability * positive_size` overflows or underflows to zero while `probability > 0`.
    pub fn from_known(
        parameters: Parameters,
        positive_size: f64,
        probability: f64,
    ) -> Result<Self, Error> {
        if !positive_size.is_finite() || positive_size <= 0. || !unit_interval(probability) {
            return Err(crate::Error::invalid(
                "invalid TSB input: initial size must be positive finite and probability in [0, 1]",
            ));
        }
        Ok(Self {
            parameters,
            current: Some(estimate(Some(positive_size), probability)?),
            observed_periods: 0,
        })
    }

    /// Explicit all-zero history with at least one observed period and no size.
    /// Equivalent to consuming that many actual zeros from `State::new`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `periods == 0`.
    pub fn from_zero_history(parameters: Parameters, periods: usize) -> Result<Self, Error> {
        if periods == 0 {
            return Err(crate::Error::invalid(
                "invalid TSB input: zero history must include at least one observed period",
            ));
        }
        Ok(Self {
            parameters,
            current: Some(estimate(None, 0.)?),
            observed_periods: periods,
        })
    }

    /// Return the fixed smoothing coefficients.
    pub fn parameters(self) -> Parameters {
        self.parameters
    }

    /// Return the number of observed periods: the consumed observations plus the
    /// periods of a declared zero history. A prior estimate from
    /// [`State::from_known`] adds none.
    pub fn observed_periods(self) -> usize {
        self.observed_periods
    }

    /// None only before any data or supplied initialization.
    pub fn current(self) -> Option<Estimate> {
        self.current
    }

    /// Consume one observed period. Any error leaves the entire state unchanged.
    /// No allocation, dates, missing-value omission or per-period scratch storage.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `demand` is
    /// nonfinite or negative; [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if
    /// `observed_periods` overflows `usize`;
    /// [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive
    /// `probability * (1 - beta)` or positive interpolated state rounds to zero; and
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if an interpolated state or
    /// the updated demand rate becomes nonfinite, negative, or rounds to zero from positive inputs.
    pub fn observe(&mut self, demand: f64) -> Result<Step, Error> {
        if !demand.is_finite() || demand < 0. {
            return Err(crate::Error::invalid(
                "invalid TSB input: demand must be finite and nonnegative",
            ));
        }
        let next_period = self
            .observed_periods
            .checked_add(1)
            .ok_or(crate::Error::work_limit(
                "TSB resource limit: observed period counter overflow",
            ))?;
        let positive = demand > 0.;
        let after = if let Some(previous) = self.current {
            let beta = self.parameters.beta_probability;
            let probability = if positive {
                interpolate(previous.probability, 1., beta)?
            } else {
                let next = previous.probability * (1. - beta);
                if next == 0. && previous.probability > 0. && beta < 1. {
                    return Err(crate::Error::below_normal_unvalued(
                        "unsupported TSB numeric range: positive occurrence probability rounded to zero",
                    ));
                }
                next
            };
            let size = if positive {
                Some(match previous.positive_size {
                    Some(size) => interpolate(size, demand, self.parameters.alpha_size)?,
                    None => demand,
                })
            } else {
                previous.positive_size
            };
            estimate(size, probability)?
        } else {
            estimate(
                if positive { Some(demand) } else { None },
                if positive { 1. } else { 0. },
            )?
        };
        let step = Step {
            one_step: self.current,
            after,
        };
        self.current = Some(after);
        self.observed_periods = next_period;
        Ok(step)
    }

    /// Constant-memory batch update. Empty input is a no-op; any error rolls
    /// back the whole slice, including earlier valid observations in that call.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`State::observe`] (`InvalidInput`, `WorkLimit`, `BelowNormal`,
    /// or `OutOfRange`) on the first failing observation, leaving `self` unchanged.
    pub fn observe_all(&mut self, observations: &[f64]) -> Result<(), Error> {
        let mut candidate = *self;
        for &demand in observations {
            candidate.observe(demand)?;
        }
        *self = candidate;
        Ok(())
    }

    /// Flat rate per future period. No new observations, state changes or decay.
    /// A zero horizon is allowed for an initialized state.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the state is
    /// uninitialized (`current().is_none()`), and
    /// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `horizon` exceeds `budget`
    /// limits (`max_steps`, `max_output_bytes`, `isize::MAX`) or allocation fails.
    pub fn forecast(self, horizon: usize, budget: OutputBudget) -> Result<Vec<f64>, Error> {
        let rate = self
            .current
            .ok_or(crate::Error::invalid(
                "TSB has neither observations nor a supplied initial state",
            ))?
            .rate;
        let mut output = allocate(horizon, budget)?;
        output.resize(horizon, rate);
        Ok(output)
    }
}

/// Batch trace and final streaming state. The trace retains observation order;
/// each index corresponds to exactly one complete input period.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Filter {
    /// One pre-observation prediction and updated estimate per input observation.
    pub steps: Vec<Step>,
    /// Streaming state after every supplied observation has been consumed.
    pub final_state: State,
}

/// Causal batch smoothing with no prior state (this module smooths fixed parameters and does
/// not fit them). Empty input refuses (the error message refers to empty input as a "batch fit",
/// meaning batch smoothing).
///
/// # Errors
///
/// Returns the same errors as [`filter_from_state`].
pub fn filter(
    parameters: Parameters,
    observations: &[f64],
    budget: OutputBudget,
) -> Result<Filter, Error> {
    filter_from_state(State::new(parameters), observations, budget)
}

/// Batch smoothing from an explicit state (fixed parameters; no parameter fitting), with
/// pre-observation predictions and post-observation estimates. Empty input refuses (note that the
/// returned error text says `"a batch fit"` for this empty-slice guard, meaning batch smoothing);
/// initial state is borrowed by value and stays unchanged on any refusal. No scratch vectors are
/// allocated.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `observations` is
/// empty or an observation is invalid, [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit)
/// if `observations.len()` exceeds `budget` limits or allocation fails or `observed_periods`
/// overflows, and [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) via [`State::observe`].
pub fn filter_from_state(
    mut initial: State,
    observations: &[f64],
    budget: OutputBudget,
) -> Result<Filter, Error> {
    if observations.is_empty() {
        return Err(crate::Error::invalid(
            "invalid TSB input: a batch fit requires at least one observation",
        ));
    }
    let mut steps = allocate(observations.len(), budget)?;
    for &demand in observations {
        steps.push(initial.observe(demand)?);
    }
    Ok(Filter {
        steps,
        final_state: initial,
    })
}

fn unit_interval(value: f64) -> bool {
    value.is_finite() && (0. ..=1.).contains(&value)
}

// Convex interpolation without separately summing large weighted terms or subtracting signs.
// Rounding can still take it a last digit past an endpoint, and at the very top of the range to a
// refusal.
fn interpolate(previous: f64, observation: f64, coefficient: f64) -> Result<f64, Error> {
    let value = if coefficient == 0. {
        previous
    } else if coefficient == 1. {
        observation
    } else if observation >= previous {
        previous + coefficient * (observation - previous)
    } else {
        observation + (1. - coefficient) * (previous - observation)
    };
    if !value.is_finite() || value < 0. {
        return Err(crate::Error::out_of_range(
            "unsupported TSB numeric range: nonfinite or negative interpolated state",
        ));
    }
    if value == 0.
        && ((previous > 0. && coefficient < 1.) || (observation > 0. && coefficient > 0.))
    {
        return Err(crate::Error::below_normal_unvalued(
            "unsupported TSB numeric range: positive interpolated state rounded to zero",
        ));
    }
    Ok(value)
}

fn estimate(positive_size: Option<f64>, probability: f64) -> Result<Estimate, Error> {
    if !unit_interval(probability) {
        return Err(crate::Error::out_of_range(
            "unsupported TSB numeric range: occurrence probability outside [0, 1]",
        ));
    }
    let rate = match positive_size {
        Some(size) => {
            if !size.is_finite() || size <= 0. {
                return Err(crate::Error::out_of_range(
                    "unsupported TSB numeric range: conditional positive size is not positive finite",
                ));
            }
            let rate = probability * size;
            if !rate.is_finite() || (rate == 0. && probability > 0.) {
                return Err(crate::Error::out_of_range(
                    "unsupported TSB numeric range: positive demand rate overflowed or rounded to zero",
                ));
            }
            rate
        }
        None => {
            if probability != 0. {
                return Err(crate::Error::out_of_range(
                    "unsupported TSB numeric range: absent size requires zero initialized probability",
                ));
            }
            0.
        }
    };
    Ok(Estimate {
        positive_size,
        probability,
        rate,
    })
}

fn allocate<T>(length: usize, budget: OutputBudget) -> Result<Vec<T>, Error> {
    if length > budget.max_steps {
        return Err(crate::Error::work_limit(
            "TSB resource limit: requested steps exceed work budget",
        ));
    }
    let bytes = length
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(crate::Error::work_limit(
            "TSB resource limit: output byte count overflow",
        ))?;
    if bytes > budget.max_output_bytes || bytes > isize::MAX as usize {
        return Err(crate::Error::work_limit(
            "TSB resource limit: requested output exceeds byte budget or addressable allocation",
        ));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(length)
        .map_err(|_| crate::Error::work_limit("TSB resource limit: output allocation failed"))?;
    Ok(output)
}
