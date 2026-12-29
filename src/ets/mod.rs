//! Six additive-error ETS forms with known initial states: `ANN` (additive error,
//! no trend, no season), `AAN` (additive error, additive trend, no season),
//! `AAdN` (additive error, damped additive trend, no season), `ANA` (additive
//! error, no trend, additive season), `AAA` (additive error, additive trend,
//! additive season), and `AAdA` (additive error, damped additive trend, additive
//! season).
//!
//! Native innovations recursions, point forecasts with supplied parameters and smoothing-only fitting.
//! Initial states remain caller-supplied. No automatic model/period selection,
//! estimated initialization, multiplicative forms, intervals or demand repair.
//! The model equations, assumptions and fit limits follow below.
//!
//! Hyndman, Koehler, Snyder and Grose (2002), "A state space framework for
//! automatic forecasting using exponential smoothing methods", *International
//! Journal of Forecasting* 18(3), 439-454, DOI 10.1016/S0169-2070(01)00110-8,
//! <https://robjhyndman.com/papers/hksg.pdf>, establishes the framework. Damping
//! starts immediately, following Gardner and McKenzie (1985),
//! DOI 10.1287/mnsc.31.10.1237, and statsmodels `ETSModel`; the 2002 paper
//! (p. 441) uses delayed damping. Further reading, not consulted for this
//! implementation: E. S. Gardner Jr. (1985), "Exponential smoothing: the state
//! of the art", *Journal of Forecasting* 4(1). The formulas here are stated in
//! this module's documentation and checked against `tests/fixtures/ets`.
//!
//! ```
//! use marketing::ets::{Model, Parameters, State, Trend, filter};
//! let model = Model { trend: Trend::None, seasonal_period: None };
//! let parameters = Parameters { alpha: 0.5, beta: None, gamma: None, phi: None };
//! let initial = State { level: 10.0, trend: None, seasons: vec![], phase: 0 };
//! let result = filter(&[12.0, 11.0], model, parameters, &initial)?;
//! assert_eq!(result.fitted(), &[10.0, 11.0]);
//! assert_eq!(result.forecast(2)?, vec![11.0, 11.0]);
//! # Ok::<(), marketing::Error>(())
//! ```
#![doc = include_str!("README.md")]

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
use crate::close_fit::{SHARE, is_whole};
use crate::experiment::typed::whole_steps;

mod fit;
mod stability;
pub use fit::{Diagnostics, Fit, FitOptions, FitReason, Termination, fit_smoothing};

/// Admission ceilings apply before allocation, including forecasts. A ceiling may rise in any
/// release and falls only in a minor release, with a changelog entry. Largest admitted number of
/// observations.
pub const MAX_OBSERVATIONS: usize = 1_000_000;
/// Largest admitted additive seasonal period.
pub const MAX_PERIOD: usize = 10_000;
/// Largest admitted forecast horizon.
pub const MAX_HORIZON: usize = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Trend component chosen by the caller.
pub enum Trend {
    /// No trend component.
    None,
    /// Undamped additive trend.
    Additive,
    /// Additive trend with immediate damping.
    DampedAdditive,
}

/// Additive errors always. `Some(m)` requests additive seasons with `m >= 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Additive-error form and optional additive seasonal period.
pub struct Model {
    /// Trend form: none, additive or damped additive.
    pub trend: Trend,
    /// Additive seasonal cycle length, or no seasonality.
    pub seasonal_period: Option<usize>,
}
impl Model {
    /// Check that a seasonal period, when present, is between 2 and `MAX_PERIOD`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
    /// `seasonal_period` is `Some(m)` with `m < 2` or `m > MAX_PERIOD`.
    pub fn validate(self) -> Result<(), Error> {
        if self
            .seasonal_period
            .is_some_and(|m| !(2..=MAX_PERIOD).contains(&m))
        {
            return Err(input(
                "ets: seasonal period must be between 2 and MAX_PERIOD",
            ));
        }
        Ok(())
    }
    fn has_trend(self) -> bool {
        self.trend != Trend::None
    }
    fn dimensions(self) -> usize {
        1 + usize::from(self.has_trend())
            + usize::from(self.seasonal_period.is_some())
            + usize::from(self.trend == Trend::DampedAdditive)
    }
}

/// `beta` is the innovation coefficient, never beta-star. Absent components
/// require `None`, including phi for undamped models. Fixed domains are inclusive
/// `alpha` in `[0,1]`, `beta` in `[0,alpha]`, `gamma` in `[0,1-alpha]`, `phi` in `(0,1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
/// Fixed smoothing coefficients for the chosen form.
pub struct Parameters {
    /// Level innovation coefficient.
    pub alpha: f64,
    /// Trend innovation coefficient, present only for a trend.
    pub beta: Option<f64>,
    /// Seasonal innovation coefficient, present only with additive seasons.
    pub gamma: Option<f64>,
    /// Immediate damping coefficient, present only for a damped trend.
    pub phi: Option<f64>,
}
impl Parameters {
    /// Check the model, then check that each coefficient is finite, lies in its
    /// documented domain and is present exactly when the model has its component.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `model` is
    /// invalid or any smoothing coefficient is missing, extraneous, nonfinite, or outside
    /// its documented domain.
    pub fn validate(self, model: Model) -> Result<(), Error> {
        model.validate()?;
        if !in_range(self.alpha, 0., 1.)
            || !optional_range(self.beta, model.has_trend(), 0., self.alpha)
            || !optional_range(self.gamma, model.seasonal_period.is_some(), 0., 1.)
            // Two typed shares that add up to 1 never round above it: together they are stored within three
            // eighths of an epsilon, and the next number above 1 is a whole epsilon away.
            || self.gamma.is_some_and(|gamma| self.alpha + gamma > 1.)
            || !optional_range(self.phi, model.trend == Trend::DampedAdditive, 0., 1.)
            || self.phi.is_some_and(|phi| phi <= 0.)
        {
            return Err(input(
                "ets: invalid smoothing domain or irrelevant/missing parameter",
            ));
        }
        Ok(())
    }
    fn damping(self) -> f64 {
        self.phi.unwrap_or(1.)
    }
}
fn in_range(x: f64, lo: f64, hi: f64) -> bool {
    x.is_finite() && x >= lo && x <= hi
}
fn optional_range(x: Option<f64>, required: bool, lo: f64, hi: f64) -> bool {
    match x {
        Some(v) => required && in_range(v, lo, hi),
        None => !required,
    }
}

/// Level/trend before the first supplied observation. Seasons are a chronological
/// cycle of lagged seasonal states. `seasons[phase]` belongs to the next observation;
/// the next index follows modulo m. No centering or normalization is performed.
/// Final states use the same convention, so filtering can continue in chunks.
#[derive(Debug, Clone, PartialEq)]
/// Known level, trend and seasonal states before the next observation.
pub struct State {
    /// Level state in observation units.
    pub level: f64,
    /// Trend component or state, absent when the model has no trend.
    pub trend: Option<f64>,
    /// Seasonal states in chronological cyclic order.
    pub seasons: Vec<f64>,
    /// Index of the seasonal slot used for the next observation or current update.
    pub phase: usize,
}
impl State {
    /// Check finite values, dimensions and the documented parameter or state domain.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `model` is
    /// invalid, any state value is nonfinite, `trend` or `seasons.len()` disagrees with
    /// `model`, or `phase` is invalid for the cycle length.
    pub fn validate(&self, model: Model) -> Result<(), Error> {
        model.validate()?;
        let m = model.seasonal_period.unwrap_or(0);
        if !self.level.is_finite()
            || self.trend.is_some() != model.has_trend()
            || self.trend.is_some_and(|v| !v.is_finite())
            || self.seasons.len() != m
            || self.seasons.iter().any(|v| !v.is_finite())
            || (m == 0 && self.phase != 0)
            || (m > 0 && self.phase >= m)
        {
            return Err(input(
                "ets: invalid state values, dimensions or seasonal phase",
            ));
        }
        Ok(())
    }
}
/// State evolution stores only the updated seasonal slot, not a dense copy of
/// every lag at every time. `phase` identifies that slot before advancing.
#[derive(Debug, Clone, Copy)]
/// Updated states after one observation, with the seasonal slot consumed.
pub struct Update {
    /// Level state in observation units.
    pub level: f64,
    /// Trend component or state, absent when the model has no trend.
    pub trend: Option<f64>,
    /// Updated seasonal slot value, absent for a nonseasonal model.
    pub season: Option<f64>,
    /// Index of the seasonal slot used for the next observation or current update.
    pub phase: usize,
}
#[derive(Debug, Clone)]
/// Fixed-parameter innovations, state updates and final state.
pub struct Filter {
    model: Model,
    parameters: Parameters,
    fitted: Vec<f64>,
    residuals: Vec<f64>,
    updates: Vec<Update>,
    final_state: State,
    sse: f64,
    variance: f64,
    log_likelihood: Option<f64>,
}
impl Filter {
    /// Return the fixed model form.
    pub fn model(&self) -> Model {
        self.model
    }
    /// Return the smoothing parameters.
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }
    /// Return one-step predictions before each observation.
    pub fn fitted(&self) -> &[f64] {
        &self.fitted
    }
    /// Return observed values minus their one-step predictions.
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }
    /// Return the state update after each observation.
    pub fn updates(&self) -> &[Update] {
        &self.updates
    }
    /// Return the state immediately after the last observation.
    pub fn final_state(&self) -> &State {
        &self.final_state
    }
    /// Return the compensated sum of squared innovations.
    pub fn sse(&self) -> f64 {
        self.sse
    }
    /// ML variance SSE/n, using all declared innovations. Zero remains useful for
    /// deterministic filtering, but has no finite positive-variance Gaussian ML.
    pub fn innovation_variance(&self) -> f64 {
        self.variance
    }
    /// Return the concentrated Gaussian log likelihood, absent for exact zero SSE.
    pub fn log_likelihood(&self) -> Option<f64> {
        self.log_likelihood
    }
    /// Forecast from the final states.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for invalid
    /// stored parameters/state, [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if
    /// `horizon > MAX_HORIZON` or output allocation fails, and
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any forecast step
    /// becomes nonfinite.
    pub fn forecast(&self, horizon: usize) -> Result<Vec<f64>, Error> {
        forecast(self.model, self.parameters, &self.final_state, horizon)
    }
}
fn input(message: &'static str) -> Error {
    crate::Error::invalid(message)
}
fn finite(x: f64) -> Result<f64, Error> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(crate::Error::out_of_range(
            "ets: nonfinite recursion or forecast arithmetic",
        ))
    }
}
fn buffer<T>(n: usize) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| crate::Error::work_limit("ets: allocation failed"))?;
    Ok(v)
}
fn copy_state(initial: &State) -> Result<State, Error> {
    let mut seasons = buffer(initial.seasons.len())?;
    seasons.extend_from_slice(&initial.seasons);
    Ok(State {
        level: initial.level,
        trend: initial.trend,
        seasons,
        phase: initial.phase,
    })
}
fn validate_data(y: &[f64]) -> Result<(), Error> {
    if y.len() > MAX_OBSERVATIONS {
        return Err(crate::Error::work_limit(
            "ets: observations must be finite, nonempty and within MAX_OBSERVATIONS",
        ));
    }
    if y.is_empty() || y.iter().any(|v| !v.is_finite()) {
        return Err(input(
            "ets: observations must be finite, nonempty and within MAX_OBSERVATIONS",
        ));
    }
    Ok(())
}
// Predict and update from old states. No per-observation allocations.
// An innovation of at most `share` of the numbers it is made of is rounding, and none when they are whole.
fn advance(
    y: f64,
    p: Parameters,
    state: &mut State,
    share: f64,
) -> Result<(f64, f64, Update), Error> {
    let b = finite(p.damping() * state.trend.unwrap_or(0.))?;
    let base = finite(state.level + b)?;
    let phase = state.phase;
    let seasonal = state.seasons.get(phase).copied().unwrap_or(0.);
    let fitted = finite(base + seasonal)?;
    let mut error = finite(y - fitted)?;
    if share > 0. && error != 0. {
        let parts = [y, state.level, b, seasonal];
        let calculated = parts.iter().filter(|&&v| !is_whole(v));
        if error.abs() <= share * calculated.map(|v| v.abs()).sum::<f64>() {
            error = 0.;
        }
    }
    state.level = finite(base + p.alpha * error)?;
    if let Some(beta) = p.beta {
        state.trend = Some(finite(b + beta * error)?);
    }
    let season = if let Some(gamma) = p.gamma {
        let next = finite(seasonal + gamma * error)?;
        state.seasons[phase] = next;
        state.phase = (phase + 1) % state.seasons.len();
        Some(next)
    } else {
        None
    };
    Ok((
        fitted,
        error,
        Update {
            level: state.level,
            trend: state.trend,
            season,
            phase,
        },
    ))
}
// Compensated sum of nonnegative squares, with explicit representability guards.
#[derive(Default)]
struct Squares {
    sum: f64,
    correction: f64,
}
impl Squares {
    fn add(&mut self, e: f64) -> Result<(), Error> {
        let square = finite(e * e)?;
        if e != 0. && square == 0. {
            return Err(crate::Error::below_normal_unvalued(
                "ets: innovation square underflow",
            ));
        }
        let adjusted = square - self.correction;
        let sum = finite(self.sum + adjusted)?;
        self.correction = (sum - self.sum) - adjusted;
        self.sum = sum;
        Ok(())
    }
}
fn likelihood(sse: f64, n: usize) -> Result<(f64, Option<f64>), Error> {
    let variance = sse / n as f64;
    if sse > 0. && variance == 0. {
        return Err(crate::Error::below_normal_unvalued(
            "ets: innovation variance underflow",
        ));
    }
    let ll = if sse > 0. {
        Some(finite(
            -0.5 * n as f64 * ((2. * std::f64::consts::PI).ln() + 1. + variance.ln()),
        )?)
    } else {
        None
    };
    Ok((variance, ll))
}
/// Fixed-parameter filtering. Equally spaced complete observations are a caller
/// obligation. Zero and negative observations/forecasts are valid additive data.
/// When [rounding](crate::panel#predictor-precision) explains how far every observation lies from its forecast, the
/// innovations are zero, the SSE too, and there is no likelihood.
///
/// The recursion runs on the series as given. When its changes are far smaller than its level, an update can be lost in
/// the last digit of the level, and the errors come out too large or too small. Take the level off the observations and
/// the initial level first. [`fit_smoothing`] tries that by itself: see [Series far from
/// zero](crate::ets#series-far-from-zero).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `y` is empty or
/// nonfinite, or `model`, `p`, or `initial` fails validation;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `y.len() > MAX_OBSERVATIONS` or
/// buffer allocation fails; [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any
/// recursion, squared innovation, SSE, variance, or log likelihood becomes nonfinite; and
/// [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a nonzero innovation's square
/// or positive-SSE variance underflows to zero.
pub fn filter(y: &[f64], model: Model, p: Parameters, initial: &State) -> Result<Filter, Error> {
    validate_data(y)?;
    p.validate(model)?;
    initial.validate(model)?;
    let start = [initial.level, initial.trend.unwrap_or(0.)];
    // Typed numbers leave no more than the last digits of the sums.
    let share = if whole_steps([y, &start, &initial.seasons]).is_some() {
        2. * f64::EPSILON
    } else {
        0.5 * SHARE
    };
    let mut state = copy_state(initial)?;
    let mut on_forecast = |&value: &f64| {
        advance(value, p, &mut state, share).is_ok_and(|(_, innovation, _)| innovation == 0.)
    };
    let share = if y.iter().all(&mut on_forecast) {
        share
    } else {
        0.
    };
    filter_within(y, model, p, initial, share)
}
fn filter_within(
    y: &[f64],
    model: Model,
    p: Parameters,
    initial: &State,
    share: f64,
) -> Result<Filter, Error> {
    validate_data(y)?;
    p.validate(model)?;
    initial.validate(model)?;
    let mut state = copy_state(initial)?;
    let mut fitted = buffer(y.len())?;
    let mut residuals = buffer(y.len())?;
    let mut updates = buffer(y.len())?;
    let mut squares = Squares::default();
    for &value in y {
        let (f, e, u) = advance(value, p, &mut state, share)?;
        squares.add(e)?;
        fitted.push(f);
        residuals.push(e);
        updates.push(u);
    }
    let (variance, ll) = likelihood(squares.sum, y.len())?;
    Ok(Filter {
        model,
        parameters: p,
        fitted,
        residuals,
        updates,
        final_state: state,
        sse: squares.sum,
        variance,
        log_likelihood: ll,
    })
}
/// Point forecasts conditional on supplied states. The trend contribution is
/// b * sum(phi^j, j=1..h). Seasons repeat starting at `state.phase`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `model`, `p`, or
/// `state` fails validation; [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if
/// `horizon > MAX_HORIZON` or output allocation fails; and
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any forecast arithmetic becomes
/// nonfinite.
pub fn forecast(
    model: Model,
    p: Parameters,
    state: &State,
    horizon: usize,
) -> Result<Vec<f64>, Error> {
    p.validate(model)?;
    state.validate(model)?;
    if horizon > MAX_HORIZON {
        return Err(crate::Error::work_limit("ets: horizon exceeds MAX_HORIZON"));
    }
    let mut output = buffer(horizon)?;
    let mut contribution = 0.;
    let mut step = state.trend.unwrap_or(0.);
    for h in 0..horizon {
        step = finite(step * p.damping())?;
        contribution = finite(contribution + step)?;
        let season = if state.seasons.is_empty() {
            0.
        } else {
            state.seasons[(state.phase + h) % state.seasons.len()]
        };
        output.push(finite(finite(state.level + contribution)? + season)?);
    }
    Ok(output)
}
