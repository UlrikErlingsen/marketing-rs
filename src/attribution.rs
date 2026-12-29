//! Multi-touch marketing attribution: rule-based heuristics, Markov-chain removal effects, and
//! cooperative-game Shapley values.
//!
//! This module implements:
//!
//! - Rule-based multi-touch attribution models over customer touchpoint journeys ([`Journey`],
//!   [`AttributionResult`]): [`first_touch`], [`last_touch`], [`linear`], [`position_based`],
//!   and [`time_decay`].
//! - Data-driven Markov-chain removal-effect attribution ([`markov_attribution`],
//!   [`MarkovAttributionResult`]) for first-order and higher-order absorbing transition graphs.
//! - Full-enumeration cooperative-game Shapley-value attribution from a full characteristic function
//!   ([`shapley_attribution`]) or directly from customer journeys ([`shapley_from_journeys`]).
//!
//! All values are dimensionless floating-point scalars. Currency conversion, rounding policies,
//! and consent or filtering rules belong in callers outside this crate.
//!
//! # Sources and conventions
//!
//! - L. S. Shapley (1953), "A Value for *n*-Person Games", in H. W. Kuhn and A. W. Tucker (eds.),
//!   *Contributions to the Theory of Games*, Vol. II, Annals of Mathematics Studies 28, Princeton
//!   University Press. For a cooperative game, the crate computes
//!   `phi_i = sum_{S subseteq N \ {i}} (|S|! (n - |S| - 1)! / n!) * (v(S union {i}) - v(S))`.
//! - E. Anderl, I. Becker, F. von Wangenheim, and J. H. Schumann (2016), "Mapping the customer
//!   journey: Lessons learned from graph-based online attribution modeling", *International
//!   Journal of Research in Marketing* 33(3), 457-474.
//!   <https://doi.org/10.1016/j.ijresmar.2016.03.001>. Read in the authors' version of November
//!   2015, whose page numbers differ from the journal's: the chain of channels with a start, a
//!   conversion and a null state, the removal effect and the higher orders are in Section 4.3
//!   (pp. 13-14 of that version).
//!
//! Conventions of this crate:
//!
//! - **Removal effect.** Anderl et al. report the change in the conversion probability when a state
//!   is removed. This crate divides that change by the baseline: `1 - p_without_channel / p_baseline`.
//!   The shares are the same, because both forms are divided by their sum.
//! - **Orders above one are a variant of this crate.** Anderl et al. take a channel's effect as the
//!   mean of the removal effects of the states that end in that channel. This crate removes every
//!   state that contains the channel, all at once, and measures one effect. For order 1 the two rules
//!   agree. From order 2 they can differ: for the paths `A > C` and `B > C`, both converting, and
//!   order 2, this crate gives A, B and C shares of 25, 25 and 50 percent, and the rule of Anderl et
//!   al. gives one third each.
//!
//! # Numerical formulation
//!
//! - **Markov hitting probabilities by linear solve:** For each empirical chain (full and with channel `c`
//!   removed), the conversion probability from every transient state solves `(I - Q) h = r` using
//!   row-equilibrated Gaussian elimination with partial pivoting and a deterministic 1-norm
//!   reciprocal condition estimator (`rcond >= 1e-12`). Diagonal entries `(I - Q)_{ii}` are formed
//!   directly from integer off-self counts `(row_total - self_count) / row_total` to avoid
//!   self-loop cancellation when `Q_{ii}` is near `1.0`. Because every finite journey terminates at
//!   `Conversion` or `Null`, the empirical transient submatrix `Q` satisfies `rho(Q) < 1`, and
//!   removing any channel `c` redirects incoming edges to `Null` (`0 <= Q_{-c} <= Q`), so
//!   `0 <= p_{-c} <= p_base` holds mathematically. Floating-point rounding noise beyond `[0, 1]`
//!   within the condition-scaled bound `clamp(64 * m * eps / rcond, 1e-12, 1e-6)` is clamped to
//!   `[0, 1]`; larger discrepancies refuse with [`crate::ErrorKind::InsufficientPrecision`].
//! - **Integer Shapley denominators and unanimity linearity:** For general cooperative games in
//!   [`shapley_attribution`] (`n <= MAX_SHAPLEY_CHANNELS = 20`), `n * C(n - 1, k) <= 1_847_560` is
//!   exact in both `u64` and `f64`; marginal contributions `v(S union {i}) - v(S)` are grouped by
//!   coalition size `k = |S|` and summed with Neumaier compensated summation before dividing once
//!   per size `k`. A dummy player gets exactly `0.0`. Symmetry and efficiency
//!   `sum_i phi_i = v(N) - v(empty)` hold up to rounding: for the three-channel game
//!   `[0.0, 0.1, 0.1, 0.1, 0.4, 0.5, 0.6, 1.0]` the values sum to `0.9999999999999999`, not
//!   `1.0`. For journey datasets in [`shapley_from_journeys`], Shapley
//!   linearity decomposes the additive characteristic function into unanimity games over each
//!   converting journey's distinct channel set `U_j`, accumulating `value / |U_j|` in
//!   `O(total_touchpoints)` time and `O(n_channels)` memory without cancellation or `2^n` blowup.
//!
//! ```
//! use marketing::attribution::{
//!     Journey, first_touch, last_touch, linear, markov_attribution, position_based,
//!     shapley_attribution, time_decay,
//! };
//!
//! let journeys = vec![
//!     Journey::new(vec![0, 1], true, 100.0),
//!     Journey::new(vec![0, 2], true, 100.0),
//!     Journey::new(vec![1, 2], false, 0.0),
//! ];
//!
//! let lin = linear(&journeys, 3)?;
//! assert!((lin.channel_credits[0] - 100.0).abs() < 1e-12);
//! assert!((lin.channel_credits[1] - 50.0).abs() < 1e-12);
//! assert!((lin.channel_credits[2] - 50.0).abs() < 1e-12);
//!
//! let ft = first_touch(&journeys, 3)?;
//! assert!((ft.channel_credits[0] - 200.0).abs() < 1e-12);
//!
//! let lt = last_touch(&journeys, 3)?;
//! assert!((lt.channel_credits[1] - 100.0).abs() < 1e-12);
//! assert!((lt.channel_credits[2] - 100.0).abs() < 1e-12);
//!
//! let pos = position_based(&journeys, 3, 0.4, 0.4)?;
//! assert!((pos.total_value - 200.0).abs() < 1e-12);
//!
//! let td = time_decay(&journeys, 3, 1.0)?;
//! assert!((td.total_value - 200.0).abs() < 1e-12);
//!
//! let mk = markov_attribution(&journeys, 3, 1)?;
//! assert!((mk.baseline_conversion_rate - 2.0 / 3.0).abs() < 1e-12);
//! assert!((mk.channel_shares.iter().sum::<f64>() - 1.0).abs() < 1e-12);
//!
//! // Two-channel synergistic cooperative game: v({}) = 0, v({0}) = 10, v({1}) = 20, v({0,1}) = 50.
//! let phi = shapley_attribution(&[0.0, 10.0, 20.0, 50.0], 2)?;
//! assert!((phi[0] - 20.0).abs() < 1e-12);
//! assert!((phi[1] - 30.0).abs() < 1e-12);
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

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use crate::Error;
use crate::whole::shares_out;

/// Zero-based channel index identifying a marketing touchpoint channel (`0..n_channels`).
pub type ChannelId = usize;

/// Largest admitted number of channels in rule-based, Markov, and journey-based Shapley
/// attribution functions.
pub const MAX_CHANNELS: usize = 512;

/// Largest admitted number of journeys in a single attribution call.
pub const MAX_JOURNEYS: usize = 2_000_000;

/// Largest admitted Markov chain order in [`markov_attribution`].
pub const MAX_MARKOV_ORDER: usize = 4;

/// Largest admitted number of distinct observed channel history states (excluding `Start`,
/// `Conversion`, and `Null`) in [`markov_attribution`].
pub const MAX_MARKOV_STATES: usize = 640;

/// Largest admitted number of channels in [`shapley_attribution`].
///
/// A full coalition value table has `2^n_channels` entries, so `20` bounds the table to
/// `1_048_576` entries.
pub const MAX_SHAPLEY_CHANNELS: usize = 20;

/// Minimum accepted reciprocal 1-norm condition number for row-equilibrated linear solves.
const RCOND_MIN: f64 = 1e-12;

/// Baseline tolerance for tiny floating-point overshoot beyond `[0, 1]` in Markov probabilities
/// and removal effects.
const PROB_CLAMP_TOL: f64 = 1e-12;

/// Upper ceiling on condition-scaled clamping tolerance for Markov probabilities and removal
/// effects.
const PROB_CLAMP_MAX: f64 = 1e-6;

const EMPTY_JOURNEYS: Error = Error::invalid("attribution: journeys must not be empty");
const TOO_MANY_JOURNEYS: Error =
    Error::work_limit("attribution: journey count exceeds MAX_JOURNEYS");
const ZERO_CHANNELS: Error = Error::invalid("attribution: n_channels must be at least 1");
const TOO_MANY_CHANNELS: Error = Error::work_limit("attribution: n_channels exceeds MAX_CHANNELS");
const TOO_MANY_SHAPLEY_CHANNELS: Error =
    Error::work_limit("attribution: n_channels exceeds MAX_SHAPLEY_CHANNELS");
const EMPTY_TOUCHPOINTS: Error =
    Error::invalid("attribution: every journey must contain at least one touchpoint");
const CHANNEL_OUT_OF_RANGE: Error =
    Error::invalid("attribution: touchpoint channel index must be less than n_channels");
const INVALID_VALUE: Error =
    Error::invalid("attribution: journey value must be finite and nonnegative");
const TIMESTAMP_LEN_MISMATCH: Error =
    Error::invalid("attribution: timestamps length must equal channels length");
const INVALID_TIMESTAMP: Error = Error::invalid("attribution: timestamps must be finite");
const NON_MONOTONIC_TIMESTAMPS: Error =
    Error::invalid("attribution: timestamps must be monotonically nondecreasing");
const INVALID_POSITION_WEIGHTS: Error = Error::invalid(
    "attribution: first_weight and last_weight must be finite, nonnegative, with 0 < first_weight + last_weight <= 1",
);
const INVALID_HALF_LIFE: Error =
    Error::invalid("attribution: half_life must be finite and strictly positive");
const INVALID_MARKOV_ORDER: Error = Error::invalid("attribution: Markov order must be at least 1");
const MARKOV_ORDER_LIMIT: Error =
    Error::work_limit("attribution: Markov order exceeds MAX_MARKOV_ORDER");
const MARKOV_STATES_LIMIT: Error =
    Error::work_limit("attribution: observed Markov state count exceeds MAX_MARKOV_STATES");
const NO_CONVERSIONS_MARKOV: Error = Error::not_identified(
    "attribution: baseline conversion rate is zero; Markov removal effects are not identified",
);
const ZERO_REMOVAL_EFFECTS: Error = Error::not_identified(
    "attribution: sum of Markov removal effects is zero; channel shares are not identified",
);
const SINGULAR_MARKOV_SYSTEM: Error =
    Error::not_convergent("attribution: Markov linear system (I - Q) is singular");
const ILL_CONDITIONED_MARKOV_SYSTEM: Error = Error::precision(
    "attribution: Markov linear system is too ill-conditioned to solve to the stated precision",
);
const MARKOV_PROB_PRECISION: Error = Error::precision(
    "attribution: Markov removal-effect solve fell outside the valid probability range",
);
const COALITION_LEN_MISMATCH: Error =
    Error::invalid("attribution: coalition_values length must equal 2^n_channels");
const INVALID_COALITION_VALUE: Error =
    Error::invalid("attribution: coalition values must be finite");
const VALUE_OVERFLOW: Error =
    Error::out_of_range("attribution: computed value exceeds the largest finite number");
const ALLOCATION_FAILED: Error =
    Error::work_limit("attribution: could not reserve memory for computation");

/// A single customer touchpoint journey with conversion outcome and value.
///
/// `channels` lists touchpoint channel indices in chronological order (`0..n_channels`).
/// `converted` records whether the journey ended in conversion.
/// `value` is a finite nonnegative scalar attributed across channels when `converted` is `true`;
/// it is still validated as finite and nonnegative when `converted` is `false`.
/// When `timestamps` is `Some`, it must have the same length as `channels` and contain finite
/// monotonically nondecreasing times.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Journey {
    /// Ordered sequence of channel indices (`0..n_channels`) visited on this journey.
    pub channels: Vec<ChannelId>,
    /// Whether this journey ended in a conversion.
    pub converted: bool,
    /// Nonnegative finite conversion value (attributed when `converted` is `true`).
    pub value: f64,
    /// Optional monotonically nondecreasing touchpoint timestamps matching `channels`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub timestamps: Option<Vec<f64>>,
}

impl Journey {
    /// Constructs a journey without explicit timestamps.
    pub fn new(channels: Vec<ChannelId>, converted: bool, value: f64) -> Self {
        Self {
            channels,
            converted,
            value,
            timestamps: None,
        }
    }

    /// Constructs a journey with explicit touchpoint timestamps.
    pub fn with_timestamps(
        channels: Vec<ChannelId>,
        converted: bool,
        value: f64,
        timestamps: Vec<f64>,
    ) -> Self {
        Self {
            channels,
            converted,
            value,
            timestamps: Some(timestamps),
        }
    }
}

/// Output of a multi-touch attribution model allocating conversion value across channels.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AttributionResult {
    /// Value credited to each channel (`len == n_channels`).
    ///
    /// Sums to [`total_value`](Self::total_value) within floating-point rounding.
    /// Each credit can round to zero for subnormal totals. Shares are
    /// calculated before that rounding.
    pub channel_credits: Vec<f64>,
    /// Normalized share of total value credited to each channel (`len == n_channels`).
    ///
    /// The credits divided by their total, so that the shares add up to 1 but for the last digits. All `0.0` when
    /// `total_value == 0.0`.
    pub channel_shares: Vec<f64>,
    /// Sum of `value` across all converting journeys.
    pub total_value: f64,
}

/// Output of Markov-chain removal-effect attribution (Anderl et al., 2016, Section 4.3, for order 1).
///
/// From order 2 the removal effects and shares follow this crate's own rule, which removes every
/// state that contains the channel at once. They can differ from those of Anderl et al., who average
/// over the states that end in the channel. See [`markov_attribution`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MarkovAttributionResult {
    /// Baseline conversion probability from `Start` in the full empirical Markov chain.
    pub baseline_conversion_rate: f64,
    /// Removal effect `RE_c = 1 - p_{-c} / p_base` for each channel `c in 0..n_channels`: the change
    /// in the conversion probability, divided by the baseline.
    pub removal_effects: Vec<f64>,
    /// Normalized attribution share `RE_c / sum_j RE_j` for each channel (`len == n_channels`),
    /// subject to rounding.
    pub channel_shares: Vec<f64>,
    /// Value credited to each channel: `total_value * channel_shares[c]` (`len == n_channels`).
    pub channel_credits: Vec<f64>,
    /// Sum of `value` across all converting journeys.
    pub total_value: f64,
}

/// First-touch attribution: credits 100% of each converting journey's value to its first channel.
///
/// The order of two touches is [compared as stored](crate#numbers-as-stored).
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `journeys` is empty, `n_channels == 0`, any journey has
///   no touchpoints, any channel index is `>= n_channels`, any `value` is non-finite or negative,
///   or any provided `timestamps` fail length, finiteness, or monotonicity checks.
/// - [`crate::ErrorKind::WorkLimit`] if `journeys.len() > MAX_JOURNEYS` or
///   `n_channels > MAX_CHANNELS`.
/// - [`crate::ErrorKind::OutOfRange`] if accumulated value overflows `f64`.
pub fn first_touch(journeys: &[Journey], n_channels: usize) -> Result<AttributionResult, Error> {
    validate_journeys(journeys, n_channels)?;

    let mut credits = vec![NeumaierSum::default(); n_channels];
    let mut total = NeumaierSum::default();

    for j in journeys {
        if j.converted {
            total.add(j.value);
            credits[j.channels[0]].add(j.value);
        }
    }

    finalize_attribution_result(1.0, &credits, total)
}

/// Last-touch attribution: credits 100% of each converting journey's value to its final channel.
///
/// The order of two touches is [compared as stored](crate#numbers-as-stored).
///
/// # Errors
///
/// Same input, limit, and overflow refusals as [`first_touch`].
pub fn last_touch(journeys: &[Journey], n_channels: usize) -> Result<AttributionResult, Error> {
    validate_journeys(journeys, n_channels)?;

    let mut credits = vec![NeumaierSum::default(); n_channels];
    let mut total = NeumaierSum::default();

    for j in journeys {
        if j.converted {
            total.add(j.value);
            let last = j.channels[j.channels.len() - 1];
            credits[last].add(j.value);
        }
    }

    finalize_attribution_result(1.0, &credits, total)
}

/// Linear attribution: splits each converting journey's value equally across all touchpoints.
///
/// A channel that appears `r` times in a journey of length `m` receives `(r / m) * value`.
///
/// The order of two touches is [compared as stored](crate#numbers-as-stored).
///
/// # Errors
///
/// Same input, limit, and overflow refusals as [`first_touch`].
pub fn linear(journeys: &[Journey], n_channels: usize) -> Result<AttributionResult, Error> {
    let scale = validate_journeys(journeys, n_channels)?;

    let mut credits = vec![NeumaierSum::default(); n_channels];
    let mut total = NeumaierSum::default();

    for j in journeys {
        if j.converted {
            let value = j.value * scale;
            total.add(value);
            let share = value / (j.channels.len() as f64);
            if !share.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            for &ch in &j.channels {
                credits[ch].add(share);
            }
        }
    }

    finalize_attribution_result(scale, &credits, total)
}

/// Position-based (U-shaped) attribution with configurable first-touch and last-touch weights.
///
/// For a converting journey of length `m`:
/// - `m == 1`: the single touchpoint receives `100%` of `value`.
/// - `m == 2`: the first touchpoint receives `first_weight / (first_weight + last_weight)` and
///   the second receives `last_weight / (first_weight + last_weight)`.
/// - `m >= 3`: the first touchpoint receives `first_weight`, the last receives `last_weight`, and
///   each of the `m - 2` interior touchpoints receives
///   `(1.0 - first_weight - last_weight) / (m - 2)`.
///
/// Standard U-shaped attribution uses `first_weight = 0.4` and `last_weight = 0.4` (leaving `0.2`
/// split equally across middle touchpoints).
///
/// The order of two touches is [compared as stored](crate#numbers-as-stored).
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `first_weight` or `last_weight` is not finite, is
///   negative, or violates `0.0 < first_weight + last_weight <= 1.0`, or for invalid journeys or
///   `n_channels == 0`.
/// - [`crate::ErrorKind::WorkLimit`] if `journeys.len() > MAX_JOURNEYS` or
///   `n_channels > MAX_CHANNELS`.
/// - [`crate::ErrorKind::OutOfRange`] if intermediate or accumulated credits overflow `f64`.
pub fn position_based(
    journeys: &[Journey],
    n_channels: usize,
    first_weight: f64,
    last_weight: f64,
) -> Result<AttributionResult, Error> {
    let scale = validate_journeys(journeys, n_channels)?;

    if !first_weight.is_finite()
        || !last_weight.is_finite()
        || first_weight < 0.0
        || last_weight < 0.0
    {
        return Err(INVALID_POSITION_WEIGHTS);
    }
    let endpoint_sum = first_weight + last_weight;
    if !endpoint_sum.is_finite() || endpoint_sum <= 0.0 || endpoint_sum > 1.0 {
        return Err(INVALID_POSITION_WEIGHTS);
    }
    let middle_total = (1.0 - endpoint_sum).max(0.0);
    let two_first = first_weight / endpoint_sum;
    let two_last = last_weight / endpoint_sum;

    let mut credits = vec![NeumaierSum::default(); n_channels];
    let mut total = NeumaierSum::default();

    for j in journeys {
        if !j.converted {
            continue;
        }
        let value = j.value * scale;
        total.add(value);
        let m = j.channels.len();
        match m {
            1 => {
                credits[j.channels[0]].add(value);
            }
            2 => {
                credits[j.channels[0]].add(value * two_first);
                credits[j.channels[1]].add(value * two_last);
            }
            _ => {
                credits[j.channels[0]].add(value * first_weight);
                credits[j.channels[m - 1]].add(value * last_weight);
                let mid_credit = value * (middle_total / ((m - 2) as f64));
                if !mid_credit.is_finite() {
                    return Err(VALUE_OVERFLOW);
                }
                for &ch in &j.channels[1..(m - 1)] {
                    credits[ch].add(mid_credit);
                }
            }
        }
    }

    finalize_attribution_result(scale, &credits, total)
}

/// Time-decay attribution with exponential half-life `half_life > 0`.
///
/// For each converting journey with `m` touchpoints, touchpoint `k` receives unnormalized weight
/// `w_k = 2^{-(t_end - t_k) / half_life}`, normalized by `sum_{j=0}^{m-1} w_j`. When
/// `journey.timestamps` is `Some(ts)`, `t_k = ts[k]` and `t_end = ts[m - 1]`. When
/// `journey.timestamps` is `None`, uniform step indices `t_k = k` and `t_end = m - 1` are used.
///
/// The order of two touches is [compared as stored](crate#numbers-as-stored).
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `half_life` is non-finite or `<= 0.0`, or for invalid
///   journeys or `n_channels == 0`.
/// - [`crate::ErrorKind::WorkLimit`] if `journeys.len() > MAX_JOURNEYS`,
///   `n_channels > MAX_CHANNELS`, or scratch memory cannot be reserved.
/// - [`crate::ErrorKind::OutOfRange`] if `t_end - t_k` or accumulated values overflow `f64`.
pub fn time_decay(
    journeys: &[Journey],
    n_channels: usize,
    half_life: f64,
) -> Result<AttributionResult, Error> {
    let scale = validate_journeys(journeys, n_channels)?;
    if !half_life.is_finite() || half_life <= 0.0 {
        return Err(INVALID_HALF_LIFE);
    }

    let mut credits = vec![NeumaierSum::default(); n_channels];
    let mut total = NeumaierSum::default();
    let mut weights: Vec<f64> = Vec::new();

    for j in journeys {
        if !j.converted {
            continue;
        }
        let value = j.value * scale;
        total.add(value);
        let m = j.channels.len();
        weights.clear();
        weights.try_reserve(m).map_err(|_| ALLOCATION_FAILED)?;

        let mut weight_sum = NeumaierSum::default();
        if let Some(ts) = &j.timestamps {
            let t_end = ts[m - 1];
            for &t_k in ts {
                let dt = t_end - t_k;
                if !dt.is_finite() {
                    return Err(VALUE_OVERFLOW);
                }
                let exponent = -dt / half_life;
                let w = if exponent.is_finite() {
                    exponent.exp2()
                } else {
                    0.0
                };
                weights.push(w);
                weight_sum.add(w);
            }
        } else {
            let last_idx = m - 1;
            for k in 0..m {
                let dt = (last_idx - k) as f64;
                let exponent = -dt / half_life;
                let w = if exponent.is_finite() {
                    exponent.exp2()
                } else {
                    0.0
                };
                weights.push(w);
                weight_sum.add(w);
            }
        }

        let w_total = weight_sum.total();
        if !w_total.is_finite() || w_total <= 0.0 {
            return Err(VALUE_OVERFLOW);
        }

        for (&ch, &w) in j.channels.iter().zip(weights.iter()) {
            let credit = value * (w / w_total);
            if !credit.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            credits[ch].add(credit);
        }
    }

    finalize_attribution_result(scale, &credits, total)
}

/// Markov-chain removal-effect attribution (Anderl et al., 2016, Section 4.3, for order 1; a variant
/// of this crate for higher orders).
///
/// Builds an empirical `order`-th order absorbing Markov chain with transient states `Start` and
/// observed channel-history tuples of length `1..=order`, plus absorbing states `Conversion` and
/// `Null`. Solves `(I - Q) h = r` for the baseline conversion probability `p_base` from
/// `Start`. For each channel `c in 0..n_channels`, removes every state containing `c` (redirecting
/// transitions into those states to `Null`), solves `(I - Q_{-c}) h_{-c} = r_{-c}` for `p_{-c}`,
/// and computes the removal effect `RE_c = 1 - p_{-c} / p_base`. Attribution shares are
/// `RE_c / sum_j RE_j`, and credits allocate `total_value * share_c`.
///
/// Removing every state that contains `c` at once is a convention of this crate. For higher orders
/// Anderl et al. instead average the removal effects of the states that end in `c`. The two rules
/// agree for `order == 1` and can differ from `order == 2`. For the paths `A > C` and `B > C`, both
/// converting, and `order == 2`, this function gives A, B and C shares of 0.25, 0.25 and 0.5, and the
/// rule of Anderl et al. gives one third each.
///
/// Every conversion counts the same, whatever it is worth. A channel that brings a few large orders can get too
/// little of `total_value`: run orders of different size apart.
///
/// Channels that never appear in `journeys` receive removal effect `0.0`, share `0.0`, and credit
/// `0.0`.
///
/// The order of two touches is [compared as stored](crate#numbers-as-stored).
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] for invalid journeys, `n_channels == 0`, or `order == 0`.
/// - [`crate::ErrorKind::WorkLimit`] if `journeys.len() > MAX_JOURNEYS`,
///   `n_channels > MAX_CHANNELS`, `order > MAX_MARKOV_ORDER`, the number of distinct observed
///   history states exceeds [`MAX_MARKOV_STATES`], or working memory cannot be reserved.
/// - [`crate::ErrorKind::NotIdentified`] if `p_base == 0.0` (no conversions) or if all removal
///   effects sum to `0.0`.
/// - [`crate::ErrorKind::NotConvergent`] or [`crate::ErrorKind::InsufficientPrecision`] if a
///   linear solve is singular, has reciprocal 1-norm condition number below `1e-12`, or yields a
///   probability or removal effect outside `[0, 1]` beyond its condition-scaled tolerance.
/// - [`crate::ErrorKind::OutOfRange`] if accumulated conversion value or linear-solve arithmetic
///   overflows `f64`.
pub fn markov_attribution(
    journeys: &[Journey],
    n_channels: usize,
    order: usize,
) -> Result<MarkovAttributionResult, Error> {
    validate_journeys(journeys, n_channels)?;
    if order == 0 {
        return Err(INVALID_MARKOV_ORDER);
    }
    if order > MAX_MARKOV_ORDER {
        return Err(MARKOV_ORDER_LIMIT);
    }

    // Collect distinct observed non-Start channel history states in deterministic order.
    let mut state_ids: BTreeMap<HistoryState, usize> = BTreeMap::new();
    let mut states: Vec<HistoryState> = Vec::new();
    let mut channel_seen = vec![false; n_channels];
    let mut total_val_sum = NeumaierSum::default();

    for j in journeys {
        if j.converted {
            total_val_sum.add(j.value);
        }
        let mut hist = HistoryState::empty();
        for &ch in &j.channels {
            channel_seen[ch] = true;
            hist = hist.push(ch, order);
            if let Entry::Vacant(entry) = state_ids.entry(hist) {
                if states.len() >= MAX_MARKOV_STATES {
                    return Err(MARKOV_STATES_LIMIT);
                }
                let idx = states.len();
                entry.insert(idx);
                states.push(hist);
            }
        }
    }

    let total_value = total_val_sum.total();
    if !total_value.is_finite() {
        return Err(VALUE_OVERFLOW);
    }

    let num_states = states.len();
    let mat_len = num_states
        .checked_mul(num_states)
        .ok_or(MARKOV_STATES_LIMIT)?;

    // Count transitions: Start -> s, s -> s', s -> Conversion, and total outgoing from s.
    let mut start_counts = vec![0u64; num_states];
    let mut trans_counts = Vec::new();
    trans_counts
        .try_reserve_exact(mat_len)
        .map_err(|_| ALLOCATION_FAILED)?;
    trans_counts.resize(mat_len, 0u64);
    let mut conv_counts = vec![0u64; num_states];
    let mut row_totals = vec![0u64; num_states];

    for j in journeys {
        let mut hist = HistoryState::empty();
        let mut prev_idx: Option<usize> = None;
        for &ch in &j.channels {
            hist = hist.push(ch, order);
            let curr_idx = state_ids[&hist];
            if let Some(p_idx) = prev_idx {
                trans_counts[p_idx * num_states + curr_idx] += 1;
                row_totals[p_idx] += 1;
            } else {
                start_counts[curr_idx] += 1;
            }
            prev_idx = Some(curr_idx);
        }
        if let Some(last_idx) = prev_idx {
            if j.converted {
                conv_counts[last_idx] += 1;
            }
            row_totals[last_idx] += 1;
        }
    }

    let start_total = journeys.len() as f64;
    let p_start: Vec<f64> = start_counts
        .iter()
        .map(|&c| (c as f64) / start_total)
        .collect();

    let (p_base, tol_base) = solve_conversion_probability(
        &trans_counts,
        &conv_counts,
        &row_totals,
        &p_start,
        num_states,
        None,
    )?;
    if p_base <= 0.0 {
        return Err(NO_CONVERSIONS_MARKOV);
    }

    let mut removal_effects = vec![0.0; n_channels];

    for c in 0..n_channels {
        if !channel_seen[c] {
            continue;
        }
        let (p_without, tol_without) = solve_conversion_probability(
            &trans_counts,
            &conv_counts,
            &row_totals,
            &p_start,
            num_states,
            Some((c, &states)),
        )?;
        let raw_re = 1.0 - p_without / p_base;
        let re_tol = PROB_CLAMP_TOL
            .max((tol_base + tol_without) / p_base)
            .min(PROB_CLAMP_MAX);
        if !raw_re.is_finite() || raw_re < -re_tol || raw_re > 1.0 + re_tol {
            return Err(MARKOV_PROB_PRECISION);
        }
        let re = normalize_zero(raw_re.clamp(0.0, 1.0));
        removal_effects[c] = re;
    }

    let mut channel_shares = removal_effects.clone();
    let total_re = shares_out(&mut channel_shares);
    if !total_re.is_finite() {
        return Err(VALUE_OVERFLOW);
    }
    if total_re <= 0.0 {
        return Err(ZERO_REMOVAL_EFFECTS);
    }

    let mut channel_credits = vec![0.0; n_channels];
    for (credit, share) in channel_credits.iter_mut().zip(&channel_shares) {
        *credit = normalize_zero(total_value * share);
        if !credit.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
    }

    Ok(MarkovAttributionResult {
        baseline_conversion_rate: p_base,
        removal_effects,
        channel_shares,
        channel_credits,
        total_value,
    })
}

/// Full-enumeration cooperative-game Shapley values for an `n_channels`-player game (Shapley, 1953).
///
/// `coalition_values` must have length `2^n_channels`, indexed by bitmask `mask` where bit `i`
/// (`(mask >> i) & 1 == 1`) indicates that channel `i` belongs to coalition `S`. In particular,
/// `coalition_values[0]` is `v(empty)` and `coalition_values[(1 << n_channels) - 1]` is `v(N)`.
///
/// Computes:
///
/// `phi_i = sum_{S subseteq N \ {i}} (|S|! (n - |S| - 1)! / n!) * (v(S union {i}) - v(S))`
///
/// using exact integer denominators `n * C(n - 1, |S|)` and Neumaier compensated summation.
/// Satisfies the dummy-player axiom exactly (`phi_i == 0.0` whenever every marginal contribution
/// of `i` is `0.0`), and efficiency (`sum_i phi_i = v(N) - v(empty)`) and symmetry up to
/// rounding.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `n_channels == 0`,
///   `coalition_values.len() != (1 << n_channels)`, or any entry is non-finite.
/// - [`crate::ErrorKind::WorkLimit`] if `n_channels > MAX_SHAPLEY_CHANNELS`.
/// - [`crate::ErrorKind::OutOfRange`] if an intermediate or final sum overflows `f64`.
pub fn shapley_attribution(coalition_values: &[f64], n_channels: usize) -> Result<Vec<f64>, Error> {
    if n_channels == 0 {
        return Err(ZERO_CHANNELS);
    }
    if n_channels > MAX_SHAPLEY_CHANNELS {
        return Err(TOO_MANY_SHAPLEY_CHANNELS);
    }
    let expected_len = 1usize << n_channels;
    if coalition_values.len() != expected_len {
        return Err(COALITION_LEN_MISMATCH);
    }
    for &v in coalition_values {
        if !v.is_finite() {
            return Err(INVALID_COALITION_VALUE);
        }
    }

    // Exact integer denominators n * C(n - 1, k) for k = 0..n.
    let denoms = shapley_denominators(n_channels);
    let half = 1usize << (n_channels - 1);
    let mut phi = vec![0.0; n_channels];

    for (i, phi_i) in phi.iter_mut().enumerate() {
        let low_mask = (1usize << i) - 1;
        let bit = 1usize << i;
        let mut by_size = [NeumaierSum::default(); MAX_SHAPLEY_CHANNELS];

        for idx in 0..half {
            let s = ((idx & !low_mask) << 1) | (idx & low_mask);
            let s_with_i = s | bit;
            let k = s.count_ones() as usize;
            let diff = coalition_values[s_with_i] - coalition_values[s];
            if !diff.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            by_size[k].add(diff);
        }

        let mut total = NeumaierSum::default();
        for k in 0..n_channels {
            let bucket = by_size[k].total();
            if !bucket.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            let term = bucket / (denoms[k] as f64);
            if !term.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            total.add(term);
        }

        let val = total.total();
        if !val.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        *phi_i = val;
    }

    Ok(phi)
}

/// Shapley-value attribution computed directly from customer touchpoint journeys.
///
/// Defines the coalition characteristic function `v(S)` as the total converted value of all journeys
/// whose set of distinct channels `U_j` is a subset of `S`:
///
/// `v(S) = sum_{j : j.converted and U_j subseteq S} j.value`
///
/// Because `v(S)` is a nonnegative linear combination of unanimity games `u_{U_j}(S)`, Shapley's
/// additivity axiom implies that the exact Shapley value splits each converting journey's value
/// equally across its distinct channels `U_j` (`j.value / |U_j|`). Evaluating that exact
/// decomposition directly avoids floating-point cancellation on mixed-scale journeys, runs in
/// `O(total_touchpoints + n_channels)` time and `O(n_channels)` memory, and admits up to
/// [`MAX_CHANNELS`] channels (unlike [`shapley_attribution`], which takes an explicit
/// `2^n_channels` table bounded by [`MAX_SHAPLEY_CHANNELS`]).
///
/// For non-additive coalition value functions (such as empirical conversion rates or uplift
/// models), supply `v(S)` directly to [`shapley_attribution`].
///
/// The order of two touches is [compared as stored](crate#numbers-as-stored).
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] for invalid journeys or `n_channels == 0`.
/// - [`crate::ErrorKind::WorkLimit`] if `journeys.len() > MAX_JOURNEYS` or
///   `n_channels > MAX_CHANNELS`.
/// - [`crate::ErrorKind::OutOfRange`] if accumulated values overflow `f64`.
pub fn shapley_from_journeys(
    journeys: &[Journey],
    n_channels: usize,
) -> Result<AttributionResult, Error> {
    let scale = validate_journeys(journeys, n_channels)?;

    let mut credits = vec![NeumaierSum::default(); n_channels];
    let mut total_sum = NeumaierSum::default();
    let mut seen_epoch = vec![0usize; n_channels];
    let mut unique: Vec<ChannelId> = Vec::with_capacity(n_channels);

    for (idx, j) in journeys.iter().enumerate() {
        if !j.converted {
            continue;
        }
        let value = j.value * scale;
        total_sum.add(value);
        let epoch = idx + 1;
        unique.clear();
        for &ch in &j.channels {
            if seen_epoch[ch] != epoch {
                seen_epoch[ch] = epoch;
                unique.push(ch);
            }
        }
        let share = value / (unique.len() as f64);
        if !share.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        for &ch in &unique {
            credits[ch].add(share);
        }
    }

    finalize_attribution_result(scale, &credits, total_sum)
}

/// Fixed-capacity chronological channel history tuple for `1..=MAX_MARKOV_ORDER` Markov states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct HistoryState {
    len: u8,
    channels: [ChannelId; MAX_MARKOV_ORDER],
}

impl HistoryState {
    const fn empty() -> Self {
        Self {
            len: 0,
            channels: [0; MAX_MARKOV_ORDER],
        }
    }

    fn push(mut self, ch: ChannelId, order: usize) -> Self {
        let current = self.len as usize;
        if current < order {
            self.channels[current] = ch;
            self.len = (current + 1) as u8;
        } else {
            for i in 0..(order - 1) {
                self.channels[i] = self.channels[i + 1];
            }
            self.channels[order - 1] = ch;
        }
        self
    }

    fn contains(&self, ch: ChannelId) -> bool {
        self.channels[..(self.len as usize)].contains(&ch)
    }
}

/// Neumaier compensated accumulator to reduce rounding drift across large sums.
#[derive(Debug, Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if !t.is_finite() {
            self.sum = t;
            self.comp = 0.0;
            return;
        }
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    fn total(self) -> f64 {
        normalize_zero(self.sum + self.comp)
    }
}

#[inline]
fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

// Return a common power of two for splitting very small amounts. Select it
// during validation so that all journeys are accumulated in the same units.
fn validate_journeys(journeys: &[Journey], n_channels: usize) -> Result<f64, Error> {
    if n_channels == 0 {
        return Err(ZERO_CHANNELS);
    }
    if n_channels > MAX_CHANNELS {
        return Err(TOO_MANY_CHANNELS);
    }
    if journeys.is_empty() {
        return Err(EMPTY_JOURNEYS);
    }
    if journeys.len() > MAX_JOURNEYS {
        return Err(TOO_MANY_JOURNEYS);
    }

    let mut largest = 0.0_f64;
    for j in journeys {
        if j.converted {
            largest = largest.max(j.value);
        }
        if j.channels.is_empty() {
            return Err(EMPTY_TOUCHPOINTS);
        }
        if !j.value.is_finite() || j.value < 0.0 {
            return Err(INVALID_VALUE);
        }
        for &ch in &j.channels {
            if ch >= n_channels {
                return Err(CHANNEL_OUT_OF_RANGE);
            }
        }
        if let Some(ts) = &j.timestamps {
            if ts.len() != j.channels.len() {
                return Err(TIMESTAMP_LEN_MISMATCH);
            }
            let mut prev: Option<f64> = None;
            for &t in ts {
                if !t.is_finite() {
                    return Err(INVALID_TIMESTAMP);
                }
                if let Some(p) = prev
                    && t < p
                {
                    return Err(NON_MONOTONIC_TIMESTAMPS);
                }
                prev = Some(t);
            }
        }
    }

    Ok(if largest < 1e-250 {
        2.0_f64.powi(512)
    } else {
        1.0
    })
}

fn finalize_attribution_result(
    scale: f64,
    credit_sums: &[NeumaierSum],
    total_sum: NeumaierSum,
) -> Result<AttributionResult, Error> {
    let total_value = total_sum.total();
    if !total_value.is_finite() {
        return Err(VALUE_OVERFLOW);
    }

    let n = credit_sums.len();
    let mut channel_credits = vec![0.0; n];
    let mut channel_shares = vec![0.0; n];

    for i in 0..n {
        let credit = credit_sums[i].total();
        if !credit.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        channel_credits[i] = credit / scale;
        channel_shares[i] = credit;
    }
    if !shares_out(&mut channel_shares).is_finite() {
        return Err(VALUE_OVERFLOW);
    }

    Ok(AttributionResult {
        channel_credits,
        channel_shares,
        total_value: total_value / scale,
    })
}

/// Computes exact integer denominators `n * C(n - 1, k)` for `k = 0..n`.
fn shapley_denominators(n: usize) -> [u64; MAX_SHAPLEY_CHANNELS] {
    let mut out = [0u64; MAX_SHAPLEY_CHANNELS];
    let n_u64 = n as u64;
    let m = (n - 1) as u64;
    let mut binom = 1u64;
    out[0] = n_u64;
    for (k, slot) in out.iter_mut().enumerate().take(n).skip(1) {
        let k_u64 = k as u64;
        // C(m, k) = C(m, k - 1) * (m - k + 1) / k; multiplication is exact in u64 for m <= 19.
        binom = (binom * (m - k_u64 + 1)) / k_u64;
        *slot = n_u64 * binom;
    }
    out
}

/// Solves for the conversion probability from `Start`, either on the full empirical chain
/// (`removed == None`) or with every state containing `removed_channel` redirected to `Null`
/// (`removed == Some((removed_channel, states))`).
///
/// Returns `(probability, prob_tol)` where `prob_tol` is the condition-scaled tolerance for
/// floating-point rounding in the linear solve.
fn solve_conversion_probability(
    trans_counts: &[u64],
    conv_counts: &[u64],
    row_totals: &[u64],
    p_start: &[f64],
    num_states: usize,
    removed: Option<(ChannelId, &[HistoryState])>,
) -> Result<(f64, f64), Error> {
    let kept: Vec<usize> = match removed {
        None => (0..num_states).collect(),
        Some((ch, states)) => states
            .iter()
            .enumerate()
            .filter_map(|(idx, st)| (!st.contains(ch)).then_some(idx))
            .collect(),
    };

    let m = kept.len();
    if m == 0 {
        return Ok((0.0, PROB_CLAMP_TOL));
    }

    // If no remaining state can transition directly to Conversion, absorption at Conversion is
    // impossible because (I - Q_sub) is nonsingular and the unique solution to (I - Q_sub) h = 0
    // is h = 0.
    let mut any_conv = false;
    let mut r_sub = vec![0.0; m];
    for (ti, &src) in kept.iter().enumerate() {
        let conv = conv_counts[src];
        if conv > 0 {
            any_conv = true;
            r_sub[ti] = (conv as f64) / (row_totals[src] as f64);
        }
    }
    if !any_conv {
        return Ok((0.0, PROB_CLAMP_TOL));
    }

    let mut a = Vec::new();
    a.try_reserve_exact(m * m).map_err(|_| ALLOCATION_FAILED)?;
    a.resize(m * m, 0.0);

    for (ti, &src) in kept.iter().enumerate() {
        let total = row_totals[src];
        let denom = total as f64;
        for (tj, &dst) in kept.iter().enumerate() {
            let cnt = trans_counts[src * num_states + dst];
            a[ti * m + tj] = if ti == tj {
                // Exact integer difference eliminates self-loop cancellation when Q_{ii} is near 1.
                ((total - cnt) as f64) / denom
            } else if cnt > 0 {
                -(cnt as f64) / denom
            } else {
                0.0
            };
        }
    }

    let (h, rcond) = solve_linear_system(&a, &r_sub, m)?;

    let mut p_conv = NeumaierSum::default();
    for (ti, &src) in kept.iter().enumerate() {
        let ps = p_start[src];
        if ps > 0.0 {
            p_conv.add(ps * h[ti]);
        }
    }
    let prob = p_conv.total();
    let prob_tol = PROB_CLAMP_TOL
        .max(64.0 * (m as f64) * f64::EPSILON / rcond)
        .min(PROB_CLAMP_MAX);
    if !prob.is_finite() || prob < -prob_tol || prob > 1.0 + prob_tol {
        return Err(MARKOV_PROB_PRECISION);
    }
    Ok((normalize_zero(prob.clamp(0.0, 1.0)), prob_tol))
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Solves an `n x n` dense linear system `A x = b` using row-equilibrated Gaussian elimination
/// with partial pivoting and a variant of Higham's (1988) Algorithm 4.1, a deterministic 1-norm reciprocal condition estimator.
fn solve_linear_system(a: &[f64], b: &[f64], n: usize) -> Result<(Vec<f64>, f64), Error> {
    if n == 0 {
        return Err(SINGULAR_MARKOV_SYSTEM);
    }

    let mut a_eq = vec![0.0; n * n];
    let mut b_eq = vec![0.0; n];
    for i in 0..n {
        let row = &a[i * n..(i + 1) * n];
        let mut scale = 0.0_f64;
        for &val in row {
            if !val.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            let av = val.abs();
            if av > scale {
                scale = av;
            }
        }
        if scale == 0.0 {
            return Err(SINGULAR_MARKOV_SYSTEM);
        }
        for j in 0..n {
            a_eq[i * n + j] = row[j] / scale;
        }
        let bi = b[i] / scale;
        if !bi.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        b_eq[i] = bi;
    }

    let mut norm_a1 = 0.0_f64;
    for j in 0..n {
        let mut col_sum = 0.0;
        for i in 0..n {
            col_sum += a_eq[i * n + j].abs();
        }
        if col_sum > norm_a1 {
            norm_a1 = col_sum;
        }
    }
    if !norm_a1.is_finite() || norm_a1 == 0.0 {
        return Err(SINGULAR_MARKOV_SYSTEM);
    }

    let mut lu = a_eq;
    let mut perm: Vec<usize> = (0..n).collect();

    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let cand = lu[i * n + k].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = i;
            }
        }
        if !pivot_abs.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        if pivot_abs == 0.0 {
            return Err(SINGULAR_MARKOV_SYSTEM);
        }
        if pivot_row != k {
            perm.swap(k, pivot_row);
            for j in 0..n {
                lu.swap(k * n + j, pivot_row * n + j);
            }
        }
        let pivot = lu[k * n + k];
        for i in (k + 1)..n {
            let mult = lu[i * n + k] / pivot;
            if !mult.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            lu[i * n + k] = mult;
            for j in (k + 1)..n {
                let updated = lu[i * n + j] - mult * lu[k * n + j];
                if !updated.is_finite() {
                    return Err(VALUE_OVERFLOW);
                }
                lu[i * n + j] = updated;
            }
        }
    }

    let norm_inv1 = estimate_inv_norm1(&lu, &perm, n)?;
    let denom = norm_a1 * norm_inv1;
    let rcond = if !denom.is_finite() || denom <= 0.0 {
        0.0
    } else {
        (1.0 / denom).min(1.0)
    };
    if !rcond.is_finite() || rcond < RCOND_MIN {
        return Err(ILL_CONDITIONED_MARKOV_SYSTEM);
    }

    let x = lu_solve(&lu, &perm, &b_eq, n)?;
    Ok((x, rcond))
}

fn lu_solve(lu: &[f64], perm: &[usize], rhs: &[f64], n: usize) -> Result<Vec<f64>, Error> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = rhs[perm[i]];
        for j in 0..i {
            sum -= lu[i * n + j] * y[j];
        }
        if !sum.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        y[i] = sum;
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= lu[i * n + j] * x[j];
        }
        let val = sum / lu[i * n + i];
        if !val.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        x[i] = val;
    }
    Ok(x)
}

fn lu_solve_transpose(
    lu: &[f64],
    perm: &[usize],
    rhs: &[f64],
    n: usize,
) -> Result<Vec<f64>, Error> {
    let mut w = vec![0.0; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= lu[j * n + i] * w[j];
        }
        let val = sum / lu[i * n + i];
        if !val.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        w[i] = val;
    }
    let mut u = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = w[i];
        for j in (i + 1)..n {
            sum -= lu[j * n + i] * u[j];
        }
        if !sum.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        u[i] = sum;
    }
    let mut x = vec![0.0; n];
    for i in 0..n {
        x[perm[i]] = u[i];
    }
    Ok(x)
}

fn estimate_inv_norm1(lu: &[f64], perm: &[usize], n: usize) -> Result<f64, Error> {
    let mut x = vec![1.0 / (n as f64); n];
    let mut v = match lu_solve(lu, perm, &x, n) {
        Ok(v) => v,
        Err(e) if e.kind() == crate::ErrorKind::OutOfRange => return Ok(f64::INFINITY),
        Err(e) => return Err(e),
    };
    let mut est: f64 = v.iter().map(|val| val.abs()).sum();
    if !est.is_finite() {
        return Ok(f64::INFINITY);
    }
    if n == 1 {
        return Ok(est);
    }

    let mut xi: Vec<f64> = v
        .iter()
        .map(|&val| if val >= 0.0 { 1.0 } else { -1.0 })
        .collect();
    let mut z = match lu_solve_transpose(lu, perm, &xi, n) {
        Ok(z) => z,
        Err(e) if e.kind() == crate::ErrorKind::OutOfRange => return Ok(f64::INFINITY),
        Err(e) => return Err(e),
    };

    for _ in 0..5 {
        let mut best_idx = 0usize;
        let mut best_abs = z[0].abs();
        for (i, &zi) in z.iter().enumerate().skip(1) {
            let az = zi.abs();
            if az > best_abs {
                best_abs = az;
                best_idx = i;
            }
        }
        if best_abs <= dot(&z, &x) {
            break;
        }
        x.fill(0.0);
        x[best_idx] = 1.0;
        v = match lu_solve(lu, perm, &x, n) {
            Ok(v) => v,
            Err(e) if e.kind() == crate::ErrorKind::OutOfRange => return Ok(f64::INFINITY),
            Err(e) => return Err(e),
        };
        let new_est: f64 = v.iter().map(|val| val.abs()).sum();
        if !new_est.is_finite() {
            return Ok(f64::INFINITY);
        }
        if new_est <= est {
            break;
        }
        est = new_est;
        for (xi_i, &vi) in xi.iter_mut().zip(v.iter()) {
            *xi_i = if vi >= 0.0 { 1.0 } else { -1.0 };
        }
        z = match lu_solve_transpose(lu, perm, &xi, n) {
            Ok(z) => z,
            Err(e) if e.kind() == crate::ErrorKind::OutOfRange => return Ok(f64::INFINITY),
            Err(e) => return Err(e),
        };
    }

    let denom_idx = (n - 1) as f64;
    for (i, xi_i) in x.iter_mut().enumerate() {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        *xi_i = sign * (1.0 + (i as f64) / denom_idx);
    }
    let v_alt = match lu_solve(lu, perm, &x, n) {
        Ok(v) => v,
        Err(e) if e.kind() == crate::ErrorKind::OutOfRange => return Ok(f64::INFINITY),
        Err(e) => return Err(e),
    };
    let alt_norm: f64 = v_alt.iter().map(|val| val.abs()).sum();
    if !alt_norm.is_finite() {
        return Ok(f64::INFINITY);
    }
    let alt_est = (2.0 * alt_norm) / (3.0 * (n as f64));
    if !alt_est.is_finite() {
        return Ok(f64::INFINITY);
    }
    if alt_est > est {
        est = alt_est;
    }
    Ok(est)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapley_denominators_match_factorials() {
        let fact = |k: usize| -> u128 { (1..=(k as u128)).product() };
        for n in 1..=MAX_SHAPLEY_CHANNELS {
            let denoms = shapley_denominators(n);
            for (k, &d) in denoms.iter().enumerate().take(n) {
                let exact = fact(n) / (fact(k) * fact(n - 1 - k));
                assert_eq!(d as u128, exact, "mismatch for n={n}, k={k}");
            }
        }
    }

    #[test]
    fn history_state_slides_window_at_order() {
        let mut h = HistoryState::empty();
        h = h.push(3, 2);
        assert_eq!(h.len, 1);
        assert!(h.contains(3));
        assert!(!h.contains(5));

        h = h.push(5, 2);
        assert_eq!(h.len, 2);
        assert!(h.contains(3));
        assert!(h.contains(5));

        h = h.push(7, 2);
        assert_eq!(h.len, 2);
        assert!(!h.contains(3));
        assert!(h.contains(5));
        assert!(h.contains(7));
    }
}
